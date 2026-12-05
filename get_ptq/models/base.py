"""Model-adapter contracts shared by GET, GMS and GSS.

A model is an ordered sequence of stages. Each stage is a torch module with named input
and output tensors (shape + dtype). Every stage becomes one ONNX file and one TensorRT
engine, so each can run at its own precision. Only what actually differs between models
lives here: stages, recipes, input preprocessing, and the final binarization.
"""
from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch

DTYPES = {"float32": torch.float32, "int32": torch.int32, "int64": torch.int64}
PRECISIONS = ("fp32", "fp16", "int8", "int8_fp16")


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple
    dtype: str = "float32"
    valid_range: tuple | None = None  # inclusive (lo, hi); required for integer tensors

    def torch_dtype(self):
        return DTYPES[self.dtype]

    def dummy(self, seed: int = 0) -> torch.Tensor:
        """A valid example input. Integer tensors are drawn inside valid_range, never random floats."""
        g = torch.Generator().manual_seed(seed)
        if self.dtype == "float32":
            return torch.randn(*self.shape, generator=g)
        if self.valid_range is None:
            raise ValueError(f"integer tensor {self.name!r} needs a valid_range")
        lo, hi = self.valid_range
        return torch.randint(lo, hi + 1, self.shape, generator=g, dtype=self.torch_dtype())

    def check(self, t: torch.Tensor, where: str = "", check_finite: bool = False) -> None:
        """Reject wrong shape, dtype, non-finite floats (when check_finite=True), or out-of-range ints."""
        if tuple(t.shape) != tuple(self.shape):
            raise ValueError(f"{where}{self.name}: shape {tuple(t.shape)} != expected {tuple(self.shape)}")
        if t.dtype != self.torch_dtype():
            raise ValueError(f"{where}{self.name}: dtype {t.dtype} != expected {self.torch_dtype()}")
        if check_finite and t.is_floating_point() and not bool(torch.isfinite(t).all()):
            raise ValueError(f"{where}{self.name}: contains non-finite values (NaN or Inf)")
        if self.dtype != "float32" and self.valid_range is not None:
            lo, hi = self.valid_range
            if int(t.min()) < lo or int(t.max()) > hi:
                raise ValueError(f"{where}{self.name}: values outside [{lo}, {hi}]")


@dataclass
class Stage:
    name: str
    module: torch.nn.Module
    inputs: list
    outputs: list
    # float exceptions recorded in manifests (e.g. a lookup table kept FP32 in every recipe)
    float_exceptions: tuple = ()

    def __call__(self, *args):
        out = self.module(*args)
        return out if isinstance(out, (tuple, list)) else (out,)


def run_stage_chain(stages, feeds: dict, runner=None, *, validate: bool = True,
                    check_finite: bool = False, context: str = "") -> dict:
    """Run stages in order. feeds: name -> tensor. Returns the pool of all named tensors.

    runner(stage, inputs_tuple) -> outputs tuple lets callers swap in TensorRT engines
    while keeping the same wiring as the PyTorch chain.
    When validate=True (default), enforces TensorSpec count, shape, dtype, and integer valid_range
    at every stage boundary; when check_finite=True (eval_policy='v2'), also rejects NaN/Inf floats
    at intermediate stage boundaries before downstream argmax/palette steps can mask them!
    """
    prefix = f"{context}/" if context else ""
    pool = dict(feeds)
    for st in stages:
        if validate:
            for s in st.inputs:
                if s.name not in pool:
                    raise KeyError(f"{prefix}{st.name}: missing input tensor {s.name!r}")
                s.check(pool[s.name], where=f"{prefix}{st.name}/in/", check_finite=check_finite)
        ins = tuple(pool[s.name] for s in st.inputs)
        outs = runner(st, ins) if runner else st(*ins)
        if not isinstance(outs, (tuple, list)):
            outs = (outs,)
        if len(outs) != len(st.outputs):
            raise ValueError(f"{prefix}{st.name}: got {len(outs)} output(s), expected {len(st.outputs)}")
        for spec, t in zip(st.outputs, outs):
            if validate:
                spec.check(t, where=f"{prefix}{st.name}/out/", check_finite=check_finite)
            pool[spec.name] = t
    return pool


class ModelAdapter:
    """Base class. Subclasses fill in name, stages, recipes, binarize and identity."""

    name: str = "?"
    stages: list
    recipes: "OrderedDict[str, tuple]"  # slug -> (label, prec_stage1, prec_stage2, ...)
    threshold_rule: str = ">=0.5"

    @property
    def stage_names(self):
        return [s.name for s in self.stages]

    @property
    def input_spec(self) -> TensorSpec:
        return self.stages[0].inputs[0]

    @property
    def output_spec(self) -> TensorSpec:
        return self.stages[-1].outputs[0]

    def binarize(self, score: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def identity(self) -> dict:
        """Hashes and settings that define the weights/recipe (goes into the cache manifest)."""
        return {"model": self.name}

    def diagnostics(self, pool: dict) -> dict:
        return {}

    def validate_recipes(self, configs: dict) -> None:
        validate_recipes(self, configs)


def validate_recipes(adapter: ModelAdapter, configs: dict) -> None:
    n = len(adapter.stages)
    for slug, (label, *precs) in configs.items():
        if slug not in adapter.recipes:
            raise ValueError(f"{adapter.name}: unknown configuration {slug!r}; "
                             f"supported: {', '.join(adapter.recipes)}")
        if tuple(adapter.recipes[slug][1:]) != tuple(precs):
            raise ValueError(f"{adapter.name}: configuration {slug!r} differs from the registered recipe")
        if len(precs) != n:
            raise ValueError(f"{adapter.name}: configuration {slug!r} has {len(precs)} precisions for {n} stages")
        bad = [p for p in precs if p not in PRECISIONS]
        if bad:
            raise ValueError(f"{adapter.name}: configuration {slug!r}: unsupported precision {bad}")


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def file_identity(path: str | None) -> dict:
    if not path or not os.path.isfile(path):
        return {"path": path, "sha256": None}
    return {"path": os.path.abspath(path), "sha256": sha256_file(path), "bytes": os.path.getsize(path)}


# The nine three-stage recipes used for GET (kept as-is; slugs are legacy and positional).
def three_stage_recipes(labels: dict | None = None) -> "OrderedDict[str, tuple]":
    r = OrderedDict([
        ("fp32",           ("FP32 (TensorRT baseline)",            "fp32", "fp32", "fp32")),
        ("fp16",           ("FP16 all parts",                      "fp16", "fp16", "fp16")),
        ("int8_all",       ("INT8 all parts",                      "int8", "int8", "int8")),
        ("int8_enc",       ("INT8 encoder only",                   "int8", "fp32", "fp32")),
        ("int8_etn",       ("INT8 ETN only",                       "fp32", "int8", "fp32")),
        ("int8_dec",       ("INT8 decoder only",                   "fp32", "fp32", "int8")),
        ("mix_vae8_etn16", ("Mixed: INT8 VAE + FP16 ETN",          "int8", "fp16", "int8")),
        ("mix_enc8_fp16",  ("Mixed: INT8 encoder + FP16 ETN/dec",  "int8", "fp16", "fp16")),
        ("mix_int8_fp16",  ("Mixed: INT8 + FP16 fallback, all",    "int8_fp16", "int8_fp16", "int8_fp16")),
    ])
    if labels:
        r = OrderedDict((k, (labels.get(k, v[0]), *v[1:])) for k, v in r.items())
    return r
