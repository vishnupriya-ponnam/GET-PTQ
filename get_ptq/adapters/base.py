"""Common interface for models that are split into TensorRT stages.

GET's own code (get_ptq/models.py, get_ptq/experiments.py) hard-codes three parts with one
input each. MedSegDiff-V2 and SDSeg don't fit that exactly:

* SDSeg has three parts, but its UNet takes two inputs (the image condition and the starting noise).
* MedSegDiff-V2 has two parts: an anchor (highway) network that runs once per image, and a
  denoising UNet that runs once per sampling step with three inputs (x_t, t, anchor).

An adapter describes one model in a form the generic pipeline (get_ptq/multistage.py) can
export, quantize, build and run, without knowing anything else about the model.

The pipeline calls `adapter.infer(run, image, extras)`, where `run(stage, **inputs)` runs one
stage. During the PyTorch reference run it calls the PyTorch module; during a TensorRT
configuration it calls the engine for that stage at that configuration's precision. So the
sampling loop (for example DDIM) is written once, in the adapter, and is identical for every
precision.
"""
from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np
import torch


class StageAdapter:
    model: str = ""                     # short id used in result folders, e.g. "sdseg"
    stages: tuple[str, ...] = ()        # stage ids in pipeline order
    stage_labels: dict[str, str] = {}   # how each stage is called in tables
    native_size: int = 256              # resolution the network runs at
    latency_iters: int = 100            # end-to-end timing repeats (median is reported)
    latency_warmup: int = 20

    # ------------------------------------------------------------------ model
    def load(self) -> dict[str, torch.nn.Module]:
        """Return {stage: module} on CPU, eval mode, trained weights loaded, grads off."""
        raise NotImplementedError

    def input_spec(self, stage: str) -> "OrderedDict[str, tuple[int, ...]]":
        """Ordered {input name: fixed shape}. The module's forward takes them in this order."""
        raise NotImplementedError

    # ------------------------------------------------------------------ data
    def preprocess(self, data_dir: str, name: str) -> np.ndarray:
        """Load one image the way the model's own test code does. Returns (1, 3, S, S) float32."""
        raise NotImplementedError

    def extras(self, index: int, seed: int) -> dict[str, np.ndarray]:
        """Fixed random inputs for one image (for example the starting noise).

        The same image always gets the same noise, in every precision configuration, so the
        FP32-vs-quantized mask comparison measures quantization only and not sampling noise.
        """
        return {}

    # ------------------------------------------------------------------ inference
    def infer(self, run, image: torch.Tensor, extras: dict[str, torch.Tensor]) -> torch.Tensor:
        """Full inference for one image. Returns foreground probability (1, 1, S, S) in [0, 1]."""
        raise NotImplementedError

    # ------------------------------------------------------------------ calibration
    def calib_keep(self, stage: str, call_index: int, image_index: int) -> bool:
        """Whether to keep the inputs of this stage call as a calibration sample.

        Stages that run once per image keep every call. A stage that runs many times per image
        (the MedSegDiff denoiser) overrides this to keep a spread of timesteps without storing
        every step of every image.
        """
        return True

    # ------------------------------------------------------------------ bookkeeping
    def describe(self) -> dict:
        """Extra facts written to environment.csv / run_manifest.json."""
        return {}


def sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def file_info(path: str | None) -> dict | None:
    if not path:
        return None
    ok = os.path.isfile(path)
    return {"path": os.path.abspath(path), "bytes": os.path.getsize(path) if ok else None,
            "sha256": sha256_file(path) if ok else None}


def git_info(path: str | None) -> dict | None:
    """Commit of the checkout containing `path`, and whether it has uncommitted changes."""
    import subprocess
    if not path:
        return None
    d = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    run = lambda *a: subprocess.run(["git", "-C", d, *a], capture_output=True, text=True)  # noqa: E731
    head = run("rev-parse", "HEAD")
    if head.returncode != 0:
        # an unpacked release tarball (no .git): its GIT_COMMIT file names the commit it was made from
        p = os.path.abspath(d)
        while True:
            f = os.path.join(p, "GIT_COMMIT")
            if os.path.isfile(f):
                return {"path": os.path.abspath(d), "commit": open(f).read().strip(), "dirty": False,
                        "source": "tarball"}
            if os.path.dirname(p) == p:
                return {"path": os.path.abspath(d), "commit": None}
            p = os.path.dirname(p)
    dirty = run("status", "--porcelain", "--untracked-files=no").stdout.strip()
    return {"path": os.path.abspath(d), "commit": head.stdout.strip(), "dirty": bool(dirty)}


def torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch
        return torch.load(path, map_location="cpu")
    except ModuleNotFoundError as e:
        # The downloaded LDM / SD-VAE checkpoints were saved by pytorch-lightning 1.x and also pickle
        # its callback and hyper-parameter objects. Only the tensors are used here, so unpickle
        # without that library (whose 1.x line doesn't install with current torch / Python).
        print(f"   {os.path.basename(path)}: '{e.name}' not installed; loading the tensors without it")
        return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_StubPickle)


class _Missing(dict):
    """Stands in for any class whose module isn't installed (unpickles as an empty holder)."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)

    def __hash__(self):
        return id(self)


class _StubUnpickler(__import__("pickle").Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            return type(name, (_Missing,), {"__module__": "missing." + module})


class _StubPickle:
    """pickle_module for torch.load: the stdlib pickle, but missing classes become _Missing."""
    import pickle as _p
    Unpickler = _StubUnpickler
    load = staticmethod(lambda f, **k: _StubUnpickler(f, **k).load())
    __name__ = "pickle"
