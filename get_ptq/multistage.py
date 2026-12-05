"""Generic version of experiments.py for models with any number of stages and multi-input stages.

Same protocol as the GET / GMS / GSS runs, so the numbers can go in the same tables:

* calibration: `n_calib` unlabeled TRAINING images, seed 0, ModelOpt `max` calibration
* FP32 baseline: TensorRT FP32 engine with TF32 off
* FP16: ModelOpt AutoCast FP16 graph, strongly typed build
* INT8: ModelOpt Q/DQ graph, strongly typed build (real INT8 kernels);
  int8_fp16 = INT8 Q/DQ with FP16 for every non-quantized layer
* evaluation on the WHOLE test split, at 224 x 224 against the same ground truth as GET
  (data.load_pair), with Dice / IoU / HD95 from metrics.py
* mask agreement vs the FP32 TensorRT mask, Wilcoxon signed-rank test on per-image Dice
* latency: median end-to-end time per image at batch 1, plus median time per stage call
* engine size: serialized engine bytes summed over stages

Output files have the same names and nearly the same columns as experiments.py
(summary.csv, per_image.csv, engines.csv, environment.csv, predictions.npz, summary.md,
run_manifest.json). The stage precision columns are named after the stages.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from tqdm.auto import tqdm

from .data import IMG_SIZE, load_pair
from .metrics import all_metrics, dice_iou

PRECISIONS = ("fp32", "fp16", "int8", "int8_fp16")


# ============================================================================ configurations
def default_configs(adapter) -> "OrderedDict[str, tuple]":
    """Precision configurations for this model: slug -> (label, precision per stage).

    For three stages the slugs are the same as in the GET / GMS / GSS runs (int8_enc = first stage,
    int8_etn = middle stage, int8_dec = last stage), so tables can be joined on the slug.
    """
    S = adapter.stages
    L = [adapter.stage_labels.get(s, s) for s in S]
    n = len(S)
    c = OrderedDict()
    c["fp32"] = ("FP32 (TensorRT baseline)", *["fp32"] * n)
    c["fp16"] = ("FP16 all parts", *["fp16"] * n)
    c["int8_all"] = ("INT8 all parts", *["int8"] * n)
    if n == 3:
        a, b, d = L
        c["int8_enc"] = (f"INT8 {a} only", "int8", "fp32", "fp32")
        c["int8_etn"] = (f"INT8 {b} only", "fp32", "int8", "fp32")
        c["int8_dec"] = (f"INT8 {d} only", "fp32", "fp32", "int8")
        c["mix_vae8_etn16"] = (f"Mixed: INT8 {a}/{d} + FP16 {b}", "int8", "fp16", "int8")
        c["mix_enc8_fp16"] = (f"Mixed: INT8 {a} + FP16 {b}/{d}", "int8", "fp16", "fp16")
    elif n == 2:
        a, b = L
        c[f"int8_{S[0]}"] = (f"INT8 {a} only", "int8", "fp32")
        c[f"int8_{S[1]}"] = (f"INT8 {b} only", "fp32", "int8")
        c[f"mix_{S[0]}8_{S[1]}16"] = (f"Mixed: INT8 {a} + FP16 {b}", "int8", "fp16")
        c[f"mix_{S[0]}16_{S[1]}8"] = (f"Mixed: FP16 {a} + INT8 {b}", "fp16", "int8")
    else:
        for i, s in enumerate(S):
            precs = ["fp32"] * n
            precs[i] = "int8"
            c[f"int8_{s}"] = (f"INT8 {L[i]} only", *precs)
    c["mix_int8_fp16"] = ("Mixed: INT8 + FP16 fallback, all", *["int8_fp16"] * n)
    return c


# ============================================================================ data
def load_split(split_file: str, split: str) -> list[str]:
    """GET's *_train_test_names.pkl: {'train': {'name_list': [...]}, 'test': {...}}."""
    with open(split_file, "rb") as f:
        return list(pickle.load(f)[split]["name_list"])


def train_val_split(train_names: list[str], val_fraction: float = 0.1, seed: int = 0):
    """(fit_names, val_names): the team's checkpoint-selection split (scripts/train_gss.py).

    n_val = max(4, round(N * val_fraction)) indices from RandomState(seed).permutation, both lists
    kept in split-file order. Checkpoints are selected on val_names ("train_val_split_hard_dice");
    the test split is never used. Calibration still draws from the whole training pool.
    """
    perm = np.random.RandomState(seed).permutation(len(train_names))
    n_val = max(4, int(round(len(train_names) * val_fraction)))
    val_idx, fit_idx = sorted(perm[:n_val].tolist()), sorted(perm[n_val:].tolist())
    return [train_names[i] for i in fit_idx], [train_names[i] for i in val_idx]


def check_files(data_dir: str, names: list[str]) -> None:
    missing = [f"{sub}/{n}.png" for n in names for sub in ("images", "masks")
               if not os.path.isfile(os.path.join(data_dir, sub, n + ".png"))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing in {data_dir} (e.g. {missing[:3]}). "
                                "Run scripts/prepare_dataset.py on the raw download first.")


def to_eval_mask(prob: torch.Tensor) -> np.ndarray:
    """Native-resolution probability (1, 1, S, S) -> binary mask at 224 x 224 (GET's eval size).

    Resize the probability map (bilinear), then threshold at 0.5, so every model is scored on the
    same 224 x 224 ground truth as GET, GMS and GSS.
    """
    p = torch.nan_to_num(prob.float(), nan=0.0, posinf=1.0, neginf=0.0).squeeze().cpu().numpy()
    if p.shape != (IMG_SIZE, IMG_SIZE):
        p = cv2.resize(p, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return (p >= 0.5).astype(np.uint8)


# ============================================================================ ONNX / ModelOpt
def export_onnx(module: torch.nn.Module, spec: "OrderedDict", path: str, opset: int = 17) -> str:
    dummies = tuple(torch.randn(*shape) for shape in spec.values())
    kw = dict(input_names=list(spec), output_names=["output"], opset_version=opset)
    with torch.no_grad():
        try:
            torch.onnx.export(module.cpu(), dummies, path, dynamo=False, **kw)
        except TypeError:  # older torch has no dynamo argument
            torch.onnx.export(module.cpu(), dummies, path, **kw)
    untie_initializers(path)
    return path


def untie_initializers(path: str) -> int:
    """Give every node its own copy of each constant it reads; returns how many copies were made.

    The ONNX exporter merges parameters with identical values into one initializer and feeds the
    other users through Identity nodes. In MedSegDiff-V2 this happens to every zero-initialised
    output convolution of an early checkpoint (all-zero weights are identical). ModelOpt then puts
    a QuantizeLinear behind such an Identity, and strongly typed TensorRT finds no INT8 + FP16
    kernel for 'weight -> Identity -> QuantizeLinear -> Conv' (Error Code 2, "No supported
    formats"). Copying the constant instead computes exactly the same graph.
    """
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    graph_outputs = {o.name for o in g.output}
    n_new = 0

    def add_copy(src: str, name: str):
        t = numpy_helper.from_array(numpy_helper.to_array(inits[src]), name)
        g.initializer.append(t)
        inits[name] = t

    keep, used = [], set()
    for n in g.node:  # Identity(constant) -> a constant of its own under the Identity's output name
        if n.op_type == "Identity" and n.input[0] in inits and n.output[0] not in graph_outputs:
            add_copy(n.input[0], n.output[0])
            n_new += 1
        else:
            keep.append(n)
    for n in keep:  # a constant read by several nodes -> one copy per extra reader
        for k, name in enumerate(n.input):
            if name not in inits:
                continue
            if name in used:
                new = f"{name}__copy{n_new}"
                add_copy(name, new)
                n.input[k] = new
                n_new += 1
            used.add(name)
    if n_new:
        del g.node[:]
        g.node.extend(keep)
        read = {i for n in g.node for i in n.input} | graph_outputs
        for t in [t for t in g.initializer if t.name not in read]:
            g.initializer.remove(t)
        onnx.checker.check_model(m)
        onnx.save(m, path)
    return n_new


INT8_VARIANTS = ("none", "concat_aware")


PASS_THROUGH = ("Cast", "Identity")


QUANTIZABLE = ("Conv", "ConvTranspose", "Gemm", "MatMul")


def quantizable_count(onnx_path: str, names: list[str]) -> int:
    """How many of `names` are layers INT8 would otherwise quantize (Conv / Gemm / MatMul);
    the rest are shape bookkeeping (Shape, Reshape) that is never quantized anyway."""
    import onnx
    ops = {n.name: n.op_type for n in onnx.load(onnx_path, load_external_data=False).graph.node}
    return sum(ops.get(n) in QUANTIZABLE for n in names)


def concat_consumer_nodes(onnx_path: str, through: tuple = PASS_THROUGH) -> list[str]:
    """Names of the nodes that read an output of a Concat node (the team's concat_aware rule).

    A Concat joins tensors with different ranges; ModelOpt gives the joined tensor one INT8 scale,
    which is what made GMS collapse (BUSI 10% Dice) until these consumers were left unquantized.
    SDSeg's UNet input is cat(noise, c) and both UNets concatenate skip connections.

    Difference from a literal reading: the guided-diffusion / LDM UNets put a Cast right after
    most Concats (GroupNorm32's x.float() and the UNet's input cast; FP32 -> FP32 in our exports).
    ModelOpt never quantizes a Cast, so excluding it would change nothing. Concat outputs are
    therefore followed through Cast / Identity to the layers that really read them, and those are
    returned. Without such pass-through nodes (e.g. GMS) the result equals the literal rule; pass
    through=() for the literal rule.
    """
    import onnx
    g = onnx.load(onnx_path, load_external_data=False).graph
    readers = {}
    for n in g.node:
        for i in n.input:
            readers.setdefault(i, []).append(n)
    found, todo = set(), [o for n in g.node if n.op_type == "Concat" for o in n.output]
    seen = set()
    while todo:
        t = todo.pop()
        if t in seen:
            continue
        seen.add(t)
        for n in readers.get(t, []):
            if n.op_type in through:
                todo.extend(n.output)
            else:
                found.add(n.name)
    return sorted(found)


_INT8_SCRIPT = r"""
import sys, json, numpy as np
from modelopt.onnx.quantization import quantize
a = json.loads(sys.argv[1])
z = np.load(a["calib"])
calib = {k: z[k] for k in z.files}
kw = {"nodes_to_exclude": a["exclude"]} if a["exclude"] else {}
quantize(onnx_path=a["onnx"], quantize_mode="int8", calibration_data=calib,
         calibration_method=a["method"], output_path=a["out"],
         high_precision_dtype=a["hp"], calibration_eps=a["eps"], **kw)
"""


def modelopt_int8(onnx_path: str, calib_npz: str, out_path: str, high_precision: str = "fp32",
                  calibration_method: str = "max", calibration_eps: list[str] | None = None,
                  nodes_to_exclude: list[str] | None = None) -> str:
    """ModelOpt INT8 Q/DQ insertion, with a dict of calibration arrays (one per ONNX input).

    Uses ModelOpt's Python API in a separate process, so ModelOpt can't patch ONNX Runtime in
    the notebook (same reason experiments.py uses a subprocess). The dict form is what lets
    multi-input stages (SDSeg UNet, MedSegDiff denoiser) be calibrated.

    ModelOpt can modify the ONNX file it is given, so it works on a private copy and the cached
    FP32 export stays untouched (as in the team's pipeline). nodes_to_exclude are exact node names
    (escaped, since ModelOpt treats them as regular expressions).
    """
    with tempfile.TemporaryDirectory() as tmp:
        private = os.path.join(tmp, os.path.basename(onnx_path))
        shutil.copyfile(onnx_path, private)
        excl = [f"^{re.escape(n)}$" for n in (nodes_to_exclude or [])]
        args = json.dumps({"onnx": private, "calib": calib_npz, "out": out_path, "hp": high_precision,
                           "method": calibration_method, "eps": calibration_eps or ["cuda:0", "cpu"],
                           "exclude": excl})
        res = subprocess.run([sys.executable, "-c", _INT8_SCRIPT, args], capture_output=True, text=True)
    if res.returncode != 0 or not os.path.isfile(out_path):
        raise RuntimeError(f"ModelOpt INT8 failed (exit code {res.returncode}) for {onnx_path}:\n"
                           f"{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return out_path


def modelopt_fp16(onnx_path: str, out_path: str) -> str:
    from .quantize import modelopt_fp16 as _fp16  # same AutoCast command as the GET runs
    with tempfile.TemporaryDirectory() as tmp:  # private copy (see modelopt_int8)
        private = os.path.join(tmp, os.path.basename(onnx_path))
        shutil.copyfile(onnx_path, private)
        return _fp16(private, out_path)


# ============================================================================ TensorRT
class MultiRunner:
    """One TensorRT engine with any number of named inputs and one output named 'output'."""

    def __init__(self, path: str):
        import tensorrt as trt

        from .trt_engine import LOGGER, _torch_dtype
        with open(path, "rb") as f:
            self.engine = trt.Runtime(LOGGER).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = {n: _torch_dtype(self.engine.get_tensor_dtype(n)) for n in names
                       if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT}
        out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.out = torch.empty(tuple(self.engine.get_tensor_shape(out)),
                               dtype=_torch_dtype(self.engine.get_tensor_dtype(out)), device="cuda")
        self.ctx.set_tensor_address(out, self.out.data_ptr())

    def __call__(self, **feeds) -> torch.Tensor:
        keep = []  # keep cast tensors alive until the engine has run
        for n, dt in self.inputs.items():
            x = feeds[n].to(device="cuda", dtype=dt).contiguous()
            keep.append(x)
            self.ctx.set_tensor_address(n, x.data_ptr())
        s = torch.cuda.current_stream()
        self.ctx.execute_async_v3(s.cuda_stream)
        s.synchronize()
        return self.out.float().clone()


def median_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


# ============================================================================ calibration
class Recorder:
    """Wraps a stage runner and keeps the inputs of selected calls (calibration samples)."""

    def __init__(self, adapter, run):
        self.adapter, self.run = adapter, run
        self.samples = {s: [] for s in adapter.stages}
        self.image_index = 0
        self._calls = {}

    def start_image(self, i):
        self.image_index, self._calls = i, {}

    def __call__(self, stage, **feeds):
        k = self._calls.get(stage, 0)
        self._calls[stage] = k + 1
        if self.adapter.calib_keep(stage, k, self.image_index):
            self.samples[stage].append({n: v.detach().float().cpu().numpy() for n, v in feeds.items()})
        return self.run(stage, **feeds)


@torch.no_grad()
def make_calibration_sets(adapter, modules, calib_images, calib_extras, out_dir, device) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    mods = {s: m.to(device) for s, m in modules.items()}
    rec = Recorder(adapter, lambda stage, **f: mods[stage](*[f[n] for n in adapter.input_spec(stage)]))
    for i, (img, ex) in enumerate(zip(calib_images, calib_extras)):
        rec.start_image(i)
        adapter.infer(rec, torch.from_numpy(img).to(device), {k: torch.from_numpy(v).to(device) for k, v in ex.items()})
    for m in modules.values():
        m.cpu()
    paths = {}
    for s in adapter.stages:
        names = list(adapter.input_spec(s))
        arrays = {n: np.concatenate([d[n] for d in rec.samples[s]]).astype(np.float32) for n in names}
        paths[s] = os.path.join(out_dir, f"calib_{s}.npz")
        np.savez(paths[s], **arrays)
    return paths


# ============================================================================ engines
def prepare_engines(adapter, modules, configs, work_dir, calib_images, calib_extras, calib_method, log,
                    device="cuda", int8_variant="none"):
    from .trt_engine import build_engine, layer_precision_counts, mb

    onnx_dir, engine_dir = os.path.join(work_dir, "onnx"), os.path.join(work_dir, "engines")
    os.makedirs(onnx_dir, exist_ok=True)
    os.makedirs(engine_dir, exist_ok=True)
    needed = sorted({(s, p) for _, *precs in configs.values() for s, p in zip(adapter.stages, precs)})

    onnx_fp32 = {}
    for s in adapter.stages:
        path = os.path.join(onnx_dir, f"{s}_fp32.onnx")
        if not os.path.isfile(path):
            log(f"Exporting {s} to ONNX")
            export_onnx(modules[s], adapter.input_spec(s), path)
        onnx_fp32[s] = path
    excluded = {s: concat_consumer_nodes(onnx_fp32[s]) if int8_variant == "concat_aware" else []
                for s in adapter.stages}
    if int8_variant == "concat_aware":
        for s in adapter.stages:
            lit = concat_consumer_nodes(onnx_fp32[s], through=())
            log(f"   {s}: Concat readers excluded from INT8: {quantizable_count(onnx_fp32[s], excluded[s])} "
                f"Conv/Gemm/MatMul layers ({len(excluded[s])} nodes); the literal rule would exclude "
                f"{quantizable_count(onnx_fp32[s], lit)} layers")

    calib = None
    if any(p.startswith("int8") for _, p in needed):
        log(f"Making calibration sets from {len(calib_images)} unlabeled training images")
        calib = make_calibration_sets(adapter, modules, calib_images, calib_extras,
                                      os.path.join(work_dir, "calib"), device)

    engines, info = {}, []
    for s, prec in needed:
        src = onnx_fp32[s]
        if prec == "fp16":
            src = os.path.join(onnx_dir, f"{s}_fp16.onnx")
            if not os.path.isfile(src):
                log(f"ModelOpt AutoCast to FP16: {s}")
                modelopt_fp16(onnx_fp32[s], src)
        elif prec.startswith("int8"):
            hp = "fp16" if prec == "int8_fp16" else "fp32"
            vt = "" if int8_variant == "none" else f"_{int8_variant}"
            src = os.path.join(onnx_dir, f"{s}_{prec}_{calib_method}{vt}_qdq.onnx")
            if not os.path.isfile(src):
                log(f"ModelOpt INT8 ({calib_method} calibration, {hp} for other layers, variant {int8_variant}"
                    f", {len(excluded[s])} Concat consumers excluded): {s}")
                modelopt_int8(onnx_fp32[s], calib[s], src, high_precision=hp, calibration_method=calib_method,
                              calibration_eps=["cuda:0", "cpu"] if device == "cuda" else ["cpu"],
                              nodes_to_exclude=excluded[s])
        tag = f"{prec}_{calib_method}{vt}" if prec.startswith("int8") else prec
        eng = os.path.join(engine_dir, f"{s}_{tag}.engine")
        if not os.path.isfile(eng):
            log(f"Building TensorRT engine: {s} {prec}")
            t0 = time.time()
            build_engine(src, eng, prec)
            log(f"   done in {time.time() - t0:.0f} s, {mb(eng):.1f} MB")
        engines[(s, prec)] = eng
        info.append({"part": s, "precision": prec, "engine_mb": mb(eng),
                     "n_excluded_layers": quantizable_count(onnx_fp32[s], excluded[s]) if prec.startswith("int8") else 0,
                     "int8_variant": int8_variant if prec.startswith("int8") else "",
                     "n_excluded_nodes": len(excluded[s]) if prec.startswith("int8") else 0,
                     **layer_precision_counts(eng)})
    return engines, pd.DataFrame(info), excluded


# ============================================================================ main run
def run_experiments(adapter, data_dir: str, split_file: str, out_dir: str, dataset: str,
                    work_dir: str | None = None, configs: dict | None = None, n_calib: int = 64,
                    calib_method: str = "max", seed: int = 0, max_test: int | None = None,
                    verbose: bool = True, device: str = "cuda", argv: list[str] | None = None,
                    int8_variant: str = "none", noise_seed: int = 0) -> dict:
    """eval_policy v1 (non-finite probabilities replaced, as for GET / GMS; the count is recorded),
    timing_protocol v1 (median over repeated runs of the first test image, default stream).

    seed picks the calibration images (as in the team's calibration-seed ablation); noise_seed fixes
    the diffusion noise of every test image, so a calibration-seed sweep changes nothing else."""
    assert int8_variant in INT8_VARIANTS, int8_variant
    from .trt_engine import TRT_MAJOR  # noqa: F401  (fails early if TensorRT is missing)

    log = print if verbose else (lambda *a, **k: None)
    configs = configs or default_configs(adapter)
    if "fp32" not in configs:
        configs = OrderedDict([("fp32", default_configs(adapter)["fp32"]), *configs.items()])
    work_dir = work_dir or os.path.join(out_dir, "_work")
    os.makedirs(out_dir, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    torch.backends.cuda.matmul.allow_tf32 = False  # true FP32 everywhere
    torch.backends.cudnn.allow_tf32 = False

    # ---------------------------------------------------------------- data
    test_full = load_split(split_file, "test")
    test_names = test_full[:max_test] if max_test else test_full
    train_names = load_split(split_file, "train")
    check_files(data_dir, test_names + train_names)
    rng = np.random.RandomState(seed)
    calib_names = [train_names[i] for i in rng.permutation(len(train_names))[:n_calib]]
    log(f"{adapter.model} / {dataset}: {len(test_names)} test images, {len(calib_names)} calibration images (train split)")

    test_inputs = [adapter.preprocess(data_dir, n) for n in tqdm(test_names, desc="Loading test set", disable=not verbose)]
    test_extras = [adapter.extras(i, noise_seed) for i in range(len(test_names))]
    test_gts = [load_pair(data_dir, n)[1] for n in test_names]
    calib_images = [adapter.preprocess(data_dir, n) for n in calib_names]
    calib_extras = [adapter.extras(100000 + i, seed) for i in range(len(calib_names))]  # never reuse test noise

    # ---------------------------------------------------------------- models and engines
    modules = adapter.load()
    engines, engine_info, excluded = prepare_engines(adapter, modules, configs, work_dir, calib_images,
                                                     calib_extras, calib_method, log, device, int8_variant)
    engine_info.to_csv(os.path.join(out_dir, "engines.csv"), index=False)

    def to_dev(i):
        return (torch.from_numpy(test_inputs[i]).to(device),
                {k: torch.from_numpy(v).to(device) for k, v in test_extras[i].items()})

    nonfinite = {}

    def run_all(run, slug):
        out, bad = [], 0
        with torch.no_grad():
            for i in tqdm(range(len(test_names)), desc=slug, disable=not verbose):
                x, ex = to_dev(i)
                prob = adapter.infer(run, x, ex)
                bad += int((~torch.isfinite(prob)).any())
                out.append(to_eval_mask(prob))
        nonfinite[slug] = bad
        if bad:
            log(f"   WARNING {slug}: {bad} images had non-finite outputs (replaced, eval_policy v1)")
        return np.stack(out)

    def timings(run, row):
        """Median end-to-end latency on test image 0, plus median time of one call of each stage."""
        x, ex = to_dev(0)
        calls = {}

        def capture(stage, **f):
            calls.setdefault(stage, {k: v.clone() for k, v in f.items()})
            return run(stage, **f)

        with torch.no_grad():
            adapter.infer(capture, x, ex)
            for s, f in calls.items():
                row[f"latency_{s}_ms"] = median_ms(lambda s=s, f=f: run(s, **f), 10, 50)
            row["latency_total_ms"] = median_ms(lambda: adapter.infer(run, x, ex),
                                                adapter.latency_warmup, adapter.latency_iters)
        return row

    preds, latency_rows = OrderedDict(), []

    # ---------------------------------------------------------------- PyTorch FP32 reference
    tmods = {s: m.to(device) for s, m in modules.items()}

    def torch_run(stage, **f):
        return tmods[stage](*[f[n] for n in adapter.input_spec(stage)])

    preds["pytorch_fp32"] = run_all(torch_run, "pytorch_fp32")
    latency_rows.append(timings(torch_run, {"config": "pytorch_fp32"}))
    for m in tmods.values():
        m.cpu()
    tmods.clear()
    torch.cuda.empty_cache()

    # ---------------------------------------------------------------- TensorRT configurations
    for slug, (label, *precs) in configs.items():
        runners = {s: MultiRunner(engines[(s, p)]) for s, p in zip(adapter.stages, precs)}

        def trt_run(stage, r=runners, **f):
            return r[stage](**f)

        preds[slug] = run_all(trt_run, slug)
        latency_rows.append(timings(trt_run, {"config": slug}))
        del runners
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- metrics
    ref = preds["fp32"]
    per_image = []
    for slug, P in preds.items():
        for i, n in enumerate(test_names):
            m = all_metrics(P[i], test_gts[i])
            agree, _ = dice_iou(P[i], ref[i])
            if P[i].sum() == 0 and ref[i].sum() == 0:
                agree = 1.0
            per_image.append({"config": slug, "name": n, **m, "agreement_dice_vs_fp32": agree,
                              "pixels_changed_vs_fp32": int((P[i] != ref[i]).sum())})
    per_image = pd.DataFrame(per_image)

    labels = {"pytorch_fp32": ("PyTorch FP32 (reference)", *["pytorch"] * len(adapter.stages)), **configs}
    lat = pd.DataFrame(latency_rows).set_index("config")
    sizes = engine_info.set_index(["part", "precision"])["engine_mb"]
    f32 = per_image[per_image.config == "fp32"].set_index("name")
    rows = []
    for slug in preds:
        g = per_image[per_image.config == slug].set_index("name").loc[f32.index]
        label, *precs = labels[slug]
        r = {"config": slug, "label": label, **dict(zip(adapter.stages, precs)),
             "precisions": " / ".join(precs), "n_images": len(g),
             "dice_mean": g.dice.mean(), "dice_std": g.dice.std(ddof=1),
             "iou_mean": g.iou.mean(), "iou_std": g.iou.std(ddof=1),
             "hd95_mean": g.hd95.mean(), "hd95_std": g.hd95.std(ddof=1),
             "delta_dice_vs_fp32": g.dice.mean() - f32.dice.mean(),
             "delta_hd95_vs_fp32": g.hd95.mean() - f32.hd95.mean(),
             "mask_agreement_dice": g.agreement_dice_vs_fp32.mean(),
             "images_changed": int((g.pixels_changed_vs_fp32 > 0).sum()),
             "pct_pixels_changed": 100 * g.pixels_changed_vs_fp32.sum() / (len(g) * IMG_SIZE * IMG_SIZE),
             "nonfinite_images": nonfinite[slug],
             "int8_variant": int8_variant if any(p.startswith("int8") for p in precs) else ""}
        diff = (g.dice - f32.dice).values
        r["wilcoxon_p_dice"] = float(wilcoxon(diff).pvalue) if slug != "fp32" and np.any(diff != 0) else np.nan
        r.update({"model": adapter.model, "run_id": run_id})
        r.update(lat.loc[slug].dropna().to_dict())
        if slug != "pytorch_fp32":
            r["engine_mb_total"] = sum(sizes[(s, p)] for s, p in zip(adapter.stages, precs))
        rows.append(r)
    summary = pd.DataFrame(rows)
    base = summary.set_index("config").loc["fp32"]
    summary["speedup_vs_fp32"] = base["latency_total_ms"] / summary["latency_total_ms"]
    summary["size_ratio_vs_fp32"] = base["engine_mb_total"] / summary["engine_mb_total"]

    # ---------------------------------------------------------------- save
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    per_image.to_csv(os.path.join(out_dir, "per_image.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "predictions.npz"), names=np.array(test_names),
                        gt=np.packbits(np.stack(test_gts), axis=-1),
                        **{k: np.packbits(v, axis=-1) for k, v in preds.items()})
    env = OrderedDict(model=adapter.model, stages=",".join(adapter.stages),
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                      torch=torch.__version__, python=platform.python_version(), dataset=dataset,
                      n_test=len(test_names), n_test_full=len(test_full), n_calib=len(calib_names),
                      calib_method=calib_method, seed=seed, noise_seed=noise_seed, run_id=run_id, eval_size=IMG_SIZE,
                      native_size=adapter.native_size, int8_variant=int8_variant,
                      int8_exclusion=("Concat readers, through Cast/Identity" if int8_variant == "concat_aware"
                                      else "none"),
                      n_int8_excluded=sum(len(v) for v in excluded.values()),
                      n_int8_excluded_layers=int(engine_info.groupby("part")["n_excluded_layers"].max().sum())
                      if "n_excluded_layers" in engine_info else 0,
                      eval_policy="v1", timing_protocol="v1", stream="default",
                      latency_iters=adapter.latency_iters, latency_warmup=adapter.latency_warmup,
                      tf32="off")
    env.update({k: v for k, v in adapter.describe().items() if not isinstance(v, (dict, list))})
    from .adapters.base import git_info, sha256_file
    code = {"get_ptq": git_info(os.path.dirname(os.path.abspath(__file__))),
            adapter.model: git_info(getattr(adapter, "code_root", None))}
    for k, g in code.items():
        if g and g.get("commit"):
            env[f"git_{k}"] = g["commit"][:12] + ("+dirty" if g.get("dirty") else "")
    env["split_sha256"] = sha256_file(split_file)
    for mod in ("tensorrt", "modelopt", "onnx"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            pass
    pd.Series(env).to_csv(os.path.join(out_dir, "environment.csv"), header=False)
    manifest = {"argv": argv or sys.argv, "env": env, "model": adapter.describe(),
                "configs": {k: list(v) for k, v in configs.items()},
                "calib_ids": calib_names, "test_ids": test_names, "subset": bool(max_test),
                "int8_excluded_nodes": excluded, "code": code, "split_file": os.path.abspath(split_file)}
    with open(os.path.join(out_dir, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, default=str)
    md = summary_markdown(summary, env, adapter)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(md)
    log(md)
    log(f"Saved results to {out_dir}")
    return {"summary": summary, "per_image": per_image, "engines": engine_info, "env": env}


# ============================================================================ report
def summary_markdown(summary: pd.DataFrame, env: dict, adapter) -> str:
    s = summary
    head = " / ".join(adapter.stage_labels.get(x, x).capitalize() for x in adapter.stages)
    t = pd.DataFrame({
        "Configuration": s["label"],
        head: s["precisions"],
        "Dice %": (100 * s.dice_mean).map("{:.2f}".format) + " ± " + (100 * s.dice_std).map("{:.2f}".format),
        "IoU %": (100 * s.iou_mean).map("{:.2f}".format),
        "HD95 px": s.hd95_mean.map("{:.2f}".format),
        "ΔDice pp": (100 * s.delta_dice_vs_fp32).map("{:+.2f}".format),
        "ΔHD95 px": s.delta_hd95_vs_fp32.map("{:+.2f}".format),
        "Mask agreement": s.mask_agreement_dice.map("{:.4f}".format),
        "Latency ms": s.latency_total_ms.map("{:.2f}".format),
        "Speedup": s.speedup_vs_fp32.map(lambda v: "" if pd.isna(v) else f"{v:.2f}×"),
        "Engines MB": s["engine_mb_total"].map(lambda v: "" if pd.isna(v) else f"{v:.1f}"),
    })
    whole = "whole test set" if env.get("n_test") == env.get("n_test_full") else \
        f"SUBSET of the {env.get('n_test_full')}-image test set"
    extra = ", ".join(f"{k} {v}" for k, v in adapter.describe().items() if k in ("sampler", "steps", "ensemble"))
    lines = [f"Model **{adapter.model}**, dataset **{env.get('dataset')}**, {env.get('n_test')} test images ({whole}), "
             f"GPU {env.get('gpu')}, TensorRT {env.get('tensorrt', '?')}, {env.get('n_calib')} calibration images, "
             f"{env.get('calib_method')} calibration" + (f", {extra}" if extra else "") + ".\n"]
    try:
        lines.append(t.to_markdown(index=False))
    except ImportError:
        lines.append("| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns))
        lines += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    lines.append("\nΔ columns are relative to the FP32 TensorRT engine (negative ΔDice = worse). "
                 "Mask agreement = mean Dice between this configuration's mask and the FP32 mask "
                 "(1.0 = identical). Latency = median end-to-end time per image, batch 1.")
    return "\n".join(lines)
