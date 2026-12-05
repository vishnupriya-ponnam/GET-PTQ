"""TensorRT engine building and running (adapted from our PTQ replication notebook).

Precisions:
  fp32 : FP32 engine with TF32 turned off (the true FP32 baseline, as in the PTQ paper)
  fp16 : FP16 engine built from an FP16 ONNX file (ModelOpt AutoCast, inputs/outputs stay FP32)
  int8 / int8_fp16 : engine built from a ModelOpt Q/DQ ONNX file (real INT8 kernels)
  Low-precision engines are strongly typed: TensorRT follows the types in the ONNX file.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import tensorrt as trt
import torch

LOGGER = trt.Logger(trt.Logger.WARNING)
TRT_MAJOR = int(trt.__version__.split(".")[0])
NDF = trt.NetworkDefinitionCreationFlag


def build_engine(onnx_path: str, engine_path: str, precision: str, workspace_gb: float = 4.0) -> str:
    """Build a TensorRT engine.

    The ONNX file already carries the precision: FP32 for fp32, an FP16 graph (ModelOpt
    AutoCast) for fp16, and a Q/DQ graph for int8 / int8_fp16. Low-precision builds are
    strongly typed, so TensorRT follows the types in the file exactly. (Recent TensorRT
    versions removed the old weakly typed FP16/INT8 builder flags, so we don't rely on them.)
    The engine file is written to a temporary name and renamed only after a successful build.
    """
    builder = trt.Builder(LOGGER)
    flags = 0 if TRT_MAJOR >= 10 else 1 << int(NDF.EXPLICIT_BATCH)
    strongly_typed = precision != "fp32" and hasattr(NDF, "STRONGLY_TYPED")
    if strongly_typed:
        flags |= 1 << int(NDF.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse_from_file(onnx_path):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse {onnx_path}:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    BF = trt.BuilderFlag
    if precision == "fp32" and hasattr(BF, "TF32"):
        config.clear_flag(BF.TF32)  # true FP32 baseline
    if not strongly_typed:  # old TensorRT without strong typing: fall back to builder flags
        if precision in ("fp16", "int8_fp16") and hasattr(BF, "FP16"):
            config.set_flag(BF.FP16)
        if precision.startswith("int8") and hasattr(BF, "INT8"):
            config.set_flag(BF.INT8)
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path} ({precision})")
    tmp = engine_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, engine_path)
    return engine_path


def _torch_dtype(trt_dtype):
    return torch.from_numpy(np.zeros(1, dtype=trt.nptype(trt_dtype))).dtype


class TRTRunner:
    """Loads an engine once; takes and returns CUDA torch tensors.

    run(dict) -> dict handles any number of named inputs/outputs and validates names, shapes and
    dtypes. Calling the runner directly with one tensor is the single-input/single-output shortcut.
    Floating outputs are returned as float32; integer outputs keep their dtype.

    stream="default" uses the current torch stream (protocol v1, as in the earlier GET runs).
    stream="private" runs on a dedicated CUDA stream with explicit waits before and after.
    """

    def __init__(self, path: str, stream: str = "default"):
        with open(path, "rb") as f:
            self.engine = trt.Runtime(LOGGER).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        mode = self.engine.get_tensor_mode
        self.inputs = [n for n in names if mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if mode(n) == trt.TensorIOMode.OUTPUT]
        self.in_dtypes = {n: _torch_dtype(self.engine.get_tensor_dtype(n)) for n in self.inputs}
        self.in_shapes = {n: tuple(self.engine.get_tensor_shape(n)) for n in self.inputs}
        self.bufs = {n: torch.empty(tuple(self.engine.get_tensor_shape(n)),
                                    dtype=_torch_dtype(self.engine.get_tensor_dtype(n)), device="cuda")
                     for n in self.outputs}
        for n, b in self.bufs.items():
            self.ctx.set_tensor_address(n, b.data_ptr())
        if stream not in ("default", "private"):
            raise ValueError("stream must be 'default' or 'private'")
        self.stream = torch.cuda.Stream() if stream == "private" else None

    def run(self, feeds: dict) -> dict:
        if set(feeds) != set(self.inputs):
            raise ValueError(f"engine inputs {sorted(self.inputs)} != provided {sorted(feeds)}")
        prepared = {}
        for n in self.inputs:
            x = feeds[n]
            if tuple(x.shape) != self.in_shapes[n]:
                raise ValueError(f"input {n!r}: shape {tuple(x.shape)} != engine shape {self.in_shapes[n]}")
            if not x.dtype.is_floating_point and x.dtype != self.in_dtypes[n]:
                raise ValueError(f"input {n!r}: dtype {x.dtype} != engine dtype {self.in_dtypes[n]}")
            prepared[n] = x.to(self.in_dtypes[n]).contiguous()  # float inputs are cast; ints must match exactly
        cur = torch.cuda.current_stream()
        s = cur
        if self.stream is not None:
            self.stream.wait_stream(cur)  # inputs were produced on the current stream
            s = self.stream
        for n, x in prepared.items():
            self.ctx.set_tensor_address(n, x.data_ptr())
        ok = self.ctx.execute_async_v3(s.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")
        if self.stream is not None:
            cur.wait_stream(self.stream)  # consumers on the current stream wait for the engine
        s.synchronize()
        out = {}
        for n, b in self.bufs.items():
            o = b.float() if b.is_floating_point() else b
            # always hand back a copy, so the result survives the next call of this engine
            out[n] = o.clone() if o.data_ptr() == b.data_ptr() else o
        return out

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.inputs) != 1 or len(self.outputs) != 1:
            raise ValueError("use run(dict) for engines with several inputs or outputs")
        return self.run({self.inputs[0]: x})[self.outputs[0]]


def median_latency_ms(fn, x, warmup: int = 20, iters: int = 100) -> float:
    """Median latency at batch size 1, same method as our replication notebook."""
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(x)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def repeated_latency_ms(fn, x, trials: int = 5, warmup: int = 20, iters: int = 100) -> dict:
    """Timing protocol v2: several independent trials; report the median of trial medians and the spread."""
    meds = [median_latency_ms(fn, x, warmup=warmup, iters=iters) for _ in range(trials)]
    return {"median": float(np.median(meds)), "min": float(np.min(meds)), "max": float(np.max(meds)),
            "std": float(np.std(meds, ddof=1)) if trials > 1 else 0.0, "trials": trials}


def _engine_info(engine_path: str) -> dict:
    with open(engine_path, "rb") as f:
        eng = trt.Runtime(LOGGER).deserialize_cuda_engine(f.read())
    return json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))


def layer_precision_counts(engine_path: str) -> dict:
    """How many engine layers TensorRT built, and how many run in Int8 / Half (string-matching heuristic)."""
    info = _engine_info(engine_path)
    layers = [L for L in info.get("Layers", []) if isinstance(L, dict)]
    text = [json.dumps(L) for L in layers]
    return {"layers": len(layers),
            "int8_layers": sum("Int8" in t for t in text),
            "fp16_layers": sum("Half" in t for t in text)}


def dump_layer_precisions(engine_path: str, out_json: str) -> str:
    """Save the full per-layer engine information (for the coverage audit; counts above are a heuristic)."""
    with open(out_json, "w") as f:
        json.dump(_engine_info(engine_path), f)
    return out_json


def mb(path: str) -> float:
    return os.path.getsize(path) / 1e6
