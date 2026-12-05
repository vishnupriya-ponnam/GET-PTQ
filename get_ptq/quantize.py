"""ONNX export and ModelOpt INT8 post-training quantization for each model stage."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

from .models.get import INPUT_SHAPES


def _export(module, dummies, input_names, output_names, path, opset):
    kw = dict(input_names=input_names, output_names=output_names, opset_version=opset)
    tmp_path = path + ".tmp.onnx"
    with torch.no_grad():
        try:
            torch.onnx.export(module.cpu(), dummies, tmp_path, dynamo=False, **kw)
        except TypeError:  # older torch has no dynamo argument
            torch.onnx.export(module.cpu(), dummies, tmp_path, **kw)
    os.replace(tmp_path, path)
    return path


def export_onnx(module: torch.nn.Module, part: str, path: str, opset: int = 17) -> str:
    """Export one GET part to ONNX with a fixed batch-1 input shape (GET-compatible entry point)."""
    dummy = torch.randn(*INPUT_SHAPES[part])
    return _export(module, dummy, ["input"], ["output"], path, opset)


def export_stage_onnx(stage, path: str, opset: int = 17) -> str:
    """Export one stage with its named, typed inputs/outputs. Integer inputs get in-range dummy values."""
    dummies = tuple(s.dummy() for s in stage.inputs)
    dummies = dummies[0] if len(dummies) == 1 else dummies
    return _export(stage.module, dummies, [s.name for s in stage.inputs],
                   [s.name for s in stage.outputs], path, opset)


@torch.no_grad()
def make_calibration_sets(parts: dict, images: np.ndarray, out_dir: str, device: str = "cuda") -> dict:
    """GET-compatible calibration inputs (encoder/etn/decoder) from the FP32 PyTorch model.

    images: (N, 3, 224, 224) float32 in [-1, 1], unlabeled training images.
    encoder sees the images; ETN sees FP32 encoder outputs; decoder sees FP32 ETN outputs.
    """
    os.makedirs(out_dir, exist_ok=True)
    feeds = {"encoder": [], "etn": [], "decoder": []}
    for i in range(len(images)):
        x = torch.from_numpy(images[i:i + 1]).to(device)
        mu = parts["encoder"].to(device)(x)
        out = parts["etn"].to(device)(mu)
        feeds["encoder"].append(images[i:i + 1])
        feeds["etn"].append(mu.cpu().numpy())
        feeds["decoder"].append(out.cpu().numpy())
    paths = {}
    for part, arrs in feeds.items():
        paths[part] = os.path.join(out_dir, f"calib_{part}.npy")
        np.save(paths[part], np.concatenate(arrs).astype(np.float32))
    return paths


@torch.no_grad()
def make_stage_calibration(adapter, images: np.ndarray, out_dir: str, device: str = "cuda") -> dict:
    """Calibration inputs for every stage, produced by walking the model's own FP32 chain.

    Each stage sees what the previous FP32 stages produce. Dtypes are preserved (integer tokens stay
    integer). Single-input stages are saved as .npy (the format ModelOpt is known to accept here);
    multi-input stages as .npz keyed by input name (ModelOpt support for that is probed separately).
    Only unlabeled training images enter these feeds.
    """
    from .models.base import run_stage_chain
    os.makedirs(out_dir, exist_ok=True)
    stages = adapter.stages
    for st in stages:
        st.module.to(device)
    feeds = {st.name: {s.name: [] for s in st.inputs} for st in stages}
    in_name = adapter.input_spec.name
    for i in range(len(images)):
        x = torch.from_numpy(images[i:i + 1]).to(device)
        pool = run_stage_chain(stages, {in_name: x})
        for st in stages:
            for s in st.inputs:
                t = pool[s.name]
                s.check(t.cpu(), where=f"calibration/{st.name}/")
                feeds[st.name][s.name].append(t.cpu().numpy())
    for st in stages:
        st.module.cpu()
    paths = {}
    for st in stages:
        arrs = {k: np.concatenate(v) for k, v in feeds[st.name].items()}
        if len(arrs) == 1:
            paths[st.name] = os.path.join(out_dir, f"calib_{st.name}.npy")
            np.save(paths[st.name], next(iter(arrs.values())))
        else:
            paths[st.name] = os.path.join(out_dir, f"calib_{st.name}.npz")
            np.savez(paths[st.name], **arrs)
    return paths


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def require_embedded_onnx(path: str) -> None:
    """The single-file cache seals embedded models only; reject untracked external tensor data."""
    import onnx
    def check(message):
        if isinstance(message, onnx.TensorProto) and message.data_location == onnx.TensorProto.EXTERNAL:
            raise RuntimeError(f"{path}: external ONNX tensor data is unsupported by the single-file cache; "
                               "export an embedded-weight ONNX model before running PTQ")
        for field, value in message.ListFields():
            if field.type == field.TYPE_MESSAGE:
                for child in value if field.is_repeated else [value]:
                    check(child)
    check(onnx.load(path, load_external_data=False))


def _modelopt_input_copy(onnx_path: str, private_dir: str) -> str:
    """ModelOpt may overwrite its input and siblings; keep both outside the sealed cache."""
    require_embedded_onnx(onnx_path)
    copy = os.path.join(private_dir, "input.onnx")
    shutil.copyfile(onnx_path, copy)
    return copy


def exception_op_types(onnx_path: str, float_exceptions) -> list[str]:
    """Op types of the named FP32-exception nodes, sorted. Initializer names contribute none."""
    import onnx
    wanted = set(resolve_fp32_exceptions(onnx_path, float_exceptions)[0])
    m = onnx.load(onnx_path)
    return sorted({n.op_type for n in m.graph.node if n.name in wanted})


def modelopt_int8(onnx_path: str, calib_npy: str, out_path: str, high_precision: str = "fp32",
                  calibration_method: str = "max", calibration_eps: list[str] | None = None,
                  extra_args: list[str] | None = None,
                  fp16_exclude_op_types: list[str] | None = None,
                  float_exceptions: tuple[str, ...] = ()) -> str:
    """Insert QuantizeLinear/DequantizeLinear nodes with NVIDIA ModelOpt (fake quantization).

    Same command as our replication notebook. Runs as a separate process so ModelOpt
    can't patch ONNX Runtime in the notebook. high_precision = dtype for layers that are
    not quantized (fp32, or fp16 for an INT8 + FP16 mixed model).
    """
    src_hash = _sha256(onnx_path)
    with tempfile.TemporaryDirectory(prefix=".modelopt-", dir=os.path.dirname(os.path.abspath(out_path))) as private:
        src_copy = _modelopt_input_copy(onnx_path, private)
        tmp_out = os.path.join(private, "output.onnx")
        cmd = [sys.executable, "-m", "modelopt.onnx.quantization",
               "--onnx_path", src_copy,
               "--quantize_mode", "int8",
               "--calibration_data", os.path.abspath(calib_npy),
               "--calibration_method", calibration_method,
               "--output_path", tmp_out,
               "--high_precision_dtype", high_precision]
        if calibration_eps:  # e.g. ["cuda:0", "cpu"]: calibrate on the GPU, fall back to CPU
            cmd += ["--calibration_eps", *calibration_eps]
        # --nodes_to_exclude only skips INT8 insertion. With --high_precision_dtype fp16, ModelOpt then casts every
        # remaining float tensor to FP16, and that cast has its own exclusion list. The bus full run lowered
        # decoder.lut.weight to FLOAT16 (ONNX dtype 10) in decoder_int8_fp16_max_qdq.onnx and the FP32-exception
        # check rejected it. The exception nodes' op types stay FP32, so the lookup table is not cast.
        if high_precision == "fp16" and fp16_exclude_op_types:
            cmd += ["--op_types_to_exclude_fp16", *fp16_exclude_op_types]
        cmd += list(extra_args or [])
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=private)
        if res.returncode != 0 or not os.path.isfile(tmp_out):
            raise RuntimeError(f"ModelOpt failed (exit code {res.returncode}) for {onnx_path}:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
        require_embedded_onnx(tmp_out)
        if float_exceptions:
            verify_fp32_exceptions(tmp_out, float_exceptions)
        if _sha256(onnx_path) != src_hash:
            raise RuntimeError(f"ModelOpt INT8 changed the sealed source {onnx_path}")
        os.replace(tmp_out, out_path)
    return out_path


INT8_VARIANTS = ("none", "concat_aware")


def concat_consumer_nodes(onnx_path: str) -> list[str]:
    """Names of the nodes that read a Concat output (sorted).

    INT8 variant 'concat_aware': leave these nodes out of quantization. ModelOpt otherwise gives the
    tensors joined by a Concat one shared scale taken from the Concat output, so a small-range tensor
    joined with a large-range one is forced onto a scale that rounds most of its values to zero
    (measured on the GMS mapper: scale 4.82 on a tensor with absmax 3.9). The rule is model-agnostic:
    it only looks at the graph, so it applies identically to every model and stage.
    """
    import onnx
    m = onnx.load(onnx_path)
    outs = {o for n in m.graph.node if n.op_type == "Concat" for o in n.output}
    return sorted({n.name for n in m.graph.node if n.name and outs & set(n.input)})


def resolve_fp32_exceptions(onnx_path: str, float_exceptions) -> tuple[list[str], list[str]]:
    """Resolve declared FP32 exceptions against an exported graph. Every name MUST resolve.

    Returns (node_names, initializer_names). An exception naming neither a node nor an initializer is an
    error (a renamed export would otherwise silently drop the protection).
    """
    import onnx
    m = onnx.load(onnx_path)
    nodes = {n.name for n in m.graph.node if n.name}
    inits = {i.name for i in m.graph.initializer}
    missing = [e for e in float_exceptions if e not in nodes and e not in inits]
    if missing:
        raise RuntimeError(f"{onnx_path}: FP32 exception(s) {missing} match no node or initializer "
                           f"(nodes sample: {sorted(nodes)[:8]}); update Stage.float_exceptions to the exported names")
    return ([e for e in float_exceptions if e in nodes], [e for e in float_exceptions if e in inits])


AUTOCAST_MAX_SAMPLES_SINGLE_INPUT = 1
AUTOCAST_MAX_SAMPLES_MULTI_INPUT = 8   # the Gate 5 probe ran the head's AutoCast with 8; 64 was OOM-killed at 32 GB


def autocast_calibration_policy(stages, n_samples: int) -> dict:
    """Record FP16 op-selection feeds separately from the full INT8 range-calibration set."""
    return {"single_input_cap": AUTOCAST_MAX_SAMPLES_SINGLE_INPUT,
            "multi_input_cap": AUTOCAST_MAX_SAMPLES_MULTI_INPUT,
            "samples_by_stage": {st.name: min(n_samples, AUTOCAST_MAX_SAMPLES_SINGLE_INPUT
                                             if len(st.inputs) == 1 else AUTOCAST_MAX_SAMPLES_MULTI_INPUT)
                                 for st in stages}}


def _calibration_npz_for_autocast(onnx_path: str, calibration_data: str, tmp_dir_hint: str) -> str:
    """AutoCast's reference runner takes an NPZ keyed by input name. It keeps every intermediate tensor as an
    output, so memory grows with the number of samples: single-input feeds are cut to one batch-1 sample, and
    multi-input feeds to AUTOCAST_MAX_SAMPLES_MULTI_INPUT samples (64 images exhausted 32 GB on the GSS head)."""
    if calibration_data.endswith(".npz"):
        out = tmp_dir_hint + ".autocast_calib.npz"
        with np.load(calibration_data) as z:
            np.savez(out, **{k: z[k][:AUTOCAST_MAX_SAMPLES_MULTI_INPUT] for k in z.files})
        return out
    import onnx
    m = onnx.load(onnx_path)
    init = {i.name for i in m.graph.initializer}
    ins = [i.name for i in m.graph.input if i.name not in init]
    if len(ins) != 1:
        raise RuntimeError(f"cannot convert single .npy calibration for multi-input model {ins}")
    arr = np.load(calibration_data)[:AUTOCAST_MAX_SAMPLES_SINGLE_INPUT]
    out = tmp_dir_hint + ".autocast_calib.npz"
    np.savez(out, **{ins[0]: arr})
    return out


def modelopt_fp16(onnx_path: str, out_path: str,
                  nodes_to_exclude: list[str] | tuple[str, ...] | None = None,
                  calibration_data: str | None = None) -> str:
    """Convert an FP32 ONNX model to FP16 with NVIDIA ModelOpt AutoCast (inputs/outputs stay FP32).

    `nodes_to_exclude` / FP32 exceptions are resolved STRICTLY against the source graph (unresolved names
    raise). There is no retry without exclusions or calibration: a failing AutoCast invocation is an error,
    never a silently weaker conversion. `calibration_data` (.npy single-input or .npz) is passed as an NPZ
    keyed by input name so integer-token stages are not fed random floats.
    """
    src_hash = _sha256(onnx_path)
    with tempfile.TemporaryDirectory(prefix=".modelopt-", dir=os.path.dirname(os.path.abspath(out_path))) as private:
        src_copy = _modelopt_input_copy(onnx_path, private)
        tmp_out = os.path.join(private, "output.onnx")
        cmd = [sys.executable, "-m", "modelopt.onnx.autocast", "--onnx_path", src_copy,
               "--output_path", tmp_out, "--low_precision_type", "fp16", "--keep_io_types",
               "--log_level", "WARNING"]
        if calibration_data:
            if not os.path.isfile(calibration_data):
                raise FileNotFoundError(f"calibration data not found: {calibration_data}")
            cmd += ["--calibration_data", _calibration_npz_for_autocast(onnx_path, calibration_data, tmp_out)]
        exc_nodes: list[str] = []
        if nodes_to_exclude:
            exc_nodes, _ = resolve_fp32_exceptions(onnx_path, nodes_to_exclude)
            if exc_nodes:
                cmd += ["--nodes_to_exclude", *exc_nodes]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=private)
        if res.returncode != 0 or not os.path.isfile(tmp_out):
            raise RuntimeError(f"ModelOpt AutoCast failed (exit code {res.returncode}) for {onnx_path}\n"
                               f"command: {' '.join(cmd)}\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
        require_embedded_onnx(tmp_out)
        if nodes_to_exclude:
            verify_fp32_exceptions(tmp_out, nodes_to_exclude)
        if _sha256(onnx_path) != src_hash:
            raise RuntimeError(f"ModelOpt AutoCast changed the sealed source {onnx_path}")
        os.replace(tmp_out, out_path)
    return out_path


def verify_fp32_exceptions(onnx_path: str, float_exceptions) -> dict:
    """Verify declared FP32 exceptions survived conversion, including effective consumer precision.

    Fails when an exception does not resolve; an exception initializer is not FLOAT; an exception initializer
    is read by a Cast-to-FLOAT16/Quantize node; or an exception Gather reads its table through a
    Cast-to-FLOAT16 or DequantizeLinear (i.e. the lookup would not execute on the FP32 table).
    """
    import onnx
    m = onnx.load(onnx_path)
    nodes_exc, inits_exc = resolve_fp32_exceptions(onnx_path, float_exceptions)
    init_types = {i.name: i.data_type for i in m.graph.initializer}
    producer = {o: n for n in m.graph.node for o in n.output}
    checked = {}
    for name in inits_exc:
        dtype = init_types[name]
        checked[name] = int(dtype)
        if dtype != onnx.TensorProto.FLOAT:
            raise RuntimeError(f"{onnx_path}: float_exception initializer {name!r} was lowered to ONNX TensorProto "
                               f"dtype={dtype} (expected FLOAT={onnx.TensorProto.FLOAT})")
        for n in m.graph.node:
            if name in n.input:
                if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
                    raise RuntimeError(f"{onnx_path}: FP32 initializer {name!r} is read by {n.op_type} {n.name!r}")
                if n.op_type == "Cast" and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT16 for a in n.attribute):
                    raise RuntimeError(f"{onnx_path}: FP32 initializer {name!r} is cast to FP16 by {n.name!r}")
    for name in nodes_exc:
        node = next(n for n in m.graph.node if n.name == name)
        if node.op_type == "Gather":
            table = node.input[0]
            if table in init_types:
                if init_types[table] != onnx.TensorProto.FLOAT:
                    raise RuntimeError(f"{onnx_path}: Gather {name!r} reads table {table!r} of dtype {init_types[table]}")
            else:
                p = producer.get(table)
                if p is not None and (p.op_type == "DequantizeLinear" or (
                        p.op_type == "Cast" and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT16
                                                    for a in p.attribute))):
                    raise RuntimeError(f"{onnx_path}: Gather {name!r} reads its table through {p.op_type} {p.name!r}")
        checked[name] = node.op_type
    return checked
