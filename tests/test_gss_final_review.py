"""Regression tests for GSS_FIX_VERIFICATION_REVIEW (R01-R09). Each test exercises the production entry point."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------------- R01: CLI imports + split path
@pytest.mark.parametrize("script", ["run_experiments.py", "check_parity.py", "probe_gss_deploy.py", "train_gss.py"])
def test_cli_entry_points_import_and_print_help(script):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--help"], capture_output=True, text=True,
                       cwd=str(ROOT), env={**os.environ, "MPLCONFIGDIR": "/tmp/mpl"})
    assert r.returncode == 0, r.stderr[-2000:]


def test_resolve_split_file_explicit_default_and_missing(tmp_path):
    from get_ptq.data import SPLIT_FILES, resolve_split_file
    explicit = tmp_path / "x.pkl"
    explicit.write_bytes(b"")
    assert resolve_split_file(None, "busi", str(explicit)) == str(explicit)
    default = tmp_path / "Dataset" / SPLIT_FILES["busi"]
    default.parent.mkdir(parents=True)
    default.write_bytes(b"")
    assert resolve_split_file(str(tmp_path), "busi") == str(default)
    with pytest.raises(FileNotFoundError):
        resolve_split_file(str(tmp_path), "glas")
    with pytest.raises(ValueError):
        resolve_split_file(None, "busi")
    with pytest.raises(ValueError, match="unknown dataset"):
        resolve_split_file(str(tmp_path), "nope")


# ---------------------------------------------------------------------------------- R02: margin pass
@pytest.fixture(scope="module")
def tiny_adapters(tmp_path_factory):
    from get_ptq.models.gss import GSSAdapter
    from get_ptq.models.gss_arch import DalleDecoder
    torch.manual_seed(0)
    p = tmp_path_factory.mktemp("dalle") / "decoder.pkl"
    torch.save(DalleDecoder(n_init=16, n_hid=64, n_blk_per_group=1, output_channels=3, vocab_size=8192), p)
    return {lay: GSSAdapter(None, "glas", str(p), ckpt=None, stage_layout=lay, allow_untrained=True)
            for lay in ("three_stage", "two_stage_fused_fallback")}


@pytest.mark.parametrize("layout", ["three_stage", "two_stage_fused_fallback"])
def test_top2_margin_pass_runs_for_both_layouts_and_matches_direct_computation(tiny_adapters, layout):
    from get_ptq.experiments import _pytorch_top2_margins
    ad = tiny_adapters[layout]
    imgs = [np.random.RandomState(i).uniform(-1, 1, (3, 224, 224)).astype(np.float32) for i in range(2)]
    m = _pytorch_top2_margins(ad.stages, "image", imgs, ["a", "b"], "cpu", strict_finite=True)
    assert m.shape == (2, 56, 56) and np.isfinite(m).all() and (m >= 0).all()
    # direct recomputation for image 0
    with torch.no_grad():
        x = torch.from_numpy(imgs[0])[None]
        if layout == "three_stage":
            f = ad.parts["backbone"](x)
            lg = ad.parts["head"].forward_logits(*f)
        else:
            lg = ad.parts["conditioner"].forward_logits(x)
        t2 = torch.topk(lg, 2, dim=1).values
    assert np.allclose(m[0], (t2[:, 0] - t2[:, 1])[0].numpy(), atol=1e-6)


def test_top2_margin_pass_rejects_nonfinite_logits_under_v2(tiny_adapters):
    from get_ptq.experiments import _pytorch_top2_margins
    ad = tiny_adapters["three_stage"]
    head = ad.parts["head"]
    orig = head.forward_logits
    head.forward_logits = lambda *a: orig(*a) * float("nan")
    try:
        imgs = [np.zeros((3, 224, 224), np.float32)]
        with pytest.raises(RuntimeError, match="non-finite"):
            _pytorch_top2_margins(ad.stages, "image", imgs, ["a"], "cpu", strict_finite=True)
    finally:
        head.forward_logits = orig


# ---------------------------------------------------------------------------------- engine prep entry point
def test_fp32_exception_resolver_is_imported_before_it_is_used():
    """Regression for the first GSS PTQ smoke test: `_prepare_engines` called `resolve_fp32_exceptions`
    during the ONNX export loop, but the `from .quantize import` that binds the name stood further down,
    so Python raised UnboundLocalError on the decoder stage (the only stage declaring FP32 exceptions)."""
    import ast
    import inspect
    from get_ptq.experiments import _prepare_engines
    fn = ast.parse(inspect.getsource(_prepare_engines)).body[0]
    line = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.ImportFrom) and node.module == "quantize":
            line["import"] = node.lineno
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "resolve_fp32_exceptions":
            line["call"] = min(line.get("call", node.lineno), node.lineno)
    assert "import" in line and "call" in line and line["import"] < line["call"]


# ---------------------------------------------------------------------------------- R06: exception verification
def _gather_model(tmp_path, name, table_dtype=TensorProto.FLOAT, cast_to_fp16=False, qdq=False):
    n = 32
    table = helper.make_tensor("decoder.lut.weight", table_dtype, [8, 4], [0.0] * n)
    ids = helper.make_tensor_value_info("tokens", TensorProto.INT32, [1, 4])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 4])
    nodes, tbl = [], "decoder.lut.weight"
    if cast_to_fp16:
        nodes.append(helper.make_node("Cast", [tbl], ["tbl16"], name="cast16", to=TensorProto.FLOAT16))
        tbl = "tbl16"
    if qdq:
        nodes.append(helper.make_node("QuantizeLinear", [tbl, "s"], ["q"], name="q"))
        nodes.append(helper.make_node("DequantizeLinear", ["q", "s"], ["dq"], name="dq"))
        tbl = "dq"
    nodes.append(helper.make_node("Gather", [tbl, "tokens"], ["out"], name="/decoder/lut/Gather", axis=0))
    inits = [table] + ([helper.make_tensor("s", TensorProto.FLOAT, [], [1.0])] if qdq else [])
    g = helper.make_graph(nodes, "g", [ids], [out], initializer=inits)
    p = str(tmp_path / f"{name}.onnx")
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), p)
    return p


EXC = ("/decoder/lut/Gather", "decoder.lut.weight")


def test_fp32_exceptions_fail_closed_on_unresolved_cast_and_qdq(tmp_path):
    from get_ptq.quantize import resolve_fp32_exceptions, verify_fp32_exceptions
    ok = _gather_model(tmp_path, "ok")
    assert verify_fp32_exceptions(ok, EXC)["decoder.lut.weight"] == TensorProto.FLOAT
    with pytest.raises(RuntimeError, match="match no node or initializer"):
        resolve_fp32_exceptions(ok, ("/decoder/lut/Gather", "renamed.weight"))
    with pytest.raises(RuntimeError, match="match no node or initializer"):
        verify_fp32_exceptions(ok, ("totally.absent",))      # absent name no longer returns an empty success
    with pytest.raises(RuntimeError, match="cast to FP16"):
        verify_fp32_exceptions(_gather_model(tmp_path, "cast", cast_to_fp16=True), EXC)
    with pytest.raises(RuntimeError, match="QuantizeLinear|DequantizeLinear"):
        verify_fp32_exceptions(_gather_model(tmp_path, "qdq", qdq=True), EXC)


def test_modelopt_fp16_has_no_retry_without_exclusions(monkeypatch, tmp_path):
    """A failing AutoCast call must raise, never re-run with the exclusions/calibration dropped."""
    from get_ptq import quantize
    src = _gather_model(tmp_path, "src")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        with np.load(cmd[cmd.index("--calibration_data") + 1]) as z:
            assert list(z.files) == ["tokens"] and z["tokens"].shape == (1, 4) and z["tokens"].dtype == np.int32
        return subprocess.CompletedProcess(cmd, 1, "", "boom")
    monkeypatch.setattr(quantize.subprocess, "run", fake_run)
    np.save(tmp_path / "c.npy", np.zeros((2, 4), np.int32))
    with pytest.raises(RuntimeError, match="ModelOpt AutoCast failed"):
        quantize.modelopt_fp16(src, str(tmp_path / "o.onnx"), nodes_to_exclude=EXC,
                               calibration_data=str(tmp_path / "c.npy"))
    assert len(calls) == 1 and "--nodes_to_exclude" in calls[0] and "--calibration_data" in calls[0]


def test_int8_fp16_keeps_the_lut_gather_out_of_the_fp16_cast(monkeypatch, tmp_path):
    """The bus full run cast decoder.lut.weight to FLOAT16 inside the INT8+FP16 recipe.

    --nodes_to_exclude only skips INT8. The FP16 cast that follows needs --op_types_to_exclude_fp16, and the
    plain INT8 recipe (high precision FP32) must not get that flag.
    """
    from get_ptq import quantize
    src = _gather_model(tmp_path, "src")
    assert quantize.exception_op_types(src, EXC) == ["Gather"]
    calls = []

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        with open(cmd[cmd.index("--output_path") + 1], "wb") as f:
            f.write(Path(src).read_bytes())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(quantize.subprocess, "run", fake_run)
    quantize.modelopt_int8(src, "c.npy", str(tmp_path / "fp16.onnx"), high_precision="fp16",
                           fp16_exclude_op_types=["Gather"])
    quantize.modelopt_int8(src, "c.npy", str(tmp_path / "fp32.onnx"), high_precision="fp32",
                           fp16_exclude_op_types=["Gather"])
    fp16, fp32 = calls
    assert fp16[fp16.index("--op_types_to_exclude_fp16") + 1] == "Gather"
    assert "--op_types_to_exclude_fp16" not in fp32


def test_modelopt_rewrites_its_copy_not_the_sealed_source(monkeypatch, tmp_path):
    """ModelOpt is given a copy of the sealed ONNX. Rewriting that copy must not change the sealed bytes.

    The glas full run hit ManifestMismatch on work/gss/glas/onnx/backbone_fp32.onnx: the file was sealed at
    export and its bytes had changed by the time the next run reused it.
    """
    from get_ptq import quantize
    src = tmp_path / "sealed.onnx"
    src.write_bytes(Path(_gather_model(tmp_path, "real")).read_bytes())
    before = src.read_bytes()

    def fake_run(cmd, **kw):
        given = cmd[cmd.index("--onnx_path") + 1]
        assert given != str(src)
        with open(given, "wb") as f:
            f.write(b"rewritten-by-modelopt")
        with open(cmd[cmd.index("--output_path") + 1], "wb") as f:
            f.write(before)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(quantize.subprocess, "run", fake_run)
    quantize.modelopt_fp16(str(src), str(tmp_path / "fp16.onnx"))
    quantize.modelopt_int8(str(src), str(tmp_path / "calib.npy"), str(tmp_path / "int8.onnx"))
    assert src.read_bytes() == before
    assert not os.path.exists(str(src) + ".modelopt_in.onnx")


def test_autocast_multi_input_calibration_is_capped(tmp_path):
    """64-image multi-input feeds exhausted 32 GB of host RAM in AutoCast on the GSS head (OOM-killed)."""
    from get_ptq.quantize import AUTOCAST_MAX_SAMPLES_MULTI_INPUT, _calibration_npz_for_autocast
    src = tmp_path / "calib_head.npz"
    np.savez(src, f0=np.zeros((64, 4), np.float32), f1=np.ones((64, 2), np.float32))
    out = _calibration_npz_for_autocast(str(tmp_path / "m.onnx"), str(src), str(tmp_path / "o.onnx"))
    z = np.load(out)
    assert sorted(z.files) == ["f0", "f1"]
    assert z["f0"].shape[0] == z["f1"].shape[0] == AUTOCAST_MAX_SAMPLES_MULTI_INPUT == 8
    assert np.load(src)["f0"].shape[0] == 64          # the stored INT8 calibration set keeps all 64


# ---------------------------------------------------------------------------------- R07: cache identity
def _ident(**kw):
    base = {"schema": 1, "model": {"m": 1}, "stages": [], "calibration": {"ids": ["a"]}, "opset": 17,
            "software": {}, "gpu": {}, "recipes": {}, "split_file": {"sha256": "s"},
            "calibration_data_sha256": "c1", "deployment_source_sha256": "d1"}
    base.update(kw)
    return base


@pytest.mark.parametrize("change", [{"calibration_data_sha256": "c2"}, {"deployment_source_sha256": "d2"},
                                    {"split_file": {"sha256": "other"}}])
def test_cache_rejects_changed_calibration_bytes_source_or_split(tmp_path, change):
    from get_ptq.manifest import ManifestMismatch, check_or_write
    check_or_write(str(tmp_path), _ident(), log=lambda *a: None)
    with pytest.raises(ManifestMismatch):
        check_or_write(str(tmp_path), _ident(**change), log=lambda *a: None)


def test_old_cache_lacking_new_provenance_is_refused(tmp_path):
    from get_ptq.manifest import ManifestMismatch, check_or_write
    old = _ident()
    for k in ("split_file", "calibration_data_sha256", "deployment_source_sha256"):
        old.pop(k)
    check_or_write(str(tmp_path), old, log=lambda *a: None)
    with pytest.raises(ManifestMismatch):
        check_or_write(str(tmp_path), _ident(), log=lambda *a: None)


def test_calibration_hash_depends_on_image_bytes_not_ids():
    from get_ptq.manifest import array_sha256
    a = np.zeros((2, 3), np.float32)
    b = a.copy()
    b[0, 0] = 1e-7
    assert array_sha256(a) != array_sha256(b) and array_sha256(a) == array_sha256(a.copy())


def test_artifact_seal_detects_nonzero_corruption_and_unsealed(tmp_path):
    from get_ptq.manifest import ManifestMismatch, seal_artifact, verify_artifact
    f = tmp_path / "x.engine"
    f.write_bytes(b"abcdef")
    with pytest.raises(ManifestMismatch, match="no recorded hash"):
        verify_artifact(str(f))
    seal_artifact(str(f))
    verify_artifact(str(f))
    f.write_bytes(b"abcdeX")       # same size, non-zero corruption
    with pytest.raises(ManifestMismatch, match="does not match"):
        verify_artifact(str(f))


def test_deployment_source_hash_tracks_model_code(tmp_path):
    from get_ptq.manifest import deployment_source_sha256
    import shutil
    (tmp_path / "get_ptq" / "models").mkdir(parents=True)
    for fn in ("quantize.py", "trt_engine.py", "data.py", "experiments.py"):
        (tmp_path / "get_ptq" / fn).write_text("x=1\n")
    (tmp_path / "get_ptq" / "models" / "m.py").write_text("y=1\n")
    h1 = deployment_source_sha256(str(tmp_path))
    (tmp_path / "get_ptq" / "models" / "m.py").write_text("y=2\n")
    assert deployment_source_sha256(str(tmp_path)) != h1


# ---------------------------------------------------------------------------------- R05: probe classification
def _load_probe():
    spec = importlib.util.spec_from_file_location("probe_gss_deploy", ROOT / "scripts" / "probe_gss_deploy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_multi_input_calibration_classifier_is_specific():
    f = _load_probe().is_multi_input_calib_failure
    assert f("ModelOpt: calibration data npz is missing input name 'f1'")
    assert not f("CUDA out of memory while calibration npz")          # OOM must propagate
    assert not f("Invalid graph: node mismatch")                       # generic conversion error must propagate
    assert not f("No such file or directory: calibration npz")


# ---------------------------------------------------------------------------------- R08/R09: trainer resume identity
@pytest.fixture(scope="module")
def tiny_train_env(tmp_path_factory):
    from get_ptq.models.gss_arch import DalleDecoder, build_backbone_from_cfg, load_gss_config
    from get_ptq.models.gss_arch.dalle import Encoder
    root = tmp_path_factory.mktemp("train_env")
    torch.manual_seed(0)
    dalle = root / "dalle"
    dalle.mkdir()
    torch.save(DalleDecoder(n_init=16, n_hid=64, n_blk_per_group=1, output_channels=3, vocab_size=8192),
               dalle / "decoder.pkl")
    torch.save(Encoder(n_hid=64, n_blk_per_group=1, input_channels=3, vocab_size=8192), dalle / "encoder.pkl")
    bb = build_backbone_from_cfg(load_gss_config())
    torch.save({"state_dict": bb.backbone.state_dict()}, root / "resnet50_v1c.pth")
    data = root / "ds"
    (data / "images").mkdir(parents=True)
    (data / "masks").mkdir()
    rng = np.random.RandomState(0)
    names = [f"c{i}" for i in range(6)]
    for n in names:
        Image.fromarray(rng.randint(0, 255, (32, 32, 3), np.uint8)).save(data / "images" / f"{n}.png")
        m = np.zeros((32, 32, 3), np.uint8)
        m[8:24, 8:24] = 255
        Image.fromarray(m).save(data / "masks" / f"{n}.png")
    split = root / "split.pkl"
    pickle.dump({"train": {"name_list": names[:4]}, "test": {"name_list": names[4:]}}, open(split, "wb"))
    return root


def _run_train(env, out_dir, *extra, epochs=1):
    cmd = [sys.executable, str(ROOT / "scripts" / "train_gss.py"), "--dataset", "glas", "--data_dir", str(env / "ds"),
           "--split_file", str(env / "split.pkl"), "--dalle_dir", str(env / "dalle"),
           "--pretrained_backbone", str(env / "resnet50_v1c.pth"), "--out_dir", str(out_dir),
           "--epochs", str(epochs), "--batch_size", "2", "--grad_accum", "1", "--val_fraction", "0",
           "--save_resume_every", "1", "--warmup_epochs", "0", *extra]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), env={**os.environ, "MPLCONFIGDIR": "/tmp/mpl"})


def test_trainer_resume_identity_rng_stale_artifacts_and_checkpoint_provenance(tiny_train_env, tmp_path):
    out = tmp_path / "run"
    r1 = _run_train(tiny_train_env, out)
    assert r1.returncode == 0, r1.stderr[-3000:]
    st = torch.load(out / "resume_latest.pt", map_location="cpu", weights_only=False)
    assert "identity" in st and "rng" in st and st["epoch"] == 1

    # (a) fresh run into the same directory must be rejected (no stale artifact reuse)
    r2 = _run_train(tiny_train_env, out)
    assert r2.returncode != 0 and "already contains artifacts" in r2.stderr

    # (b) exact resume with identical identity succeeds and records parent linkage
    r3 = _run_train(tiny_train_env, out, "--resume")
    assert r3.returncode == 0, r3.stderr[-3000:]
    man = json.load(open(out / "train_manifest.json"))
    assert man["parent_run"]["resumed_from_epoch"] == 1 and man["status"] == "completed"
    rows = list(csv.DictReader(open(out / "learning_curve.csv")))
    assert [int(r["epoch"]) for r in rows] == [1]                       # no duplicate/stale epoch rows

    # (c) changed schedule / loss weight under --resume is an identity mismatch, not a silent continuation
    r4 = _run_train(tiny_train_env, out, "--resume", epochs=2)
    assert r4.returncode != 0 and "identity mismatch" in r4.stderr and "epochs" in r4.stderr
    r5 = _run_train(tiny_train_env, out, "--resume", "--token_loss_weight", "0.5")
    assert r5.returncode != 0 and "token_loss_weight" in r5.stderr

    # (d) --resume without a resume file is an error, not a silent fresh start
    r6 = _run_train(tiny_train_env, tmp_path / "empty", "--resume")
    assert r6.returncode != 0 and "does not exist" in r6.stderr

    # (e) the exported checkpoint carries the provenance GSSAdapter now demands
    ck = torch.load(out / "gss_glas_best.pth", map_location="cpu", weights_only=False)
    for k in ("dataset", "config_sha256", "dalle_decoder_sha256", "selection", "train_identity_sha256"):
        assert ck["meta"].get(k), k
    assert ck["meta"]["selection"] == "last_epoch"     # val_fraction=0: best==last, labelled explicitly
