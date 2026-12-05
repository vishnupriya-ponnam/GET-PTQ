"""Regression tests for the adversarial review hardening items (F01-F11)."""
from __future__ import annotations

import pickle

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper

from get_ptq.data import check_dataset
from get_ptq.manifest import ManifestMismatch, check_or_write
from get_ptq.models.gss_arch.postprocess import nearest_palette_onehot_resize
from get_ptq.quantize import verify_fp32_exceptions


def test_palette_postprocess_never_overflows_fp16():
    """F06: 3 * 255^2 = 195,075 overflows FP16 (max 65,504), whereas normalized [0, 1] RGB squared distance <= 3.0."""
    rng = torch.Generator().manual_seed(42)
    rgb = torch.rand(2, 3, 32, 32, generator=rng) * 255.0
    pal = torch.tensor([[0.0, 0.0, 0.0], [255.0, 255.0, 255.0]])

    # Verify the unscaled [0, 255] formula would indeed overflow FP16 on bright pixels vs black palette:
    white_fp16 = torch.full((1, 3, 4, 4), 255.0, dtype=torch.float16)
    black_pal_fp16 = torch.zeros((1, 1, 3, 1, 1), dtype=torch.float16)
    unscaled_dist2_16 = ((white_fp16.unsqueeze(1) - black_pal_fp16) ** 2).sum(dim=2)
    assert torch.isinf(unscaled_dist2_16).all()

    out_fp32 = nearest_palette_onehot_resize(rgb, pal, out_size=(16, 16))
    # Simulate TensorRT AutoCast lowering internal float ops/inputs to FP16 on our normalized [0, 1] formula:
    rgb_fp16 = rgb.half()
    pal_fp16 = pal.half()
    rgb_norm_16 = rgb_fp16 / torch.tensor(255.0, dtype=torch.float16)
    pal_norm_16 = (pal_fp16 / torch.tensor(255.0, dtype=torch.float16)).view(1, 2, 3, 1, 1)
    diff_16 = rgb_norm_16.unsqueeze(1) - pal_norm_16
    dist2_16 = (diff_16 * diff_16).sum(dim=2)
    assert torch.isfinite(dist2_16).all(), "FP16 squared distance overflowed!"
    assert float(dist2_16.max()) <= 3.01
    hard_16 = (dist2_16[:, 1:2] < dist2_16[:, 0:1]).float()
    out_fp16_sim = torch.nn.functional.interpolate(hard_16, size=(16, 16), mode="bilinear", align_corners=False)
    mismatch = float(((out_fp32[:, 1:2] > 0.5) != (out_fp16_sim > 0.5)).float().mean())
    assert mismatch < 0.01


def test_verify_fp32_exceptions_rejects_fp16_lut_initializer(tmp_path):
    """F06: verify_fp32_exceptions must fail if ModelOpt lowers decoder.lut.weight to FLOAT16."""
    lut_fp16 = helper.make_tensor("decoder.lut.weight", TensorProto.FLOAT16, [8, 4], [0] * 32)
    ids = helper.make_tensor_value_info("tokens", TensorProto.INT32, [1, 1, 4, 4])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 1, 4, 4, 4])
    node = helper.make_node("Gather", ["decoder.lut.weight", "tokens"], ["out"], name="/decoder/lut/Gather", axis=0)
    graph = helper.make_graph([node], "g", [ids], [out], initializer=[lut_fp16])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    p_bad = str(tmp_path / "bad_lut_fp16.onnx")
    onnx.save(model, p_bad)

    with pytest.raises(RuntimeError, match="expected FLOAT"):
        verify_fp32_exceptions(p_bad, ("/decoder/lut/Gather", "decoder.lut.weight"))

    lut_fp32 = helper.make_tensor("decoder.lut.weight", TensorProto.FLOAT, [8, 4], [0.0] * 32)
    out32 = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 4, 4, 4])
    graph_ok = helper.make_graph([node], "g", [ids], [out32], initializer=[lut_fp32])
    p_ok = str(tmp_path / "ok_lut_fp32.onnx")
    onnx.save(helper.make_model(graph_ok, opset_imports=[helper.make_opsetid("", 17)]), p_ok)
    verify_fp32_exceptions(p_ok, ("/decoder/lut/Gather", "decoder.lut.weight"))


def test_check_dataset_rejects_overlap_and_duplicates(tmp_path):
    """F07: check_dataset must reject train/test overlap and duplicate IDs."""
    from PIL import Image

    data_dir = tmp_path / "ds"
    (data_dir / "images").mkdir(parents=True)
    (data_dir / "masks").mkdir(parents=True)
    for stem in ("case_a", "case_b"):
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(data_dir / "images" / f"{stem}.png")
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(data_dir / "masks" / f"{stem}.png")

    p_overlap = tmp_path / "overlap.pkl"
    pickle.dump({"train": {"name_list": ["case_a"]}, "test": {"name_list": ["case_a"]}}, open(p_overlap, "wb"))
    with pytest.raises(ValueError, match="overlap"):
        check_dataset(None, "bus", str(data_dir), str(p_overlap))

    p_dup = tmp_path / "dup.pkl"
    pickle.dump({"train": {"name_list": ["case_a", "case_a"]}, "test": {"name_list": ["case_b"]}}, open(p_dup, "wb"))
    with pytest.raises(ValueError, match="duplicate"):
        check_dataset(None, "bus", str(data_dir), str(p_dup))

    p_ok = tmp_path / "ok.pkl"
    pickle.dump({"train": {"name_list": ["case_a"]}, "test": {"name_list": ["case_b"]}}, open(p_ok, "wb"))
    info = check_dataset(None, "bus", str(data_dir), str(p_ok))
    assert info["train"] == ["case_a"] and info["test"] == ["case_b"]


def test_manifest_rejects_corrupt_zero_byte_engine_and_split_mismatch(tmp_path):
    """F07: check_or_write must reject 0-byte cached engines and changed split_file provenance."""
    ident = {
        "schema": 1,
        "model": {"model": "gss"},
        "stages": [{"name": "backbone"}],
        "calibration": {"ids": ["a"], "seed": 0},
        "opset": 17,
        "software": {"tensorrt": "11.4"},
        "gpu": {"name": "T4"},
        "recipes": {"fp32": ["x"]},
        "split_file": {"sha256": "1111"},
    }
    check_or_write(str(tmp_path), ident, log=lambda *a: None)

    with pytest.raises(ManifestMismatch, match="split_file"):
        check_or_write(str(tmp_path), {**ident, "split_file": {"sha256": "2222"}}, log=lambda *a: None)

    eng_dir = tmp_path / "engines"
    eng_dir.mkdir()
    (eng_dir / "backbone_fp32.engine").write_bytes(b"")
    with pytest.raises(ManifestMismatch, match="0-byte"):
        check_or_write(str(tmp_path), ident, log=lambda *a: None)
