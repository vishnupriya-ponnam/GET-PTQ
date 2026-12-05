"""Unit tests for the plain-PyTorch GSS-FF medical adaptation (`ADAPTER_IMPLEMENTATION_HANDOFF.md` §6–8):

- Exact shape trace (`f0..f3`, `logits`, `tokens`, `rgb`, `score`) and parameter count audit for R50/R101.
- Folded ImageNet normalization parity (`[-1, 1]` canonical input -> upstream `0..255` `[123.675,...]` norm).
- OpenAI DALL-E `use_float16=False` enforcement and algebraic equivalence between `one_hot(8192) + Conv1x1`
  and `GatherDecoder` (including boundary token IDs `0` and `8191`).
- Upstream postprocessing order (`448` RGB -> nearest semantic palette excluding ignore `[128,128,128]` ->
  2-channel one-hot -> bilinear `224x224` `align_corners=False, antialias=False` -> `argmax` tie-breaking).
- 3-stage and 2-stage fused fallback recipe validation and honest GSS stage labels (no VAE/ETN mislabelling).
- Full ONNX export + ONNX Runtime numerical execution parity on CPU for `backbone`, `head`, and `decoder`.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from get_ptq.models import build_adapter
from get_ptq.models.base import run_stage_chain, validate_recipes
from get_ptq.models.gss import GSSAdapter, three_stage_gss_recipes, two_stage_gss_recipes
from get_ptq.models.gss_arch import (
    DalleDecoder,
    GatherDecoder,
    ResNetV1c,
    build_backbone_from_cfg,
    build_head_from_cfg,
    force_dalle_fp32,
    load_dalle_model,
    load_gss_config,
    nearest_palette_onehot_resize,
)
from get_ptq.quantize import export_stage_onnx


@pytest.fixture(scope="module")
def tiny_dalle_decoder_pkl(tmp_path_factory) -> str:
    """Small valid `DalleDecoder` (`n_init=16, n_hid=64, n_blk_per_group=1, vocab=8192`) for fast CPU tests."""
    torch.manual_seed(0)
    dec = DalleDecoder(n_init=16, n_hid=64, n_blk_per_group=1, output_channels=3, vocab_size=8192)
    p = tmp_path_factory.mktemp("dalle") / "decoder.pkl"
    torch.save(dec, p)
    return str(p)


def test_r50_shape_trace_and_param_count():
    cfg = load_gss_config()
    bb = build_backbone_from_cfg(cfg).eval()
    hd = build_head_from_cfg(cfg, include_pixel_branch=False).eval()

    # Verify contract_dilation=True on R50: layer3[0]=1, layer3[1]=2; layer4[0]=2, layer4[1]=4
    assert bb.backbone.layer3[0].conv2.dilation == (1, 1)
    assert bb.backbone.layer3[1].conv2.dilation == (2, 2)
    assert bb.backbone.layer4[0].conv2.dilation == (2, 2)
    assert bb.backbone.layer4[1].conv2.dilation == (4, 4)

    x = torch.randn(1, 3, 224, 224).clamp(-1.0, 1.0)
    with torch.no_grad():
        f0, f1, f2, f3 = bb(x)
        logits = hd.forward_logits(f0, f1, f2, f3)
        tokens = hd(f0, f1, f2, f3)

    assert tuple(f0.shape) == (1, 256, 56, 56)
    assert tuple(f1.shape) == (1, 512, 28, 28)
    assert tuple(f2.shape) == (1, 1024, 28, 28)
    assert tuple(f3.shape) == (1, 2048, 28, 28)
    assert tuple(logits.shape) == (1, 8192, 56, 56)
    assert tuple(tokens.shape) == (1, 1, 56, 56)
    assert tokens.dtype == torch.int32
    assert 0 <= int(tokens.min()) and int(tokens.max()) < 8192

    # Parameter count audit:
    # - Inference path (backbone + head without train-only pixel branch): 47,842,432
    # - Full segmentor module (backbone + head with train-only pixel branch, as counted by
    #   MMSeg `sum(p.numel() for p in segmentor.parameters())`): 49,911,426 (~49.9M vs GET paper's 49.84M)
    infer_params = sum(p.numel() for p in bb.parameters()) + sum(p.numel() for p in hd.parameters())
    hd_with_aux = build_head_from_cfg(cfg, include_pixel_branch=True)
    full_params = sum(p.numel() for p in bb.parameters()) + sum(p.numel() for p in hd_with_aux.parameters())
    assert infer_params == 47_842_432
    assert full_params == 49_911_426


def test_r101_cityscapes_ref_config_builds():
    ref_path = Path(__file__).resolve().parent.parent / "get_ptq" / "models" / "configs" / "gss_ff_r101_cityscapes_ref.yaml"
    cfg = load_gss_config(ref_path)
    r101 = ResNetV1c(depth=cfg["backbone"]["depth"], contract_dilation=cfg["backbone"]["contract_dilation"])
    hd = build_head_from_cfg(cfg, include_pixel_branch=True)
    assert len(r101.layer3) == 23
    assert len(hd.transformer_block.blocks) == 6
    assert hd.conv_seg_pixel.out_channels == 19


def test_folded_imagenet_norm_matches_mmseg_255_convention():
    cfg = load_gss_config()
    bb = build_backbone_from_cfg(cfg).eval()
    img_255 = torch.tensor([0.0, 127.5, 255.0]).view(1, 3, 1, 1).expand(1, 3, 4, 4)
    # Canonical get_ptq input: 2 * (img / 255) - 1
    x_canon = 2.0 * (img_255 / 255.0) - 1.0
    got = bb.normalize(x_canon)

    # Upstream MMSeg img_norm_cfg: mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]
    mean_255 = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    std_255 = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
    expected = (img_255 - mean_255) / std_255
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)


def test_dalle_force_fp32_and_gather_equivalence(tiny_dalle_decoder_pkl):
    raw = load_dalle_model(tiny_dalle_decoder_pkl, device="cpu", force_fp32=False)
    assert any(getattr(m, "use_float16", False) for m in raw.modules())

    force_dalle_fp32(raw)
    assert not any(getattr(m, "use_float16", False) for m in raw.modules())

    gather = GatherDecoder(raw).eval()
    g = torch.Generator().manual_seed(42)
    tokens = torch.randint(0, 8192, (1, 1, 14, 14), generator=g, dtype=torch.int64)
    tokens[0, 0, 0, 0] = 0
    tokens[0, 0, 0, 1] = 8191

    with torch.no_grad():
        oh = F.one_hot(tokens.squeeze(1), num_classes=8192).permute(0, 3, 1, 2).float()
        y_oh = raw(oh)
        y_ga = gather(tokens.to(torch.int32))
    assert y_ga.shape == (1, 6, 112, 112)
    assert torch.allclose(y_oh, y_ga, atol=1e-5, rtol=1e-5)


def test_postprocess_palette_ignore_exclusion_and_2x_tie_breaking():
    """Verify upstream postprocess order and exact tie-breaking against `probs_224.argmax(dim=1)`."""
    semantic_pal = torch.tensor([[0.0, 0.0, 0.0], [255.0, 255.0, 255.0]])
    # Construct a 4x4 RGB map (-> 2x2 after 2x downsample):
    # Top-left 2x2 block: 2 black + 2 white -> exact 0.5 tie -> must resolve to class 0 (False)
    # Top-right 2x2 block: 1 black + 3 white -> 0.75 -> class 1 (True)
    # Bottom-left 2x2 block: all gray [128, 128, 128] (closer to 255 than 0: 127^2 < 128^2 -> class 1,
    #   confirming ignore color [128,128,128] is NOT a 3rd candidate class at inference!)
    # Bottom-right 2x2 block: exact midpoint [127.5, 127.5, 127.5] -> dist0 == dist1 -> argmin picks 0!
    rgb = torch.zeros(1, 3, 4, 4)
    # Top-left (2 black, 2 white)
    rgb[:, :, 0, 1] = 255.0
    rgb[:, :, 1, 0] = 255.0
    # Top-right (1 black, 3 white)
    rgb[:, :, 0, 3] = 255.0
    rgb[:, :, 1, 2] = 255.0
    rgb[:, :, 1, 3] = 255.0
    # Bottom-left ([128, 128, 128])
    rgb[:, :, 2:4, 0:2] = 128.0
    # Bottom-right (exact 127.5 tie)
    rgb[:, :, 2:4, 2:4] = 127.5

    probs = nearest_palette_onehot_resize(rgb, semantic_pal, out_size=(2, 2), align_corners=False)
    ref_argmax = probs.argmax(dim=1)                  # upstream MMSeg decision
    score = probs[:, 1:2]
    got_mask = (score > 0.5).squeeze(1).long()        # GSSAdapter.binarize

    assert torch.equal(got_mask, ref_argmax)
    assert got_mask[0, 0, 0].item() == 0              # 2-of-4 tie -> 0
    assert got_mask[0, 0, 1].item() == 1              # 3-of-4 -> 1
    assert got_mask[0, 1, 0].item() == 1              # 128 > 127.5 -> 1 (ignore color excluded)
    assert got_mask[0, 1, 1].item() == 0              # 127.5 distance tie -> 0


def test_gss_adapter_recipes_and_onnx_runtime_parity(tiny_dalle_decoder_pkl, tmp_path):
    ort = pytest.importorskip("onnxruntime")

    # Save a checkpoint so standard build_adapter(..., allow_untrained=False) path works end-to-end
    probe = GSSAdapter(None, "glas", tiny_dalle_decoder_pkl, ckpt=None, allow_untrained=True)
    ckpt_path = str(tmp_path / "gss_glas_best.pth")
    sd = {f"backbone.{k}": v for k, v in probe.parts["backbone"].backbone.state_dict().items()}
    sd.update({f"decode_head.{k}": v for k, v in probe.parts["head"].state_dict().items()})
    from get_ptq.models.base import sha256_file
    good_meta = {"dataset": "glas", "selection": "train_val_split_hard_dice",
                 "config_sha256": sha256_file(probe.config_path),
                 "dalle_decoder_sha256": sha256_file(tiny_dalle_decoder_pkl)}
    torch.save({"state_dict": sd, "meta": good_meta}, ckpt_path)

    # Fail closed on missing / mismatching provenance (R07)
    nometa = str(tmp_path / "nometa.pth")
    torch.save({"state_dict": sd}, nometa)
    with pytest.raises(ValueError, match="no 'meta'"):
        build_adapter("gss", None, "glas", tiny_dalle_decoder_pkl, ckpt=nometa)
    partial = str(tmp_path / "partial.pth")
    torch.save({"state_dict": sd, "meta": {"dataset": "glas"}}, partial)
    with pytest.raises(ValueError, match="missing required provenance"):
        build_adapter("gss", None, "glas", tiny_dalle_decoder_pkl, ckpt=partial)
    for bad_key in ("config_sha256", "dalle_decoder_sha256"):
        bad = str(tmp_path / f"bad_{bad_key}.pth")
        torch.save({"state_dict": sd, "meta": {**good_meta, bad_key: "0" * 64}}, bad)
        with pytest.raises(ValueError, match="mismatch|different DALL-E"):
            build_adapter("gss", None, "glas", tiny_dalle_decoder_pkl, ckpt=bad)

    # Without --ckpt and allow_untrained=False, GSSAdapter must refuse to run PTQ on random weights
    with pytest.raises(ValueError, match="trained medical checkpoint"):
        build_adapter("gss", None, "glas", tiny_dalle_decoder_pkl, ckpt=None)

    # Wrong checkpoint dataset or overfit_pilot checkpoint must be rejected unless explicitly allowed (F07)
    wrong_ds_ckpt = str(tmp_path / "gss_busi_wrong.pth")
    torch.save({"state_dict": sd, "meta": {**good_meta, "dataset": "busi"}}, wrong_ds_ckpt)
    with pytest.raises(ValueError, match="dataset mismatch"):
        build_adapter("gss", None, "glas", tiny_dalle_decoder_pkl, ckpt=wrong_ds_ckpt)

    pilot_ckpt = str(tmp_path / "gss_glas_pilot.pth")
    torch.save({"state_dict": sd, "meta": {**good_meta, "selection": "overfit_pilot"}}, pilot_ckpt)
    with pytest.raises(ValueError, match="overfit pilot"):
        build_adapter("gss", None, "glas", tiny_dalle_decoder_pkl, ckpt=pilot_ckpt)
    assert build_adapter("gss", None, "glas", tiny_dalle_decoder_pkl, ckpt=pilot_ckpt, allow_pilot_ckpt=True) is not None

    adapter = build_adapter("gss", None, "glas", tiny_dalle_decoder_pkl, ckpt=ckpt_path)
    assert adapter.stage_names == ["backbone", "head", "decoder"]
    validate_recipes(adapter, adapter.recipes)
    # Labels must never call GSS stages VAE or ETN
    for label, *_ in adapter.recipes.values():
        assert "VAE" not in label and "ETN" not in label

    # Verify 2-stage fallback rejects 3-stage recipes and validates its own 2-stage recipes
    fb = build_adapter("gss", None, "glas", tiny_dalle_decoder_pkl, ckpt=ckpt_path,
                       stage_layout="two_stage_fused_fallback")
    assert fb.stage_names == ["conditioner", "decoder"]
    validate_recipes(fb, two_stage_gss_recipes())
    with pytest.raises(ValueError):
        validate_recipes(fb, three_stage_gss_recipes())

    # Export all 3 stages to ONNX and verify ONNX Runtime CPU output matches PyTorch FP32
    x = torch.randn(1, 3, 224, 224).clamp(-1.0, 1.0)
    with torch.no_grad():
        pt_pool = run_stage_chain(adapter.stages, {"image": x})

    ort_pool = {"image": x.numpy()}
    for st in adapter.stages:
        onnx_file = os.path.join(str(tmp_path), f"{st.name}.onnx")
        export_stage_onnx(st, onnx_file, opset=17)
        if st.float_exceptions:   # declared FP32 exception names must exist in the REAL exported graph (R06)
            from get_ptq.quantize import resolve_fp32_exceptions, verify_fp32_exceptions
            nodes, inits = resolve_fp32_exceptions(onnx_file, st.float_exceptions)
            assert nodes == ["/decoder/lut/Gather"] and inits == ["decoder.lut.weight"]
            verify_fp32_exceptions(onnx_file, st.float_exceptions)
        sess = ort.InferenceSession(onnx_file, providers=["CPUExecutionProvider"])
        feeds = {s.name: ort_pool[s.name] for s in st.inputs}
        outs = sess.run([s.name for s in st.outputs], feeds)
        for spec, arr in zip(st.outputs, outs):
            t = torch.from_numpy(arr)
            spec.check(t, where=f"ort/{st.name}/")
            ort_pool[spec.name] = arr

    # 1) Continuous stages (`backbone`) agree within ~1e-6 FP32 roundoff, and `head` integer tokens match 100%
    for feat in ("f0", "f1", "f2", "f3"):
        assert np.allclose(ort_pool[feat], pt_pool[feat].numpy(), atol=1e-5, rtol=1e-5)
    assert np.array_equal(ort_pool["tokens"], pt_pool["tokens"].numpy())

    # 2) Also verify continuous `GatherDecoder` (`tokens -> (1, 6, 448, 448)`) before discrete palette snap
    from get_ptq.models.base import Stage, TensorSpec
    raw_dec_stage = Stage(
        "raw_decoder",
        adapter.parts["decoder"].decoder,
        adapter.stages[2].inputs,
        [TensorSpec("raw_stats", (1, 6, 448, 448), "float32")],
    )
    raw_onnx = os.path.join(str(tmp_path), "raw_decoder.onnx")
    export_stage_onnx(raw_dec_stage, raw_onnx, opset=17)
    raw_sess = ort.InferenceSession(raw_onnx, providers=["CPUExecutionProvider"])
    ort_raw = raw_sess.run(["raw_stats"], {"tokens": ort_pool["tokens"]})[0]
    with torch.no_grad():
        pt_raw = adapter.parts["decoder"].decoder(pt_pool["tokens"]).numpy()
    assert np.allclose(ort_raw, pt_raw, atol=1e-5, rtol=1e-5)

    # 3) On a randomly initialized decoder whose RGB mean sits right at ~127.5 (`sigmoid(0)=0.5`), a handful of
    #    1e-7 float boundary pixels can step across the hard palette step at 448x448; pixel agreement > 99.9%.
    pt_mask = adapter.binarize(pt_pool["score"]).numpy()
    ort_mask = adapter.binarize(torch.from_numpy(ort_pool["score"])).numpy()
    assert float((pt_mask == ort_mask).mean()) > 0.999
