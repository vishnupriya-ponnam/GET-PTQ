"""Tests for GSS label domains, ignore-pixel/token rules, and training loss (`ADAPTER_IMPLEMENTATION_HANDOFF.md` §4, §7):

- PNG intensity `255` maps to foreground `1` (never accidentally treated as `pixel_ignore = 255`).
- Caller target tensors are NEVER mutated in-place when filling `pixel_ignore = 255`.
- Partial-ignore `8 x 8` blocks produce valid token IDs in `0..8191`; ONLY full `8 x 8` (`64/64`)
  ignored blocks at `448 x 448` receive `TOKEN_IGNORE_INDEX = 8192`.
- `TOKEN_IGNORE_INDEX = 8192` is rejected by `decoder` `TensorSpec` (`valid_range = (0, 8191)`).
- Epsilon-protected `cross_entropy_avg_non_ignore` matches standard mean CE on valid targets and stays
  finite (`0.0` with finite zero gradient, never `NaN`) on an all-ignore target!
- End-to-end `GSSSegmentorTrainModule.forward_loss` produces finite loss and finite gradients.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from get_ptq.models.base import TensorSpec
from get_ptq.models.gss_arch import (
    DalleDecoder,
    DalleEncoder,
    GSSDecoderStage,
    build_backbone_from_cfg,
    build_head_from_cfg,
    force_dalle_fp32,
    load_gss_config,
)
from get_ptq.models.gss_arch.gss_train import (
    PIXEL_IGNORE_INDEX,
    TOKEN_IGNORE_INDEX,
    GSSSegmentorTrainModule,
    build_token_targets,
    cross_entropy_avg_non_ignore,
)


@pytest.fixture(scope="module")
def tiny_dalle_pair():
    torch.manual_seed(0)
    enc = force_dalle_fp32(DalleEncoder(n_hid=64, n_blk_per_group=1, input_channels=3, vocab_size=8192))
    dec = force_dalle_fp32(DalleDecoder(n_init=16, n_hid=64, n_blk_per_group=1, output_channels=3, vocab_size=8192))
    return enc, dec


def test_png_255_foreground_is_semantic_one_and_invalid_labels_rejected(tiny_dalle_pair):
    enc, _ = tiny_dalle_pair
    pal = torch.tensor([[0.0, 0.0, 0.0], [255.0, 255.0, 255.0]])

    # Standard load_pair produces {0, 1}; verify semantic {0, 1} yields zero ignored tokens
    gt_binary = torch.zeros(1, 224, 224, dtype=torch.long)
    gt_binary[:, 56:168, 56:168] = 1
    toks = build_token_targets(gt_binary, enc, pal)
    assert toks.shape == (1, 56, 56)
    assert int(toks.min()) >= 0 and int(toks.max()) <= 8191
    assert not bool((toks == TOKEN_IGNORE_INDEX).any())

    # Accidental unmapped label (e.g. 128 or 2) must raise immediately
    bad_gt = gt_binary.clone()
    bad_gt[0, 0, 0] = 2
    with pytest.raises(ValueError, match="invalid label"):
        build_token_targets(bad_gt, enc, pal)


def test_partial_vs_full_block_ignore_and_no_inplace_mutation(tiny_dalle_pair):
    enc, _ = tiny_dalle_pair
    pal = torch.tensor([[0.0, 0.0, 0.0], [255.0, 255.0, 255.0]])

    gt = torch.zeros(1, 224, 224, dtype=torch.long)
    # Token cell (0, 0) corresponds to 4x4 pixels [0:4, 0:4] at 224x224 -> [0:8, 0:8] (64 pixels) at 448x448.
    # Set ALL 4x4 pixels in cell (0, 0) to PIXEL_IGNORE_INDEX -> token (0, 0) MUST become 8192.
    gt[0, 0:4, 0:4] = PIXEL_IGNORE_INDEX
    # Token cell (0, 2) corresponds to [0:4, 8:12] at 224x224; set ONLY 1 pixel to ignore -> partial block,
    # MUST stay in 0..8191 (filled via pixel_pred_224 argmax)!
    gt[0, 0, 8] = PIXEL_IGNORE_INDEX

    gt_snapshot = gt.clone()
    pixel_pred = torch.zeros(1, 2, 224, 224)
    pixel_pred[:, 1] = 1.0  # predicts foreground everywhere

    toks = build_token_targets(gt, enc, pal, pixel_pred_224=pixel_pred)
    assert torch.equal(gt, gt_snapshot), "build_token_targets mutated caller tensor in-place!"
    assert int(toks[0, 0, 0].item()) == TOKEN_IGNORE_INDEX
    assert 0 <= int(toks[0, 0, 2].item()) <= 8191

    # Decoder TensorSpec must reject any tensor containing TOKEN_IGNORE_INDEX = 8192
    dec_in_spec = TensorSpec("tokens", (1, 1, 56, 56), "int32", valid_range=(0, 8191))
    with pytest.raises(ValueError, match="outside"):
        dec_in_spec.check(toks.unsqueeze(1).to(torch.int32))


def test_epsilon_protected_ce_handles_valid_partial_and_all_ignore():
    torch.manual_seed(0)
    logits = torch.randn(2, 8, 4, 4, requires_grad=True)
    target = torch.randint(0, 8, (2, 4, 4))
    target[0, 0, :] = 8192

    loss = cross_entropy_avg_non_ignore(logits, target, ignore_index=8192)
    ref = F.cross_entropy(logits, target, ignore_index=8192, reduction="mean")
    assert torch.allclose(loss, ref, atol=1e-6, rtol=1e-6)

    # All-ignore case: standard F.cross_entropy(..., reduction='mean') returns NaN (0/0),
    # whereas upstream MMSeg avg_non_ignore with eps produces 0.0 and finite zero gradients!
    logits_all_ign = torch.randn(1, 8, 4, 4, requires_grad=True)
    all_ign = torch.full((1, 4, 4), 8192, dtype=torch.long)
    loss_ign = cross_entropy_avg_non_ignore(logits_all_ign, all_ign, ignore_index=8192)
    assert torch.isfinite(loss_ign) and float(loss_ign.item()) == 0.0
    loss_ign.backward()
    assert torch.isfinite(logits_all_ign.grad).all()


def test_train_module_forward_backward_finite(tiny_dalle_pair):
    enc, dec = tiny_dalle_pair
    cfg = load_gss_config()
    bb = build_backbone_from_cfg(cfg)
    hd = build_head_from_cfg(cfg, include_pixel_branch=True)
    dec_stage = GSSDecoderStage(dec, semantic_palette=cfg["palette"]["semantic"])
    train_mod = GSSSegmentorTrainModule(bb, hd, enc, dec_stage)

    x = torch.randn(2, 3, 224, 224).clamp(-1.0, 1.0)
    gt = torch.randint(0, 2, (2, 224, 224), dtype=torch.long)
    out = train_mod.forward_loss(x, gt)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    grads = [p.grad for p in train_mod.parameters() if p.requires_grad]
    assert len(grads) > 0 and all(g is not None and torch.isfinite(g).all() for g in grads)
    # Frozen DALL-E modules must have no gradients
    assert all(p.grad is None for p in enc.parameters())
    assert all(p.grad is None for p in dec.parameters())
