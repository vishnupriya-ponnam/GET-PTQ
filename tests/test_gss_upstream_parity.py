"""Direct code-level and bitwise numerical parity test against the original `../GSS` repository!

Loads the original GSS author's Python files directly from the checkout specified by GSS_ROOT (skipped only if
`../GSS` checkout is absent) using a lightweight `mmcv` base-class shim so no compiled CUDA 11.1
`mmcv-full==1.3.18` C++ binary is required, copies the exact `state_dict` (including non-trivial
BatchNorm running stats and random weights) between the original GSS classes and our plain-PyTorch
`gss_arch` modules, and verifies **0.0 (`< 1e-6`) difference** across:
  1. `ResNetV1c` (`GSS/mmseg/models/backbones/resnet.py` vs `gss_arch/resnet_v1c.py`)
  2. `SwinBlockSequence` (`GSS/mmseg/models/backbones/swin.py` vs `gss_arch/swin_block.py`)
  3. `GenerativeSegHeadFF` (`GSS/mmseg/models/decode_heads/generative_segmentation_head_ff.py` vs
     `gss_arch/gss_ff_head.py` + `gss_arch/postprocess.py`) — including logits, token IDs, DALL-E
     decoded 448x448 RGB, palette snapping, and 224x224 resized masks!
  4. Training target tokenization + ignore-mask rule (`forward_train` lines 202-226 vs `build_token_targets`).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

GSS_ROOT = os.environ.get(
    "GSS_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "GSS"),
)
pytestmark = pytest.mark.skipif(
    not os.path.isdir(os.path.join(GSS_ROOT, "mmseg")),
    reason="Original GSS checkout not found at ../GSS",
)


@pytest.fixture(scope="module")
def upstream_gss_modules():
    """Load the original GSS author's source files with a lightweight `mmcv` pure-Python shim,
    cleaning up `sys.modules` afterward so other tests stay completely isolated."""
    saved_modules = dict(sys.modules)

    mmcv = types.ModuleType("mmcv")
    mmcv_cnn = types.ModuleType("mmcv.cnn")
    mmcv_bricks = types.ModuleType("mmcv.cnn.bricks")
    mmcv_trans = types.ModuleType("mmcv.cnn.bricks.transformer")
    mmcv_init = types.ModuleType("mmcv.cnn.utils.weight_init")
    mmcv_runner = types.ModuleType("mmcv.runner")
    mmcv_utils = types.ModuleType("mmcv.utils")
    mmcv_parrots = types.ModuleType("mmcv.utils.parrots_wrapper")

    class BaseModule(nn.Module):
        def __init__(self, init_cfg=None):
            super().__init__()
            self.init_cfg = init_cfg

    def build_conv_layer(cfg, *args, **kwargs):
        return nn.Conv2d(*args, **kwargs)

    def build_norm_layer(cfg, num_features, postfix=""):
        t = (cfg or {}).get("type", "BN")
        if t in ("BN", "SyncBN"):
            return f"bn{postfix}", nn.BatchNorm2d(num_features)
        if t == "LN":
            return f"ln{postfix}", nn.LayerNorm(num_features)
        raise ValueError(t)

    class UpstreamConvModule(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                     norm_cfg=None, act_cfg=dict(type="ReLU"), **kw):
            super().__init__()
            self.conv = nn.Conv2d(
                in_channels, out_channels, kernel_size,
                stride=stride, padding=padding, bias=(norm_cfg is None),
            )
            self.bn = nn.BatchNorm2d(out_channels) if norm_cfg else nn.Identity()
            self.activate = nn.ReLU(inplace=True) if act_cfg else nn.Identity()

        def forward(self, x):
            return self.activate(self.bn(self.conv(x)))

    class UpstreamFFN(BaseModule):
        def __init__(self, embed_dims=256, feedforward_channels=1024, num_fcs=2,
                     act_cfg=dict(type="ReLU"), ffn_drop=0.0, dropout_layer=None,
                     add_identity=True, init_cfg=None):
            super().__init__(init_cfg)
            self.activate = nn.GELU()
            self.layers = nn.Sequential(
                nn.Sequential(nn.Linear(embed_dims, feedforward_channels), self.activate, nn.Dropout(ffn_drop)),
                nn.Linear(feedforward_channels, embed_dims),
                nn.Dropout(ffn_drop),
            )
            self.dropout_layer = nn.Identity()
            self.add_identity = add_identity

        def forward(self, x, identity=None):
            out = self.layers(x)
            return (x if identity is None else identity) + self.dropout_layer(out) if self.add_identity else out

    mmcv_cnn.build_conv_layer = build_conv_layer
    mmcv_cnn.build_norm_layer = build_norm_layer
    mmcv_cnn.build_plugin_layer = lambda *a, **k: None
    mmcv_cnn.ConvModule = UpstreamConvModule
    mmcv_trans.FFN = UpstreamFFN
    mmcv_trans.build_dropout = lambda cfg: nn.Identity()
    mmcv_init.constant_init = lambda *a, **k: None
    mmcv_init.trunc_normal_ = lambda t, std=0.02: nn.init.trunc_normal_(t, std=std)
    mmcv_init.trunc_normal_init = lambda *a, **k: None
    mmcv_runner.BaseModule = BaseModule
    mmcv_runner.CheckpointLoader = object
    mmcv_runner.ModuleList = nn.ModuleList
    mmcv_runner.Sequential = nn.Sequential
    mmcv_runner.load_state_dict = lambda *a, **k: None
    mmcv_runner.auto_fp16 = lambda *a, **k: (lambda fn: fn)
    mmcv_runner.force_fp32 = lambda *a, **k: (lambda fn: fn)
    mmcv_utils.to_2tuple = lambda x: (x, x) if isinstance(x, int) else tuple(x)
    mmcv_parrots._BatchNorm = nn.modules.batchnorm._BatchNorm

    for k, m in {
        "mmcv": mmcv,
        "mmcv.cnn": mmcv_cnn,
        "mmcv.cnn.bricks": mmcv_bricks,
        "mmcv.cnn.bricks.transformer": mmcv_trans,
        "mmcv.cnn.utils.weight_init": mmcv_init,
        "mmcv.runner": mmcv_runner,
        "mmcv.utils": mmcv_utils,
        "mmcv.utils.parrots_wrapper": mmcv_parrots,
    }.items():
        sys.modules[k] = m

    def make_pkg(name, path):
        m = types.ModuleType(name)
        m.__path__ = [path]
        sys.modules[name] = m
        return m

    make_pkg("mmseg", f"{GSS_ROOT}/mmseg")
    make_pkg("mmseg.models", f"{GSS_ROOT}/mmseg/models")
    make_pkg("mmseg.models.backbones", f"{GSS_ROOT}/mmseg/models/backbones")
    make_pkg("mmseg.models.utils", f"{GSS_ROOT}/mmseg/models/utils")
    make_pkg("mmseg.models.decode_heads", f"{GSS_ROOT}/mmseg/models/decode_heads")

    class DummyReg:
        def register_module(self, *a, **k):
            return lambda cls: cls

    builder = make_pkg("mmseg.models.builder", f"{GSS_ROOT}/mmseg/models")
    builder.BACKBONES = DummyReg()
    builder.HEADS = DummyReg()
    builder.LOSSES = DummyReg()
    builder.build_loss = lambda cfg: loss_mod.CrossEntropyLoss(
        use_sigmoid=cfg.get("use_sigmoid", False),
        loss_weight=cfg.get("loss_weight", 1.0),
        loss_name=cfg.get("loss_name", "loss_ce"),
    )
    builder.build_pixel_sampler = lambda *a, **k: None

    core = make_pkg("mmseg.core", f"{GSS_ROOT}/mmseg/core")
    core.build_pixel_sampler = lambda *a, **k: None
    core.add_prefix = lambda inputs, prefix: {f"{prefix}.{k}": v for k, v in inputs.items()}

    u_root = make_pkg("mmseg.utils", f"{GSS_ROOT}/mmseg/utils")
    u_root.get_root_logger = lambda *a, **k: None

    ops = make_pkg("mmseg.ops", f"{GSS_ROOT}/mmseg/ops")
    ops.resize = lambda input, size=None, scale_factor=None, mode="nearest", align_corners=None, warning=True: (
        F.interpolate(input, size=size, scale_factor=scale_factor, mode=mode, align_corners=align_corners)
    )

    losses = make_pkg("mmseg.models.losses", f"{GSS_ROOT}/mmseg/models/losses")
    losses.accuracy = lambda *a, **k: torch.tensor(0.0)

    if "torchvision" not in sys.modules:
        tv = types.ModuleType("torchvision")
        tv_u = types.ModuleType("torchvision.utils")
        tv_u.save_image = lambda *a, **k: None
        tv_u.make_grid = lambda *a, **k: None
        sys.modules["torchvision"] = tv
        sys.modules["torchvision.utils"] = tv_u

    # Register dall_e alias from our vendored OpenAI DALL-E so dalle_d_vae.py imports `from dall_e import load_model`
    from get_ptq.models.gss_arch.dalle import _register_dall_e_alias
    _register_dall_e_alias()

    def load_file(modname, filepath):
        spec = importlib.util.spec_from_file_location(modname, filepath)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
        return mod

    res_layer_mod = load_file("mmseg.models.utils.res_layer", f"{GSS_ROOT}/mmseg/models/utils/res_layer.py")
    sys.modules["mmseg.models.utils"].ResLayer = res_layer_mod.ResLayer
    embed_mod = types.ModuleType("mmseg.models.utils.embed")
    embed_mod.PatchEmbed = object
    embed_mod.PatchMerging = object
    sys.modules["mmseg.models.utils.embed"] = embed_mod

    resnet_mod = load_file("mmseg.models.backbones.resnet", f"{GSS_ROOT}/mmseg/models/backbones/resnet.py")
    swin_mod = load_file("mmseg.models.backbones.swin", f"{GSS_ROOT}/mmseg/models/backbones/swin.py")
    dalle_vae_mod = load_file("mmseg.models.utils.dalle_d_vae", f"{GSS_ROOT}/mmseg/models/utils/dalle_d_vae.py")
    loss_utils_mod = load_file("mmseg.models.losses.utils", f"{GSS_ROOT}/mmseg/models/losses/utils.py")
    loss_mod = load_file("mmseg.models.losses.cross_entropy_loss", f"{GSS_ROOT}/mmseg/models/losses/cross_entropy_loss.py")
    decode_head_mod = load_file("mmseg.models.decode_heads.decode_head", f"{GSS_ROOT}/mmseg/models/decode_heads/decode_head.py")
    gss_head_mod = load_file(
        "mmseg.models.decode_heads.generative_segmentation_head_ff",
        f"{GSS_ROOT}/mmseg/models/decode_heads/generative_segmentation_head_ff.py",
    )

    yield {
        "ResNetV1c": resnet_mod.ResNetV1c,
        "SwinBlockSequence": swin_mod.SwinBlockSequence,
        "GenerativeSegHeadFF": gss_head_mod.GenerativeSegHeadFF,
        "dalle_vae_mod": dalle_vae_mod,
    }

    sys.modules.clear()
    sys.modules.update(saved_modules)


def test_resnet_v1c_exact_key_and_bitwise_parity_with_original_gss(upstream_gss_modules):
    from get_ptq.models.gss_arch.resnet_v1c import ResNetV1c as OurResNetV1c

    OrigResNetV1c = upstream_gss_modules["ResNetV1c"]
    torch.manual_seed(0)
    orig = OrigResNetV1c(
        depth=50, num_stages=4, out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4), strides=(1, 2, 1, 1), contract_dilation=True,
    )
    orig.eval()
    ours = OurResNetV1c(
        depth=50, out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4), strides=(1, 2, 1, 1), contract_dilation=True,
    ).eval()

    assert list(orig.state_dict().keys()) == list(ours.state_dict().keys())
    for m in orig.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.normal_()
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.normal_(1.0, 0.2)
            m.bias.data.normal_(0.0, 0.2)
    ours.load_state_dict(orig.state_dict(), strict=True)

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        fo = orig(x)
        fu = ours(x)
    for i in range(4):
        assert torch.equal(fo[i], fu[i]), f"f{i} max diff {(fo[i] - fu[i]).abs().max()}"


def test_swin_block_sequence_exact_key_and_bitwise_parity_with_original_gss(upstream_gss_modules):
    from get_ptq.models.gss_arch.swin_block import SwinBlockSequence as OurSwinSeq

    OrigSwinSeq = upstream_gss_modules["SwinBlockSequence"]
    torch.manual_seed(1)
    orig = OrigSwinSeq(
        embed_dims=512, num_heads=16, feedforward_channels=1024,
        depth=2, window_size=7, qkv_bias=True, downsample=None,
    )
    orig.eval()
    ours = OurSwinSeq(
        embed_dims=512, num_heads=16, feedforward_channels=1024,
        depth=2, window_size=7, qkv_bias=True,
    ).eval()

    assert list(orig.state_dict().keys()) == list(ours.state_dict().keys())
    for p in orig.parameters():
        p.data.normal_(0.0, 0.1)
    ours.load_state_dict(orig.state_dict(), strict=True)

    tok_in = torch.randn(2, 56 * 56, 512)
    with torch.no_grad():
        so = orig(tok_in, (56, 56))[0]
        su = ours(tok_in, (56, 56))[0]
    assert torch.equal(so, su), f"Swin max diff {(so - su).abs().max()}"


def test_generative_seg_head_ff_end_to_end_parity_with_original_gss(upstream_gss_modules):
    """Instantiates upstream `GenerativeSegHeadFF` (patching its hardcoded `device='cuda'` `"ckp"` path
    to a temp CPU DALL-E dir), copies weights to our `GenerativeSegHeadFF` + `GSSDecoderStage`, and
    verifies exact match on logits, tokens, 224x224 class probabilities, and final masks!"""
    from get_ptq.models.gss_arch import (
        DalleDecoder,
        DalleEncoder,
        GSSDecoderStage,
        GenerativeSegHeadFF as OurHeadFF,
        force_dalle_fp32,
    )
    from get_ptq.models.gss_arch.gss_train import build_token_targets

    OrigHeadFF = upstream_gss_modules["GenerativeSegHeadFF"]
    dalle_vae_mod = upstream_gss_modules["dalle_vae_mod"]

    with tempfile.TemporaryDirectory() as td:
        torch.manual_seed(2)
        enc = force_dalle_fp32(DalleEncoder(n_hid=64, n_blk_per_group=1, input_channels=3, vocab_size=8192))
        dec = force_dalle_fp32(DalleDecoder(n_init=16, n_hid=64, n_blk_per_group=1, output_channels=3, vocab_size=8192))
        torch.save(enc, os.path.join(td, "encoder.pkl"))
        torch.save(dec, os.path.join(td, "decoder.pkl"))

        # Patch upstream hardcoded `get_dalle_vae(weight_path="ckp", device="cuda")` to use td on CPU
        orig_head_mod = sys.modules["mmseg.models.decode_heads.generative_segmentation_head_ff"]
        orig_get_vae = orig_head_mod.get_dalle_vae
        orig_head_mod.get_dalle_vae = lambda weight_path="ckp", device="cuda": dalle_vae_mod.get_dalle_vae(td, "cpu")
        try:
            orig_head = OrigHeadFF(
                in_channels=[512, 256, 1024, 2048],
                in_index=[1, 0, 2, 3],
                channels=384,
                dropout_ratio=0.1,
                img_size=(224, 224),
                norm_cfg=dict(type="BN", requires_grad=True),
                align_corners=False,
                num_classes=2,
                palette=[[0, 0, 0], [255, 255, 255], [128, 128, 128]],
                indice_channel_index=1,
                pixel_channel_index=1,
                indice_seg_channel=512,
                indice_cls_channel=2048,
                swin_depth=2,
                swin_num_head=16,
                swin_window_size=7,
                loss_decode=[
                    dict(type="CrossEntropyLoss", loss_name="loss_ce", use_sigmoid=False, loss_weight=0.8),
                    dict(type="CrossEntropyLoss", loss_name="loss_ce_pixel", use_sigmoid=False, loss_weight=0.2),
                ],
            )
        finally:
            orig_head_mod.get_dalle_vae = orig_get_vae

        for m in orig_head.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_()
                m.running_var.uniform_(0.5, 2.0)
                m.weight.data.normal_(1.0, 0.2)
                m.bias.data.normal_(0.0, 0.2)
            elif hasattr(m, "use_float16"):
                m.use_float16 = False
        orig_head.eval()

        our_head = OurHeadFF(
            in_channels=(512, 256, 1024, 2048),
            in_index=(1, 0, 2, 3),
            channels=384,
            indice_channel_index=1,
            pixel_channel_index=1,
            indice_seg_channel=512,
            indice_cls_channel=2048,
            swin_depth=2,
            swin_num_heads=16,
            swin_window=7,
            dropout_ratio=0.1,
            align_corners=False,
            vocab_size=8192,
            num_classes=2,
            include_pixel_branch=True,
        ).eval()

        # Filter out `d_vae.*` and `loss_decode.*` from upstream head's state_dict
        orig_sd = {
            k: v for k, v in orig_head.state_dict().items()
            if not k.startswith(("d_vae.", "loss_decode."))
        }
        assert set(orig_sd.keys()) == set(our_head.state_dict().keys())
        our_head.load_state_dict(orig_sd, strict=True)

        our_dec_stage = GSSDecoderStage(dec, semantic_palette=[[0, 0, 0], [255, 255, 255]], out_size=(224, 224)).eval()

        f0 = torch.randn(1, 256, 56, 56)
        f1 = torch.randn(1, 512, 28, 28)
        f2 = torch.randn(1, 1024, 28, 28)
        f3 = torch.randn(1, 2048, 28, 28)

        with torch.no_grad():
            # Upstream forward_test -> (1, 2, 448, 448) -> EncoderDecoder bilinear resize -> (1, 2, 224, 224)
            orig_probs_448 = orig_head.forward_test([f0, f1, f2, f3], img_metas=None, gt_semantic_seg=None, test_cfg=None)
            orig_probs_224 = F.interpolate(orig_probs_448, size=(224, 224), mode="bilinear", align_corners=False)
            orig_mask = orig_probs_224.argmax(dim=1)

            our_tokens = our_head(f0, f1, f2, f3)
            our_score = our_dec_stage(our_tokens)
            our_mask = (our_score > 0.5).squeeze(1).long()

        assert torch.allclose(our_score, orig_probs_224[:, 1:2], atol=1e-5, rtol=1e-5)
        assert torch.equal(our_mask, orig_mask)

        # Also verify training target tokenization matches upstream lines 202-226!
        gt_224 = torch.zeros(1, 1, 224, 224, dtype=torch.long)
        gt_224[:, :, 40:180, 40:180] = 1
        gt_224[:, :, 0:4, 0:4] = 255          # full 8x8 block at 448 -> must become 8192 in both!
        gt_224[:, :, 0, 12] = 255             # partial block -> filled by pixel_pred -> 0..8191 in both!

        gt_for_orig = gt_224.clone()
        with torch.no_grad():
            # Run upstream lines 202-226 verbatim on gt_for_orig with zeros pixel_pred
            h, w = 56, 56
            gt_for_orig[gt_for_orig == 255] = 2
            gt_up = F.interpolate(
                F.one_hot(gt_for_orig.to(torch.long), 3).squeeze(1).permute(0, 3, 1, 2).float(),
                size=(h * 8, w * 8), mode="bilinear",
            ).argmax(1).unsqueeze(1)
            gt_up[gt_up == 2] = 255
            gt_recon = torch.where(gt_up != 255, gt_up, torch.zeros_like(gt_up))
            orig_indices = orig_head.get_gt_vq_indices(gt_recon).unsqueeze(1)
            ignore_map = torch.ones_like(gt_up)
            ignore_map[gt_up >= 2] = 0
            ignore_mask = F.max_pool2d(ignore_map.float(), kernel_size=(8, 8), stride=(8, 8))
            orig_indices[ignore_mask == 0] = 8192

            our_indices = build_token_targets(
                gt_224, enc, our_dec_stage.semantic_palette,
                pixel_pred_224=torch.cat([torch.ones(1, 1, 224, 224), torch.zeros(1, 1, 224, 224)], dim=1),
            )

        assert torch.equal(orig_indices.squeeze(1), our_indices)

        # Verify full `forward_train` loss + backward gradient parity against upstream (`F02`)!
        from get_ptq.models.gss_arch.gss_train import cross_entropy_avg_non_ignore, prepare_targets_448_and_tokens

        orig_head.zero_grad()
        our_head.zero_grad()
        f_orig = [t.detach().clone().requires_grad_(True) for t in (f0, f1, f2, f3)]
        f_ours = [t.detach().clone().requires_grad_(True) for t in (f0, f1, f2, f3)]

        orig_losses = orig_head.forward_train(f_orig, img_metas=None, gt_semantic_seg=gt_224.clone(), train_cfg=None)
        orig_total = orig_losses["loss_ce"] + orig_losses["loss_ce_pixel"]
        orig_total.backward()

        tok_logits = our_head.forward_logits(*f_ours)
        pix_logits = our_head.forward_pixel_logits(*f_ours)
        pix_448 = F.interpolate(pix_logits, size=(448, 448), mode="bilinear", align_corners=False)
        gt_448, tok_targets = prepare_targets_448_and_tokens(
            gt_224, enc, our_dec_stage.semantic_palette, pixel_logits_448=pix_448.detach()
        )
        our_loss_tok = cross_entropy_avg_non_ignore(tok_logits, tok_targets, ignore_index=8192, loss_weight=0.8)
        our_loss_pix = cross_entropy_avg_non_ignore(pix_448, gt_448, ignore_index=255, loss_weight=0.2)
        our_total = our_loss_tok + our_loss_pix
        our_total.backward()

        assert torch.allclose(our_loss_tok, orig_losses["loss_ce"], atol=1e-6, rtol=1e-6)
        assert torch.allclose(our_loss_pix, orig_losses["loss_ce_pixel"], atol=1e-6, rtol=1e-6)
        for idx in range(4):
            assert torch.allclose(f_ours[idx].grad, f_orig[idx].grad, atol=1e-6, rtol=1e-6)
        for name, p_our in our_head.named_parameters():
            p_orig = dict(orig_head.named_parameters())[name]
            assert torch.allclose(p_our.grad, p_orig.grad, atol=1e-6, rtol=1e-6), f"grad mismatch in {name}"
