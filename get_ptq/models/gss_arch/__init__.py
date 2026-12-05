"""Plain-PyTorch GSS-FF architecture package (ResNetV1c, SwinBlockSequence, GenerativeSegHeadFF, DALL-E)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .dalle import (
    Conv2d as DalleConv2d,
    Decoder as DalleDecoder,
    Encoder as DalleEncoder,
    GatherDecoder,
    force_dalle_fp32,
    load_dalle_model,
    map_pixels,
    unmap_pixels,
)
from .gss_ff_head import ConvModule, GenerativeSegHeadFF
from .postprocess import FusedGSSConditioner, GSSDecoderStage, nearest_palette_onehot_resize, unmap_rgb_255
from .resnet_v1c import Bottleneck, NormalizedBackbone, ResNetV1c
from .swin_block import SwinBlock, SwinBlockSequence


def load_gss_config(config_path: str | Path | None = None) -> dict[str, Any]:
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "configs" / "gss_ff_r50_medical.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_backbone_from_cfg(cfg: dict[str, Any]) -> NormalizedBackbone:
    bcfg = cfg["backbone"]
    norm = bcfg.get("norm", {})
    backbone = ResNetV1c(
        depth=int(bcfg["depth"]),
        stem_channels=int(bcfg.get("stem_channels", 64)),
        base_channels=int(bcfg.get("base_channels", 64)),
        strides=tuple(bcfg.get("strides", [1, 2, 1, 1])),
        dilations=tuple(bcfg.get("dilations", [1, 1, 2, 4])),
        out_indices=tuple(bcfg.get("out_indices", [0, 1, 2, 3])),
        contract_dilation=bool(bcfg.get("contract_dilation", True)),
        bn_eps=float(norm.get("eps", 1e-5)),
        bn_momentum=float(norm.get("momentum", 0.1)),
        norm_eval=bool(bcfg.get("norm_eval", False)),
        frozen_stages=int(bcfg.get("frozen_stages", -1)),
        zero_init_residual=bool(bcfg.get("zero_init_residual", True)),
    )
    ncfg = cfg.get("input", {}).get("normalize", {})
    mean = tuple(ncfg.get("mean", [0.485, 0.456, 0.406]))
    std = tuple(ncfg.get("std", [0.229, 0.224, 0.225]))
    return NormalizedBackbone(backbone, mean=mean, std=std)


def build_head_from_cfg(cfg: dict[str, Any], include_pixel_branch: bool = False) -> GenerativeSegHeadFF:
    hcfg = cfg["head"]
    scfg = hcfg["swin"]
    norm = hcfg.get("norm", {})
    interp = hcfg.get("interpolate", {})
    return GenerativeSegHeadFF(
        in_channels=tuple(hcfg["in_channels"]),
        in_index=tuple(hcfg["in_index"]),
        channels=int(hcfg["channels"]),
        indice_channel_index=int(hcfg["indice_channel_index"]),
        pixel_channel_index=int(hcfg.get("pixel_channel_index", 1)),
        indice_seg_channel=int(hcfg["indice_seg_channel"]),
        indice_cls_channel=int(hcfg["indice_cls_channel"]),
        swin_depth=int(scfg["depth"]),
        swin_num_heads=int(scfg["num_heads"]),
        swin_window=int(scfg["window"]),
        swin_ffn_channels=int(scfg["ffn_channels"]),
        swin_qkv_bias=bool(scfg.get("qkv_bias", True)),
        swin_drop=float(scfg.get("drop", 0.0)),
        swin_attn_drop=float(scfg.get("attn_drop", 0.0)),
        swin_drop_path=float(scfg.get("drop_path", 0.0)),
        swin_ln_eps=float(scfg.get("ln_eps", 1e-5)),
        dropout_ratio=float(hcfg.get("dropout_ratio", 0.1)),
        bn_eps=float(norm.get("eps", 1e-5)),
        bn_momentum=float(norm.get("momentum", 0.1)),
        align_corners=bool(interp.get("align_corners", False)),
        vocab_size=int(hcfg.get("vocab_size", 8192)),
        num_classes=int(hcfg.get("num_classes", 2)),
        include_pixel_branch=include_pixel_branch,
    )


__all__ = [
    "Bottleneck",
    "ConvModule",
    "DalleConv2d",
    "DalleDecoder",
    "DalleEncoder",
    "FusedGSSConditioner",
    "GSSDecoderStage",
    "GatherDecoder",
    "GenerativeSegHeadFF",
    "NormalizedBackbone",
    "ResNetV1c",
    "SwinBlock",
    "SwinBlockSequence",
    "build_backbone_from_cfg",
    "build_head_from_cfg",
    "force_dalle_fp32",
    "load_dalle_model",
    "load_gss_config",
    "map_pixels",
    "nearest_palette_onehot_resize",
    "unmap_pixels",
    "unmap_rgb_255",
]
