"""Vendored OpenAI DALL-E discrete VAE loader with safe `dall_e.*` pickle compatibility."""
from __future__ import annotations

import sys
import types

import torch
import torch.nn as nn

from . import decoder as _decoder
from . import encoder as _encoder
from . import utils as _utils
from .decoder import Decoder, DecoderBlock, GatherDecoder
from .encoder import Encoder, EncoderBlock
from .utils import Conv2d, logit_laplace_eps, map_pixels, unmap_pixels

__all__ = [
    "Conv2d",
    "Decoder",
    "DecoderBlock",
    "Encoder",
    "EncoderBlock",
    "GatherDecoder",
    "force_dalle_fp32",
    "load_dalle_model",
    "logit_laplace_eps",
    "map_pixels",
    "unmap_pixels",
]


def _register_dall_e_alias() -> None:
    """Register `dall_e.*` in sys.modules if OpenAI's `DALL-E` pip package isn't installed.

    OpenAI's official `encoder.pkl` and `decoder.pkl` are pickled `dall_e.encoder.Encoder` and
    `dall_e.decoder.Decoder` instances, so `torch.load` resolves `dall_e`, `dall_e.encoder`,
    `dall_e.decoder`, and `dall_e.utils`.
    """
    if "dall_e" in sys.modules:
        return
    pkg = types.ModuleType("dall_e")
    pkg.Encoder = Encoder
    pkg.Decoder = Decoder
    pkg.map_pixels = map_pixels
    pkg.unmap_pixels = unmap_pixels
    pkg.load_model = load_dalle_model
    sys.modules["dall_e"] = pkg
    sys.modules["dall_e.utils"] = _utils
    sys.modules["dall_e.encoder"] = _encoder
    sys.modules["dall_e.decoder"] = _decoder


def force_dalle_fp32(module: nn.Module) -> nn.Module:
    """Disable DALL-E's internal CUDA float16 cast on every Conv2d (true-FP32 contract)."""
    for m in module.modules():
        if hasattr(m, "use_float16"):
            m.use_float16 = False
        if hasattr(m, "use_mixed_precision"):
            m.use_mixed_precision = False
    for p in module.parameters():
        p.requires_grad_(False)
    return module.float().eval()


def load_dalle_model(path: str, device: str | torch.device = "cpu",
                     force_fp32: bool = True) -> nn.Module:
    """Load a DALL-E `encoder.pkl` or `decoder.pkl` file onto `device`."""
    _register_dall_e_alias()
    with open(path, "rb") as f:
        # PyTorch >= 2.6 defaults weights_only=True, while OpenAI DALL-E .pkl files serialize
        # full nn.Module instances (`dall_e.encoder.Encoder` / `dall_e.decoder.Decoder`).
        try:
            m = torch.load(f, map_location=device, weights_only=False)
        except TypeError:
            m = torch.load(f, map_location=device)
    if force_fp32:
        force_dalle_fp32(m)
    else:
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
    return m.to(device)
