"""Vendored OpenAI DALL-E discrete VAE Decoder + Gather first-layer rewrite."""
from __future__ import annotations

from collections import OrderedDict
from functools import partial

import attr
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import Conv2d


@attr.s(eq=False, repr=False)
class DecoderBlock(nn.Module):
    n_in: int = attr.ib(validator=lambda i, a, x: x >= 1)
    n_out: int = attr.ib(validator=lambda i, a, x: x >= 1 and x % 4 == 0)
    n_layers: int = attr.ib(validator=lambda i, a, x: x >= 1)

    device: torch.device = attr.ib(default=None)
    requires_grad: bool = attr.ib(default=False)

    def __attrs_post_init__(self) -> None:
        super().__init__()
        self.n_hid = self.n_out // 4
        self.post_gain = 1 / (self.n_layers ** 2)

        make_conv = partial(Conv2d, device=self.device, requires_grad=self.requires_grad)
        self.id_path = make_conv(self.n_in, self.n_out, 1) if self.n_in != self.n_out else nn.Identity()
        self.res_path = nn.Sequential(OrderedDict([
            ("relu_1", nn.ReLU()),
            ("conv_1", make_conv(self.n_in, self.n_hid, 1)),
            ("relu_2", nn.ReLU()),
            ("conv_2", make_conv(self.n_hid, self.n_hid, 3)),
            ("relu_3", nn.ReLU()),
            ("conv_3", make_conv(self.n_hid, self.n_hid, 3)),
            ("relu_4", nn.ReLU()),
            ("conv_4", make_conv(self.n_hid, self.n_out, 3)),
        ]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.id_path(x) + self.post_gain * self.res_path(x)


@attr.s(eq=False, repr=False)
class Decoder(nn.Module):
    group_count: int = 4
    n_init: int = attr.ib(default=128, validator=lambda i, a, x: x >= 8)
    n_hid: int = attr.ib(default=256, validator=lambda i, a, x: x >= 64)
    n_blk_per_group: int = attr.ib(default=2, validator=lambda i, a, x: x >= 1)
    output_channels: int = attr.ib(default=3, validator=lambda i, a, x: x >= 1)
    vocab_size: int = attr.ib(default=8192, validator=lambda i, a, x: x >= 8)

    device: torch.device = attr.ib(default=torch.device("cpu"))
    requires_grad: bool = attr.ib(default=False)
    use_mixed_precision: bool = attr.ib(default=True)

    def __attrs_post_init__(self) -> None:
        super().__init__()

        blk_range = range(self.n_blk_per_group)
        n_layers = self.group_count * self.n_blk_per_group
        make_conv = partial(Conv2d, device=self.device, requires_grad=self.requires_grad)
        make_blk = partial(DecoderBlock, n_layers=n_layers, device=self.device,
                           requires_grad=self.requires_grad)

        self.blocks = nn.Sequential(OrderedDict([
            ("input", make_conv(self.vocab_size, self.n_init, 1, use_float16=False)),
            ("group_1", nn.Sequential(OrderedDict([
                *[(f"block_{i + 1}", make_blk(self.n_init if i == 0 else 8 * self.n_hid, 8 * self.n_hid)) for i in blk_range],
                ("upsample", nn.Upsample(scale_factor=2, mode="nearest")),
            ]))),
            ("group_2", nn.Sequential(OrderedDict([
                *[(f"block_{i + 1}", make_blk(8 * self.n_hid if i == 0 else 4 * self.n_hid, 4 * self.n_hid)) for i in blk_range],
                ("upsample", nn.Upsample(scale_factor=2, mode="nearest")),
            ]))),
            ("group_3", nn.Sequential(OrderedDict([
                *[(f"block_{i + 1}", make_blk(4 * self.n_hid if i == 0 else 2 * self.n_hid, 2 * self.n_hid)) for i in blk_range],
                ("upsample", nn.Upsample(scale_factor=2, mode="nearest")),
            ]))),
            ("group_4", nn.Sequential(OrderedDict([
                *[(f"block_{i + 1}", make_blk(2 * self.n_hid if i == 0 else 1 * self.n_hid, 1 * self.n_hid)) for i in blk_range],
            ]))),
            ("output", nn.Sequential(OrderedDict([
                ("relu", nn.ReLU()),
                ("conv", make_conv(1 * self.n_hid, 2 * self.output_channels, 1)),
            ]))),
        ]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(x.shape) != 4:
            raise ValueError(f"input shape {x.shape} is not 4d")
        if x.shape[1] != self.vocab_size:
            raise ValueError(f"input has {x.shape[1]} channels but model built for {self.vocab_size}")
        if x.dtype != torch.float32:
            raise ValueError("input must have dtype torch.float32")
        return self.blocks(x)


class GatherDecoder(nn.Module):
    """Algebraically equivalent DALL-E decoder replacing one_hot(8192) + 1x1 Conv with Gather.

    Upstream path:
      z = F.one_hot(tokens, 8192).permute(0, 3, 1, 2).float()      # (B, 8192, H, W)
      h = F.conv2d(z, w, b)                                        # w: (n_init, 8192, 1, 1)
    At each spatial pixel with integer token k in [0, 8191], the 1x1 conv sums over channel c:
      h[:, :, y, x] = w[:, k, 0, 0] + b[:]
    Lookup table is lut = w[:, :, 0, 0].T + b[None, :] of shape (8192, n_init), kept FP32.
    Using F.embedding(tokens, lut) exports cleanly as ONNX Gather without materializing an
    8192-channel float tensor (~102 MiB at 56x56).
    """

    def __init__(self, decoder: Decoder):
        super().__init__()
        inp: Conv2d = decoder.blocks.input
        with torch.no_grad():
            # w: (n_init, vocab_size, 1, 1), b: (n_init,) -> lut: (vocab_size, n_init) float32
            lut = inp.w.detach().float()[:, :, 0, 0].transpose(0, 1).contiguous() + inp.b.detach().float().unsqueeze(0)
        self.vocab_size = int(lut.shape[0])
        self.lut = nn.Embedding.from_pretrained(lut, freeze=True)
        # Remaining blocks (group_1 .. group_4, output) run unchanged.
        rest = OrderedDict((k, v) for k, v in decoder.blocks.named_children() if k != "input")
        self.rest = nn.Sequential(rest)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, 1, H, W) or (B, H, W) integer tensor in [0, vocab_size - 1]."""
        if tokens.dim() == 4:
            if tokens.shape[1] != 1:
                raise ValueError(f"expected tokens channel dim 1, got {tokens.shape}")
            tokens = tokens.squeeze(1)
        if tokens.dim() != 3:
            raise ValueError(f"expected 3D or 4D tokens, got {tokens.shape}")
        # F.embedding accepts int32 or int64 and exports to ONNX Gather.
        emb = self.lut(tokens)                           # (B, H, W, n_init) float32
        x = emb.permute(0, 3, 1, 2).contiguous()         # (B, n_init, H, W)
        return self.rest(x)
