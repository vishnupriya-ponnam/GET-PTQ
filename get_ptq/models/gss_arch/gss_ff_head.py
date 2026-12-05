"""Plain-PyTorch GenerativeSegHeadFF matching upstream GSS (`generative_segmentation_head_ff.py`).

State-dict keys match MMSegmentation v0.26.0 + MMCV v1.3.18:
- `convs.{0..3}.{conv,bn}`
- `fusion_conv.{conv,bn}`
- `transformer_block.blocks.{0..depth-1}.*`
- `swin_ln.{weight,bias}`
- `conv_before_seg.{conv,bn}`
- `conv_seg.{weight,bias}`
- Optional training-only auxiliary pixel supervision branch (`include_pixel_branch=True`):
  `convs_pixel.{0..3}.{conv,bn}`, `fusion_conv_pixel.{conv,bn}`, `conv_seg_pixel.{weight,bias}`

Inference Stage 2 (`GenerativeSegHeadFF.forward_tokens`) accepts `(f0, f1, f2, f3)` directly,
reorders via `in_index = [1, 0, 2, 3]` -> `[f1, f0, f2, f3]`, aggregates to `inputs[1]` (`56 x 56`),
applies `SwinBlockSequence`, `swin_ln`, `conv_before_seg`, `conv_seg` (`8192` logits), and emits
`argmax(dim=1, keepdim=True).to(torch.int32)` of shape `(B, 1, 56, 56)` (`int32` for TensorRT).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .swin_block import SwinBlockSequence


class ConvModule(nn.Module):
    """Matches `mmcv.cnn.ConvModule(in_ch, out_ch, kernel_size=k, padding=p, norm_cfg=BN, act_cfg=ReLU)`."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1, padding: int = 0,
                 bn_eps: float = 1e-5, bn_momentum: float = 0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum)
        self.activate = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.bn(self.conv(x)))


class GenerativeSegHeadFF(nn.Module):
    def __init__(
        self,
        in_channels: tuple[int, ...] = (512, 256, 1024, 2048),
        in_index: tuple[int, ...] = (1, 0, 2, 3),
        channels: int = 384,
        indice_channel_index: int = 1,
        pixel_channel_index: int = 1,
        indice_seg_channel: int = 512,
        indice_cls_channel: int = 2048,
        swin_depth: int = 2,
        swin_num_heads: int = 16,
        swin_window: int = 7,
        swin_ffn_channels: int = 1024,
        swin_qkv_bias: bool = True,
        swin_drop: float = 0.0,
        swin_attn_drop: float = 0.0,
        swin_drop_path: float = 0.0,
        swin_ln_eps: float = 1e-5,
        dropout_ratio: float = 0.1,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
        align_corners: bool = False,
        vocab_size: int = 8192,
        num_classes: int = 2,
        include_pixel_branch: bool = False,
    ):
        super().__init__()
        self.in_channels = tuple(in_channels)
        self.in_index = tuple(in_index)
        self.channels = int(channels)
        self.indice_channel_index = int(indice_channel_index)
        self.pixel_channel_index = int(pixel_channel_index)
        self.indice_seg_channel = int(indice_seg_channel)
        self.indice_cls_channel = int(indice_cls_channel)
        self.align_corners = bool(align_corners)
        self.vocab_size = int(vocab_size)
        self.num_classes = int(num_classes)
        self.include_pixel_branch = bool(include_pixel_branch)

        self.convs = nn.ModuleList([
            ConvModule(ch, self.channels, kernel_size=1, bn_eps=bn_eps, bn_momentum=bn_momentum)
            for ch in self.in_channels
        ])
        self.fusion_conv = ConvModule(
            self.channels * len(self.in_channels),
            self.indice_seg_channel,
            kernel_size=1,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )

        self.transformer_block = SwinBlockSequence(
            embed_dims=self.indice_seg_channel,
            num_heads=swin_num_heads,
            feedforward_channels=swin_ffn_channels,
            depth=swin_depth,
            window_size=swin_window,
            qkv_bias=swin_qkv_bias,
            drop_rate=swin_drop,
            attn_drop_rate=swin_attn_drop,
            drop_path_rate=swin_drop_path,
            ln_eps=swin_ln_eps,
        )
        self.swin_ln = nn.LayerNorm(self.indice_seg_channel, eps=swin_ln_eps)
        self.conv_before_seg = ConvModule(
            self.indice_seg_channel,
            self.indice_cls_channel,
            kernel_size=1,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0.0 else nn.Identity()
        self.conv_seg = nn.Conv2d(self.indice_cls_channel, self.vocab_size, kernel_size=1)

        if self.include_pixel_branch:
            self.convs_pixel = nn.ModuleList([
                ConvModule(ch, self.channels, kernel_size=1, bn_eps=bn_eps, bn_momentum=bn_momentum)
                for ch in self.in_channels
            ])
            self.fusion_conv_pixel = ConvModule(
                self.channels * len(self.in_channels),
                self.channels,
                kernel_size=1,
                bn_eps=bn_eps,
                bn_momentum=bn_momentum,
            )
            self.conv_seg_pixel = nn.Conv2d(self.channels, self.num_classes, kernel_size=1)

        self.init_weights()

    def init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
        nn.init.normal_(self.conv_seg.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.conv_seg.bias, 0.0)
        if self.include_pixel_branch:
            nn.init.normal_(self.conv_seg_pixel.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.conv_seg_pixel.bias, 0.0)

    def _transform_inputs(self, feats: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> list[torch.Tensor]:
        return [feats[i] for i in self.in_index]

    def _aggregate(self, inputs: list[torch.Tensor], convs: nn.ModuleList,
                   fusion_conv: ConvModule, target_index: int) -> torch.Tensor:
        target_hw = (int(inputs[target_index].shape[2]), int(inputs[target_index].shape[3]))
        outs = []
        for idx, x in enumerate(inputs):
            y = convs[idx](x)
            if (int(y.shape[2]), int(y.shape[3])) != target_hw:
                y = F.interpolate(y, size=target_hw, mode="bilinear", align_corners=self.align_corners)
            outs.append(y)
        return fusion_conv(torch.cat(outs, dim=1))

    def forward_logits(self, f0: torch.Tensor, f1: torch.Tensor,
                       f2: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
        inputs = self._transform_inputs((f0, f1, f2, f3))
        x = self._aggregate(inputs, self.convs, self.fusion_conv, self.indice_channel_index)
        b, c, h, w = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
        x = x.flatten(2).transpose(1, 2)                      # (B, H*W, C)
        x, _, _, _ = self.transformer_block(x, (h, w))
        x = self.swin_ln(x)
        x = x.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        x = self.conv_before_seg(x)
        x = self.dropout(x)
        return self.conv_seg(x)                               # (B, 8192, H, W)

    def forward_pixel_logits(self, f0: torch.Tensor, f1: torch.Tensor,
                             f2: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
        if not self.include_pixel_branch:
            raise RuntimeError("GenerativeSegHeadFF built with include_pixel_branch=False")
        inputs = self._transform_inputs((f0, f1, f2, f3))
        x = self._aggregate(inputs, self.convs_pixel, self.fusion_conv_pixel, self.pixel_channel_index)
        # Upstream `generative_segmentation_head_ff.py:196` calls `self.conv_seg_pixel(x_p)` directly
        # without `self.dropout` (`cls_seg` dropout only applies to `conv_seg`).
        return self.conv_seg_pixel(x)                         # (B, num_classes, H, W)

    def forward(self, f0: torch.Tensor, f1: torch.Tensor,
                f2: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
        """Inference Stage 2 forward: `(f0, f1, f2, f3) -> int32 tokens (B, 1, 56, 56)`."""
        logits = self.forward_logits(f0, f1, f2, f3)
        return torch.argmax(logits, dim=1, keepdim=True).to(torch.int32)
