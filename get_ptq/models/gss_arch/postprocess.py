"""Exact upstream GSS postprocessing inside Stage 3 (`DecoderWithPostprocess`).

Verified against `GSS/mmseg/models/decode_heads/generative_segmentation_head_ff.py:249-255`
and `GSS/mmseg/models/segmentors/encoder_decoder.py:78-82` (ADAPTER_IMPLEMENTATION_HANDOFF.md §6):

1. Decode `(B, 1, 56, 56)` integer tokens via DALL-E `GatherDecoder` -> `(B, 6, 448, 448)` raw stats.
2. Slice RGB mean logits `[:, :3]` and apply `unmap_pixels(torch.sigmoid(rgb)) * 255.0` where
   `unmap_pixels(u) = clamp((u - 0.1) / 0.8, 0, 1)`.
3. Nearest semantic palette lookup **at 448 x 448**, excluding the ignore color (`palette[:-1]`):
   `seg_448 = argmin_c || rgb_448 - palette_c ||_2^2` (`c in {0, ..., K-1}`).
4. Convert `seg_448` to float32 `K`-channel one-hot `(B, K, 448, 448)` and bilinearly resize to
   `(224, 224)` with `align_corners=False, antialias=False` (matching MMSeg `EncoderDecoder.encode_decode`).
5. For binary medical evaluation (`K = 2`), output foreground probability `probs_224[:, 1:2]` of shape
   `(B, 1, 224, 224)`.

Tie-breaking invariant:
In upstream MMSeg, `probs_224.argmax(dim=1)` breaks ties (`ch0 == ch1 == 0.5`) toward index `0`
(background). Because `ch0 + ch1 == 1.0`, `argmax(dim=1) == 1` iff `ch1 > ch0`, which is algebraically
identical to `ch1 > 0.5` (strict `>`). `GSSAdapter.binarize(score)` uses strict `score > 0.5`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dalle import Decoder, GatherDecoder, logit_laplace_eps


def unmap_rgb_255(raw_stats: torch.Tensor) -> torch.Tensor:
    """Slice `[:, :3]` from `(B, 6, H, W)` DALL-E decoder output and map to `[0, 255]` float32."""
    rgb = torch.sigmoid(raw_stats[:, :3].float())
    rgb = torch.clamp((rgb - logit_laplace_eps) / (1.0 - 2.0 * logit_laplace_eps), 0.0, 1.0)
    return rgb * 255.0


def nearest_palette_onehot_resize(
    rgb_255: torch.Tensor,
    semantic_palette: torch.Tensor,
    out_size: tuple[int, int] = (224, 224),
    align_corners: bool = False,
) -> torch.Tensor:
    """Map `(B, 3, 448, 448)` RGB in `[0, 255]` to `(B, K, 224, 224)` bilinearly resized class scores.

    Scale invariance & FP16 overflow safety (`GSS_IMPLEMENTATION_ADVERSARIAL_REVIEW` F06):
    Dividing both `rgb_255` and `semantic_palette` by `255.0` scales squared distances by `1 / 255^2`
    (`max(dist2) = 3.0` instead of `3 * 255^2 = 195,075 > 65,504 = FP16_MAX`), keeping `argmin` / `<`
    100% mathematically identical while making FP16 AutoCast overflow impossible!
    """
    rgb_01 = rgb_255 / 255.0
    pal_01 = (semantic_palette / 255.0).view(1, -1, 3, 1, 1)    # (1, K, 3, 1, 1) in [0, 1]
    dist2 = ((rgb_01.unsqueeze(1) - pal_01) ** 2).sum(dim=2)    # (B, K, H, W) in [0, 3]
    num_classes = int(semantic_palette.shape[0])

    if num_classes == 2:
        # Avoid int64 F.one_hot inside TensorRT: class 1 iff dist2[:, 1] < dist2[:, 0] (strict `<` so
        # exact ties `dist2[:, 0] == dist2[:, 1]` map to class 0, identical to torch.argmin(dist2, dim=1)!).
        fg = (dist2[:, 1:2] < dist2[:, 0:1]).to(torch.float32)
        onehot = torch.cat([1.0 - fg, fg], dim=1)              # (B, 2, H, W)
    else:
        seg_id = torch.argmin(dist2, dim=1)                    # (B, H, W)
        onehot = F.one_hot(seg_id, num_classes=num_classes).permute(0, 3, 1, 2).to(torch.float32)

    return F.interpolate(onehot, size=out_size, mode="bilinear",
                         align_corners=align_corners, antialias=False)


class GSSDecoderStage(nn.Module):
    """Stage 3 (`tokens -> score`): DALL-E GatherDecoder + upstream 448->palette->224 postprocessing."""

    def __init__(self, dalle_decoder: Decoder | GatherDecoder,
                 semantic_palette: list[list[float]] | tuple[tuple[float, ...], ...] = ((0.0, 0.0, 0.0), (255.0, 255.0, 255.0)),
                 out_size: tuple[int, int] = (224, 224),
                 align_corners: bool = False):
        super().__init__()
        self.decoder = dalle_decoder if isinstance(dalle_decoder, GatherDecoder) else GatherDecoder(dalle_decoder)
        pal = torch.tensor(semantic_palette, dtype=torch.float32)
        if pal.ndim != 2 or pal.shape[1] != 3 or pal.shape[0] < 2:
            raise ValueError(f"semantic_palette must have shape (K>=2, 3), got {tuple(pal.shape)}")
        self.register_buffer("semantic_palette", pal, persistent=False)
        self.out_size = (int(out_size[0]), int(out_size[1]))
        self.align_corners = bool(align_corners)

    def decode_rgb_255(self, tokens: torch.Tensor) -> torch.Tensor:
        return unmap_rgb_255(self.decoder(tokens))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        rgb_255 = self.decode_rgb_255(tokens)
        probs = nearest_palette_onehot_resize(
            rgb_255, self.semantic_palette, out_size=self.out_size, align_corners=self.align_corners
        )
        if int(probs.shape[1]) == 2:
            return probs[:, 1:2].contiguous()                  # (B, 1, 224, 224) foreground prob
        return probs


class FusedGSSConditioner(nn.Module):
    """2-stage fallback Stage 1 (`image -> tokens`): NormalizedBackbone + GenerativeSegHeadFF."""

    def __init__(self, backbone_stage: nn.Module, head_stage: nn.Module):
        super().__init__()
        self.backbone = backbone_stage
        self.head = head_stage

    def forward_logits(self, image: torch.Tensor) -> torch.Tensor:
        """`image -> (B, 8192, 56, 56)` head logits (diagnostics only; not an exported stage)."""
        f0, f1, f2, f3 = self.backbone(image)
        return self.head.forward_logits(f0, f1, f2, f3)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        f0, f1, f2, f3 = self.backbone(image)
        return self.head(f0, f1, f2, f3)
