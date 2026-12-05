"""Medical GSS-FF training module (`ADAPTER_IMPLEMENTATION_HANDOFF.md` §6–7, `GSS_IMPLEMENTATION_ADVERSARIAL_REVIEW` F02).

Exact supervision parity with upstream `GSS/mmseg/models/decode_heads/generative_segmentation_head_ff.py:183-232`
and `GSS/mmseg/models/losses/cross_entropy_loss.py` + `losses/utils.py`:

1. Canonical PNG mask mapping: intensity `0 -> 0` (background), `>0 -> 1` (foreground).
   `255` in PNG masks is foreground (`1`), NEVER confused with GSS's pixel ignore index `255`!
2. Upstream `(num_classes + 1)`-channel one-hot target resize to `(8 * H_tok, 8 * W_tok)` (`448 x 448`):
   - Clones `gt_semantic_224` (never mutates caller's tensor in-place), maps `pixel_ignore = 255 -> num_classes`,
     builds `(num_classes + 1)`-channel float32 one-hot, bilinearly interpolates to `448 x 448`
     (`align_corners=False`, matching upstream `F.interpolate(..., mode='bilinear')`), takes `argmax(dim=1)`,
     and restores `== num_classes -> pixel_ignore = 255`.
   - Auxiliary `pixel_logits` (`(B, num_classes, 56, 56)`) are also resized bilinearly to `448 x 448`,
     and `loss_pixel` is computed at `448 x 448` against `gt_448` (exact upstream supervision resolution!).
3. Upstream ignore-fill & `max_pool2d(8, 8)` token ignore mask:
   - Before painting the RGB mask for DALL-E `encoder.pkl`, ignored pixels in `gt_448` are filled with
     `pixel_logits_448.detach().argmax(dim=1)`.
   - `ignore_map = (gt_448 < num_classes).float()` -> `F.max_pool2d(ignore_map, kernel_size=8, stride=8)`:
     equals `0` iff all 64 pixels in that `8 x 8` block at `448 x 448` are ignored -> `TOKEN_IGNORE_INDEX = 8192`.
4. Exact MMCV/MMSeg `weight_reduce_loss` epsilon formula (`losses/utils.py:75-76`):
   - `eps = torch.finfo(torch.float32).eps`
   - `loss = per_elem.sum() / (valid_count + eps)` (bitwise identical to upstream `CrossEntropyLoss(avg_non_ignore=True)`!).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dalle import Encoder as DalleEncoder, map_pixels
from .gss_ff_head import GenerativeSegHeadFF
from .postprocess import GSSDecoderStage
from .resnet_v1c import NormalizedBackbone

PIXEL_IGNORE_INDEX = 255
TOKEN_IGNORE_INDEX = 8192


def cross_entropy_avg_non_ignore(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
    loss_weight: float = 1.0,
) -> torch.Tensor:
    """Bitwise match to upstream MMSeg `CrossEntropyLoss(avg_non_ignore=True)` (`losses/utils.py:75-76`)."""
    per_elem = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction="none")
    avg_factor = float(target.numel() - int((target == ignore_index).sum().item()))
    eps = torch.finfo(torch.float32).eps
    return loss_weight * (per_elem.sum() / (avg_factor + eps))


@torch.no_grad()
def prepare_targets_448_and_tokens(
    gt_semantic_224: torch.Tensor,
    dalle_encoder: DalleEncoder,
    semantic_palette: torch.Tensor,
    pixel_logits_448: torch.Tensor | None = None,
    token_hw: tuple[int, int] = (56, 56),
    pixel_ignore: int = PIXEL_IGNORE_INDEX,
    token_ignore: int = TOKEN_IGNORE_INDEX,
    align_corners: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(gt_448, token_targets_56)` matching upstream `generative_segmentation_head_ff.py:200-226`.

    Never mutates `gt_semantic_224` in-place.
    """
    gt = gt_semantic_224.squeeze(1).clone() if gt_semantic_224.ndim == 4 else gt_semantic_224.clone()
    if gt.dtype != torch.long:
        gt = gt.long()

    num_classes = int(semantic_palette.shape[0])
    valid_vals = ((gt >= 0) & (gt < num_classes)) | (gt == pixel_ignore)
    if not bool(valid_vals.all()):
        bad = torch.unique(gt[~valid_vals]).tolist()
        raise ValueError(
            f"gt_semantic_224 contains invalid label(s) {bad}; expected 0..{num_classes - 1} or {pixel_ignore}"
        )

    th, tw = int(token_hw[0]), int(token_hw[1])
    h448, w448 = th * 8, tw * 8

    # Upstream lines 202-207: map ignore -> num_classes, resize (num_classes + 1) one-hot to 448x448, argmax, restore ignore
    gt_mapped = gt.clone()
    gt_mapped[gt_mapped == pixel_ignore] = num_classes
    gt_oh = F.one_hot(gt_mapped, num_classes=num_classes + 1).permute(0, 3, 1, 2).float()
    gt_448 = F.interpolate(gt_oh, size=(h448, w448), mode="bilinear", align_corners=align_corners).argmax(dim=1)
    gt_448[gt_448 == num_classes] = pixel_ignore

    # Upstream lines 210-214: fill ignored pixels at 448x448 using auxiliary pixel branch argmax
    if pixel_logits_448 is not None:
        fill = pixel_logits_448.detach()
        if fill.shape[-2:] != (h448, w448):
            fill = F.interpolate(fill.float(), size=(h448, w448), mode="bilinear", align_corners=align_corners)
        pixel_pred_448 = fill.argmax(dim=1) if fill.ndim == 4 else fill.long()
    else:
        pixel_pred_448 = torch.zeros_like(gt_448)

    gt_for_recon = torch.where(gt_448 != pixel_ignore, gt_448, pixel_pred_448)

    # Encode RGB segmap at 448x448 via DALL-E encoder -> argmax tokens at 56x56
    pal = semantic_palette.to(device=gt.device, dtype=torch.float32)       # (K, 3) in 0..255
    rgb_01 = (pal[gt_for_recon] / 255.0).permute(0, 3, 1, 2).contiguous() # (B, 3, 448, 448)
    z_logits = dalle_encoder(map_pixels(rgb_01))                          # (B, 8192, 56, 56)
    tokens = torch.argmax(z_logits, dim=1).long()                         # (B, 56, 56) in 0..8191

    # Upstream lines 217-226: max_pool2d(8, 8) over valid-pixel indicator == 0 iff all 64 pixels ignored
    valid_map = (gt_448 < num_classes).unsqueeze(1).float()
    valid_block = F.max_pool2d(valid_map, kernel_size=(8, 8), stride=(8, 8)).squeeze(1)
    tokens = tokens.masked_fill(valid_block == 0, token_ignore)
    return gt_448, tokens


@torch.no_grad()
def build_token_targets(
    gt_semantic_224: torch.Tensor,
    dalle_encoder: DalleEncoder,
    semantic_palette: torch.Tensor,
    pixel_pred_224: torch.Tensor | None = None,
    token_hw: tuple[int, int] = (56, 56),
    pixel_ignore: int = PIXEL_IGNORE_INDEX,
    token_ignore: int = TOKEN_IGNORE_INDEX,
    align_corners: bool = False,
) -> torch.Tensor:
    """Convenience wrapper returning `(B, 56, 56)` token targets."""
    _, tokens = prepare_targets_448_and_tokens(
        gt_semantic_224,
        dalle_encoder,
        semantic_palette,
        pixel_logits_448=pixel_pred_224,
        token_hw=token_hw,
        pixel_ignore=pixel_ignore,
        token_ignore=token_ignore,
        align_corners=align_corners,
    )
    return tokens


class GSSSegmentorTrainModule(nn.Module):
    """Trainable GSS-FF medical adaptation (`ResNetV1c` + `GenerativeSegHeadFF` + frozen DALL-E VQ-VAE)."""

    def __init__(
        self,
        backbone: NormalizedBackbone,
        head: GenerativeSegHeadFF,
        dalle_encoder: DalleEncoder,
        decoder_stage: GSSDecoderStage,
        token_loss_weight: float = 0.8,
        pixel_loss_weight: float = 0.2,
    ):
        super().__init__()
        if not head.include_pixel_branch:
            raise ValueError("GSSSegmentorTrainModule requires head with include_pixel_branch=True")
        self.backbone = backbone
        self.decode_head = head
        self.dalle_encoder = dalle_encoder.eval()
        self.decoder_stage = decoder_stage.eval()
        for p in self.dalle_encoder.parameters():
            p.requires_grad_(False)
        for p in self.decoder_stage.parameters():
            p.requires_grad_(False)
        self.token_loss_weight = float(token_loss_weight)
        self.pixel_loss_weight = float(pixel_loss_weight)

    def train(self, mode: bool = True):
        super().train(mode)
        self.dalle_encoder.eval()
        self.decoder_stage.eval()
        return self

    def forward_loss(self, image: torch.Tensor, gt_semantic_224: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute token CE + 448x448 auxiliary pixel CE matching upstream `GenerativeSegHeadFF.forward_train`."""
        f0, f1, f2, f3 = self.backbone(image)
        token_logits = self.decode_head.forward_logits(f0, f1, f2, f3)         # (B, 8192, 56, 56)
        pixel_logits = self.decode_head.forward_pixel_logits(f0, f1, f2, f3)   # (B, 2, 56, 56)

        th, tw = int(token_logits.shape[2]), int(token_logits.shape[3])
        h448, w448 = th * 8, tw * 8
        # Upstream line 197: `pixel_logits = F.interpolate(pixel_logits, size=(h * 8, w * 8), mode='bilinear')`
        pixel_logits_448 = F.interpolate(
            pixel_logits, size=(h448, w448), mode="bilinear", align_corners=self.decode_head.align_corners
        )

        gt_448, token_targets = prepare_targets_448_and_tokens(
            gt_semantic_224,
            self.dalle_encoder,
            self.decoder_stage.semantic_palette,
            pixel_logits_448=pixel_logits_448.detach(),
            token_hw=(th, tw),
            align_corners=self.decode_head.align_corners,
        )

        loss_token = cross_entropy_avg_non_ignore(
            token_logits, token_targets, ignore_index=TOKEN_IGNORE_INDEX, loss_weight=self.token_loss_weight
        )
        loss_pixel = cross_entropy_avg_non_ignore(
            pixel_logits_448, gt_448, ignore_index=PIXEL_IGNORE_INDEX, loss_weight=self.pixel_loss_weight
        )
        total = loss_token + loss_pixel
        with torch.no_grad():
            valid_tok = token_targets != TOKEN_IGNORE_INDEX
            pred_tok = token_logits.argmax(dim=1)
            tok_acc = (
                (pred_tok[valid_tok] == token_targets[valid_tok]).float().mean()
                if bool(valid_tok.any())
                else torch.tensor(1.0, device=image.device)
            )
        return {
            "loss": total,
            "loss_token": loss_token,
            "loss_pixel": loss_pixel,
            "token_acc": tok_acc,
        }

    @torch.no_grad()
    def predict_mask(self, image: torch.Tensor) -> torch.Tensor:
        """Inference chain matching `GSSAdapter` (`image -> f0..f3 -> int32 tokens -> score -> >0.5`)."""
        f0, f1, f2, f3 = self.backbone(image)
        tokens = self.decode_head(f0, f1, f2, f3)
        score = self.decoder_stage(tokens)
        return (score > 0.5).to(torch.uint8)

    def export_inference_checkpoint(self, extra_meta: dict | None = None) -> dict:
        """Export clean MMSeg-compatible `state_dict` (`backbone.*`, `decode_head.*`) for `GSSAdapter`."""
        sd = {}
        for k, v in self.backbone.backbone.state_dict().items():
            sd[f"backbone.{k}"] = v.detach().cpu()
        for k, v in self.decode_head.state_dict().items():
            sd[f"decode_head.{k}"] = v.detach().cpu()
        return {"state_dict": sd, "meta": extra_meta or {}}


def check_gradients_finite(model: nn.Module, where: str = "") -> None:
    """Raise RuntimeError if any trainable parameter has a non-finite gradient before `optimizer.step()`."""
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            if not bool(torch.isfinite(p.grad).all().item()):
                raise RuntimeError(f"{where}non-finite gradient in parameter {name!r}")


def build_gss_param_groups(model: nn.Module, base_lr: float = 1e-4, weight_decay: float = 1e-2) -> list[dict]:
    """Match upstream GSS `custom_keys` zero weight-decay rules:
    `pos_block`, `norm`, `relative_position_bias_table` get `decay_mult=0.0`.
    """
    decay, no_decay = [], []
    zero_wd_tokens = ("pos_block", "norm", "bn", "swin_ln", "relative_position_bias_table")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or any(tok in name for tok in zero_wd_tokens):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "lr": base_lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": base_lr, "weight_decay": 0.0},
    ]
