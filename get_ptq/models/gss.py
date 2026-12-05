"""GSS adapter: ResNetV1c-50 backbone -> GenerativeSegHeadFF -> DALL-E GatherDecoder (this work).

Documented explicitly as `GSS-FF medical adaptation (this work)` (ADAPTER_IMPLEMENTATION_HANDOFF.md §6).

Stage layouts:
1. Primary 3-stage layout (`stage_layout="three_stage"`, default):
   - `backbone`: `image (1, 3, 224, 224) float32` -> `f0 (1, 256, 56, 56)`, `f1 (1, 512, 28, 28)`,
     `f2 (1, 1024, 28, 28)`, `f3 (1, 2048, 28, 28)` float32 (folded ImageNet norm inside).
   - `head`: `(f0, f1, f2, f3) float32` -> `tokens (1, 1, 56, 56) int32` in `[0, 8191]`.
   - `decoder`: `tokens (1, 1, 56, 56) int32` -> `score (1, 1, 224, 224) float32`
     (DALL-E GatherDecoder with FP32 LUT exception + 448->palette->224 bilinear postprocess).

2. Explicit 2-stage fused fallback (`stage_layout="two_stage_fused_fallback"`), used ONLY if
   ModelOpt 0.48 rejects multi-input `.npz` calibration on `head` during Gate 5:
   - `conditioner`: `image (1, 3, 224, 224) float32` -> `tokens (1, 1, 56, 56) int32`.
   - `decoder`: `tokens (1, 1, 56, 56) int32` -> `score (1, 1, 224, 224) float32`.
   Uses its own 6-recipe table (`two_stage_gss_recipes()`); never silently zips 3-stage recipes onto 2 stages.
"""
from __future__ import annotations

import os
import subprocess
from collections import OrderedDict
from pathlib import Path

import torch

from .base import ModelAdapter, Stage, TensorSpec, file_identity, sha256_file, three_stage_recipes
from .gss_arch import (
    FusedGSSConditioner,
    GSSDecoderStage,
    build_backbone_from_cfg,
    build_head_from_cfg,
    load_dalle_model,
    load_gss_config,
)

STAGE_LAYOUTS = ("three_stage", "two_stage_fused_fallback")


def three_stage_gss_recipes() -> "OrderedDict[str, tuple]":
    """Position-compatible 3-stage recipes with honest GSS stage labels (never called VAE/ETN)."""
    return three_stage_recipes({
        "int8_enc":       "INT8 backbone only",
        "int8_etn":       "INT8 head only",
        "int8_dec":       "INT8 decoder only",
        "mix_vae8_etn16": "Mixed: INT8 backbone/dec + FP16 head",
        "mix_enc8_fp16":  "Mixed: INT8 backbone + FP16 head/dec",
    })


def two_stage_gss_recipes() -> "OrderedDict[str, tuple]":
    """Explicit 2-stage recipes for the fused backbone+head fallback (`conditioner`, `decoder`)."""
    return OrderedDict([
        ("fp32",          ("FP32 (TensorRT baseline)",             "fp32",      "fp32")),
        ("fp16",          ("FP16 all parts",                       "fp16",      "fp16")),
        ("int8_all",      ("INT8 all parts",                       "int8",      "int8")),
        ("int8_cond",     ("INT8 conditioner (backbone+head) only", "int8",     "fp32")),
        ("int8_dec",      ("INT8 decoder only",                    "fp32",      "int8")),
        ("mix_int8_fp16", ("Mixed: INT8 + FP16 fallback, all",     "int8_fp16", "int8_fp16")),
    ])


def _git_head(path: str | None) -> str | None:
    if not path or not os.path.isdir(path):
        return None
    try:
        r = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _extract_sub_state(state_dict: dict, prefix: str, drop_prefixes: tuple[str, ...] = ()) -> dict:
    out = {}
    for k, v in state_dict.items():
        if k.startswith(prefix):
            sub = k[len(prefix):]
            if any(sub.startswith(dp) for dp in drop_prefixes):
                continue
            out[sub] = v
    return out


class GSSAdapter(ModelAdapter):
    name = "gss"
    threshold_rule = ">0.5 (argmax over [bg, fg] at 224x224)"

    def __init__(
        self,
        code_root: str | None,
        dataset: str,
        vae_ckpt: str,
        ckpt: str | None = None,
        *,
        config_path: str | None = None,
        stage_layout: str = "three_stage",
        allow_untrained: bool = False,
        allow_pilot_ckpt: bool = False,
    ):
        """Build GSS-FF adapter.

        Parameters:
          code_root: optional upstream GSS checkout path (recorded for provenance if present; not required).
          dataset: dataset name (`bus`, `busi`, `glas`, `kvasir-instrument`).
          vae_ckpt: path to OpenAI DALL-E `decoder.pkl` (or directory containing `decoder.pkl`).
          ckpt: path to trained medical GSS checkpoint (`backbone.*` and `decode_head.*` / `head.*` weights).
          config_path: path to frozen YAML spec (defaults to `get_ptq/models/configs/gss_ff_r50_medical.yaml`).
          stage_layout: `"three_stage"` (default) or `"two_stage_fused_fallback"`.
          allow_untrained: ONLY True for explicit Gate 5 deployment-graph probes; False for real PTQ runs.
          allow_pilot_ckpt: ONLY True when deliberately testing a tiny-set overfit pilot checkpoint.
        """
        if stage_layout not in STAGE_LAYOUTS:
            raise ValueError(f"stage_layout must be one of {STAGE_LAYOUTS}, got {stage_layout!r}")
        self.dataset = dataset
        self.stage_layout = stage_layout
        self.allow_untrained = bool(allow_untrained)
        self.allow_pilot_ckpt = bool(allow_pilot_ckpt)

        default_cfg = Path(__file__).resolve().parent / "configs" / "gss_ff_r50_medical.yaml"
        self.config_path = str(Path(config_path).resolve()) if config_path else str(default_cfg)
        self.cfg = load_gss_config(self.config_path)

        decoder_pkl = (
            os.path.join(vae_ckpt, "decoder.pkl")
            if os.path.isdir(vae_ckpt)
            else vae_ckpt
        )
        if not decoder_pkl or not os.path.isfile(decoder_pkl):
            raise FileNotFoundError(
                f"DALL-E decoder.pkl not found at {decoder_pkl!r}. "
                "Pass --vae_ckpt /path/to/decoder.pkl (stage via hprc/stage_gss_assets.sh)."
            )

        if ckpt is None and code_root:
            candidate = os.path.join(code_root, "checkpoints", f"gss_{dataset}_best.pth")
            if os.path.isfile(candidate):
                ckpt = candidate

        if not ckpt and not allow_untrained:
            raise ValueError(
                "GSS requires a trained medical checkpoint (--ckpt /path/to/gss_<dataset>_best.pth). "
                "Train first with scripts/train_gss.py (allow_untrained=True is reserved for Gate 5 probes)."
            )

        backbone_stage = build_backbone_from_cfg(self.cfg).eval()
        head_stage = build_head_from_cfg(self.cfg, include_pixel_branch=False).eval()

        ckpt_meta = {}
        if ckpt:
            if not os.path.isfile(ckpt):
                raise FileNotFoundError(f"GSS checkpoint not found: {ckpt}")
            raw = _torch_load(ckpt)
            if not (isinstance(raw, dict) and isinstance(raw.get("meta"), dict)):
                raise ValueError(
                    f"GSS checkpoint {ckpt} has no 'meta' provenance block; only checkpoints written by "
                    "scripts/train_gss.py are accepted (no unverified legacy import).")
            ckpt_meta = dict(raw["meta"])
            required = ("dataset", "config_sha256", "dalle_decoder_sha256", "selection")
            absent = [k for k in required if not ckpt_meta.get(k)]
            if absent:
                raise ValueError(f"GSS checkpoint {ckpt} meta is missing required provenance field(s): {absent}")
            if ckpt_meta["dataset"] != dataset:
                raise ValueError(
                    f"GSS checkpoint dataset mismatch: checkpoint trained for {ckpt_meta['dataset']!r}, "
                    f"but adapter requested {dataset!r} ({ckpt})"
                )
            if ckpt_meta["selection"] == "overfit_pilot" and not self.allow_pilot_ckpt:
                raise ValueError(
                    f"GSS checkpoint {ckpt} was produced by an overfit pilot (selection='overfit_pilot') "
                    "and cannot be used for reported PTQ runs without allow_pilot_ckpt=True."
                )
            if ckpt_meta["config_sha256"] != sha256_file(self.config_path):
                raise ValueError(f"GSS checkpoint config hash mismatch: trained with {ckpt_meta['config_sha256'][:12]}, "
                                 f"active config {self.config_path} is {sha256_file(self.config_path)[:12]}")
            if ckpt_meta["dalle_decoder_sha256"] != sha256_file(decoder_pkl):
                raise ValueError("GSS checkpoint was trained against a different DALL-E decoder.pkl than the one "
                                 f"supplied ({decoder_pkl})")
            sd = raw.get("state_dict", raw.get("model", raw))
            bb_sd = _extract_sub_state(sd, "backbone.", drop_prefixes=("fc.",))
            if not bb_sd and "backbone" in raw and isinstance(raw["backbone"], dict):
                bb_sd = raw["backbone"]
            hd_sd = _extract_sub_state(
                sd,
                "decode_head." if any(k.startswith("decode_head.") for k in sd) else "head.",
                drop_prefixes=("convs_pixel.", "fusion_conv_pixel.", "conv_seg_pixel.", "loss_decode."),
            )
            if not hd_sd and "head" in raw and isinstance(raw["head"], dict):
                hd_sd = {
                    k: v for k, v in raw["head"].items()
                    if not k.startswith(("convs_pixel.", "fusion_conv_pixel.", "conv_seg_pixel."))
                }
            if not bb_sd or not hd_sd:
                raise ValueError(
                    f"GSS checkpoint {ckpt} missing expected 'backbone.*' or 'decode_head.*'/'head.*' keys"
                )
            backbone_stage.backbone.load_state_dict(bb_sd, strict=True)
            head_stage.load_state_dict(hd_sd, strict=True)

        dalle_dec = load_dalle_model(decoder_pkl, device="cpu", force_fp32=True)
        sem_palette = self.cfg["palette"]["semantic"]
        in_h, in_w = tuple(self.cfg["input"]["size"])
        align_corners = bool(self.cfg["head"].get("interpolate", {}).get("align_corners", False))
        decoder_stage = GSSDecoderStage(
            dalle_dec, semantic_palette=sem_palette, out_size=(in_h, in_w), align_corners=align_corners
        ).eval()

        for mod in (backbone_stage, head_stage, decoder_stage):
            for p in mod.parameters():
                p.requires_grad_(False)

        vocab = int(self.cfg["head"].get("vocab_size", 8192))
        s_img = TensorSpec("image", (1, 3, in_h, in_w), "float32")
        s_f0 = TensorSpec("f0", (1, *self.cfg["expected_shapes"]["f0"]), "float32")
        s_f1 = TensorSpec("f1", (1, *self.cfg["expected_shapes"]["f1"]), "float32")
        s_f2 = TensorSpec("f2", (1, *self.cfg["expected_shapes"]["f2"]), "float32")
        s_f3 = TensorSpec("f3", (1, *self.cfg["expected_shapes"]["f3"]), "float32")
        s_tok = TensorSpec("tokens", (1, *self.cfg["expected_shapes"]["tokens"]), "int32", valid_range=(0, vocab - 1))
        s_score = TensorSpec("score", (1, *self.cfg["expected_shapes"]["score"]), "float32")

        # Exact exported ONNX node/initializer names kept in FP32 by ModelOpt AutoCast / INT8
        dec_exceptions = ("/decoder/lut/Gather", "decoder.lut.weight")
        if stage_layout == "three_stage":
            self.parts = {"backbone": backbone_stage, "head": head_stage, "decoder": decoder_stage}
            self.stages = [
                Stage("backbone", backbone_stage, [s_img], [s_f0, s_f1, s_f2, s_f3]),
                Stage("head", head_stage, [s_f0, s_f1, s_f2, s_f3], [s_tok]),
                Stage("decoder", decoder_stage, [s_tok], [s_score], float_exceptions=dec_exceptions),
            ]
            self.recipes = three_stage_gss_recipes()
        else:
            cond = FusedGSSConditioner(backbone_stage, head_stage).eval()
            for p in cond.parameters():
                p.requires_grad_(False)
            self.parts = {"conditioner": cond, "decoder": decoder_stage}
            self.stages = [
                Stage("conditioner", cond, [s_img], [s_tok]),
                Stage("decoder", decoder_stage, [s_tok], [s_score], float_exceptions=dec_exceptions),
            ]
            self.recipes = two_stage_gss_recipes()

        lut_bytes = decoder_stage.decoder.lut.weight.detach().cpu().numpy().tobytes()
        import hashlib
        lut_sha = hashlib.sha256(lut_bytes).hexdigest()

        self.meta = {
            "adaptation": self.cfg.get("adaptation", "GSS-FF medical adaptation (this work)"),
            "stage_layout": stage_layout,
            "allow_untrained": self.allow_untrained,
            "code_root": os.path.abspath(code_root) if code_root and os.path.isdir(code_root) else code_root,
            "code_commit": _git_head(code_root),
            "config": {"path": self.config_path, "sha256": sha256_file(self.config_path)},
            "gss_ckpt": file_identity(ckpt),
            "gss_ckpt_meta": {
                k: ckpt_meta[k] for k in ("dataset", "epoch", "selection", "config_sha256", "dalle_decoder_sha256")
                if k in ckpt_meta
            },
            "dalle_decoder_ckpt": file_identity(decoder_pkl),
            "dalle_use_float16": False,
            "dalle_lut_fp32_sha256": lut_sha,
            "semantic_palette": sem_palette,
            "ignore_palette": self.cfg["palette"]["ignore"],
        }

    def binarize(self, score: torch.Tensor) -> torch.Tensor:
        # Strict `> 0.5` matches upstream `probs_224.argmax(dim=1)` where ties (`0.5 == 0.5`) go to class 0.
        return score > 0.5

    def diagnostics(self, pool: dict) -> dict:
        if "tokens" not in pool:
            return {}
        tok = pool["tokens"].detach().cpu()
        return {
            "tokens_min": int(tok.min()),
            "tokens_max": int(tok.max()),
            "tokens_unique": int(tok.unique().numel()),
        }

    def identity(self) -> dict:
        return {
            "model": self.name,
            "dataset": self.dataset,
            "threshold": self.threshold_rule,
            **self.meta,
        }
