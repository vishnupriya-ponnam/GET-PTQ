"""Load GET (ETN + frozen SD-VAE) and split it into three exportable parts.

GET inference (see GET's valid.py):
    mu   = scale * VAE.encode(img).mean          # encoder part
    out  = ETN(mu)['out']                          # ETN part
    prob = decode(out)                             # decoder part
where decode() = clamp(out/scale) -> VAE decoder -> mean over RGB -> [0, 1].

Each part becomes its own ONNX file and TensorRT engine, so every part can run
at its own precision (FP32, FP16 or INT8). That is what makes the mixed-precision
experiments possible.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import yaml

from .base import ModelAdapter, Stage, TensorSpec, file_identity, three_stage_recipes
from .sdvae import SDVAE, DecoderPart as _SDDecoder, EncoderPart, load_vae_state


def _import_get(get_root: str):
    """Put GET's repo on the path and return its modules."""
    get_root = os.path.abspath(get_root)
    if get_root not in sys.path:
        sys.path.insert(0, get_root)
    import networks.vae_setup.diffusion_model as dm

    # xformers attention cannot be exported to ONNX; force the plain attention block
    # (numerically the same computation).
    dm.XFORMERS_IS_AVAILBLE = False
    from networks.embedding_translation import MainPipeline

    return dm, MainPipeline


class ETNPart(nn.Module):
    """image latent (1, 4, 28, 28)  ->  predicted mask latent (1, 4, 28, 28)."""

    def __init__(self, etn: nn.Module):
        super().__init__()
        self.etn = etn

    def forward(self, mu):
        return self.etn(mu)["out"]


class DecoderPart(_SDDecoder):
    """GET decoder: latent clamp enabled (see sdvae.DecoderPart)."""

    def __init__(self, vae: SDVAE, scale: float):
        super().__init__(vae, scale, clamp_latent=True)


# --- GET-compatible exports (existing callers import these) -------------------------------------
PART_NAMES = ("encoder", "etn", "decoder")
INPUT_SHAPES = {"encoder": (1, 3, 224, 224), "etn": (1, 4, 28, 28), "decoder": (1, 4, 28, 28)}


def _load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch
        return torch.load(path, map_location="cpu")


def load_get(get_root: str, dataset: str, vae_ckpt: str, etn_ckpt: str | None = None):
    """Build the three GET parts on CPU, in eval mode, with trained weights loaded.

    dataset: one of bus, busi, glas, ham10000, kvasir-instrument (selects GET's
    configs/<dataset>_valid.yaml and Results/valid_<dataset>/best_model.pth).
    """
    parts, _meta = _load_get_with_meta(get_root, dataset, vae_ckpt, etn_ckpt)
    return parts


def _load_get_with_meta(get_root, dataset, vae_ckpt, etn_ckpt=None):
    dm, MainPipeline = _import_get(get_root)
    cfg_path = os.path.join(get_root, "configs", f"{dataset}_valid.yaml")
    cfg = yaml.safe_load(open(cfg_path))
    etn_ckpt = etn_ckpt or os.path.join(get_root, cfg["model_weight"])

    etn = MainPipeline(in_channel=cfg["in_channel"], out_channels=cfg["out_channels"],
                       ch=cfg["ch"], ch_mult=tuple(cfg["ch_mult"]))
    etn.load_state_dict(_load(etn_ckpt)["model"])

    vae_cfg = yaml.safe_load(open(os.path.join(get_root, cfg["vae_config_path"])))["first_stage_config"]
    vae = SDVAE(dm, dict(vae_cfg["params"]["ddconfig"]), vae_cfg["params"]["embed_dim"])
    state = _load(vae_ckpt)
    state = state.get("state_dict", state)
    load_vae_state(vae, state, strict_all_keys=False)
    scale = float(vae_cfg["scale_factor"])

    parts = {
        "encoder": EncoderPart(vae, scale).eval(),
        "etn": ETNPart(etn).eval(),
        "decoder": DecoderPart(vae, scale).eval(),
    }
    for p in parts.values():
        p.requires_grad_(False)
    meta = {"config": file_identity(cfg_path), "etn_ckpt": file_identity(etn_ckpt),
            "vae_ckpt": file_identity(vae_ckpt), "scale": scale}
    return parts, meta


class GETAdapter(ModelAdapter):
    """GET: SD-VAE encoder -> ETN -> SD-VAE decoder. Binarization: score >= 0.5 (GET's valid.py)."""

    name = "get"
    threshold_rule = ">=0.5"

    def __init__(self, code_root: str, dataset: str, vae_ckpt: str, ckpt: str | None = None):
        parts, self.meta = _load_get_with_meta(code_root, dataset, vae_ckpt, ckpt)
        self.parts = parts
        self.dataset = dataset
        f32 = "float32"
        specs = {
            "image": TensorSpec("image", INPUT_SHAPES["encoder"], f32),
            "mu": TensorSpec("mu", INPUT_SHAPES["etn"], f32),
            "mu_pred": TensorSpec("mu_pred", INPUT_SHAPES["decoder"], f32),
            "score": TensorSpec("score", (1, 1, 224, 224), f32),
        }
        self.stages = [
            Stage("encoder", parts["encoder"], [specs["image"]], [specs["mu"]]),
            Stage("etn", parts["etn"], [specs["mu"]], [specs["mu_pred"]]),
            Stage("decoder", parts["decoder"], [specs["mu_pred"]], [specs["score"]]),
        ]
        self.recipes = three_stage_recipes()

    def binarize(self, score):
        return score >= 0.5

    def identity(self):
        return {"model": self.name, "dataset": self.dataset, "threshold": self.threshold_rule,
                "decoder_latent_clamp": [-10, 10], **self.meta}
