"""SDSeg (Lin et al., MICCAI 2024) split into three TensorRT stages.

Code: https://github.com/lin-tianyu/Stable-Diffusion-Seg

SDSeg's own test code (SDSeg.log_dice, sampler "direct") predicts the mask in ONE step:

    c     = cond_stage_model(image)                       # trainable image encoder, (1, 4, 32, 32)
    eps   = unet(concat[noise, c], t = T - 1)             # EMA weights
    z0    = predict_start_from_noise(noise, T - 1, eps)
    x     = first_stage_model.decode(z0 / scale_factor)   # frozen SD kl-f8 VAE decoder, (1, 3, 256, 256)
    prob  = clamp((x + 1) / 2, 0, 1).mean(over RGB)       # mask = prob > 0.5

Stages here:
    condenc : image (1, 3, 256, 256) in [-1, 1]  ->  c (1, 4, 32, 32)
    unet    : c, noise (1, 4, 32, 32)            ->  z0 (1, 4, 32, 32)
    decoder : z0                                 ->  prob (1, 1, 256, 256)

The starting noise is an input of the unet stage, fixed per image (seeded), so every precision sees
the same noise. Everything else is SDSeg's computation unchanged.

Loading avoids SDSeg's pytorch-lightning stack (pinned to PL 1.4 / Python 3.8, which doesn't
install on current Colab): the three networks are built straight from SDSeg's ldm modules and the
weights are taken from the SDSeg checkpoint by key prefix.
"""
from __future__ import annotations

import os
import sys
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image

from .base import StageAdapter, file_info, torch_load


# ---------------------------------------------------------------------------- building blocks
def import_ldm(code_root: str):
    code_root = os.path.abspath(code_root)
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    from ldm.modules.diffusionmodules import model as ae
    from ldm.modules.diffusionmodules import openaimodel as om

    # SDSeg's AttentionBlock always goes through a custom autograd checkpoint function, which the
    # ONNX exporter can't trace. Calling _forward directly is the same computation.
    om.AttentionBlock.forward = lambda self, x: self._forward(x)
    return ae, om


def read_config(config_path: str) -> dict:
    """SDSeg yaml (configs/SDSeg/*.yaml, or logs/<run>/configs/*-project.yaml)."""
    with open(config_path) as f:
        return yaml.safe_load(f)["model"]["params"]


def linear_alphas_cumprod(p: dict) -> torch.Tensor:
    T = int(p.get("timesteps", 1000))
    betas = torch.linspace(float(p.get("linear_start", 1e-4)) ** 0.5, float(p.get("linear_end", 2e-2)) ** 0.5,
                           T, dtype=torch.float64) ** 2
    return torch.cumprod(1.0 - betas, dim=0)


class CondEncoder(nn.Module):
    """Same layout as ldm.modules.encoders.modules.AEEncoderEmbedder (keys: encoder.*, out.*)."""

    def __init__(self, ae, params: dict):
        super().__init__()
        p = {k: v for k, v in params.items() if k not in ("ckpt_path", "embed_dim")}
        self.encoder = ae.Encoder(**p)
        zc = 2 * p["z_channels"] if p.get("double_z", True) else p["z_channels"]
        self.out = nn.Conv2d(zc, params["embed_dim"], 1)

    def forward(self, x):
        return self.out(self.encoder(x))


class FirstStage(nn.Module):
    """SD kl-f8 AutoencoderKL weights (keys: encoder.*, decoder.*, quant_conv.*, post_quant_conv.*)."""

    def __init__(self, ae, params: dict):
        super().__init__()
        dd = dict(params["ddconfig"])
        self.encoder = ae.Encoder(**dd)
        self.decoder = ae.Decoder(**dd)
        self.quant_conv = nn.Conv2d(2 * dd["z_channels"], 2 * params["embed_dim"], 1)
        self.post_quant_conv = nn.Conv2d(params["embed_dim"], dd["z_channels"], 1)

    def encode_mean(self, x):
        mean, _ = torch.chunk(self.quant_conv(self.encoder(x)), 2, dim=1)
        return mean


def build_sdseg(code_root: str, config_path: str):
    """Untrained networks + schedule, laid out exactly like the SDSeg checkpoint."""
    ae, om = import_ldm(code_root)
    p = read_config(config_path)
    unet = om.UNetModel(**p["unet_config"]["params"])
    cond = CondEncoder(ae, p["cond_stage_config"]["params"])
    first = FirstStage(ae, p["first_stage_config"]["params"])
    return unet, cond, first, p


def sub_state(sd: dict, prefix: str) -> dict:
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


def load_sdseg_weights(unet, cond, first, ckpt_path: str, use_ema: bool = True) -> dict:
    ck = torch_load(ckpt_path)
    sd = ck.get("state_dict", ck)
    unet.load_state_dict(sub_state(sd, "model.diffusion_model."), strict=True)
    # scripts/train_sdseg.py writes best.ckpt with the EMA weights stored as the UNet weights
    # (unet_weights = "ema") so it is a third of the size; SDSeg's own checkpoints keep both.
    ema_used = ck.get("unet_weights") == "ema"
    if ema_used and not use_ema:
        raise ValueError(f"{ckpt_path} holds only the EMA UNet weights; raw weights were not saved")
    if use_ema and any(k.startswith("model_ema.") for k in sd):
        # LitEma stores "model_ema." + ("diffusion_model." + param name) with the dots removed
        new = {}
        for name, _ in unet.named_parameters():
            key = "model_ema." + ("diffusion_model." + name).replace(".", "")
            if key not in sd:
                raise KeyError(f"EMA weight missing for {name} ({key})")
            new[name] = sd[key]
        unet.load_state_dict(new, strict=False)
        ema_used = True
    cond.load_state_dict(sub_state(sd, "cond_stage_model."), strict=True)
    fs = {k: v for k, v in sub_state(sd, "first_stage_model.").items() if not k.startswith("loss.")}
    missing, _ = first.load_state_dict(fs, strict=False)
    if missing:
        raise KeyError(f"first-stage (VAE) weights missing from the SDSeg checkpoint: {missing[:5]}")
    if "scale_factor" not in sd:
        raise KeyError("scale_factor missing from the SDSeg checkpoint (scale_by_std run?)")
    return {"scale_factor": float(sd["scale_factor"]), "ema_used": ema_used,
            "global_step": ck.get("global_step"), "best_val_dice": ck.get("best_val_dice"),
            "selection": (ck.get("train_meta") or {}).get("selection")}


# ---------------------------------------------------------------------------- stages
class CondStage(nn.Module):
    def __init__(self, cond):
        super().__init__()
        self.cond = cond

    def forward(self, image):
        return self.cond(image)


class UNetStage(nn.Module):
    """One-step reverse process: z0 = predict_start_from_noise(noise, T-1, unet([noise, c], T-1))."""

    def __init__(self, unet, alphas_cumprod: torch.Tensor):
        super().__init__()
        self.unet = unet
        T = len(alphas_cumprod)
        a = alphas_cumprod[T - 1]
        self.register_buffer("t", torch.tensor([float(T - 1)]))
        self.c0 = float(torch.sqrt(1.0 / a))         # sqrt_recip_alphas_cumprod[T-1]
        self.c1 = float(torch.sqrt(1.0 / a - 1.0))   # sqrt_recipm1_alphas_cumprod[T-1]

    def forward(self, cond, noise):
        eps = self.unet(torch.cat([noise, cond], dim=1), self.t)
        return self.c0 * noise - self.c1 * eps


class DecoderStage(nn.Module):
    def __init__(self, first: FirstStage, scale_factor: float):
        super().__init__()
        self.decoder, self.post_quant_conv, self.scale = first.decoder, first.post_quant_conv, float(scale_factor)

    def forward(self, z0):
        x = self.decoder(self.post_quant_conv(z0 / self.scale))
        return torch.clamp((x + 1.0) / 2.0, 0.0, 1.0).mean(dim=1, keepdim=True)


# ---------------------------------------------------------------------------- adapter
class SDSegAdapter(StageAdapter):
    model = "sdseg"
    stages = ("condenc", "unet", "decoder")
    stage_labels = {"condenc": "cond. encoder", "unet": "UNet", "decoder": "decoder"}
    native_size = 256

    def __init__(self, code_root: str, config_path: str, ckpt: str, use_ema: bool = True):
        self.code_root, self.config_path, self.ckpt, self.use_ema = code_root, config_path, ckpt, use_ema
        self._meta = {}
        p = read_config(config_path)
        self.latent_ch = int(p["unet_config"]["params"]["out_channels"])
        self.latent = int(p["unet_config"]["params"]["image_size"])

    def load(self):
        unet, cond, first, p = build_sdseg(self.code_root, self.config_path)
        self._meta = load_sdseg_weights(unet, cond, first, self.ckpt, self.use_ema)
        parts = {"condenc": CondStage(cond), "unet": UNetStage(unet, linear_alphas_cumprod(p)),
                 "decoder": DecoderStage(first, self._meta["scale_factor"])}
        for m in parts.values():
            m.eval().requires_grad_(False)
        return parts

    def input_spec(self, stage):
        S, L, C = self.native_size, self.latent, self.latent_ch
        return {"condenc": OrderedDict(image=(1, 3, S, S)),
                "unet": OrderedDict(cond=(1, C, L, L), noise=(1, C, L, L)),
                "decoder": OrderedDict(z0=(1, C, L, L))}[stage]

    def preprocess(self, data_dir, name):
        # SDSeg's dataloaders: PIL bicubic resize to 256, then [0, 255] -> [-1, 1]
        img = Image.open(os.path.join(data_dir, "images", name + ".png")).convert("RGB")
        img = img.resize((self.native_size, self.native_size), resample=Image.BICUBIC)
        x = np.asarray(img, np.float32) / 255.0 * 2.0 - 1.0
        return x.transpose(2, 0, 1)[None].copy()

    def extras(self, index, seed):
        g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(index))
        return {"noise": torch.randn(1, self.latent_ch, self.latent, self.latent, generator=g).numpy()}

    def infer(self, run, image, extras):
        c = run("condenc", image=image)
        z0 = run("unet", cond=c, noise=extras["noise"])
        return run("decoder", z0=z0)

    def describe(self):
        return {"sampler": "direct (single step, t=T-1)", "steps": 1, "ensemble": 1,
                "ema": self._meta.get("ema_used"), "scale_factor": self._meta.get("scale_factor"),
                "ckpt_step": self._meta.get("global_step"), "ckpt_val_dice": self._meta.get("best_val_dice"),
                "ckpt_selection": self._meta.get("selection"),
                "ckpt": file_info(self.ckpt), "config": file_info(self.config_path),
                "noise": "fixed per image (seeded)"}
