"""GMS adapter: SD-VAE encoder -> ResAttnUNet_DS mapper -> SD-VAE decoder (Huo et al., AAAI 2025).

Native behaviour reproduced (GMS valid.py):
    latent  = scale * VAE.encode(img).mean              (img in [-1, 1])
    out     = ResAttnUNet_DS(latent)['out']
    score   = clamp((mean_rgb(VAE.decode(out / scale)) + 1) / 2, 0, 1)    (no latent clamp)
    mask    = score > 0.5                                (native saved masks use > 0.5)

GMS source files are loaded by file path under unique module names (gms_src.*), so GMS's
top-level `networks` / `utils` / `data` packages never collide with GET's. Use one model per
process. The Lightning wrapper is not needed: the VAE is rebuilt as a plain module.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess

import torch
import torch.nn as nn
import yaml

from .base import ModelAdapter, Stage, TensorSpec, file_identity, three_stage_recipes
from .sdvae import SDVAE, DecoderPart, EncoderPart, load_vae_state


def _load_module(unique_name: str, path: str):
    spec = importlib.util.spec_from_file_location(unique_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MapperPart(nn.Module):
    """image latent (1, 4, 28, 28)  ->  mask latent (1, 4, 28, 28)  (ResAttnUNet_DS output 'out' only)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, mu):
        return self.net(mu)["out"]


def _git_head(path: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class GMSAdapter(ModelAdapter):
    name = "gms"
    threshold_rule = ">0.5"

    def __init__(self, code_root: str, dataset: str, vae_ckpt: str, ckpt: str | None = None):
        code_root = os.path.abspath(code_root)
        self.dataset = dataset
        cfg_path = os.path.join(code_root, "configs", f"{dataset}_valid.yaml")
        cfg = yaml.safe_load(open(cfg_path))
        ckpt = ckpt or os.path.join(code_root, cfg["model_weight"])
        vae_cfg_path = os.path.join(code_root, "configs", "v2-inference-v-first-stage-VAE.yaml")
        vae_cfg = yaml.safe_load(open(vae_cfg_path))["first_stage_config"]

        vae_mod = _load_module("gms_src.vae_model", os.path.join(code_root, "networks", "models", "model.py"))
        vae_mod.XFORMERS_IS_AVAILBLE = False  # xformers attention cannot be exported to ONNX
        map_mod = _load_module("gms_src.latent_mapping_model",
                               os.path.join(code_root, "networks", "latent_mapping_model.py"))

        net = map_mod.ResAttnUNet_DS(in_channel=cfg["in_channel"], out_channels=cfg["out_channels"],
                                     num_res_blocks=cfg["num_res_blocks"], ch=cfg["ch"],
                                     ch_mult=tuple(cfg["ch_mult"]))
        state = _torch_load(ckpt)
        net.load_state_dict(state["model"], strict=True)

        vae = SDVAE(vae_mod, dict(vae_cfg["params"]["ddconfig"]), vae_cfg["params"]["embed_dim"])
        sd = _torch_load(vae_ckpt)
        sd = sd.get("state_dict", sd)
        load_vae_state(vae, sd, strict_all_keys=True)  # GMS valid.py loads the whole file with strict=True
        scale = float(vae_cfg["scale_factor"])

        parts = {
            "encoder": EncoderPart(vae, scale).eval(),
            "mapper": MapperPart(net).eval(),
            "decoder": DecoderPart(vae, scale, clamp_latent=False).eval(),
        }
        for p in parts.values():
            p.requires_grad_(False)
        self.parts = parts
        f32 = "float32"
        s_img = TensorSpec("image", (1, 3, 224, 224), f32)
        s_mu = TensorSpec("mu", (1, 4, 28, 28), f32)
        s_out = TensorSpec("mu_pred", (1, 4, 28, 28), f32)
        s_score = TensorSpec("score", (1, 1, 224, 224), f32)
        self.stages = [
            Stage("encoder", parts["encoder"], [s_img], [s_mu]),
            Stage("mapper", parts["mapper"], [s_mu], [s_out]),
            Stage("decoder", parts["decoder"], [s_out], [s_score]),
        ]
        self.recipes = three_stage_recipes({"int8_etn": "INT8 mapper only",
                                            "mix_vae8_etn16": "Mixed: INT8 VAE + FP16 mapper",
                                            "mix_enc8_fp16": "Mixed: INT8 encoder + FP16 mapper/dec"})
        self.meta = {"code_root": code_root, "code_commit": _git_head(code_root),
                     "config": file_identity(cfg_path), "vae_config": file_identity(vae_cfg_path),
                     "mapper_ckpt": file_identity(ckpt), "vae_ckpt": file_identity(vae_ckpt), "scale": scale}

    @property
    def stage_labels(self):
        return {"encoder": "encoder", "mapper": "mapper", "decoder": "decoder"}

    def binarize(self, score):
        return score > 0.5

    def identity(self):
        return {"model": self.name, "dataset": self.dataset, "threshold": self.threshold_rule,
                "decoder_latent_clamp": None, **self.meta}
