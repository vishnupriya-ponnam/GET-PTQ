"""MedSegDiff-V2 (Wu et al., AAAI 2024) split into two TensorRT stages.

Code: https://github.com/SuperMedIntel/MedSegDiff (version 'new' = V2, the repo default)

The V2 network (UNetModel_newpreview) takes x = concat[image (3 ch, [0, 1]), noisy mask (1 ch)]
and a timestep. Inside every call it first runs an anchor ("highway") network on the image only:

    anch, cal = hwm(image)                         # depends on the image only, not on x_t or t
    h = input_block_0(x, emb) + concat[anch0, anch0, anch1]
    ... rest of the UNet ...  -> out (2 ch: eps, variance); eps = out[:, :1]

Because the anchor depends only on the image, it is computed ONCE per image and passed to every
denoising step. That gives two stages with identical results to calling the full network each step:

    highway  : image (1, 3, 256, 256)                         -> anchor (1, 128, 256, 256)
    denoiser : x (1, 4, 256, 256), t (1,), anchor            -> eps (1, 1, 256, 256)

(In V2 inference the anchor network is called with hs=None, so its FFT-based FF-Parser blocks are
never used; the exported graphs contain no FFT.)

Sampling. The paper samples 1000 DDPM steps and fuses an ensemble of 5 masks with STAPLE, which is
5,000 UNet calls per image: far too slow for 9 precision configurations x 4 datasets on a T4. We use
deterministic DDIM (eta = 0) on the trained 1000-step schedule with `steps` evenly spaced timesteps
(guided-diffusion's "ddimN" spacing), clip x0 to [-1, 1] as the repo does, one sample per image
with fixed seeded noise, and threshold the final x0 at 0.5. The same sampler is used for the
PyTorch reference and every TensorRT configuration, so quantization is the only thing that changes.
"""
from __future__ import annotations

import json
import os
import sys
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .base import StageAdapter, file_info, torch_load

# Training/sampling settings from MedSegDiff's README (ISIC / custom datasets, 256 x 256)
README_HPARAMS = dict(image_size=256, num_channels=128, class_cond=False, num_res_blocks=2, num_heads=1,
                      learn_sigma=True, use_scale_shift_norm=False, attention_resolutions="16",
                      diffusion_steps=1000, noise_schedule="linear", rescale_learned_sigmas=False,
                      rescale_timesteps=False, in_ch=4, version="new")


def import_guided_diffusion(code_root: str):
    code_root = os.path.abspath(code_root)
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    from guided_diffusion import nn as gnn
    from guided_diffusion import unet as gunet
    from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults

    # AttentionBlock always goes through a custom autograd checkpoint function, which the ONNX
    # exporter can't trace. Calling _forward directly is the same computation.
    gunet.AttentionBlock.forward = lambda self, x: self._forward(x)
    return gnn, create_model_and_diffusion, model_and_diffusion_defaults


def build_medsegdiff(code_root: str, hparams: dict | None = None):
    gnn, create, defaults = import_guided_diffusion(code_root)
    args = defaults()
    args.update(README_HPARAMS)
    args.update(hparams or {})
    args = {k: args[k] for k in defaults().keys()}
    model, diffusion = create(**args)
    return model, diffusion, gnn, args


def load_medsegdiff_weights(model, ckpt_path: str):
    sd = torch_load(ckpt_path)
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)


class HighwayStage(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.hwm = model.hwm

    def forward(self, image):
        anch, _cal = self.hwm(image, hs=None)
        return torch.cat((anch[0], anch[0], anch[1]), dim=1)


class DenoiserStage(nn.Module):
    """UNetModel_newpreview.forward with the anchor passed in instead of recomputed."""

    def __init__(self, model, gnn):
        super().__init__()
        self.m = model
        self._emb = gnn.timestep_embedding

    def forward(self, x, t, anchor):
        m = self.m
        emb = m.time_embed(self._emb(t, m.model_channels))
        hs = []
        h = x
        for ind, module in enumerate(m.input_blocks):
            h = module(h, emb)
            if ind == 0:
                h = h + anchor
            hs.append(h)
        h = m.middle_block(h, emb)
        for module in m.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, emb)
        return m.out(h)[:, :1]  # eps (channel 1 is the learned variance, unused by DDIM)


def ddim_timesteps(T: int, steps: int) -> list[int]:
    """guided-diffusion space_timesteps(T, 'ddim<steps>'): stride T // steps starting at 0."""
    if steps >= T:
        return list(range(T))
    stride = T // steps
    return list(range(0, T, stride))[:steps]


class MedSegDiffV2Adapter(StageAdapter):
    model = "medsegdiff_v2"
    stages = ("highway", "denoiser")
    stage_labels = {"highway": "anchor network", "denoiser": "denoising UNet"}
    native_size = 256
    # timing_protocol v1 like the other models (median of 100 runs, 20 warm-up), even though one
    # end-to-end call is `steps` UNet calls: about 2 min per configuration on a T4

    def __init__(self, code_root: str, ckpt: str, steps: int = 25, hparams: dict | None = None):
        self.code_root, self.ckpt, self.steps, self.hparams = code_root, ckpt, int(steps), dict(hparams or {})
        self.native_size = int(self.hparams.get("image_size", README_HPARAMS["image_size"]))
        self._args = None
        self.ts = None
        self.acp = None

    def load(self):
        model, diffusion, gnn, self._args = build_medsegdiff(self.code_root, self.hparams)
        load_medsegdiff_weights(model, self.ckpt)
        model.eval().requires_grad_(False)
        self.acp = torch.tensor(diffusion.alphas_cumprod, dtype=torch.float64)
        self.ts = ddim_timesteps(len(self.acp), self.steps)
        parts = {"highway": HighwayStage(model).eval(), "denoiser": DenoiserStage(model, gnn).eval()}
        with torch.no_grad():
            ch = parts["highway"](torch.zeros(1, 3, self.native_size, self.native_size)).shape[1]
        self.anchor_ch = int(ch)
        return parts

    def input_spec(self, stage):
        S = self.native_size
        if stage == "highway":
            return OrderedDict(image=(1, 3, S, S))
        return OrderedDict(x=(1, 4, S, S), t=(1,), anchor=(1, self.anchor_ch, S, S))

    def preprocess(self, data_dir, name):
        # MedSegDiff's CustomDataset: PIL RGB -> Resize((256, 256)) (bilinear) -> ToTensor ([0, 1])
        import torchvision.transforms as T
        img = Image.open(os.path.join(data_dir, "images", name + ".png")).convert("RGB")
        x = T.ToTensor()(T.Resize((self.native_size, self.native_size))(img))
        return x[None].numpy().astype(np.float32)

    def extras(self, index, seed):
        g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(index))
        return {"noise": torch.randn(1, 1, self.native_size, self.native_size, generator=g).numpy()}

    def calib_keep(self, stage, call_index, image_index):
        # the denoiser runs `steps` times per image: keep one step per image, cycling through the
        # timesteps, so 64 calibration images cover the whole trajectory
        return stage != "denoiser" or call_index == (image_index * 7) % len(self.ts)

    def infer(self, run, image, extras):
        acp = self.acp
        anchor = run("highway", image=image)
        x = extras["noise"]
        x0 = x
        for i in reversed(range(len(self.ts))):
            t = self.ts[i]
            a_t = float(acp[t])
            a_prev = float(acp[self.ts[i - 1]]) if i > 0 else 1.0
            tt = torch.full((1,), float(t), device=x.device)
            eps = run("denoiser", x=torch.cat([image, x], dim=1), t=tt, anchor=anchor)
            x0 = ((x - (1 - a_t) ** 0.5 * eps) / a_t ** 0.5).clamp(-1, 1)
            eps = (x - a_t ** 0.5 * x0) / (1 - a_t) ** 0.5   # re-derived from the clipped x0, as in the repo
            x = a_prev ** 0.5 * x0 + (1 - a_prev) ** 0.5 * eps
        return x0.clamp(0, 1)

    def describe(self):
        # written by scripts/train_medsegdiff.py next to best_ema.pt
        done = os.path.join(os.path.dirname(os.path.abspath(self.ckpt)), "done.json")
        sel = json.load(open(done)) if os.path.isfile(done) else {}
        return {"sampler": "DDIM eta=0", "steps": self.steps, "ensemble": 1,
                "ckpt_step": sel.get("best_step"), "ckpt_val_dice": sel.get("best_val_dice"),
                "ckpt_selection": sel.get("selection"),
                "hparams": self._args, "ckpt": file_info(self.ckpt),
                "noise": "fixed per image (seeded)", "anchor": "computed once per image"}
