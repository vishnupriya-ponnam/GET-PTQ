"""SD-VAE pieces shared by GET and GMS (same VAE file, same layout; differences are explicit flags)."""
from __future__ import annotations

import torch
import torch.nn as nn


class SDVAE(nn.Module):
    """Same layout as AutoencoderKL, minus the pytorch-lightning dependency."""

    def __init__(self, dm, ddconfig: dict, embed_dim: int):
        super().__init__()
        self.encoder = dm.Encoder(**ddconfig)
        self.decoder = dm.Decoder(**ddconfig)
        self.quant_conv = nn.Conv2d(2 * ddconfig["z_channels"], 2 * embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)


class EncoderPart(nn.Module):
    """image in [-1, 1], (1, 3, 224, 224)  ->  scaled latent mean, (1, 4, 28, 28)."""

    def __init__(self, vae: SDVAE, scale: float):
        super().__init__()
        self.encoder, self.quant_conv, self.scale = vae.encoder, vae.quant_conv, float(scale)

    def forward(self, img):
        moments = self.quant_conv(self.encoder(img))
        mean, _logvar = torch.chunk(moments, 2, dim=1)
        return mean * self.scale


class DecoderPart(nn.Module):
    """predicted mask latent (1, 4, 28, 28)  ->  mask score in [0, 1], (1, 1, 224, 224).

    clamp_latent=True  : GET  (clamp(-10, 10) on the rescaled latent, then clamp(-1, 1) before (x+1)/2)
    clamp_latent=False : GMS  (no latent clamp; clamp((mean+1)/2, 0, 1), the order used in GMS valid.py)
    """

    def __init__(self, vae: SDVAE, scale: float, clamp_latent: bool = True):
        super().__init__()
        self.decoder, self.post_quant_conv, self.scale = vae.decoder, vae.post_quant_conv, float(scale)
        self.clamp_latent = bool(clamp_latent)

    def forward(self, mu_pred):
        z = mu_pred / self.scale
        if self.clamp_latent:
            z = z.clamp(-10, 10)
            seg = self.decoder(self.post_quant_conv(z)).mean(1, keepdim=True).clamp(-1, 1)
            return ((seg + 1) * 0.5).clamp(0, 1)
        seg = self.decoder(self.post_quant_conv(z)).mean(1, keepdim=True)
        return ((seg + 1.0) / 2.0).clamp(0.0, 1.0)


def load_vae_state(vae: SDVAE, state: dict, strict_all_keys: bool) -> int:
    """Load VAE weights strictly. Returns how many checkpoint keys were not part of the VAE.

    strict_all_keys=True also fails if the checkpoint has keys outside the four VAE modules
    (GMS loads the whole checkpoint with strict=True, so extra keys would have failed there).
    """
    keep = ("encoder.", "decoder.", "quant_conv.", "post_quant_conv.")
    kept = {k: v for k, v in state.items() if k.startswith(keep)}
    dropped = len(state) - len(kept)
    if strict_all_keys and dropped:
        raise RuntimeError(f"VAE checkpoint has {dropped} unexpected keys outside {keep}")
    vae.load_state_dict(kept, strict=True)  # fails loudly if the VAE file is wrong
    return dropped
