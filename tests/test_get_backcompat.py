"""GET compatibility: old imports still work and the shared decoder keeps GET's exact numerics."""
import torch

from get_ptq.models import INPUT_SHAPES, PART_NAMES, load_get  # noqa: F401  (existing callers import these)
from get_ptq.models.get import DecoderPart as GETDecoder
from get_ptq.models.sdvae import DecoderPart as SharedDecoder


class FakeVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.post_quant_conv = torch.nn.Conv2d(4, 4, 1)
        self.decoder = torch.nn.Sequential(torch.nn.Conv2d(4, 3, 3, padding=1), torch.nn.Upsample(scale_factor=8))


def test_compat_exports():
    assert PART_NAMES == ("encoder", "etn", "decoder")
    assert INPUT_SHAPES["encoder"] == (1, 3, 224, 224)


def test_get_decoder_matches_original_formula():
    vae, scale = FakeVAE(), 0.18215
    x = torch.randn(1, 4, 28, 28) * 8           # large enough that the latent clamp is active
    z = (x / scale).clamp(-10, 10)               # original models.py DecoderPart.forward, verbatim
    seg = vae.decoder(vae.post_quant_conv(z)).mean(1, keepdim=True).clamp(-1, 1)
    want = ((seg + 1) * 0.5).clamp(0, 1)
    assert torch.equal(GETDecoder(vae, scale)(x), want)


def test_gms_decoder_has_no_latent_clamp_and_native_order():
    vae, scale = FakeVAE(), 0.18215
    x = torch.randn(1, 4, 28, 28) * 8
    seg = vae.decoder(vae.post_quant_conv(x / scale)).mean(1, keepdim=True)
    want = torch.clamp((seg + 1.0) / 2.0, 0.0, 1.0)
    got = SharedDecoder(vae, scale, clamp_latent=False)(x)
    assert torch.equal(got, want)
    assert not torch.equal(got, SharedDecoder(vae, scale, clamp_latent=True)(x))   # the clamp really matters here
