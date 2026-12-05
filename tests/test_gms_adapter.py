"""GMS adapter on CPU with random VAE weights: loading, shapes, isolation, and parity with GMS's own
Lightning AutoencoderKL when pytorch-lightning is installed. Skipped if the GMS checkout is absent."""
import importlib
import importlib.util
import os
import sys

import pytest
import torch

GMS = os.environ.get("GMS_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "GMS"))
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(GMS, "networks")), reason="GMS checkout not found")


@pytest.fixture(scope="module")
def fake_vae_ckpt(tmp_path_factory):
    from get_ptq.models.gms import _load_module
    from get_ptq.models.sdvae import SDVAE
    import yaml
    mod = _load_module("gms_src.vae_model_test", os.path.join(GMS, "networks", "models", "model.py"))
    mod.XFORMERS_IS_AVAILBLE = False
    cfg = yaml.safe_load(open(os.path.join(GMS, "configs", "v2-inference-v-first-stage-VAE.yaml")))["first_stage_config"]
    torch.manual_seed(0)
    vae = SDVAE(mod, dict(cfg["params"]["ddconfig"]), cfg["params"]["embed_dim"])
    p = tmp_path_factory.mktemp("vae") / "vae.ckpt"
    torch.save({"state_dict": vae.state_dict()}, p)
    return str(p)


@pytest.fixture(scope="module")
def adapter(fake_vae_ckpt):
    from get_ptq.models import build_adapter
    return build_adapter("gms", GMS, "busi", fake_vae_ckpt)


def test_stage_contract_and_threshold(adapter):
    assert adapter.stage_names == ["encoder", "mapper", "decoder"]
    assert adapter.threshold_rule == ">0.5"
    s = torch.tensor([0.5, 0.5001, 0.4999])
    assert adapter.binarize(s).tolist() == [False, True, False]         # GMS: strictly > 0.5
    assert adapter.recipes["int8_etn"][0] == "INT8 mapper only"
    assert all(not p.requires_grad for st in adapter.stages for p in st.module.parameters())
    assert all(not st.module.training for st in adapter.stages)


def test_forward_shapes(adapter):
    from get_ptq.models.base import run_stage_chain
    pool = run_stage_chain(adapter.stages, {"image": torch.randn(1, 3, 224, 224).clamp(-1, 1)})
    for st in adapter.stages:
        for spec in st.outputs:
            spec.check(pool[spec.name], where=f"{st.name}/")
    assert 0.0 <= float(pool["score"].min()) and float(pool["score"].max()) <= 1.0


def test_mapper_onnx_export_uses_named_tensors(adapter, tmp_path):
    onnx = pytest.importorskip("onnx")
    from get_ptq.quantize import export_stage_onnx
    st = adapter.stages[1]
    p = export_stage_onnx(st, str(tmp_path / "mapper.onnx"))
    m = onnx.load(p)
    assert [i.name for i in m.graph.input] == ["mu"] and [o.name for o in m.graph.output] == ["mu_pred"]


def test_matches_native_gms_lightning_vae(adapter, fake_vae_ckpt):
    pytest.importorskip("pytorch_lightning")
    from omegaconf import OmegaConf
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in ("networks", "utils", "data")}
    sys.path.insert(0, GMS)
    try:
        from networks.models.autoencoder import AutoencoderKL
        cfg = OmegaConf.load(os.path.join(GMS, "configs", "v2-inference-v-first-stage-VAE.yaml"))
        native = AutoencoderKL(**cfg.first_stage_config.get("params", dict()))
        native.load_state_dict(torch.load(fake_vae_ckpt)["state_dict"], strict=True)
        native.eval()
        scale = cfg.first_stage_config.scale_factor
        x = torch.randn(1, 3, 224, 224).clamp(-1, 1)
        with torch.no_grad():
            lat_native = scale * native.encode(x).mu_and_sigma()[0]
            lat_ours = adapter.stages[0](x)[0]
            assert torch.allclose(lat_ours, lat_native, atol=1e-4, rtol=1e-4), (lat_ours - lat_native).abs().max()
            out = torch.randn(1, 4, 28, 28)
            sc_native = torch.clamp((native.decode(1.0 / scale * out).mean(1, keepdim=True) + 1.0) / 2.0, 0.0, 1.0)
            sc_ours = adapter.stages[2](out)[0]
            assert torch.allclose(sc_ours, sc_native, atol=1e-4, rtol=1e-4), (sc_ours - sc_native).abs().max()
    finally:
        sys.path.remove(GMS)
        for k in [k for k in sys.modules if k.split(".")[0] in ("networks", "utils", "data")]:
            sys.modules.pop(k)
        sys.modules.update(saved)


def test_mapper_matches_native_class(adapter):
    """Our file-path import of ResAttnUNet_DS is the same network as GMS's package import."""
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in ("networks",)}
    sys.path.insert(0, GMS)
    try:
        from networks.latent_mapping_model import ResAttnUNet_DS
        import yaml
        cfg = yaml.safe_load(open(os.path.join(GMS, "configs", "busi_valid.yaml")))
        native = ResAttnUNet_DS(cfg["in_channel"], cfg["out_channels"], cfg["num_res_blocks"], cfg["ch"],
                                tuple(cfg["ch_mult"]))
        native.load_state_dict(torch.load(os.path.join(GMS, cfg["model_weight"]), map_location="cpu")["model"])
        native.eval()
        mu = torch.randn(1, 4, 28, 28)
        with torch.no_grad():
            assert torch.equal(native(mu)["out"], adapter.stages[1](mu)[0])
    finally:
        sys.path.remove(GMS)
        for k in [k for k in sys.modules if k.split(".")[0] == "networks"]:
            sys.modules.pop(k)
        sys.modules.update(saved)
