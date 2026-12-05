"""CPU checks for the SDSeg and MedSegDiff-V2 adapters (no GPU, no TensorRT, random weights).

What is checked:
1. The stage split computes exactly what the original model computes
   (MedSegDiff: highway + denoiser == UNetModel_newpreview.forward; SDSeg: one-step formula).
2. Checkpoints in each repo's key layout load (MedSegDiff 'module.' prefix; SDSeg EMA keys),
   and the SDSeg checkpoint written by train_sdseg.py's layout loads back with EMA applied.
3. Every stage exports to ONNX and ONNX Runtime matches PyTorch.
4. The whole multistage pipeline runs end to end on a synthetic dataset, with ONNX Runtime
   standing in for TensorRT, and writes the same output files as the GET runs.

Run:  MEDSEGDIFF_ROOT=... SDSEG_ROOT=... python -m pytest tests/test_new_models_cpu.py -q
"""
import os
import pickle
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MSD = os.environ.get("MEDSEGDIFF_ROOT")
SDS = os.environ.get("SDSEG_ROOT")
needs_msd = pytest.mark.skipif(not MSD, reason="set MEDSEGDIFF_ROOT to a MedSegDiff checkout")
needs_sds = pytest.mark.skipif(not SDS, reason="set SDSEG_ROOT to a Stable-Diffusion-Seg checkout")
torch.set_grad_enabled(False)


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("newmodels")


def make_dataset(d, n_train=5, n_test=3):
    """GET layout: images/<name>.png, masks/<name>.png, <ds>_train_test_names.pkl. Odd sizes on purpose."""
    rng = np.random.RandomState(0)
    os.makedirs(os.path.join(d, "images"), exist_ok=True)
    os.makedirs(os.path.join(d, "masks"), exist_ok=True)
    names = [f"img_{i}" for i in range(n_train + n_test)]
    for n in names:
        h, w = rng.randint(180, 320), rng.randint(180, 320)
        Image.fromarray(rng.randint(0, 255, (h, w, 3), np.uint8)).save(os.path.join(d, "images", n + ".png"))
        m = np.zeros((h, w), np.uint8)
        m[h // 4: 3 * h // 4, w // 3: 2 * w // 3] = 255
        Image.fromarray(m).save(os.path.join(d, "masks", n + ".png"))
    split = os.path.join(d, "toy_train_test_names.pkl")
    with open(split, "wb") as f:
        pickle.dump({"train": {"name_list": names[:n_train]}, "test": {"name_list": names[n_train:]}}, f)
    return split


def sdseg_config():
    return os.path.join(SDS, "configs", "SDSeg", "kseg-ldm-kl-8.yaml")


# ----------------------------------------------------------------------------- MedSegDiff-V2
@pytest.fixture(scope="module")
def msd_ckpt(tmp):
    from get_ptq.adapters.medsegdiff_v2 import build_medsegdiff
    torch.manual_seed(0)
    model, _, _, _ = build_medsegdiff(MSD)
    # make the zero-initialised output conv non-zero so the test is meaningful
    for p in model.out.parameters():
        p.normal_(0, 0.02)
    path = os.path.join(tmp, "msd.pt")
    torch.save({"module." + k: v for k, v in model.state_dict().items()}, path)  # DataParallel-style keys
    return path, model


@needs_msd
def test_medsegdiff_split_matches_original(msd_ckpt):
    from get_ptq.adapters.medsegdiff_v2 import MedSegDiffV2Adapter
    path, model = msd_ckpt
    model.eval()
    ad = MedSegDiffV2Adapter(MSD, path, steps=3)
    parts = ad.load()
    torch.manual_seed(1)
    img, noisy = torch.rand(1, 3, 256, 256), torch.randn(1, 1, 256, 256)
    x = torch.cat([img, noisy], 1)
    for t in (0, 500, 999):
        tt = torch.tensor([t])
        ref = model(x, tt)[0][:, :1]
        out = parts["denoiser"](x, tt.float(), parts["highway"](img))
        assert torch.allclose(ref, out, atol=1e-5, rtol=1e-4), (t, (ref - out).abs().max())
    assert ad.anchor_ch == 128


@needs_msd
def test_medsegdiff_ddim_matches_guided_diffusion(msd_ckpt):
    """Our DDIM loop == guided-diffusion's ddim_sample (eta 0) over the same respaced timesteps."""
    from get_ptq.adapters.medsegdiff_v2 import MedSegDiffV2Adapter
    path, model = msd_ckpt
    sys.path.insert(0, MSD)
    from guided_diffusion import gaussian_diffusion as gd
    from guided_diffusion.respace import SpacedDiffusion, space_timesteps

    ad = MedSegDiffV2Adapter(MSD, path, steps=4)
    parts = ad.load()
    betas = gd.get_named_beta_schedule("linear", 1000)
    sd = SpacedDiffusion(use_timesteps=space_timesteps(1000, "ddim4"), betas=betas,
                         model_mean_type=gd.ModelMeanType.EPSILON, model_var_type=gd.ModelVarType.LEARNED_RANGE,
                         loss_type=gd.LossType.MSE, dpm_solver=False, rescale_timesteps=False)
    assert sorted(sd.timestep_map) == ad.ts
    torch.manual_seed(2)
    img, noise = torch.rand(1, 3, 256, 256), torch.randn(1, 1, 256, 256)

    def run(stage, **f):
        return parts[stage](*[f[n] for n in ad.input_spec(stage)])

    ours = ad.infer(run, img, {"noise": noise})
    x = noise
    wrapped = sd._wrap_model(model)
    out = None
    for i in reversed(range(len(ad.ts))):
        t = torch.tensor([i])
        out = sd.ddim_sample(wrapped, torch.cat([img, x], 1), t, clip_denoised=True, eta=0.0)
        x = out["sample"][:, -1:]  # the repo's ddim_sample returns all 4 channels; the mask is the last
    ref = out["pred_xstart"].clamp(0, 1)
    assert torch.allclose(ours, ref, atol=1e-4), (ours - ref).abs().max()


@needs_msd
def test_medsegdiff_onnx(msd_ckpt, tmp):
    from get_ptq.adapters.medsegdiff_v2 import MedSegDiffV2Adapter
    ad = MedSegDiffV2Adapter(MSD, msd_ckpt[0], steps=2)
    _check_onnx(ad, ad.load(), tmp)


# ----------------------------------------------------------------------------- SDSeg
@pytest.fixture(scope="module")
def sds_ckpt(tmp):
    """A checkpoint in SDSeg's layout, with EMA weights that differ from the raw weights."""
    from get_ptq.adapters.sdseg import build_sdseg
    torch.manual_seed(0)
    unet, cond, first, _ = build_sdseg(SDS, sdseg_config())
    for p in unet.out.parameters():
        p.normal_(0, 0.02)
    sd = {"model.diffusion_model." + k: v for k, v in unet.state_dict().items()}
    ema = {}
    for k, p in unet.named_parameters():
        ema["model_ema." + ("diffusion_model." + k).replace(".", "")] = p + 0.01 * torch.randn_like(p)
    sd.update(ema)
    sd["model_ema.decay"], sd["model_ema.num_updates"] = torch.tensor(0.9999), torch.tensor(10, dtype=torch.int)
    sd.update({"cond_stage_model." + k: v for k, v in cond.state_dict().items()})
    sd.update({"first_stage_model." + k: v for k, v in first.state_dict().items()})
    sd["scale_factor"] = torch.tensor(0.18215)
    path = os.path.join(tmp, "sdseg.ckpt")
    torch.save({"state_dict": sd, "global_step": 10}, path)
    return path, ema


@needs_sds
def test_sdseg_loads_ema_and_matches_formula(sds_ckpt):
    from get_ptq.adapters.sdseg import SDSegAdapter, linear_alphas_cumprod, read_config
    path, ema = sds_ckpt
    ad = SDSegAdapter(SDS, sdseg_config(), path)
    parts = ad.load()
    unet = parts["unet"].unet
    k, p = next(iter(unet.named_parameters()))
    assert torch.equal(p, ema["model_ema." + ("diffusion_model." + k).replace(".", "")]), "EMA weights not applied"
    assert ad.describe()["ema"] is True and abs(ad.describe()["scale_factor"] - 0.18215) < 1e-6

    torch.manual_seed(3)
    img = torch.rand(1, 3, 256, 256) * 2 - 1
    noise = torch.randn(1, 4, 32, 32)
    c = parts["condenc"](img)
    assert c.shape == (1, 4, 32, 32)
    acp = linear_alphas_cumprod(read_config(sdseg_config()))
    a = acp[-1].float()
    eps = unet(torch.cat([noise, c], 1), torch.tensor([999]))
    ref = (1 / a).sqrt() * noise - (1 / a - 1).sqrt() * eps     # SDSeg.predict_start_from_noise at T-1
    assert torch.allclose(parts["unet"](c, noise), ref, atol=1e-5)
    prob = parts["decoder"](ref)
    assert prob.shape == (1, 1, 256, 256) and prob.min() >= 0 and prob.max() <= 1


@needs_sds
def test_sdseg_onnx(sds_ckpt, tmp):
    from get_ptq.adapters.sdseg import SDSegAdapter
    ad = SDSegAdapter(SDS, sdseg_config(), sds_ckpt[0])
    _check_onnx(ad, ad.load(), tmp)


# ----------------------------------------------------------------------------- helpers
def _check_onnx(ad, parts, tmp):
    import onnxruntime as ort

    from get_ptq.multistage import export_onnx
    torch.manual_seed(4)
    for s in ad.stages:
        spec = ad.input_spec(s)
        path = os.path.join(tmp, f"{ad.model}_{s}.onnx")
        export_onnx(parts[s], spec, path)
        feeds = {n: (torch.full(shape, 700.0) if n == "t" else torch.randn(*shape)) for n, shape in spec.items()}
        ref = parts[s](*feeds.values()).numpy()
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        out = sess.run(["output"], {n: v.numpy() for n, v in feeds.items()})[0]
        err = np.abs(out - ref).max()
        assert err < 1e-3 * max(1.0, np.abs(ref).max()), f"{ad.model}/{s}: ONNX differs by {err}"


class OrtRunner:
    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def __call__(self, **feeds):
        return torch.from_numpy(self.s.run(["output"], {k: v.cpu().float().numpy() for k, v in feeds.items()})[0])


def _run_pipeline(ad, tmp, tag, monkeypatch):
    """multistage.run_experiments on CPU, ONNX Runtime FP32 in place of every TensorRT engine."""
    import pandas as pd

    from get_ptq import multistage as ms
    stub = types.ModuleType("get_ptq.trt_engine")
    stub.TRT_MAJOR = 0
    monkeypatch.setitem(sys.modules, "get_ptq.trt_engine", stub)

    calib_seen = {}

    def fake_prepare(adapter, modules, configs, work_dir, calib_images, calib_extras, calib_method, log, device,
                     int8_variant):
        paths = ms.make_calibration_sets(adapter, modules, calib_images, calib_extras, os.path.join(work_dir, "calib"), device)
        for s, p in paths.items():
            z = np.load(p)
            calib_seen[s] = {k: z[k].shape for k in z.files}
        eng, rows = {}, []
        for s in adapter.stages:
            path = os.path.join(work_dir, f"{s}.onnx")
            ms.export_onnx(modules[s], adapter.input_spec(s), path)
            for prec in ms.PRECISIONS:
                eng[(s, prec)] = path
                rows.append({"part": s, "precision": prec, "engine_mb": os.path.getsize(path) / 1e6,
                             "layers": 0, "int8_layers": 0, "fp16_layers": 0})
        return eng, pd.DataFrame(rows), {s: [] for s in adapter.stages}

    monkeypatch.setattr(ms, "prepare_engines", fake_prepare)
    monkeypatch.setattr(ms, "MultiRunner", OrtRunner)
    monkeypatch.setattr(ms, "median_ms", lambda fn, w, i: (fn(), 1.0)[1])
    data = os.path.join(tmp, f"data_{tag}")
    split = make_dataset(data)
    out = os.path.join(tmp, f"out_{tag}")
    cfg = ms.default_configs(ad)
    res = ms.run_experiments(ad, data, split, out, "toy", configs={k: cfg[k] for k in list(cfg)[:3]},
                             n_calib=3, device="cpu", verbose=False)
    for f in ("summary.csv", "summary.md", "per_image.csv", "engines.csv", "environment.csv",
              "predictions.npz", "run_manifest.json"):
        assert os.path.isfile(os.path.join(out, f)), f
    s = res["summary"].set_index("config")
    assert list(s.index) == ["pytorch_fp32", "fp32", "fp16", "int8_all"]
    # ORT FP32 stands in for every precision, so every row must equal the FP32 engine
    assert np.allclose(s.mask_agreement_dice, 1.0, atol=1e-6), s.mask_agreement_dice
    assert s.loc["fp32", "n_images"] == 3
    assert (s.nonfinite_images == 0).all()
    env = res["env"]
    assert (env["int8_variant"], env["eval_policy"], env["timing_protocol"], env["tf32"]) == ("none", "v1", "v1", "off")
    assert len(calib_seen) == len(ad.stages)
    return res, calib_seen


@needs_sds
def test_sdseg_pipeline_end_to_end(sds_ckpt, tmp, monkeypatch):
    from get_ptq.adapters.sdseg import SDSegAdapter
    ad = SDSegAdapter(SDS, sdseg_config(), sds_ckpt[0])
    res, calib = _run_pipeline(ad, tmp, "sdseg", monkeypatch)
    assert calib["unet"] == {"cond": (3, 4, 32, 32), "noise": (3, 4, 32, 32)}
    # reproducibility record + the per-run sanity checks
    import json
    man = json.load(open(os.path.join(tmp, "out_sdseg", "run_manifest.json")))
    assert len(man["model"]["ckpt"]["sha256"]) == 64 and "get_ptq" in man["code"]
    assert res["env"]["noise_seed"] == 0 and len(res["env"]["split_sha256"]) == 64
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import check_run
    _, checks = check_run.check(os.path.join(tmp, "out_sdseg"))
    st = {c["check"]: c["status"] for c in checks}
    assert st["coverage"] == st["export"] == st["finite"] == "PASS", checks
    assert st["protocol"] == "WARN"   # CPU, not a T4
    assert st["engines"] == "FAIL"    # the ONNX Runtime stand-ins have no INT8 layers


@needs_msd
def test_medsegdiff_pipeline_end_to_end(msd_ckpt, tmp, monkeypatch):
    from get_ptq.adapters.medsegdiff_v2 import MedSegDiffV2Adapter
    ad = MedSegDiffV2Adapter(MSD, msd_ckpt[0], steps=2)
    _, calib = _run_pipeline(ad, tmp, "msd", monkeypatch)
    # one denoiser step kept per calibration image
    assert calib["denoiser"]["x"] == (3, 4, 256, 256) and calib["denoiser"]["t"] == (3,)
    assert calib["highway"]["image"] == (3, 3, 256, 256)


# ----------------------------------------------------------------------------- team-protocol pieces
def test_train_val_split_matches_team_rule():
    """Same split as the team's scripts/train_gss.py (checkpoint selection on held-out train images)."""
    from get_ptq.multistage import train_val_split
    for n in (5, 30, 437, 1000):
        names = [f"img{i:04d}" for i in range(n)]
        fit, val = train_val_split(names, 0.1, 0)
        # train_gss.py, verbatim logic
        perm = np.random.RandomState(0).permutation(n)
        n_val = max(4, int(round(n * 0.1)))
        assert val == [names[i] for i in sorted(perm[:n_val].tolist())]
        assert fit == [names[i] for i in sorted(perm[n_val:].tolist())]
        assert len(val) == max(4, round(n / 10)) and not set(fit) & set(val) and len(fit) + len(val) == n


def _concat_graph(path):
    import onnx
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])
    o = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 4, 4])
    w = helper.make_tensor("w", TensorProto.FLOAT, [4, 4, 1, 1], np.ones(16, np.float32).tolist())
    nodes = [helper.make_node("Relu", ["x"], ["rx"], name="/in/Relu"),
             helper.make_node("Concat", ["rx", "y"], ["cat"], axis=1, name="/cat/Concat"),
             helper.make_node("Conv", ["cat", "w"], ["c1"], name="/conv_in/Conv"),
             helper.make_node("Relu", ["c1"], ["output"], name="/out/Relu")]
    onnx.save(helper.make_model(helper.make_graph(nodes, "g", [x, y], [o], [w])), path)


def test_concat_consumers_and_modelopt_call(tmp, monkeypatch):
    """concat_aware excludes exactly the nodes that read a Concat output; ModelOpt gets them as
    anchored, escaped patterns and works on a private copy of the ONNX file."""
    import hashlib
    import subprocess

    from get_ptq import multistage as ms
    path = os.path.join(tmp, "concat.onnx")
    _concat_graph(path)
    assert ms.concat_consumer_nodes(path) == ["/conv_in/Conv"] == ms.concat_consumer_nodes(path, through=())
    before = hashlib.sha256(open(path, "rb").read()).hexdigest()
    seen = {}

    def fake_run(cmd, **kw):
        import json
        a = json.loads(cmd[-1])
        seen.update(a)
        assert a["onnx"] != path and os.path.isfile(a["onnx"])  # private copy
        with open(a["onnx"], "ab") as f:  # ModelOpt may modify its input; must not reach the cache
            f.write(b"x")
        open(a["out"], "wb").close()
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(ms.subprocess, "run", fake_run)
    out = os.path.join(tmp, "concat_qdq.onnx")
    ms.modelopt_int8(path, "calib.npz", out, nodes_to_exclude=ms.concat_consumer_nodes(path))
    assert seen["exclude"] == ["^/conv_in/Conv$"]
    import re
    assert re.match(seen["exclude"][0], "/conv_in/Conv") and not re.match(seen["exclude"][0], "/conv_in/Conv_1")
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == before
    ms.modelopt_int8(path, "calib.npz", out)
    assert seen["exclude"] == []


@needs_sds
def test_sdseg_unet_has_concat_consumers(sds_ckpt, tmp):
    """SDSeg's UNet input is cat(noise, c) and its decoder concatenates skips: concat_aware matters."""
    from get_ptq.adapters.sdseg import SDSegAdapter
    from get_ptq.multistage import concat_consumer_nodes, export_onnx
    ad = SDSegAdapter(SDS, sdseg_config(), sds_ckpt[0])
    parts = ad.load()
    p = export_onnx(parts["unet"], ad.input_spec("unet"), os.path.join(tmp, "sds_unet_cc.onnx"))
    import onnx
    ops = {n.name: n.op_type for n in onnx.load(p, load_external_data=False).graph.node}
    literal, cc = concat_consumer_nodes(p, through=()), concat_consumer_nodes(p)
    assert {ops[n] for n in literal} <= {"Cast", "Gemm"}  # literal rule hits only no-op casts here
    assert "Cast" not in {ops[n] for n in cc}
    assert any("input_blocks.0" in n and ops[n] == "Conv" for n in cc), cc[:5]  # conv_in reads cat(noise, c)
    assert sum(ops[n] == "Conv" and "skip_connection" in n for n in cc) >= 12  # skip-concat 1x1 convs


# ----------------------------------------------------------------------------- cluster dry-run fixes
def test_untie_initializers_removes_shared_constants(tmp):
    """Identical (e.g. all-zero) weights are merged by the exporter and shared through Identity nodes,
    which broke the MedSegDiff INT8+FP16 TensorRT build; export_onnx now gives each layer its own copy."""
    import onnx
    import onnxruntime as ort
    from get_ptq.multistage import export_onnx

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Conv2d(3, 3, 3, padding=1)
            self.b = torch.nn.Conv2d(3, 3, 3, padding=1)
            self.c = torch.nn.Conv2d(3, 3, 3, padding=1)
            for m in (self.b, self.c):  # zero_module, like MedSegDiff's out_layers
                torch.nn.init.zeros_(m.weight)
                torch.nn.init.zeros_(m.bias)

        def forward(self, x):
            return self.c(self.a(x) + self.b(x)) + self.a(x)

    net = Net().eval()
    p = export_onnx(net, {"x": (1, 3, 8, 8)}, os.path.join(tmp, "tied.onnx"))
    g = onnx.load(p).graph
    inits = {i.name for i in g.initializer}
    assert not [n for n in g.node if n.op_type == "Identity" and n.input[0] in inits]
    reads = {}
    for n in g.node:
        for i in n.input:
            reads[i] = reads.get(i, 0) + 1
    assert all(reads.get(i, 0) <= 1 for i in inits)
    x = torch.randn(1, 3, 8, 8)
    out = ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})[0]
    np.testing.assert_allclose(out, net(x).numpy(), rtol=1e-5, atol=1e-6)


def test_torch_load_without_pytorch_lightning(tmp, monkeypatch):
    """The LDM / SD-VAE downloads pickle pytorch-lightning objects; their tensors must load without it."""
    import importlib
    from get_ptq.adapters.base import torch_load
    pkg = os.path.join(tmp, "fake_pl")
    os.makedirs(os.path.join(pkg, "pytorch_lightning"), exist_ok=True)
    with open(os.path.join(pkg, "pytorch_lightning", "__init__.py"), "w") as f:
        f.write("class ModelCheckpoint:\n    pass\nclass AttributeDict(dict):\n    pass\n")
    sys.path.insert(0, pkg)
    try:
        pl = importlib.import_module("pytorch_lightning")
        ck = {"state_dict": {"w": torch.arange(3.)}, "callbacks": {pl.ModelCheckpoint: {"s": 1}},
              "obj": pl.ModelCheckpoint(), "hyper_parameters": pl.AttributeDict(lr=1e-4)}
        path = os.path.join(tmp, "pl.ckpt")
        torch.save(ck, path)
    finally:
        sys.path.remove(pkg)
        sys.modules.pop("pytorch_lightning", None)
    with pytest.raises(ModuleNotFoundError):
        torch.load(path, map_location="cpu", weights_only=False)
    back = torch_load(path)
    assert back["state_dict"]["w"].tolist() == [0.0, 1.0, 2.0]
    assert back["hyper_parameters"]["lr"] == 1e-4


def test_check_run_reports_missing_results(tmp):
    import subprocess
    d = os.path.join(tmp, "never_written")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_run.py"), d],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "no results" in r.stdout and "Traceback" not in r.stderr
