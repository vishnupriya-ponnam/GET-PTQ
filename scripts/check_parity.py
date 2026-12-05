"""Native-vs-adapter parity check for GMS (two steps, because the native code needs older packages).

Step 1, in the reference environment (pytorch-lightning + albumentations<2 installed), runs GMS's OWN
data loader and network classes exactly as GMS valid.py does, and saves every intermediate tensor:
  python scripts/check_parity.py native-gms --gms_root ../GMS --dataset busi --vae_ckpt <vae.ckpt> \
      --n 8 --out parity/gms_busi_native.npz

Step 2, in the deployment environment (the one used for TensorRT), loads the adapter, feeds it the
SAME input tensors, and compares each stage and the final masks:
  python scripts/check_parity.py compare-gms --gms_root ../GMS --dataset busi --vae_ckpt <vae.ckpt> \
      --data_dir ../GET/Dataset/busi --native parity/gms_busi_native.npz --out parity/gms_busi_report.json

Tolerances come from tests/fixtures/tolerances.yaml. They must be frozen on development fixtures BEFORE
full experiments; a stage with an unset tolerance is reported but cannot pass. Never loosen a tolerance
after seeing test results.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def native_gms(a):
    """Mirror GMS valid.py. Imports GMS's own packages, so run this in its own process."""
    import torch
    from PIL import Image
    from omegaconf import OmegaConf
    import yaml

    gms = os.path.abspath(a.gms_root)
    os.chdir(gms)
    sys.path.insert(0, gms)
    from data.image_dataset import Image_Dataset
    from networks.latent_mapping_model import ResAttnUNet_DS
    from networks.models.autoencoder import AutoencoderKL

    cfg = yaml.load(open(f"configs/{a.dataset}_valid.yaml"), Loader=yaml.FullLoader)
    ds = Image_Dataset(cfg["pickle_file_path"], stage="test")
    net = ResAttnUNet_DS(in_channel=cfg["in_channel"], out_channels=cfg["out_channels"],
                         num_res_blocks=cfg["num_res_blocks"], ch=cfg["ch"], ch_mult=cfg["ch_mult"])
    net.load_state_dict(torch.load(cfg["model_weight"], map_location="cpu")["model"])
    net.eval()
    vae_cfg = OmegaConf.load("configs/v2-inference-v-first-stage-VAE.yaml")
    vae = AutoencoderKL(**vae_cfg.first_stage_config.get("params", dict()))
    vae.load_state_dict(torch.load(a.vae_ckpt, map_location="cpu")["state_dict"], strict=True)
    vae.freeze()
    scale = vae_cfg.first_stage_config.scale_factor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, vae = net.to(dev), vae.to(dev)

    rec = {k: [] for k in ("img", "latent", "mapper_out", "score", "mask", "gt", "names")}
    with torch.no_grad():
        for i in range(min(a.n, len(ds))):
            b = ds[i]
            img = (2.0 * b["img"][None] - 1.0).to(dev)                  # as valid.py: 2*img - 1
            latent = scale * vae.encode(img).mu_and_sigma()[0]
            out = net(latent)["out"]
            pred = vae.decode(1.0 / scale * out).mean(1, keepdim=True)
            score = torch.clamp((pred + 1.0) / 2.0, 0.0, 1.0)
            rec["img"].append(img.cpu().numpy()); rec["latent"].append(latent.cpu().numpy())
            rec["mapper_out"].append(out.cpu().numpy()); rec["score"].append(score.cpu().numpy())
            rec["mask"].append((score.cpu().numpy() > 0.5).astype(np.uint8))
            rec["names"].append(b["name"])
    # native ground truth: valid.py reads masks with convert("L"), resize NEAREST, >= 0.5, for ALL test images
    gts = []
    mask_dir = os.path.join(os.path.dirname(cfg["pickle_file_path"]), "masks")
    for n in ds.name_list:
        m = Image.open(os.path.join(mask_dir, n + ".png")).convert("L").resize((224, 224), resample=Image.NEAREST)
        gts.append((np.array(m).astype(np.float32) / 255.0 >= 0.5).astype(np.uint8))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **{k: np.concatenate(v) for k, v in rec.items() if k != "names"},
             names=np.array(rec["names"]), gt_all=np.stack(gts), names_all=np.array(ds.name_list),
             device=dev, torch=torch.__version__)
    print("saved", a.out, "device", dev)


def _stats(x, y):
    d = np.abs(x.astype(np.float64) - y.astype(np.float64))
    denom = np.maximum(np.abs(y.astype(np.float64)), 1e-12)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "rmse": float(np.sqrt((d ** 2).mean())),
            "max_rel": float((d / denom).max()), "finite": bool(np.isfinite(x).all())}


def compare_gms(a):
    import torch
    import yaml
    from get_ptq.data import load_pair
    from get_ptq.models import build_adapter
    from get_ptq.models.base import run_stage_chain

    nat = np.load(a.native, allow_pickle=False)
    tol = yaml.safe_load(open(os.path.join(ROOT, "tests", "fixtures", "tolerances.yaml")))["gms"]
    adapter = build_adapter("gms", a.gms_root, a.dataset, a.vae_ckpt)
    report = {"native_device": str(nat["device"]), "native_torch": str(nat["torch"]), "stages": {}}

    names = [str(n) for n in nat["names"]]
    pre, lat, mapo, score, mask = [], [], [], [], []
    with torch.no_grad():
        for i, n in enumerate(names):
            img_native = torch.from_numpy(nat["img"][i:i + 1])
            img_ours, _ = load_pair(a.data_dir, n)
            pre.append(np.abs(img_ours - nat["img"][i]).max())     # preprocessing difference
            pool = run_stage_chain(adapter.stages, {"image": img_native.float()})  # same tensor into both
            lat.append(pool["mu"].numpy()); mapo.append(pool["mu_pred"].numpy()); score.append(pool["score"].numpy())
            mask.append(adapter.binarize(pool["score"]).numpy().astype(np.uint8))
    report["preprocessing_max_abs_vs_native_input"] = float(max(pre))
    for key, ours, theirs in (("encoder_latent", lat, nat["latent"]), ("mapper_out", mapo, nat["mapper_out"]),
                              ("decoder_score", score, nat["score"])):
        s = _stats(np.concatenate(ours), theirs)
        t = tol.get(key, {})
        if all(t.get(k) is None for k in ("atol", "rmse")):
            s["status"] = "UNSET (tolerance not frozen; report only)"
        else:
            ok = s["finite"] and (t.get("atol") is None or s["max_abs"] <= t["atol"]) and \
                 (t.get("rmse") is None or s["rmse"] <= t["rmse"])
            s["status"] = "PASS" if ok else "FAIL"
        report["stages"][key] = s
    ours_m, nat_m = np.concatenate(mask), nat["mask"]
    report["mask_pixels_different"] = int((ours_m != nat_m).sum())
    report["mask_agreement_exact"] = bool((ours_m == nat_m).all())
    # near-threshold pixels: where do differences sit relative to the 0.5 tie?
    sc = np.concatenate(score)
    diff = ours_m != nat_m
    report["score_at_differing_pixels_min_abs_dist_to_0.5"] = float(np.abs(sc[diff] - 0.5).min()) if diff.any() else None
    report["scores_exactly_0.5"] = int((sc == 0.5).sum())
    # ground truth: native L conversion vs the shared evaluator's RGB-mean conversion, on ALL test images
    all_names = [str(n) for n in nat["names_all"]]
    gt_diff = 0
    for i, n in enumerate(all_names):
        _, gt = load_pair(a.data_dir, n)
        gt_diff += int((gt != nat["gt_all"][i]).sum())
    report["gt_pixels_different_L_vs_rgbmean_all_test"] = gt_diff
    json.dump(report, open(a.out, "w"), indent=1)
    print(json.dumps(report, indent=1))
    failed = any(s["status"] == "FAIL" for s in report["stages"].values())
    sys.exit(1 if failed else 0)


def native_gss(a):
    """Run upstream GSS (MMSegmentation 0.26.0 + MMCV 1.3.18) on canonical shared state_dict + inputs.

    Fixes all F01 review items:
    - Resolves all CLI paths (`--gss_root`, `--ckpt`, `--dalle_dir`, `--out`) BEFORE `os.chdir`!
    - Explicitly Monkey-patches `get_dalle_vae` to load from `dalle_dir` on the chosen explicit `device`
      (`cuda` or `cpu`) instead of relying on upstream's hardcoded `ckp/` directory or `device='cuda'`!
    - Checks `load_state_dict(..., strict=False)` incompatibility report so ONLY documented `d_vae.*` /
      `loss_decode.*` / auxiliary pixel keys can be missing/unexpected!
    - Saves full golden intermediate tensors (`f0..f3`, `logits`, `tokens`, `raw_rgb_255`, `probs_224`, `mask`).
    """
    import torch
    import torch.nn.functional as F

    gss = os.path.abspath(a.gss_root)
    ckpt_path = os.path.abspath(a.ckpt)
    dalle_dir = os.path.abspath(a.dalle_dir)
    out_path = os.path.abspath(a.out)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    sys.path.insert(0, gss)
    import mmseg.models.decode_heads.generative_segmentation_head_ff as gss_head_mod
    from mmseg.models.backbones.resnet import ResNetV1c as NativeResNetV1c
    from mmseg.models.utils.dalle_d_vae import get_dalle_vae as orig_get_dalle_vae, unmap_pixels

    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)

    bb = NativeResNetV1c(
        depth=50, num_stages=4, out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4), strides=(1, 2, 1, 1),
        norm_cfg=dict(type="BN", requires_grad=True),
        norm_eval=False, style="pytorch", contract_dilation=True,
    )
    orig_loader = gss_head_mod.get_dalle_vae
    gss_head_mod.get_dalle_vae = lambda weight_path="ckp", device="cuda": orig_get_dalle_vae(dalle_dir, dev)
    try:
        hd = gss_head_mod.GenerativeSegHeadFF(
            in_channels=[512, 256, 1024, 2048], in_index=[1, 0, 2, 3],
            channels=384, indice_channel_index=1, pixel_channel_index=1,
            indice_seg_channel=512, indice_cls_channel=2048,
            img_size=(224, 224),
            swin_depth=2, swin_num_head=16, swin_window_size=7, dropout_ratio=0.1,
            num_classes=2,
            norm_cfg=dict(type="BN", requires_grad=True), align_corners=False,
            palette=[[0, 0, 0], [255, 255, 255], [128, 128, 128]],
        )
    finally:
        gss_head_mod.get_dalle_vae = orig_loader

    bb_sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    hd_sd = {k[len("decode_head."):]: v for k, v in sd.items() if k.startswith("decode_head.")}
    bb.load_state_dict(bb_sd, strict=True)
    incompat = hd.load_state_dict(hd_sd, strict=False)
    allowed_missing_prefixes = ("d_vae.", "loss_decode.", "convs_pixel.", "fusion_conv_pixel.", "conv_seg_pixel.")
    bad_missing = [k for k in incompat.missing_keys if not k.startswith(allowed_missing_prefixes)]
    if bad_missing or incompat.unexpected_keys:
        raise RuntimeError(
            f"native_gss head state_dict mismatch: missing={bad_missing}, unexpected={incompat.unexpected_keys}"
        )

    if not a.keep_dalle_fp16:
        for m in hd.d_vae.decoder.modules():
            if hasattr(m, "use_float16"):
                m.use_float16 = False
    bb = bb.to(dev).eval()
    hd = hd.to(dev).eval()

    g = torch.Generator().manual_seed(0)
    imgs_canon = torch.randn(a.n, 3, 224, 224, generator=g).clamp(-1.0, 1.0)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    imgs_norm = (((imgs_canon.to(dev) + 1.0) * 0.5) - mean) / std

    with torch.no_grad():
        f0, f1, f2, f3 = bb(imgs_norm)
        ins = hd._transform_inputs([f0, f1, f2, f3])
        agg = hd.feature_aggregation(ins)
        bsz, c, h, w = agg.shape
        swin_out, _, _, _ = hd.transformer_block(agg.flatten(2).transpose(1, 2), (h, w))
        swin_ln = hd.swin_ln(swin_out).transpose(1, 2).view(bsz, c, h, w).contiguous()
        logits = hd.forward(hd.conv_before_seg(swin_ln)).view(-1, hd.vocab_size, h, w)
        tokens = logits.argmax(1, keepdim=True).to(torch.int32)
        rec_raw = hd.d_vae.decode(tokens.long(), img_size=[h, w])
        raw_rgb_255 = unmap_pixels(torch.sigmoid(rec_raw[:, :3])) * 255.0
        probs_448 = hd.forward_test([f0, f1, f2, f3], img_metas=None, gt_semantic_seg=None, test_cfg=None)
        probs_224 = F.interpolate(probs_448, size=(224, 224), mode="bilinear", align_corners=False)
        mask = probs_224.argmax(dim=1).to(torch.uint8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(
        out_path,
        img=imgs_canon.numpy(),
        f0=f0.cpu().numpy(), f1=f1.cpu().numpy(), f2=f2.cpu().numpy(), f3=f3.cpu().numpy(),
        logits=logits.cpu().numpy(), tokens=tokens.cpu().numpy(),
        raw_rgb_255=raw_rgb_255.cpu().numpy(),
        probs_224=probs_224.cpu().numpy(), mask=mask.cpu().numpy(),
        device=dev, torch=torch.__version__, dalle_force_fp32=(not a.keep_dalle_fp16),
    )
    print("saved", out_path, "device", dev)


def compare_gss(a):
    """Compare our plain-PyTorch `GSSAdapter` against golden `.npz` tensors from `native-gss` and exit non-zero on FAIL."""
    import torch
    import yaml
    from get_ptq.models import build_adapter
    from get_ptq.models.base import run_stage_chain

    nat = np.load(os.path.abspath(a.native), allow_pickle=False)
    tol = yaml.safe_load(open(os.path.join(ROOT, "tests", "fixtures", "tolerances.yaml")))["gss"]
    adapter = build_adapter("gss", None, a.dataset, os.path.abspath(a.dalle_decoder), ckpt=os.path.abspath(a.ckpt))
    imgs = torch.from_numpy(nat["img"]).float()

    f0s, f1s, f2s, f3s, logits_l, toks_l, rgb_l, scores, masks = [], [], [], [], [], [], [], [], []
    with torch.no_grad():
        for i in range(imgs.shape[0]):
            pool = run_stage_chain(adapter.stages, {"image": imgs[i:i + 1]}, check_finite=True, context="compare_gss")
            f0s.append(pool["f0"].numpy())
            f1s.append(pool["f1"].numpy())
            f2s.append(pool["f2"].numpy())
            f3s.append(pool["f3"].numpy())
            logits_l.append(adapter.parts["head"].forward_logits(pool["f0"], pool["f1"], pool["f2"], pool["f3"]).numpy())
            toks_l.append(pool["tokens"].numpy())
            rgb_l.append(adapter.parts["decoder"].decode_rgb_255(pool["tokens"]).numpy())
            scores.append(pool["score"].numpy())
            masks.append(adapter.binarize(pool["score"]).squeeze(1).numpy().astype(np.uint8))

    pairs = [
        ("f0", np.concatenate(f0s), nat["f0"]),
        ("f1", np.concatenate(f1s), nat["f1"]),
        ("f2", np.concatenate(f2s), nat["f2"]),
        ("f3", np.concatenate(f3s), nat["f3"]),
        ("fg_prob_224", np.concatenate(scores), nat["probs_224"][:, 1:2]),
    ]
    if "logits" in nat.files:
        pairs.append(("logits", np.concatenate(logits_l), nat["logits"]))
    if "raw_rgb_255" in nat.files:
        pairs.append(("raw_rgb_255", np.concatenate(rgb_l), nat["raw_rgb_255"]))

    stage_rep = {}
    for key, ours, theirs in pairs:
        s = _stats(ours, theirs)
        t = tol.get(key, {})
        ok = s["finite"] and (t.get("atol") is None or s["max_abs"] <= t["atol"]) and \
             (t.get("rmse") is None or s["rmse"] <= t["rmse"])
        s["status"] = "PASS" if ok else "FAIL"
        stage_rep[key] = s

    tok_flips = int((np.concatenate(toks_l) != nat["tokens"]).sum()) if "tokens" in nat.files else 0
    mask_diffs = int((np.concatenate(masks) != nat["mask"]).sum())
    report = {
        "native_torch": str(nat["torch"]),
        "native_device": str(nat["device"]) if "device" in nat.files else "unknown",
        "stages": stage_rep,
        "token_flips": tok_flips,
        "mask_pixels_different": mask_diffs,
        "mask_agreement_exact": (mask_diffs == 0),
    }
    out_path = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(report, open(out_path, "w"), indent=2)
    print(json.dumps(report, indent=2))
    failed = any(s["status"] == "FAIL" for s in stage_rep.values()) or tok_flips > 0 or mask_diffs > 0
    sys.exit(1 if failed else 0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("native-gms", native_gms), ("compare-gms", compare_gms)):
        p = sub.add_parser(name)
        p.add_argument("--gms_root", required=True)
        p.add_argument("--dataset", required=True)
        p.add_argument("--vae_ckpt", required=True)
        p.add_argument("--out", required=True)
        if name == "native-gms":
            p.add_argument("--n", type=int, default=8)
        else:
            p.add_argument("--native", required=True)
            p.add_argument("--data_dir", required=True)
        p.set_defaults(fn=fn)

    pg_nat = sub.add_parser("native-gss")
    pg_nat.add_argument("--gss_root", required=True)
    pg_nat.add_argument("--ckpt", required=True)
    pg_nat.add_argument("--dalle_dir", required=True, help="directory containing encoder.pkl and decoder.pkl")
    pg_nat.add_argument("--device", default=None, choices=["cpu", "cuda"],
                        help="explicit execution device (default: cuda if available else cpu)")
    pg_nat.add_argument("--keep_dalle_fp16", action="store_true",
                        help="record upstream mixed-precision CUDA DALL-E behavior without forcing use_float16=False")
    pg_nat.add_argument("--n", type=int, default=4)
    pg_nat.add_argument("--out", required=True)
    pg_nat.set_defaults(fn=native_gss)

    pg_cmp = sub.add_parser("compare-gss")
    pg_cmp.add_argument("--dataset", default="glas")
    pg_cmp.add_argument("--ckpt", required=True)
    pg_cmp.add_argument("--dalle_decoder", required=True)
    pg_cmp.add_argument("--native", required=True)
    pg_cmp.add_argument("--out", required=True)
    pg_cmp.set_defaults(fn=compare_gss)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
