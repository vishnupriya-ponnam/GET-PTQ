"""Gate 5 GSS early deployment & tokenizer reconstruction probe for HPRC FASTER T4.

Enforces explicit executable acceptance criteria (`GSS_IMPLEMENTATION_ADVERSARIAL_REVIEW` F05/F06/F09):
1. DALL-E `encoder.pkl` / `decoder.pkl` inspection & `one_hot + Conv1x1` vs `GatherDecoder` check:
   - Fails if `after_force_fp32_layer_count != 0` or `gather_vs_onehot_max_abs > 1e-4` or non-finite.
2. GT-tokenizer reconstruction baseline (`GT -> 448 RGB -> encoder.pkl -> tokens -> GatherDecoder -> 224`):
   - Persists results immediately to `probe_gss_deploy.json` as each stage completes!
3. 3-stage ONNX + ModelOpt FP16 + ModelOpt INT8 + TensorRT 11.4 probe (`backbone`, `head`, `decoder`):
   - Passes `float_exceptions` (`/decoder/lut/Gather`, `decoder.lut.weight`) and integer `calib_decoder.npy`
     to `modelopt_fp16` / `modelopt_int8`, verifying `decoder.lut.weight` stays `FLOAT` in converted ONNX!
   - Enforces valid `int32` token range `[0, 8191]`, finite continuous outputs, `int8_layers > 0` on
     every INT8 engine, and exact `tokens_flips_vs_pytorch_fp32 == 0` on TRT FP32 (unless near-tie margin).
   - Restricts automatic 2-stage fused fallback ONLY to a genuine `head` multi-input calibration failure
     (never masking OOM, missing assets, or decoder bugs), and always writes partial/failure JSON before
     exiting non-zero on failure.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from get_ptq.data import check_dataset, load_pair, split_names  # noqa: E402
from get_ptq.experiments import _trt_stage_fn  # noqa: E402  (same TRT binding validation as production)
from get_ptq.metrics import all_metrics  # noqa: E402
from get_ptq.models.base import run_stage_chain  # noqa: E402
from get_ptq.models.gss import GSSAdapter  # noqa: E402
from get_ptq.models.gss_arch.dalle import GatherDecoder, force_dalle_fp32, load_dalle_model  # noqa: E402
from get_ptq.models.gss_arch.gss_train import build_token_targets  # noqa: E402
from get_ptq.models.gss_arch.postprocess import GSSDecoderStage  # noqa: E402
from get_ptq.quantize import (  # noqa: E402
    concat_consumer_nodes,
    export_stage_onnx,
    make_stage_calibration,
    modelopt_fp16,
    modelopt_int8,
    resolve_fp32_exceptions,
    verify_fp32_exceptions,
)


class HeadMultiInputCalibError(RuntimeError):
    """Raised strictly when ModelOpt INT8 fails specifically on multi-input `head` `.npz` calibration."""


_NOT_CALIB_CAUSES = ("out of memory", "oom", "cuda error", "no space left", "killed", "no such file",
                     "cannot allocate", "memoryerror")


def is_multi_input_calib_failure(message: str) -> bool:
    """True only for a ModelOpt failure that names the calibration feed/input binding as the cause.

    OOM, disk, missing-file and generic conversion/graph errors are NOT calibration-format failures and must
    propagate instead of silently selecting the fused fallback.
    """
    m = message.lower()
    if any(c in m for c in _NOT_CALIB_CAUSES):
        return False
    return "calibration" in m and any(k in m for k in ("npz", "input name", "input_name", "missing input",
                                                       "unexpected input", "feed", "keyerror"))


def _flush_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def inspect_dalle_and_gather(dalle_dir: str, device: str, gather_atol: float = 1e-4) -> dict:
    enc_path = os.path.join(dalle_dir, "encoder.pkl")
    dec_path = os.path.join(dalle_dir, "decoder.pkl")
    if not os.path.isfile(enc_path) or not os.path.isfile(dec_path):
        raise FileNotFoundError(f"Missing encoder.pkl or decoder.pkl in {dalle_dir}")

    raw_dec = load_dalle_model(dec_path, device="cpu", force_fp32=False)
    orig_fp16 = [
        name for name, m in raw_dec.named_modules()
        if hasattr(m, "use_float16") and bool(m.use_float16)
    ]
    force_dalle_fp32(raw_dec)
    after_fp16 = [
        name for name, m in raw_dec.named_modules()
        if hasattr(m, "use_float16") and bool(m.use_float16)
    ]

    raw_dec = raw_dec.to(device).eval()
    gather_dec = GatherDecoder(raw_dec).to(device).eval()

    g = torch.Generator().manual_seed(0)
    tok = torch.randint(0, 8192, (1, 1, 56, 56), generator=g, dtype=torch.int64).to(device)
    tok[0, 0, 0, 0] = 0
    tok[0, 0, 0, 1] = 8191

    with torch.no_grad():
        oh = F.one_hot(tok.squeeze(1), num_classes=8192).permute(0, 3, 1, 2).float()
        y_onehot = raw_dec(oh)
        y_gather = gather_dec(tok.to(torch.int32))
        diff = (y_onehot - y_gather).abs()
        finite = bool(torch.isfinite(y_gather).all().item() and torch.isfinite(y_onehot).all().item())
        max_abs = float(diff.max().item())

    passed = (len(after_fp16) == 0) and finite and (max_abs <= gather_atol)
    report = {
        "status": "PASS" if passed else "FAIL",
        "gather_atol": gather_atol,
        "encoder_exists": True,
        "decoder_exists": True,
        "orig_use_float16_layer_count": len(orig_fp16),
        "after_force_fp32_layer_count": len(after_fp16),
        "gather_vs_onehot_max_abs": max_abs,
        "gather_vs_onehot_mean_abs": float(diff.mean().item()),
        "finite": finite,
        "output_shape": list(y_gather.shape),
        "output_dtype": str(y_gather.dtype),
    }
    print("[1/3] DALL-E inspection & Gather equivalence:", json.dumps(report, indent=2))
    del raw_dec, gather_dec, oh, y_onehot, y_gather
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not passed:
        raise RuntimeError(f"Gate 5 DALL-E Gather check FAILED: {report}")
    return report


def probe_gt_tokenizer_reconstruction(dalle_dir: str, dataset: str, data_dir: str,
                                      split_file: str, device: str, max_images: int = 0) -> dict:
    enc = load_dalle_model(os.path.join(dalle_dir, "encoder.pkl"), device=device, force_fp32=True)
    dec = load_dalle_model(os.path.join(dalle_dir, "decoder.pkl"), device=device, force_fp32=True)
    dec_stage = GSSDecoderStage(dec).to(device).eval()

    names = split_names(None, dataset, "test", split_file)
    if max_images > 0:
        names = names[:max_images]

    dices, ious, hd95s = [], [], []
    with torch.no_grad():
        for n in names:
            _, gt = load_pair(data_dir, n)
            gt_t = torch.from_numpy(gt[None]).long().to(device)
            toks = build_token_targets(gt_t, enc, dec_stage.semantic_palette)   # (1, 56, 56)
            score = dec_stage(toks.unsqueeze(1).to(torch.int32))
            pred = (score > 0.5).squeeze().cpu().numpy().astype(np.uint8)
            m = all_metrics(pred, gt)
            dices.append(m["dice"])
            ious.append(m["iou"])
            hd95s.append(m["hd95"])

    del enc, dec, dec_stage
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    res = {
        "dataset": dataset,
        "n_test": len(names),
        "dice_mean": float(np.mean(dices)),
        "dice_std": float(np.std(dices, ddof=1)) if len(dices) > 1 else 0.0,
        "iou_mean": float(np.mean(ious)),
        "hd95_mean": float(np.mean(hd95s)),
    }
    print(f"[2/3] DALL-E GT-tokenizer reconstruction on {dataset} ({len(names)} test imgs): "
          f"Dice={100*res['dice_mean']:.2f}%  IoU={100*res['iou_mean']:.2f}%  HD95={res['hd95_mean']:.2f}px")
    return res


def probe_layout(layout: str, dalle_dir: str, pretrained_backbone: str | None,
                 dataset: str, data_dir: str, split_file: str, out_dir: str,
                 n_calib: int, device: str, report: dict, flush=lambda: None,
                 fp32_tie_margin: float = 0.05, fp32_max_flips: int = 16) -> dict:
    """Probe one layout. `report` is mutated in place and `flush()` called after every measurement so a later
    failure never discards earlier quantitative evidence."""
    from get_ptq.trt_engine import TRTRunner, build_engine, dump_layer_precisions, layer_precision_counts, mb

    work = os.path.join(out_dir, layout)
    onnx_dir = os.path.join(work, "onnx")
    eng_dir = os.path.join(work, "engines")
    cal_dir = os.path.join(work, "calib")
    os.makedirs(onnx_dir, exist_ok=True)
    os.makedirs(eng_dir, exist_ok=True)

    adapter = GSSAdapter(
        code_root=None,
        dataset=dataset,
        vae_ckpt=os.path.join(dalle_dir, "decoder.pkl"),
        ckpt=None,
        stage_layout=layout,
        allow_untrained=True,
    )
    if pretrained_backbone and os.path.isfile(pretrained_backbone):
        if layout == "three_stage":
            info = adapter.parts["backbone"].backbone.load_pretrained(pretrained_backbone)
        else:
            info = adapter.parts["conditioner"].backbone.backbone.load_pretrained(pretrained_backbone)
        print(f"Loaded ResNet50-V1c pretrained weights ({layout}): dropped={info['dropped']}")

    train_ids = split_names(None, dataset, "train", split_file)[:n_calib]
    calib_imgs = np.stack([load_pair(data_dir, n)[0] for n in train_ids]).astype(np.float32)

    stage_reports = report
    stage_reports["calib_note"] = f"probe_subset_first_{len(train_ids)}_train_images"
    flush()
    onnx_paths = {}
    for st in adapter.stages:
        p = os.path.join(onnx_dir, f"{st.name}_fp32.onnx")
        export_stage_onnx(st, p, opset=17)
        onnx_paths[st.name] = p
        cc = concat_consumer_nodes(p)
        stage_reports[st.name] = {
            "onnx_mb": round(mb(p), 2),
            "concat_consumers_count": len(cc),
            "concat_consumers": cc,
            "float_exceptions": list(st.float_exceptions),
        }
        if st.float_exceptions:
            nodes_r, inits_r = resolve_fp32_exceptions(p, st.float_exceptions)   # strict: must exist in export
            stage_reports[st.name]["resolved_fp32_exceptions"] = {"nodes": nodes_r, "initializers": inits_r}
        flush()
        print(f"  Exported {st.name}: {mb(p):.1f} MB, Concat consumers={len(cc)} {cc[:4]}")

    calib_paths = make_stage_calibration(adapter, calib_imgs, cal_dir, device=device)
    for st in adapter.stages:
        stage_reports[st.name]["calib_file"] = os.path.basename(calib_paths[st.name])

    x0 = torch.from_numpy(calib_imgs[0:1]).to(device)
    for st in adapter.stages:
        st.module.to(device)
    with torch.no_grad():
        pt_pool = run_stage_chain(adapter.stages, {"image": x0}, check_finite=True, context="probe_pt_fp32")
        pt_raw_rgb = adapter.parts["decoder"].decode_rgb_255(pt_pool["tokens"]).cpu()
        head_mod = adapter.parts["conditioner"] if layout != "three_stage" else adapter.parts["head"]
        lg = head_mod.forward_logits(x0) if layout != "three_stage" else head_mod.forward_logits(
            pt_pool["f0"], pt_pool["f1"], pt_pool["f2"], pt_pool["f3"])
        t2 = torch.topk(lg, 2, dim=1).values
        pt_margin = (t2[:, 0] - t2[:, 1]).cpu()                      # (1, 56, 56)
        del lg, t2
    pt_pool_cpu = {k: v.cpu() for k, v in pt_pool.items()}
    for st in adapter.stages:
        st.module.cpu()
    del pt_pool
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for prec in ("fp32", "fp16", "int8"):
        t0 = time.time()
        eng_paths = {}
        for st in adapter.stages:
            src = onnx_paths[st.name]
            f_exc = st.float_exceptions
            if prec == "fp16":
                src = os.path.join(onnx_dir, f"{st.name}_fp16.onnx")
                modelopt_fp16(onnx_paths[st.name], src, nodes_to_exclude=f_exc,
                              calibration_data=calib_paths[st.name])
            elif prec == "int8":
                src = os.path.join(onnx_dir, f"{st.name}_int8_qdq.onnx")
                excl = resolve_fp32_exceptions(onnx_paths[st.name], f_exc)[0] if f_exc else []
                try:
                    modelopt_int8(
                        onnx_paths[st.name],
                        calib_paths[st.name],
                        src,
                        high_precision="fp32",
                        calibration_method="max",
                        calibration_eps=["cuda:0", "cpu"],
                        extra_args=(["--nodes_to_exclude", *excl] if excl else None),
                    )
                except Exception as exc:
                    if st.name == "head" and len(st.inputs) > 1 and is_multi_input_calib_failure(str(exc)):
                        stage_reports[st.name]["int8_conversion_error"] = str(exc)[-4000:]
                        flush()
                        raise HeadMultiInputCalibError(str(exc)) from exc
                    stage_reports[st.name]["int8_conversion_error"] = str(exc)[-4000:]
                    flush()
                    raise
                if f_exc:
                    stage_reports[st.name]["verified_fp32_initializers_int8"] = verify_fp32_exceptions(src, f_exc)

            eng = os.path.join(eng_dir, f"{st.name}_{prec}.engine")
            build_engine(src, eng, prec)
            dump_layer_precisions(eng, eng + ".layers.json")
            counts = layer_precision_counts(eng)
            stage_reports[st.name][f"trt_{prec}"] = {"engine_mb": round(mb(eng), 2), **counts}
            flush()
            if prec == "int8" and counts["int8_layers"] == 0:
                raise RuntimeError(f"Gate 5 FAIL: {layout}/{st.name} INT8 engine built with 0 Int8 layers!")
            eng_paths[st.name] = eng

        # Execute chain in a bounded scope so TRTRunner contexts are released before the next precision
        runners = {st.name: TRTRunner(eng_paths[st.name]) for st in adapter.stages}
        try:
            run_trt = _trt_stage_fn(runners)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            trt_pool = run_stage_chain(
                adapter.stages, {"image": x0}, runner=run_trt, check_finite=True, context=f"probe_{layout}_{prec}"
            )
            peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
            score_diff = float((trt_pool["score"].cpu() - pt_pool_cpu["score"]).abs().max().item())
            tok_flips = int((trt_pool["tokens"].cpu() != pt_pool_cpu["tokens"]).sum().item())
            flipped = (trt_pool["tokens"].cpu().squeeze(1) != pt_pool_cpu["tokens"].squeeze(1))
            flip_margins = pt_margin[flipped]
            max_flip_margin = float(flip_margins.max().item()) if flip_margins.numel() else 0.0
            mask_agree = float(((trt_pool["score"].cpu() > 0.5) == (pt_pool_cpu["score"] > 0.5)).float().mean().item())
            chain_rep = {
                "feasibility": "PASS",     # built, ran, finite, tokens in range with declared dtypes/shapes
                "build_and_run_sec": round(time.time() - t0, 2),
                "peak_infer_vram_mb": round(peak_vram_mb, 1),
                "tokens_dtype": str(trt_pool["tokens"].dtype),
                "tokens_min": int(trt_pool["tokens"].min().item()),
                "tokens_max": int(trt_pool["tokens"].max().item()),
                "tokens_flips_vs_pytorch_fp32": tok_flips,
                "pt_top2_margin_at_flips_max": max_flip_margin,
                "score_max_abs_vs_pytorch_fp32": score_diff,
                "mask_agreement_vs_pytorch_fp32": mask_agree,
                "score_finite": True,
                "pt_rgb_255_range": [float(pt_raw_rgb.min().item()), float(pt_raw_rgb.max().item())],
            }
            if prec == "fp32":
                ok = tok_flips <= fp32_max_flips and max_flip_margin <= fp32_tie_margin
                chain_rep["numerical_acceptance"] = {
                    "status": "PASS" if ok else "FAIL",
                    "criterion": f"flips <= {fp32_max_flips} AND every flipped token has PyTorch top-2 logit margin "
                                 f"<= {fp32_tie_margin} (near-tie); development defaults, not frozen thresholds",
                }
            else:
                chain_rep["numerical_acceptance"] = {
                    "status": "NOT_EVALUATED",
                    "note": "FP16/INT8 drift is measured here (flips, margins, score drift, mask agreement); "
                            "acceptance is judged on the full-test PTQ run, not this single-image probe",
                }
            stage_reports[f"chain_{prec}"] = chain_rep
            flush()   # persist the measurement BEFORE any acceptance failure is raised
            if prec == "fp32" and chain_rep["numerical_acceptance"]["status"] == "FAIL":
                raise RuntimeError(
                    f"Gate 5 FAIL: TRT FP32 flipped {tok_flips}/3136 tokens (max PyTorch margin at flips "
                    f"{max_flip_margin:.4f}); criterion: {chain_rep['numerical_acceptance']['criterion']}")
            print(f"  [{layout} / {prec}] feasibility PASS: tokens={chain_rep['tokens_dtype']} flips={tok_flips}/3136 "
                  f"margin@flips<={max_flip_margin:.4f} mask_agree={100*mask_agree:.2f}% "
                  f"score_max_abs={score_diff:.6f} vram={peak_vram_mb:.0f}MB")
        finally:
            runners.clear()
            del runners
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return stage_reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dalle_dir", required=True, help="directory containing encoder.pkl and decoder.pkl")
    ap.add_argument("--pretrained_backbone", default=None, help="optional path to resnet50_v1c-2cccc1ad.pth")
    ap.add_argument("--dataset", default="glas")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_calib", type=int, default=8, help="calibration subset size for fast Gate 5 probe")
    ap.add_argument("--max_recon_test", type=int, default=0, help="0 = full test split for GT reconstruction check")
    ap.add_argument("--fp32_tie_margin", type=float, default=0.05,
                    help="max PyTorch top-2 logit margin allowed at a TRT-FP32 flipped token (development default)")
    ap.add_argument("--fp32_max_flips", type=int, default=16, help="max TRT-FP32 token flips (development default)")
    ap.add_argument("--skip_trt", action="store_true", help="run only DALL-E + GT reconstruction checks (no TRT)")
    ap.add_argument("--test_fused_fallback", action="store_true",
                    help="also probe two_stage_fused_fallback even if three_stage succeeds")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    out_json = os.path.join(a.out, "probe_gss_deploy.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    check_dataset(None, a.dataset, a.data_dir, a.split_file)
    summary: dict = {
        "status": "running",
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    _flush_json(out_json, summary)

    try:
        summary["dalle"] = inspect_dalle_and_gather(a.dalle_dir, device)
        _flush_json(out_json, summary)

        summary["gt_reconstruction"] = probe_gt_tokenizer_reconstruction(
            a.dalle_dir, a.dataset, a.data_dir, a.split_file, device, max_images=a.max_recon_test
        )
        _flush_json(out_json, summary)

        if not a.skip_trt:
            print("[3/3] Probing 3-stage GSS TensorRT + ModelOpt pipeline (`backbone`, `head`, `decoder`)...")
            def _layout(name):
                rep: dict = {}
                summary[name] = {"status": "RUNNING", "details": rep}
                fl = lambda: _flush_json(out_json, summary)
                try:
                    probe_layout(name, a.dalle_dir, a.pretrained_backbone, a.dataset, a.data_dir,
                                 a.split_file, a.out, a.n_calib, device, rep, fl,
                                 fp32_tie_margin=a.fp32_tie_margin, fp32_max_flips=a.fp32_max_flips)
                except HeadMultiInputCalibError as exc:
                    summary[name].update(status="UNSUPPORTED_MULTI_INPUT_NPZ", error=str(exc)[-4000:],
                                         traceback=traceback.format_exc())
                    fl()
                    raise
                except Exception as exc:
                    summary[name].update(status="FAIL", error=str(exc)[-4000:], traceback=traceback.format_exc())
                    fl()
                    raise
                summary[name]["status"] = "FEASIBILITY_PASS"
                fl()

            try:
                _layout("three_stage")
                summary["recommended_stage_layout"] = "three_stage"
            except HeadMultiInputCalibError:
                print("  [three_stage] ModelOpt rejected multi-input head calibration; probing fused fallback.",
                      file=sys.stderr)
                a.test_fused_fallback = True

            if a.test_fused_fallback:
                print("[3b/3] Probing 2-stage fused fallback (`conditioner`, `decoder`)...")
                _layout("two_stage_fused_fallback")
                if summary.get("recommended_stage_layout") is None:
                    summary["recommended_stage_layout"] = "two_stage_fused_fallback"
                _flush_json(out_json, summary)

        summary["status"] = "FEASIBILITY_PASS"
        summary["scope"] = ("deployment feasibility + FP32 token/near-tie agreement on one image; FP16/INT8 "
                            "numerical acceptance is NOT established by this probe")
        _flush_json(out_json, summary)
        print(f"\nGate 5 probe FEASIBILITY_PASS (not a numerical acceptance of FP16/INT8) -> {out_json}")
    except Exception as exc:
        summary["status"] = "FAIL"
        summary["fatal_error"] = str(exc)
        summary["traceback"] = traceback.format_exc()
        _flush_json(out_json, summary)
        print(f"\nGate 5 probe FAILED (details saved to {out_json}):\n{summary['traceback']}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
