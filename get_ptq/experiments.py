"""Run a model (GET, GMS, ...) under several precision configurations on the WHOLE test set.

For every configuration we record, per test image: Dice, IoU, HD95 against the
ground truth, plus how much the mask changed relative to the FP32 TensorRT mask.
We also record per-stage latency and engine size, and save every predicted mask so
the qualitative figures can be made (or remade) later.

The notebook and the CLI both call run_experiments(); model-specific logic lives in the
adapters (get_ptq/models), never here.
"""
from __future__ import annotations

import json
import os
import platform
import time
import traceback
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from tqdm.auto import tqdm

from .data import check_dataset, load_pair, resolve_split_file, split_names
from .manifest import (acquire_run_lock, array_sha256, build_identity, check_or_write, seal_artifact, verify_artifact,
                       write_run_manifest)
from .metrics import all_metrics, dice_iou
from .models import build_adapter
from .models.base import file_identity, run_stage_chain, three_stage_recipes, validate_recipes
from .quantize import (INT8_VARIANTS, concat_consumer_nodes, export_stage_onnx, make_stage_calibration,
                       modelopt_fp16, modelopt_int8)

ONNX_OPSET = 17

# slug: (label, stage-1 precision, stage-2 precision, stage-3 precision)
# precisions: fp32 | fp16 | int8 (INT8 Q/DQ, other layers FP32) | int8_fp16 (INT8 Q/DQ, other layers FP16)
# These are the GET recipes; each model adapter carries its own (relabelled) copy.
DEFAULT_CONFIGS = three_stage_recipes()


def _free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _seal_validated_onnx(path, float_exceptions):
    """Reject failed conversions before they become sealed cache entries."""
    from .quantize import require_embedded_onnx, verify_fp32_exceptions
    try:
        require_embedded_onnx(path)
        if float_exceptions:
            verify_fp32_exceptions(path, float_exceptions)
        seal_artifact(path)
    except Exception:
        for candidate in (path, path + ".sha256"):
            if os.path.isfile(candidate):
                os.remove(candidate)
        raise


def _prepare_engines(adapter, configs, onnx_dir, engine_dir, calib_dir, train_images,
                     calib_method, log, device="cuda", int8_variant="none"):
    """Export ONNX, quantize and build every (stage, precision) engine the configs need."""
    from .trt_engine import build_engine, dump_layer_precisions, layer_precision_counts, mb
    from .quantize import (autocast_calibration_policy, exception_op_types, resolve_fp32_exceptions,
                           verify_fp32_exceptions)

    names = adapter.stage_names
    needed = sorted({(st, prec) for _, *precs in configs.values() for st, prec in zip(names, precs)})
    os.makedirs(onnx_dir, exist_ok=True)
    os.makedirs(engine_dir, exist_ok=True)

    onnx_fp32 = {}
    for stage in adapter.stages:
        path = os.path.join(onnx_dir, f"{stage.name}_fp32.onnx")
        if not os.path.isfile(path):
            log(f"Exporting {stage.name} to ONNX")
            export_stage_onnx(stage, path, ONNX_OPSET)
            _seal_validated_onnx(path, stage.float_exceptions)
        else:
            verify_artifact(path)
        if stage.float_exceptions:   # strict: every declared FP32 exception must exist in the exported graph
            resolve_fp32_exceptions(path, stage.float_exceptions)
        onnx_fp32[stage.name] = path

    stage_by_name = {st.name: st for st in adapter.stages}
    has_int_stage_input = any(s.dtype != "float32" for st in adapter.stages for s in st.inputs)
    calib = None
    if any(p.startswith("int8") for _, p in needed) or (
        has_int_stage_input and any(p == "fp16" for _, p in needed)
    ):
        log(f"Making calibration sets from {len(train_images)} unlabeled training images")
        calib = make_stage_calibration(adapter, train_images, calib_dir, device=device)

    engines, info = {}, []
    for part, prec in needed:
        src = onnx_fp32[part]
        f_exc = stage_by_name[part].float_exceptions
        if prec == "fp16":
            src = os.path.join(onnx_dir, f"{part}_fp16.onnx")
            if not os.path.isfile(src):
                log(f"ModelOpt AutoCast to FP16: {part}")
                cal_path = calib[part] if (calib and part in calib) else None
                modelopt_fp16(onnx_fp32[part], src, nodes_to_exclude=f_exc, calibration_data=cal_path)
                _seal_validated_onnx(src, f_exc)
            else:
                verify_artifact(src)
                if f_exc:
                    verify_fp32_exceptions(src, f_exc)
        elif prec.startswith("int8"):
            hp = "fp16" if prec == "int8_fp16" else "fp32"
            vtag = "" if int8_variant == "none" else f"_{int8_variant}"
            src = os.path.join(onnx_dir, f"{part}_{prec}_{calib_method}{vtag}_qdq.onnx")
            if not os.path.isfile(src):
                excluded_nodes = []
                if f_exc:
                    excluded_nodes.extend(resolve_fp32_exceptions(onnx_fp32[part], f_exc)[0])
                if int8_variant == "concat_aware":
                    cc_nodes = concat_consumer_nodes(onnx_fp32[part])
                    with open(os.path.join(onnx_dir, f"{part}{vtag}_excluded_nodes.json"), "w") as f:
                        json.dump(cc_nodes, f, indent=1)
                    log(f"INT8 variant concat_aware: {part}: {len(cc_nodes)} Concat-consuming node(s) left unquantized")
                    excluded_nodes.extend(cc_nodes)
                excluded_nodes = sorted(set(excluded_nodes))
                extra = ["--nodes_to_exclude", *excluded_nodes] if excluded_nodes else None
                fp16_ops = exception_op_types(onnx_fp32[part], f_exc) if hp == "fp16" and f_exc else None
                if fp16_ops:
                    log(f"keeping {fp16_ops} in FP32 under the FP16 high precision ({part})")
                log(f"ModelOpt INT8 ({calib_method} calibration, {hp} for other layers): {part}")
                modelopt_int8(onnx_fp32[part], calib[part], src, high_precision=hp,
                              calibration_method=calib_method,
                              calibration_eps=["cuda:0", "cpu"] if device == "cuda" else ["cpu"],
                              extra_args=extra, fp16_exclude_op_types=fp16_ops, float_exceptions=f_exc)
                _seal_validated_onnx(src, f_exc)
            else:
                verify_artifact(src)
            if f_exc:
                verify_fp32_exceptions(src, f_exc)
        tag = f"{prec}_{calib_method}{'' if int8_variant == 'none' else '_' + int8_variant}" if prec.startswith("int8") else prec
        eng = os.path.join(engine_dir, f"{part}_{tag}.engine")
        if not os.path.isfile(eng):
            log(f"Building TensorRT engine: {part} {prec}")
            t0 = time.time()
            build_engine(src, eng, prec)
            seal_artifact(eng)
            log(f"   done in {time.time() - t0:.0f} s, {mb(eng):.1f} MB")
        else:
            verify_artifact(eng)
        dump_layer_precisions(eng, eng + ".layers.json")
        engines[(part, prec)] = eng
        selection = autocast_calibration_policy([stage_by_name[part]], len(train_images))["samples_by_stage"][part]
        info.append({"part": part, "precision": prec, "engine_mb": mb(eng),
                     "fp16_selection_samples": selection if prec == "fp16" and calib else None,
                     "int8_calibration_samples": len(train_images) if prec.startswith("int8") else None,
                     **layer_precision_counts(eng)})
    return engines, pd.DataFrame(info)


def _trt_stage_fn(runners):
    """runner(stage, inputs) for run_stage_chain, driving one TRTRunner per stage.

    Validates declared input/output names unless the engine was exported via legacy single-IO
    `export_onnx` (`['input'] -> ['output']`).
    """
    def run(stage, ins):
        r = runners[stage.name]
        expected_in = [s.name for s in stage.inputs]
        if set(r.inputs) == set(expected_in):
            feeds = {s.name: t for s, t in zip(stage.inputs, ins)}
        elif r.inputs == ["input"] and len(ins) == 1:
            feeds = {"input": ins[0]}
        else:
            raise ValueError(f"{stage.name}: engine inputs {r.inputs} != stage spec {expected_in}")
        outs = r.run(feeds)
        expected_out = [s.name for s in stage.outputs]
        if set(r.outputs) == set(expected_out):
            return tuple(outs[s.name] for s in stage.outputs)
        if r.outputs == ["output"] and len(expected_out) == 1:
            return (outs["output"],)
        raise ValueError(f"{stage.name}: engine outputs {r.outputs} != stage spec {expected_out}")
    return run


def _check_finite(t, slug, case, stage="final output"):
    if not torch.isfinite(t.float()).all():
        raise RuntimeError(f"non-finite values in {stage}: config={slug!r} case={case!r}. "
                           "eval_policy='v2' refuses to replace NaN/Inf with numbers.")


def _pytorch_top2_margins(stages, in_name, test_imgs, test_names, device, strict_finite):
    """Per-image FP32 top-2 head-logit margin map (N, H, W), streamed so 8192-ch logits are never stored.

    Runs the stages before the logit-producing stage, then `forward_logits` on it. Handles the 3-stage
    layout (head stage owns `forward_logits`) and the fused 2-stage layout (module.forward_logits on the
    conditioner). Scoped in its own function so every GPU intermediate is released on return.
    Returns None when no stage exposes logits.
    """
    target = next((st for st in stages if hasattr(st.module, "forward_logits")), None)
    if target is None:
        return None
    margins = []
    with torch.no_grad():
        for i, name in enumerate(test_names):
            pool = {in_name: torch.from_numpy(test_imgs[i].astype(np.float32))[None].to(device)}
            for st in stages:
                ins = tuple(pool[s.name] for s in st.inputs)
                if st is target:
                    lg = st.module.forward_logits(*ins)
                    _check_finite(lg, "pytorch_fp32", name, stage=f"{st.name}/logits") if strict_finite else None
                    top2 = torch.topk(lg, k=2, dim=1).values
                    margins.append((top2[:, 0] - top2[:, 1]).squeeze(0).cpu().numpy().astype(np.float32))
                    break
                for spec, t in zip(st.outputs, st(*ins)):
                    pool[spec.name] = t
    return np.stack(margins) if margins else None


def run_experiments(get_root: str, dataset: str, data_dir: str, vae_ckpt: str, out_dir: str,
                    work_dir: str | None = None, configs: dict | None = None, n_calib: int = 64,
                    calib_method: str = "max", seed: int = 0, max_test: int | None = None,
                    latency_iters: int = 100, verbose: bool = True, device: str = "cuda",
                    *, model: str = "get", adapter=None, ckpt: str | None = None,
                    split_file: str | None = None, eval_policy: str = "v1",
                    timing_protocol: str = "v1", stream: str = "default",
                    int8_variant: str = "none") -> dict:
    """Full pipeline. Returns a dict of DataFrames; also writes CSVs and predictions to out_dir.

    get_root is the model's code root (GET repo for model='get', GMS repo for model='gms').
    eval_policy  v1: NaN/Inf replaced by 0/1/0 before thresholding (as in the GET runs so far)
                 v2: any non-finite output raises with config/case context
    timing_protocol v1: median of 100 runs on the first test image (as in the GET runs so far)
                    v2: five independent trials of the same, with the spread reported
    stream       'default' (v1) or 'private' CUDA stream for TensorRT execution
    """
    from .trt_engine import TRTRunner, median_latency_ms, repeated_latency_ms

    if eval_policy not in ("v1", "v2") or timing_protocol not in ("v1", "v2"):
        raise ValueError("eval_policy and timing_protocol must be 'v1' or 'v2'")
    if int8_variant not in INT8_VARIANTS:
        raise ValueError(f"int8_variant must be one of {INT8_VARIANTS}")
    log = print if verbose else (lambda *a, **k: None)
    run_id = time.strftime("%Y%m%dT%H%M%S")
    os.makedirs(out_dir, exist_ok=True)

    adapter = adapter or build_adapter(model, get_root, dataset, vae_ckpt, ckpt)
    configs = configs or adapter.recipes
    if "fp32" not in configs:
        configs = OrderedDict([("fp32", adapter.recipes["fp32"]), *configs.items()])
    validate_recipes(adapter, configs)
    stages, names = adapter.stages, adapter.stage_names
    work_dir = work_dir or os.path.join(out_dir, "_work")

    # True FP32 everywhere (same rule as the replication notebook)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # ---------------------------------------------------------------- data
    check_dataset(get_root, dataset, data_dir, split_file)
    test_names = split_names(get_root, dataset, "test", split_file)
    if max_test:
        test_names = test_names[:max_test]
    train_names = split_names(get_root, dataset, "train", split_file)
    rng = np.random.RandomState(seed)
    calib_names = [train_names[i] for i in rng.permutation(len(train_names))[:n_calib]]
    log(f"{adapter.name}/{dataset}: {len(test_names)} test images, {len(calib_names)} calibration images (from train split)")

    test_imgs, test_gts = [], []
    for n in tqdm(test_names, desc="Loading test set", disable=not verbose):
        img, gt = load_pair(data_dir, n)
        test_imgs.append(img.astype(np.float16) if len(test_names) > 500 else img)
        test_gts.append(gt)
    train_images = np.stack([load_pair(data_dir, n)[0] for n in calib_names]).astype(np.float32)

    # ---------------------------------------------------------------- engines (cache validated by manifest)
    resolved_split = resolve_split_file(get_root, dataset, split_file)
    identity = build_identity(adapter, calib_names, calib_method, seed, ONNX_OPSET, n_calib, configs,
                              extra={"split_file": file_identity(resolved_split),
                                     "calibration_data_sha256": array_sha256(train_images)},
                              int8_variant=int8_variant)
    with acquire_run_lock(work_dir):
        check_or_write(work_dir, identity, log)
        engines, engine_info = _prepare_engines(
            adapter, configs, os.path.join(work_dir, "onnx"), os.path.join(work_dir, "engines"),
            os.path.join(work_dir, "calib"), train_images, calib_method, log, device, int8_variant)
    engine_info.to_csv(os.path.join(out_dir, "engines.csv"), index=False)

    in_name, out_name = adapter.input_spec.name, adapter.output_spec.name
    has_tokens = any(s.name == "tokens" for st in stages for s in st.outputs)
    preds = OrderedDict()
    token_grids = OrderedDict()
    per_image = []
    latency_rows = []

    strict_finite = (eval_policy == "v2")

    def run_chain(chain_pool, slug):
        out, toks = [], []
        for i, n in enumerate(tqdm(test_names, desc=slug, disable=not verbose)):
            x = torch.from_numpy(test_imgs[i].astype(np.float32))[None].to(device)
            pool = chain_pool(x, case=f"{slug}:{n}")
            score = pool[out_name]
            if strict_finite:
                _check_finite(score, slug, n)
            else:
                score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0)
            out.append(adapter.binarize(score).squeeze().cpu().numpy().astype(np.uint8))
            if has_tokens and "tokens" in pool:
                toks.append(pool["tokens"].squeeze().cpu().numpy().astype(np.int32))
        if toks:
            token_grids[slug] = np.stack(toks)
        return np.stack(out)

    def time_chain(chain, x):
        if timing_protocol == "v2":
            t = repeated_latency_ms(chain, x, iters=latency_iters)
            return {"latency_total_ms": t["median"], "latency_total_ms_min": t["min"],
                    "latency_total_ms_max": t["max"], "latency_total_ms_std": t["std"]}
        return {"latency_total_ms": median_latency_ms(chain, x, iters=latency_iters)}

    x0 = torch.from_numpy(test_imgs[0].astype(np.float32))[None].to(device)

    # ---------------------------------------------------------------- PyTorch FP32 reference
    for st in stages:
        st.module.to(device)

    @torch.no_grad()
    def torch_pool(x, case="pytorch_fp32"):
        return run_stage_chain(stages, {in_name: x}, check_finite=strict_finite, context=case)

    @torch.no_grad()
    def torch_chain(x):
        return run_stage_chain(stages, {in_name: x}, validate=False)[out_name]

    preds["pytorch_fp32"] = run_chain(torch_pool, "pytorch_fp32")
    latency_rows.append({"config": "pytorch_fp32", **time_chain(torch_chain, x0)})
    # For GSS-like models with discrete head logits, compute per-image FP32 top-2 logit margin once in a
    # streaming pass (~0.01 MB per image instead of storing 8192-ch logits) so token flip margins can be logged!
    pt_top2_margins = None
    if has_tokens:
        pt_top2_margins = _pytorch_top2_margins(stages, in_name, test_imgs, test_names, device, strict_finite)

    del torch_pool, torch_chain
    for st in stages:
        st.module.cpu()
    _free_gpu()

    # ---------------------------------------------------------------- TensorRT configurations
    def _eval_trt_config(slug, precs):
        runners = {n: TRTRunner(engines[(n, p)], stream=stream) for n, p in zip(names, precs)}
        trt_fn = _trt_stage_fn(runners)
        try:
            @torch.no_grad()
            def chain_pool(x, case=slug):
                return run_stage_chain(stages, {in_name: x}, runner=trt_fn,
                                       check_finite=strict_finite, context=case)

            @torch.no_grad()
            def chain(x):
                return run_stage_chain(stages, {in_name: x}, runner=trt_fn, validate=False)[out_name]

            p_arr = run_chain(chain_pool, slug)
            row = {"config": slug}
            with torch.no_grad():
                pool = run_stage_chain(stages, {in_name: x0}, runner=trt_fn,
                                       check_finite=strict_finite, context=f"{slug}:timing")
            for st in stages:
                ins = tuple(pool[s.name] for s in st.inputs)
                row[f"latency_{st.name}_ms"] = median_latency_ms(
                    lambda _x, st=st, ins=ins: trt_fn(st, ins), x0, iters=latency_iters
                )
            row.update(time_chain(chain, x0))
            return p_arr, row
        finally:
            runners.clear()

    for slug, (label, *precs) in configs.items():
        preds[slug], row = _eval_trt_config(slug, precs)
        latency_rows.append(row)
        import gc
        gc.collect()
        _free_gpu()

    # ---------------------------------------------------------------- metrics
    ref = preds["fp32"]
    for slug, P in preds.items():
        for i, n in enumerate(test_names):
            m = all_metrics(P[i], test_gts[i])
            agree, _ = dice_iou(P[i], ref[i])
            if P[i].sum() == 0 and ref[i].sum() == 0:
                agree = 1.0
            per_image.append({"config": slug, "name": n, **m, "agreement_dice_vs_fp32": agree,
                              "pixels_changed_vs_fp32": int((P[i] != ref[i]).sum())})
    per_image = pd.DataFrame(per_image)

    labels = {"pytorch_fp32": ("PyTorch FP32 (reference)", *(["pytorch"] * len(names))), **configs}
    lat = pd.DataFrame(latency_rows).set_index("config")
    sizes = engine_info.set_index(["part", "precision"])["engine_mb"]
    fp32_rows = per_image[per_image.config == "fp32"].set_index("name")
    rows = []
    for slug in preds:
        g = per_image[per_image.config == slug].set_index("name")
        label, *precs = labels[slug]
        r = {"config": slug, "label": label, **dict(zip(names, precs)),
             "n_images": len(g),
             "dice_mean": g.dice.mean(), "dice_std": g.dice.std(ddof=1),
             "iou_mean": g.iou.mean(), "iou_std": g.iou.std(ddof=1),
             "hd95_mean": g.hd95.mean(), "hd95_std": g.hd95.std(ddof=1),
             "delta_dice_vs_fp32": g.dice.mean() - fp32_rows.dice.mean(),
             "delta_hd95_vs_fp32": g.hd95.mean() - fp32_rows.hd95.mean(),
             "mask_agreement_dice": g.agreement_dice_vs_fp32.mean(),
             "images_changed": int((g.pixels_changed_vs_fp32 > 0).sum()),
             "pct_pixels_changed": 100 * g.pixels_changed_vs_fp32.sum() / (len(g) * 224 * 224)}
        diff = (g.dice - fp32_rows.dice).values
        r["wilcoxon_p_dice"] = (float(wilcoxon(diff).pvalue) if slug != "fp32" and np.any(diff != 0)
                                else np.nan)
        r.update(lat.loc[slug].dropna().to_dict())
        if slug != "pytorch_fp32":
            r["engine_mb_total"] = sum(sizes[(n, p)] for n, p in zip(names, precs))
        r.update({"model": adapter.name, "eval_policy": eval_policy, "timing_protocol": timing_protocol,
                  "int8_variant": int8_variant, "run_id": run_id})
        rows.append(r)
    summary = pd.DataFrame(rows)
    base = summary.set_index("config").loc["fp32"]
    summary["speedup_vs_fp32"] = base["latency_total_ms"] / summary["latency_total_ms"]
    summary["size_ratio_vs_fp32"] = base["engine_mb_total"] / summary["engine_mb_total"]

    # ---------------------------------------------------------------- save
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    per_image.to_csv(os.path.join(out_dir, "per_image.csv"), index=False)
    if token_grids and "fp32" in token_grids:
        tok_ref = token_grids["fp32"]
        tok_rows = []
        for slug, T in token_grids.items():
            for i, n in enumerate(test_names):
                flip_mask = (T[i] != tok_ref[i])
                flips = int(flip_mask.sum())
                total = int(T[i].size)
                row_tok = {
                    "config": slug,
                    "name": n,
                    "run_id": run_id,
                    "token_grid_total": total,
                    "tokens_flipped_vs_fp32": flips,
                    "token_agreement_vs_fp32": 1.0 - (flips / total),
                    "tokens_unique": int(np.unique(T[i]).size),
                    "tokens_min": int(T[i].min()),
                    "tokens_max": int(T[i].max()),
                }
                if pt_top2_margins is not None:
                    m_grid = pt_top2_margins[i]
                    row_tok["fp32_top2_margin_all_median"] = float(np.median(m_grid))
                    row_tok["fp32_top2_margin_at_flips_median"] = (
                        float(np.median(m_grid[flip_mask])) if flips > 0 else np.nan
                    )
                    row_tok["fp32_top2_margin_at_flips_max"] = (
                        float(np.max(m_grid[flip_mask])) if flips > 0 else np.nan
                    )
                tok_rows.append(row_tok)
        pd.DataFrame(tok_rows).to_csv(os.path.join(out_dir, "token_diagnostics.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "predictions.npz"), names=np.array(test_names),
                        gt=np.packbits(np.stack(test_gts), axis=-1),
                        **{k: np.packbits(v, axis=-1) for k, v in preds.items()})
    n_full = len(split_names(get_root, dataset, "test", split_file))
    env = {"model": adapter.name, "stages": ",".join(names),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "torch": torch.__version__, "python": platform.python_version(),
           "dataset": dataset, "n_test": len(test_names), "n_test_full": n_full, "n_calib": len(calib_names),
           "calib_method": calib_method, "seed": seed, "eval_policy": eval_policy,
           "timing_protocol": timing_protocol, "stream": stream, "int8_variant": int8_variant,
           "run_id": run_id}
    try:
        import tensorrt
        env["tensorrt"] = tensorrt.__version__
        import modelopt
        env["modelopt"] = modelopt.__version__
    except Exception:
        pass
    pd.Series(env).to_csv(os.path.join(out_dir, "environment.csv"), header=False)
    write_run_manifest(out_dir, {"run_id": run_id, "env": env, "model": adapter.identity(),
                                 "configs": {k: list(v) for k, v in configs.items()},
                                 "test_ids": test_names, "calib_ids": calib_names,
                                 "subset": bool(max_test)})
    log(f"Saved results to {out_dir}")
    return {"summary": summary, "per_image": per_image, "engines": engine_info, "env": env}


def _worker(q, kwargs):
    try:
        q.put(("ok", run_experiments(**kwargs)))
    except BaseException:  # noqa: BLE001 - report any failure to the parent
        q.put(("err", traceback.format_exc()))


def run_isolated(**kwargs) -> dict:
    """run_experiments in a fresh (spawned) process.

    Use this when switching models inside one notebook session: GET and GMS both import a top-level
    `networks` package, and already-imported modules would otherwise leak between them.
    """
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(q, kwargs))
    p.start()
    status, payload = q.get()
    p.join()
    if status != "ok":
        raise RuntimeError("isolated run failed:\n" + payload)
    return payload


def load_predictions(out_dir: str) -> dict:
    """Read predictions.npz back as {config: (N, 224, 224) uint8} plus names and gt."""
    z = np.load(os.path.join(out_dir, "predictions.npz"))
    out = {"names": list(z["names"])}
    for k in z.files:
        if k != "names":
            out[k] = np.unpackbits(z[k], axis=-1)[..., :224]
    return out
