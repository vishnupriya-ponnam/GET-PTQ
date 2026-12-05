"""Collect every model's results into the paper tables (Table 1: main results, Table 2: stage ablation).

Reads each run folder's summary.csv + environment.csv (written by experiments.py, the cluster
version, or multistage.py) and writes CSV, Markdown and LaTeX (booktabs) tables.

Rules, so every model is compared the same way:
* only runs on the whole test set (n_test == n_test_full) are used; subsets are skipped
* copies such as "summary(1).csv" (older downloads) are ignored
* baseline = TensorRT FP32 engine of the same run; Δ, speedup and size ratio are relative to it
* if a model/dataset has more than one INT8 variant (e.g. GMS none vs concat_aware), the one
  named by --variant MODEL=VARIANT is used, otherwise "none"; the alternatives are listed

Example:
  python scripts/combine_results.py --roots results ~/Downloads/drive-download-*/ \
      --variant gms=concat_aware --out tables/
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

MODEL_NAMES = {"get": "GET", "gms": "GMS", "gss": "GSS", "medsegdiff_v2": "MedSegDiff-V2", "sdseg": "SDSeg"}
DATASET_NAMES = {"bus": "BUS", "busi": "BUSI", "glas": "GlaS", "kvasir-instrument": "Kvasir-Inst.", "ham10000": "HAM10000"}
MODEL_ORDER = ["get", "gms", "gss", "medsegdiff_v2", "sdseg"]
DATASET_ORDER = ["bus", "busi", "glas", "kvasir-instrument", "ham10000"]


def read_env(folder):
    p = os.path.join(folder, "environment.csv")
    if not os.path.isfile(p):
        return {}
    s = pd.read_csv(p, header=None, index_col=0).iloc[:, 0]
    return {str(k): str(v) for k, v in s.items()}


def discover(roots):
    runs = []
    for root in roots:
        for path in glob.glob(os.path.join(os.path.expanduser(root), "**", "summary.csv"), recursive=True):
            folder = os.path.dirname(path)
            env = read_env(folder)
            s = pd.read_csv(path)
            model = env.get("model") or (s["model"].iloc[0] if "model" in s else None)
            if not model or "fp32" not in set(s.config):
                print(f"skip (no model id or no FP32 row): {folder}")
                continue
            n_test, n_full = env.get("n_test"), env.get("n_test_full")
            if n_test and n_full and n_test != n_full:
                print(f"skip (test subset {n_test}/{n_full}): {folder}")
                continue
            runs.append({"model": model, "dataset": env.get("dataset"), "variant": env.get("int8_variant", "none"),
                         "eval_policy": env.get("eval_policy", ""), "gpu": env.get("gpu", ""),
                         "tensorrt": env.get("tensorrt", ""), "run_id": env.get("run_id", ""),
                         "seed": int(float(env.get("seed", 0) or 0)),
                         "folder": folder, "summary": s})
    return runs


def choose(runs, variant_pref):
    chosen = {}
    for r in runs:
        key = (r["model"], r["dataset"])
        want = variant_pref.get(r["model"], "none")
        cur = chosen.get(key)
        if cur is None:
            chosen[key] = r
        elif cur["variant"] != want and r["variant"] == want:
            chosen[key] = r
        elif cur["variant"] == r["variant"] and r["run_id"] > cur["run_id"]:
            chosen[key] = r  # newest run of the same variant
    for (m, d), r in sorted(chosen.items()):
        others = sorted({x["variant"] for x in runs if (x["model"], x["dataset"]) == (m, d)} - {r["variant"]})
        note = f" (also available: {', '.join(others)})" if others else ""
        print(f"{m:14s} {d:18s} variant={r['variant']:12s} {r['folder']}{note}")
    return chosen


def seed_table(runs):
    """Calibration-seed spread for every model / dataset / variant run with more than one seed
    (newest run per seed). SD is the sample SD over calibration selections, as in EXPERIMENTS.md."""
    best = {}
    for r in runs:
        k = (r["model"], r["dataset"], r["variant"], r["seed"])
        if k not in best or r["run_id"] > best[k]["run_id"]:
            best[k] = r
    rows = []
    groups = {}
    for (m, d, v, sd), r in best.items():
        groups.setdefault((m, d, v), []).append((sd, r))
    for (m, d, v), lst in sorted(groups.items()):
        if len(lst) < 2:
            continue
        for slug in ("fp16", "int8_all", "mix_int8_fp16"):
            vals = {sd: float(r["summary"].set_index("config").loc[slug, "dice_mean"]) * 100
                    for sd, r in lst if slug in set(r["summary"].config)}
            if not vals:
                continue
            x = pd.Series(vals)
            rows.append({"model": m, "dataset": d, "variant": v, "config": slug,
                         **{f"dice_seed{k}": round(val, 2) for k, val in sorted(vals.items())},
                         "mean": round(x.mean(), 2), "sd": round(x.std(ddof=1), 2) if len(x) > 1 else None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- rows in the paper's table layout
PAPER_DATASETS = ("bus", "busi", "glas", "kvasir-instrument")
PAPER_NAMES = {"get": "GET (Baseline)", "gms": "GMS", "gss": "GSS", "medsegdiff_v2": "MedSegDiff-V2", "sdseg": "SDSeg"}
T1_ROWS = [("FP32", "fp32", "none"), ("FP16", "fp16", "none"), ("INT8", "int8_all", "none"),
           ("INT8+FP16", "mix_int8_fp16", "none"), ("INT8$^\\dagger$", "int8_all", "concat_aware")]
T2_ROWS = {  # (label, slug, variant), stages in each model's order
    3: [("INT8 {0} only", "int8_enc", "none"), ("INT8 {1} only", "int8_etn", "none"),
        ("INT8 {1} only$^\\dagger$", "int8_etn", "concat_aware"), ("INT8 {2} only", "int8_dec", "none"),
        ("INT8 / FP16 / INT8", "mix_vae8_etn16", "none"), ("INT8 / FP16 / FP16", "mix_enc8_fp16", "none")],
    2: [("INT8 {0} only", "int8_{s0}", "none"), ("INT8 {1} only", "int8_{s1}", "none"),
        ("INT8 {1} only$^\\dagger$", "int8_{s1}", "concat_aware"), ("INT8 / FP16", "mix_{s0}8_{s1}16", "none"),
        ("FP16 / INT8", "mix_{s0}16_{s1}8", "none")]}
STAGE_WORDS = {"medsegdiff_v2": ("anchor network", "denoiser"), "sdseg": ("condition encoder", "UNet", "decoder"),
               "get": ("encoder", "ETN", "decoder"), "gms": ("encoder", "mapper", "decoder"),
               "gss": ("backbone", "head", "decoder")}


def newest_by(runs, seed):
    """{(model, dataset, variant): run} for one calibration seed, newest run of each."""
    out = {}
    for r in runs:
        if r["seed"] != seed:
            continue
        k = (r["model"], r["dataset"], r["variant"])
        if k not in out or r["run_id"] > out[k]["run_id"]:
            out[k] = r
    return out


def paper_row(label, slug, variant, model, by):
    """One LaTeX row: label & Size & Lat. & (Dice IoU HD95) x 4 datasets. Size and latency are the
    mean over the datasets that have the configuration (as in the paper); '--' where missing."""
    cells, sizes, lats, n = [], [], [], 0
    for d in PAPER_DATASETS:
        r = by.get((model, d, variant))
        s = r["summary"].set_index("config") if r else None
        if s is None or slug not in s.index:
            cells += ["--"] * 3
            continue
        x = s.loc[slug]
        n += 1
        cells += [f"{100 * x.dice_mean:.2f}", f"{100 * x.iou_mean:.2f}", f"{x.hd95_mean:.2f}"]
        if "engine_mb_total" in x and pd.notna(x.engine_mb_total):
            sizes.append(float(x.engine_mb_total))
        lats.append(float(x.latency_total_ms))
    if not n:
        return None
    size = f"{np.mean(sizes):.1f}" if sizes else "--"
    lat = f"{np.mean(lats):.2f}"
    note = "" if n == len(PAPER_DATASETS) else f"  % only {n}/4 datasets"
    return " & ".join([label, size, lat, *cells]) + r" \\" + note


def paper_rows(all_runs, models, seed=0):
    by = newest_by(all_runs, seed)
    t1, t2 = [], []
    for m in models:
        words = STAGE_WORDS.get(m)
        t1.append(f"% {PAPER_NAMES.get(m, m)}")
        t2.append(f"% {PAPER_NAMES.get(m, m)}")
        for label, slug, variant in T1_ROWS:
            r = paper_row(label, slug, variant, m, by)
            if r:
                t1.append(r)
        if words and len(words) in T2_ROWS:
            s0, s1 = (("highway", "denoiser") if m == "medsegdiff_v2" else (None, None))
            for label, slug, variant in T2_ROWS[len(words)]:
                r = paper_row(label.format(*words), slug.format(s0=s0, s1=s1), variant, m, by)
                if r:
                    t2.append(r)
    return "\n".join(t1) + "\n", "\n".join(t2) + "\n"


def row(s, slug):
    s = s.set_index("config")
    return s.loc[slug] if slug in s.index else None


def table1(chosen):
    rows = []
    for (m, d), r in chosen.items():
        s = r["summary"]
        f32, f16, i8 = row(s, "fp32"), row(s, "fp16"), row(s, "int8_all")
        mix = row(s, "mix_int8_fp16")
        rec = {"model": m, "dataset": d, "variant": r["variant"], "gpu": r["gpu"], "tensorrt": r["tensorrt"],
               "n_images": int(f32.n_images)}
        for tag, x in (("fp32", f32), ("fp16", f16), ("int8", i8), ("int8fp16", mix)):
            if x is None:
                continue
            rec[f"{tag}_dice"] = 100 * x.dice_mean
            rec[f"{tag}_hd95"] = x.hd95_mean
            rec[f"{tag}_ddice"] = 100 * x.delta_dice_vs_fp32
            rec[f"{tag}_agree"] = x.mask_agreement_dice
            rec[f"{tag}_ms"] = x.latency_total_ms
            rec[f"{tag}_speedup"] = x.speedup_vs_fp32
            rec[f"{tag}_mb"] = x.engine_mb_total
            rec[f"{tag}_size_ratio"] = x.size_ratio_vs_fp32
        rows.append(rec)
    t = pd.DataFrame(rows)
    t["_m"] = t.model.map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    t["_d"] = t.dataset.map({d: i for i, d in enumerate(DATASET_ORDER)}).fillna(99)
    return t.sort_values(["_m", "_d"]).drop(columns=["_m", "_d"]).reset_index(drop=True)


def table2(chosen):
    """Stage ablation: ΔDice (pp) and speedup for every configuration, per model and dataset."""
    rows = []
    for (m, d), r in chosen.items():
        for _, x in r["summary"].iterrows():
            if x.config in ("pytorch_fp32", "fp32"):
                continue
            rows.append({"model": m, "dataset": d, "config": x.config, "label": x.label,
                         "ddice_pp": 100 * x.delta_dice_vs_fp32, "agree": x.mask_agreement_dice,
                         "speedup": x.speedup_vs_fp32, "engine_mb": x.engine_mb_total,
                         "wilcoxon_p": x.get("wilcoxon_p_dice", float("nan"))})
    return pd.DataFrame(rows)


def latex_table1(t):
    L = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{llccc ccc ccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{Dice (\%)} & \multicolumn{3}{c}{Latency (ms) / speedup} & \multicolumn{3}{c}{Engine size (MB)} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
         r"Model & Dataset & FP32 & FP16 & INT8 & FP32 & FP16 & INT8 & FP32 & FP16 & INT8 \\", r"\midrule"]
    prev = None
    for _, r in t.iterrows():
        name = MODEL_NAMES.get(r.model, r.model) if r.model != prev else ""
        if prev is not None and r.model != prev:
            L.append(r"\midrule")
        prev = r.model

        def d(tag):
            if pd.isna(r.get(f"{tag}_dice")):
                return "--"
            return f"{r[f'{tag}_dice']:.2f}" + ("" if tag == "fp32" else f" ({r[f'{tag}_ddice']:+.2f})")

        def ms(tag):
            if pd.isna(r.get(f"{tag}_ms")):
                return "--"
            return f"{r[f'{tag}_ms']:.1f}" + ("" if tag == "fp32" else f" / {r[f'{tag}_speedup']:.2f}$\\times$")

        def mb(tag):
            return "--" if pd.isna(r.get(f"{tag}_mb")) else f"{r[f'{tag}_mb']:.1f}"

        L.append(f"{name} & {DATASET_NAMES.get(r.dataset, r.dataset)} & {d('fp32')} & {d('fp16')} & {d('int8')} & "
                 f"{ms('fp32')} & {ms('fp16')} & {ms('int8')} & {mb('fp32')} & {mb('fp16')} & {mb('int8')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{TensorRT FP32, FP16 and INT8 (all stages) on each model and dataset. "
          r"Parentheses: change in Dice vs.\ the FP32 engine (pp). Latency is the median end-to-end time per image "
          r"at batch size 1 on one Tesla T4; speedup and size are relative to the FP32 engine.}",
          r"\label{tab:main}", r"\end{table*}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--variant", nargs="*", default=[], help="MODEL=VARIANT, e.g. gms=concat_aware")
    ap.add_argument("--seed", type=int, default=0, help="calibration seed for the main tables")
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    pref = dict(v.split("=", 1) for v in a.variant)
    all_runs = [r for r in discover(a.roots) if not re.search(r"\(\d+\)", r["folder"])]
    runs = [r for r in all_runs if r["seed"] == a.seed]
    chosen = choose(runs, pref)
    os.makedirs(a.out, exist_ok=True)
    models = sorted({r["model"] for r in all_runs}, key=lambda m: list(PAPER_NAMES).index(m)
                    if m in PAPER_NAMES else 99)
    p1, p2 = paper_rows(all_runs, models, a.seed)
    for name, txt in (("paper_table1_rows.tex", p1), ("paper_table2_rows.tex", p2)):
        with open(os.path.join(a.out, name), "w") as f:
            f.write("% columns: precision & Size(MB) & Lat.(ms) & BUS Dice IoU HD95 & BUSI ... & GlaS ... & Kvasir ...\n" + txt)
    t3 = seed_table(all_runs)
    if len(t3):
        t3.to_csv(os.path.join(a.out, "table3_calibration_seeds.csv"), index=False)
        print(t3.to_string(index=False))
    os.makedirs(a.out, exist_ok=True)
    t1, t2 = table1(chosen), table2(chosen)
    t1.to_csv(os.path.join(a.out, "table1_main.csv"), index=False)
    t2.to_csv(os.path.join(a.out, "table2_stage_ablation.csv"), index=False)
    with open(os.path.join(a.out, "table1_main.tex"), "w") as f:
        f.write(latex_table1(t1))
    cols = ["model", "dataset", "variant", "fp32_dice", "fp16_dice", "int8_dice", "int8_ddice", "int8_agree",
            "fp32_ms", "int8_ms", "int8_speedup", "fp32_mb", "int8_mb", "int8_size_ratio"]
    md = t1[[c for c in cols if c in t1]].round(3).to_markdown(index=False)
    with open(os.path.join(a.out, "table1_main.md"), "w") as f:
        f.write(md + "\n")
    print("\n" + md)
    missing = [(m, d) for m in MODEL_ORDER for d in DATASET_ORDER[:4] if (m, d) not in chosen]
    if missing:
        print("\nstill missing:", ", ".join(f"{m}/{d}" for m, d in missing))
    print(f"\nwrote {a.out}/table1_main.(csv|md|tex), table2_stage_ablation.csv")


if __name__ == "__main__":
    main()
