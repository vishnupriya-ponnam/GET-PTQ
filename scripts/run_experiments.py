"""Command-line version of the notebook. One CLI for every model (GET, GMS, ...).

Existing GET call (unchanged):
  python scripts/run_experiments.py --get_root ../GET --dataset busi \
      --vae_ckpt ../GET/SD-VAE-weight/768-v-ema-first-stage-VAE.ckpt --out results/busi

GMS (--get_root / --code_root is the model's code repo):
  python scripts/run_experiments.py --model gms --code_root ../GMS --dataset busi \
      --data_dir ../GET/Dataset/busi --vae_ckpt ../GET/SD-VAE-weight/768-v-ema-first-stage-VAE.ckpt \
      --out results/gms/busi

Options added with the multi-model support: --model, --code_root, --ckpt, --split_file, --seed,
--eval_policy, --timing_protocol, --stream. Defaults keep the earlier GET behaviour.
"""
import argparse
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from get_ptq.experiments import run_experiments  # noqa: E402
from get_ptq.models import MODELS, build_adapter  # noqa: E402
from get_ptq.report import summary_markdown  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="get", choices=MODELS)
    ap.add_argument("--get_root", help="model code root (kept for GET; same as --code_root)")
    ap.add_argument("--code_root", help="model code root (GET repo, GMS repo, ...)")
    ap.add_argument("--dataset", default="busi")
    ap.add_argument("--data_dir", help="default: <code_root>/Dataset/<dataset>")
    ap.add_argument("--vae_ckpt", required=True)
    ap.add_argument("--ckpt", help="mapping-network checkpoint (default: the one named in the model's valid config)")
    ap.add_argument("--split_file", help="train/test split pickle (default: the model repo's own)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work_dir", help="ONNX/engine cache (default: <out>/_work); must be fresh per model/checkpoint/stack")
    ap.add_argument("--configs", nargs="*", default=None,
                    help="subset of the model's recipes (default: all); fp32 is always included")
    ap.add_argument("--n_calib", type=int, default=64)
    ap.add_argument("--calib_method", default="max", choices=["max", "entropy"])
    ap.add_argument("--seed", type=int, default=0, help="seed for choosing calibration images")
    ap.add_argument("--max_test", type=int, default=None, help="only for quick tests; omit for the whole test set")
    ap.add_argument("--eval_policy", default="v1", choices=["v1", "v2"],
                    help="v1: replace NaN/Inf (earlier GET runs). v2: fail on non-finite outputs")
    ap.add_argument("--timing_protocol", default="v1", choices=["v1", "v2"],
                    help="v1: median of 100 runs. v2: five trials, spread reported")
    ap.add_argument("--stream", default="default", choices=["default", "private"])
    ap.add_argument("--int8_variant", default="none", choices=["none", "concat_aware"],
                    help="none: standard ModelOpt INT8 (the recipe for every reported result). concat_aware: "
                         "leave nodes that read a Concat output unquantized (separate, labelled variant; "
                         "applies the same graph rule to every model)")
    ap.add_argument("--gss_stage_layout", default="three_stage",
                    choices=["three_stage", "two_stage_fused_fallback"],
                    help="GSS only: 3-stage (backbone/head/decoder) or explicit 2-stage fused fallback")
    ap.add_argument("--gss_config", default=None,
                    help="GSS only: override path to frozen GSS YAML config")
    a = ap.parse_args()

    code_root = a.code_root or a.get_root
    if a.model in ("get", "gms") and not code_root:
        ap.error("one of --code_root / --get_root is required")
    if not a.data_dir:
        if not code_root:
            ap.error("--data_dir is required when --code_root is omitted")
        data_dir = os.path.join(code_root, "Dataset", a.dataset)
    else:
        data_dir = a.data_dir
    if not a.split_file and not code_root:
        ap.error("--split_file is required when --code_root is omitted")

    adapter_kw = {}
    if a.model == "gss":
        adapter_kw = {"stage_layout": a.gss_stage_layout, "config_path": a.gss_config}
    adapter = build_adapter(a.model, code_root, a.dataset, a.vae_ckpt, a.ckpt, **adapter_kw)
    names = a.configs or list(adapter.recipes)
    unknown = [k for k in names if k not in adapter.recipes]
    if unknown:
        ap.error(f"unknown configuration(s) for {a.model}: {unknown}; supported: {list(adapter.recipes)}")
    configs = {k: adapter.recipes[k] for k in names}

    res = run_experiments(code_root, a.dataset, data_dir, a.vae_ckpt, a.out, work_dir=a.work_dir,
                          configs=configs, n_calib=a.n_calib, calib_method=a.calib_method, seed=a.seed,
                          max_test=a.max_test, model=a.model, adapter=adapter, ckpt=a.ckpt,
                          split_file=a.split_file, eval_policy=a.eval_policy,
                          timing_protocol=a.timing_protocol, stream=a.stream, int8_variant=a.int8_variant)
    md = summary_markdown(res["summary"], res["env"])
    open(os.path.join(a.out, "summary.md"), "w").write(md)
    print(md)

    # Figures are optional: a figure failure must never invalidate the completed metrics.
    try:
        from get_ptq.figures import make_all_figures
        focus = [c for c in ("int8_all", "mix_int8_fp16", "fp16") if c in configs]
        for p in make_all_figures(a.out, data_dir, {**adapter.recipes, **configs}, focus or ["fp32"],
                                  dataset=a.dataset):
            print("figure:", p)
    except Exception:
        msg = traceback.format_exc()
        open(os.path.join(a.out, "FIGURES_FAILED.txt"), "w").write(msg)
        print("\n" + "!" * 70 + "\nWARNING: metrics are complete and saved, but figure generation FAILED "
              "(see FIGURES_FAILED.txt).\n" + "!" * 70 + "\n" + msg, file=sys.stderr)


if __name__ == "__main__":
    main()
