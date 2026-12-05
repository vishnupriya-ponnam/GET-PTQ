"""Sanity checks on one finished run folder before its numbers go in a table.

  python scripts/check_run.py results/sdseg/busi_none_seed0 [more folders ...]

FAIL = the numbers should not be reported until fixed. WARN = report, but look at it / mention it.
Writes checks.json into each folder; exit code 1 if any check FAILs.

Checks
  protocol      T4, TensorRT 11.4.0.106, ModelOpt 0.48.0, TF32 off, 64 max-calibration images,
                eval policy v1, timing protocol v1 (the team's reference setup; WARN if different)
  coverage      whole test split, not a --max_test subset
  export        PyTorch FP32 and the TensorRT FP32 engine give the same masks (agreement >= 0.99)
  finite        no configuration produced NaN / Inf probabilities
  engines       INT8 engines really contain INT8 layers, FP16 engines FP16 layers
  concat_aware  the variant excluded at least one layer
  code          code commits recorded and the checkout had no uncommitted changes
  checkpoint    checkpoint hash and its validation selection recorded
  fp32_quality  FP32 test Dice (information; compare with the paper and with the validation Dice)
"""
import argparse
import json
import os
import sys

import pandas as pd

REF = {"tensorrt": "11.4.0.106", "modelopt": "0.48.0"}


def check(folder):
    res = []

    def add(name, status, msg):
        res.append({"check": name, "status": status, "detail": msg})

    env = pd.read_csv(os.path.join(folder, "environment.csv"), header=None, index_col=0)[1].to_dict()
    summ = pd.read_csv(os.path.join(folder, "summary.csv")).set_index("config")
    eng = pd.read_csv(os.path.join(folder, "engines.csv"))
    man = json.load(open(os.path.join(folder, "run_manifest.json")))

    # protocol
    bad = []
    if "T4" not in str(env.get("gpu", "")):
        bad.append(f"gpu {env.get('gpu')}")
    for k, v in REF.items():
        if str(env.get(k)) != v:
            bad.append(f"{k} {env.get(k)} (team: {v})")
    for k, v in (("tf32", "off"), ("n_calib", "64"), ("calib_method", "max"), ("eval_policy", "v1"),
                 ("timing_protocol", "v1")):
        if str(env.get(k)) != v:
            bad.append(f"{k}={env.get(k)} (team: {v})")
    add("protocol", "WARN" if bad else "PASS", "; ".join(bad) or "matches the team's reference setup")

    # coverage
    n, full = int(env["n_test"]), int(env["n_test_full"])
    add("coverage", "FAIL" if man.get("subset") or n != full else "PASS", f"{n} of {full} test images")

    # export
    if "pytorch_fp32" in summ.index:
        ag = float(summ.loc["pytorch_fp32", "mask_agreement_dice"])
        add("export", "PASS" if ag >= 0.99 else ("WARN" if ag >= 0.95 else "FAIL"),
            f"PyTorch vs TensorRT FP32 mask agreement {ag:.4f}")

    # finite
    if "nonfinite_images" in summ:
        badc = summ[summ.nonfinite_images > 0].nonfinite_images.to_dict()
        add("finite", "FAIL" if badc else "PASS", f"non-finite outputs: {badc}" if badc else "all finite")

    # engines
    probs = []
    for _, r in eng.iterrows():
        if str(r.precision).startswith("int8") and r.get("int8_layers", 1) == 0:
            probs.append(f"{r.part} {r.precision}: no INT8 layers")
        if r.precision in ("fp16", "int8_fp16") and r.get("fp16_layers", 1) == 0:
            probs.append(f"{r.part} {r.precision}: no FP16 layers")
    add("engines", "FAIL" if probs else "PASS", "; ".join(probs) or "every engine has its precision's layers")

    # concat_aware
    if env.get("int8_variant") == "concat_aware":
        k = int(float(env.get("n_int8_excluded_layers", env.get("n_int8_excluded", 0))))
        add("concat_aware", "PASS" if k > 0 else "FAIL", f"{k} Conv/Gemm/MatMul layers excluded from INT8")

    # code
    code = man.get("code") or {}
    msgs, st = [], "PASS"
    for k, g in code.items():
        if not g or not g.get("commit"):
            msgs.append(f"{k}: no commit recorded")
            st = "WARN"
        else:
            msgs.append(f"{k}: {g['commit'][:12]}{' (uncommitted changes!)' if g.get('dirty') else ''}")
            st = "WARN" if g.get("dirty") else st
    add("code", st if code else "WARN", "; ".join(msgs) or "no code commits recorded")

    # checkpoint
    ck = (man.get("model") or {}).get("ckpt") or {}
    sel = env.get("ckpt_selection")
    add("checkpoint", "PASS" if ck.get("sha256") and sel == "train_val_split_hard_dice" else "WARN",
        f"sha256 {str(ck.get('sha256'))[:12]}..., selection {sel}, val Dice {env.get('ckpt_val_dice')}, "
        f"step {env.get('ckpt_step')}")

    # fp32 quality (information)
    f = summ.loc["fp32"]
    add("fp32_quality", "INFO", f"FP32 test Dice {100 * f.dice_mean:.2f}%, IoU {100 * f.iou_mean:.2f}%, "
        f"HD95 {f.hd95_mean:.2f}")
    return env, res


NEEDED = ("environment.csv", "summary.csv", "engines.csv", "run_manifest.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--allow", action="append", default=[], metavar="CHECK",
                    help="checks whose FAIL is expected (the dry run uses --allow coverage)")
    a = ap.parse_args()
    failed = False
    for d in a.folders:
        missing = [f for f in NEEDED if not os.path.isfile(os.path.join(d, f))]
        if missing:  # the run stopped before writing its results; its own log has the real error
            print(f"\n{d}\n  FAIL  results      no results ({', '.join(missing)} missing): the run "
                  "failed earlier, see the error above in this log")
            failed = True
            continue
        env, res = check(d)
        print(f"\n{env.get('model')} / {env.get('dataset')} / int8_variant={env.get('int8_variant')}  ({d})")
        for r in res:
            note = "  (expected here)" if r["status"] == "FAIL" and r["check"] in a.allow else ""
            print(f"  {r['status']:4s}  {r['check']:13s} {r['detail']}{note}")
        failed |= any(r["status"] == "FAIL" and r["check"] not in a.allow for r in res)
        with open(os.path.join(d, "checks.json"), "w") as fh:
            json.dump(res, fh, indent=1)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
