#!/usr/bin/env bash
# One-screen progress for MedSegDiff-V2 / SDSeg: training, selected checkpoint, PTQ runs and checks.
#   bash hprc/status.sh
ROOT="${NEW_MODELS_DIR:-$SCRATCH/new_models}"
ENV_PREFIX="${ENV_PREFIX:-$SCRATCH/conda-envs/get-ptq-colab}"
squeue -u "$USER" -o "%.10i %.32j %.8T %.10M %R" 2>/dev/null | grep -E "JOBID|train-|ptq-" || true
echo
"$ENV_PREFIX/bin/python" - "$ROOT" <<'PY'
import glob, json, os, sys
root = sys.argv[1]
print(f"{'model':14s} {'dataset':18s} {'training':34s} {'PTQ runs (checks)'}")
for model in ("sdseg", "medsegdiff_v2"):
    for ds in ("bus", "busi", "glas", "kvasir-instrument"):
        ck = os.path.join(root, "checkpoints", model, ds)
        done = os.path.join(ck, "done.json")
        if os.path.isfile(done):
            d = json.load(open(done))
            tr = f"done: best step {d['best_step']}, val Dice {100 * d['best_val_dice']:.2f}"
        else:
            hist = []
            log = os.path.join(ck, "train_log.jsonl")          # SDSeg
            sel = os.path.join(ck, "selection.json")           # MedSegDiff-V2
            if os.path.isfile(log):
                hist = [json.loads(l) for l in open(log) if '"val_dice"' in l]
            elif os.path.isfile(sel):
                hist = json.load(open(sel))["history"]
            tr = (f"running: step {hist[-1]['step']}, best val Dice {100 * max(h['val_dice'] for h in hist):.2f}"
                  if hist else ("started" if os.path.isdir(ck) else "not started"))
        runs = []
        for out in sorted(glob.glob(os.path.join(root, "results", model, f"{ds}_*"))):
            c = os.path.join(out, "checks.json")
            if os.path.isfile(c):
                st = [x["status"] for x in json.load(open(c))]
                flag = "FAIL" if "FAIL" in st else ("WARN" if "WARN" in st else "PASS")
            else:
                flag = "running" if not os.path.isfile(os.path.join(out, "summary.csv")) else "no checks"
            runs.append(f"{os.path.basename(out)[len(ds) + 1:]}={flag}")
        print(f"{model:14s} {ds:18s} {tr:34s} {', '.join(runs) or '-'}")
PY
