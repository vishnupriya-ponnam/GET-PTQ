#!/usr/bin/env bash
# The whole MedSegDiff-V2 / SDSeg experiment in one command, with Slurm dependencies:
#
#   dry run (~1 h, both models, 3 images)  --only if it passes-->  for each model x dataset:
#   training (chained 10 h jobs, each resumes the previous) -> PTQ (all configs, both INT8 variants) -> checks
#
#   bash hprc/submit_all.sh                     # everything the paper needs (+ BUS calibration seeds 1, 2)
#   bash hprc/submit_all.sh sdseg "busi glas"   # a subset
#   NO_DRYRUN=1 bash hprc/submit_all.sh ...     # skip the dry-run gate (e.g. it already passed)
#
# If the dry run fails, Slurm cancels every job queued behind it; nothing long runs on broken code.
# Chained training jobs whose model is already finished exit at once, so spare links cost nothing.
# Progress: bash hprc/status.sh
set -euo pipefail
MODELS="${1:-sdseg medsegdiff_v2}"
DATASETS="${2:-bus busi glas kvasir-instrument}"
CALIB_SEEDS="${CALIB_SEEDS:-0}"
BUS_EXTRA_SEEDS="${BUS_EXTRA_SEEDS-1 2}"   # calibration-seed ablation on BUS, like GSS Table 3 ("" = skip)
REPO_DIR="${REPO_DIR:-$SCRATCH/GET-PTQ-newmodels}"
cd "$REPO_DIR"
mkdir -p "$SCRATCH/new_models/logs"
LOG="--output=$SCRATCH/new_models/logs/%x-%j.out"
GATE=""
if [[ "${NO_DRYRUN:-0}" != "1" ]]; then
  GATE=$(sbatch --parsable $LOG --export=ALL hprc/dry_run.slurm "$MODELS")   # dry-runs only these models
  echo "dry run: job $GATE (everything below starts only if it ends with DRY RUN OK)"
fi
# Every job waits for the dry run to SUCCEED (afterok) and, if chained, for the previous job to END
# (afterany, so a time-limited training link still hands over). If the dry run fails, the afterok
# can never be met and --kill-on-invalid-dep cancels the job.
deps () {
  local d=()
  [[ -n "$GATE" ]] && d+=("afterok:$GATE")
  [[ -n "$1" ]] && d+=("afterany:$1")
  (( ${#d[@]} )) && echo "--dependency=$(IFS=,; echo "${d[*]}") --kill-on-invalid-dep=yes"
  return 0
}
for MODEL in $MODELS; do
  # 10 h per job: SDSeg ~3 h needs 1; MedSegDiff-V2 may need several (one link = 10 h)
  if [[ "$MODEL" == "sdseg" ]]; then LINKS="${LINKS_SDSEG:-2}"; else LINKS="${LINKS_MSD:-4}"; fi
  for DS in $DATASETS; do
    dep=""
    for ((i = 1; i <= LINKS; i++)); do
      jid=$(sbatch --parsable $LOG --job-name="train-$MODEL-$DS" $(deps "$dep") --export=ALL \
            hprc/train_new_model.slurm "$MODEL" "$DS")
      dep=$jid
    done
    SEEDS="$CALIB_SEEDS"
    [[ "$DS" == "bus" ]] && SEEDS="$CALIB_SEEDS $BUS_EXTRA_SEEDS"
    for CS in $SEEDS; do
      pj=$(sbatch --parsable $LOG --job-name="ptq-$MODEL-$DS-s$CS" $(deps "$dep") \
           --export=ALL hprc/run_new_model_ptq.slurm "$MODEL" "$DS" "$CS")
      echo "$MODEL $DS: training chain ending in job $dep ($LINKS links), PTQ seed $CS job $pj"
    done
  done
done
echo "Logs: $SCRATCH/new_models/logs   Progress: bash hprc/status.sh"
