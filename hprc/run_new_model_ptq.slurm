#!/bin/bash
#SBATCH --job-name=ptq-newmodel
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:t4:1
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# PTQ experiments for a trained SDSeg / MedSegDiff-V2 checkpoint: all precision configurations,
# both INT8 variants (none, concat_aware), whole test split, then the sanity checks.
#   sbatch hprc/run_new_model_ptq.slurm sdseg busi            # calibration seed 0
#   sbatch hprc/run_new_model_ptq.slurm sdseg bus 1           # calibration-seed ablation (seeds 1, 2)
# Results: $SCRATCH/new_models/results/<model>/<dataset>_<variant>_seed<seed>/  (+ checks.json)
set -euo pipefail
: "${1:?Usage: sbatch hprc/run_new_model_ptq.slurm sdseg|medsegdiff_v2 <dataset> [calib_seed]}"
: "${2:?dataset}"
MODEL="$1"; DS="$2"; CSEED="${3:-0}"
ENV_PREFIX="${ENV_PREFIX:-$SCRATCH/conda-envs/get-ptq-colab}"
REPO_DIR="${REPO_DIR:-$SCRATCH/GET-PTQ-newmodels}"
GET_DIR="${GET_DIR:-$SCRATCH/GET}"
CODE_DIR="${CODE_DIR:-$SCRATCH/new_models}"
CKPT_DIR="${CKPT_DIR:-$SCRATCH/new_models/checkpoints/$MODEL/$DS}"
RESULTS="${RESULTS:-$SCRATCH/new_models/results/$MODEL}"
export PATH="$ENV_PREFIX/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$REPO_DIR"
source hprc/common.sh
echo "=== $(hostname) $(code_version) $MODEL $DS calib seed $CSEED"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python hprc/versions.py

[[ -f "$CKPT_DIR/done.json" ]] || { echo "training not finished: $CKPT_DIR/done.json missing"; exit 1; }
DATA="$GET_DIR/Dataset/$DS"
SPLIT=$(ls "$DATA"/*_train_test_names.pkl | head -1)
if [[ "$MODEL" == "sdseg" ]]; then
  SDS="$CODE_DIR/Stable-Diffusion-Seg"
  MARGS=(--ckpt "$CKPT_DIR/best.ckpt" --code_root "$SDS" --config "$SDS/configs/SDSeg/kseg-ldm-kl-8.yaml")
else
  MARGS=(--ckpt "$CKPT_DIR/best_ema.pt" --code_root "$CODE_DIR/MedSegDiff" --steps 25)
fi
WORK="$SCRATCH/new_models/work/$MODEL/${DS}_calib$CSEED"   # FP32/FP16 engines shared by both variants
status=0
for VARIANT in none concat_aware; do
  OUT="$RESULTS/${DS}_${VARIANT}_seed${CSEED}"
  python scripts/run_model.py --model "$MODEL" "${MARGS[@]}" --dataset "$DS" --data_dir "$DATA" \
    --split_file "$SPLIT" --out "$OUT" --work_dir "$WORK" --n_calib 64 --calib_method max \
    --seed "$CSEED" --noise_seed 0 --int8_variant "$VARIANT"
  python hprc/versions.py --freeze "$OUT/pip_freeze.txt" >/dev/null 2>&1 || true
  python scripts/check_run.py "$OUT" || status=1
  # small training records (selected step, validation Dice) travel with the results
  mkdir -p "$OUT/training"
  cp "$CKPT_DIR"/done.json "$CKPT_DIR"/train_log.jsonl "$CKPT_DIR"/selection.json "$OUT/training/" 2>/dev/null || true
done
exit $status
