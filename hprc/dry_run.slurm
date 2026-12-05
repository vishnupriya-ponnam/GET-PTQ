#!/bin/bash
#SBATCH --job-name=newmodels-dryrun
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:t4:1
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# ~1 h end-to-end check on the real cluster stack, before the long jobs: 300 training steps on GlaS
# (with validation + checkpoint selection), then ONNX -> ModelOpt -> TensorRT for FP32 / FP16 / INT8 /
# mixed, both INT8 variants, on 3 test images, then the sanity checks.
#   sbatch hprc/dry_run.slurm                  # both models
#   sbatch hprc/dry_run.slurm sdseg            # one model (sdseg or medsegdiff_v2)
# Each model starts from a clean $SCRATCH/new_models/dryrun/<model> (nothing cached from earlier tries).
# Expected last line: "DRY RUN OK". "coverage FAIL" in the checks is expected (only 3 test images).
set -uo pipefail
MODELS="${1:-sdseg medsegdiff_v2}"
ENV_PREFIX="${ENV_PREFIX:-$SCRATCH/conda-envs/get-ptq-colab}"
REPO_DIR="${REPO_DIR:-$SCRATCH/GET-PTQ-newmodels}"
GET_DIR="${GET_DIR:-$SCRATCH/GET}"
CODE_DIR="${CODE_DIR:-$SCRATCH/new_models}"
DRY="$SCRATCH/new_models/dryrun"
DS="${DS:-glas}"
export PATH="$ENV_PREFIX/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$REPO_DIR" || exit 1
source hprc/common.sh
echo "=== $(hostname) code $(code_version) models: $MODELS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python hprc/versions.py
DATA="$GET_DIR/Dataset/$DS"
SPLIT=$(ls "$DATA"/*_train_test_names.pkl | head -1)
SDS="$CODE_DIR/Stable-Diffusion-Seg"
ok=1
step () { echo; echo "=== $*"; "$@" || { echo "FAILED: $*"; ok=0; return 1; }; }

for MODEL in $MODELS; do
  D="$DRY/$MODEL"
  rm -rf "$D"
  if [[ "$MODEL" == "sdseg" ]]; then
    step python scripts/train_sdseg.py --code_root "$SDS" --config "$SDS/configs/SDSeg/kseg-ldm-kl-8.yaml" \
      --unet_init "$CODE_DIR/weights/lsun_churches256/model.ckpt" --vae_ckpt "$CODE_DIR/weights/kl-f8/model.ckpt" \
      --data_dir "$DATA" --split_file "$SPLIT" --out "$D/ck" --max_steps 300 --eval_every 150 --warmup 100 --resume \
      || continue
    CK="$D/ck/best.ckpt"; EXTRA=(--config "$SDS/configs/SDSeg/kseg-ldm-kl-8.yaml"); ROOT="$SDS"
  elif [[ "$MODEL" == "medsegdiff_v2" ]]; then
    step python scripts/train_medsegdiff.py --code_root "$CODE_DIR/MedSegDiff" --data_dir "$DATA" --split_file "$SPLIT" \
      --work_dir "$D/train_work" --out "$D/ck" --max_steps 300 --save_interval 150 --val_steps 25 || continue
    CK="$D/ck/best_ema.pt"; EXTRA=(--steps 25); ROOT="$CODE_DIR/MedSegDiff"
  else
    echo "unknown model $MODEL (use sdseg or medsegdiff_v2)"; ok=0; continue
  fi
  for V in none concat_aware; do
    step python scripts/run_model.py --model "$MODEL" --ckpt "$CK" --code_root "$ROOT" "${EXTRA[@]}" \
      --dataset "$DS" --data_dir "$DATA" --split_file "$SPLIT" --out "$D/results/$V" --work_dir "$D/work" \
      --int8_variant "$V" --max_test 3 --no_figures
  done
  python scripts/check_run.py --allow coverage "$D"/results/none "$D"/results/concat_aware || ok=0
done
echo
if [[ $ok -eq 1 ]]; then echo "DRY RUN OK"; else echo "DRY RUN FAILED - send this log to Roa"; exit 1; fi
