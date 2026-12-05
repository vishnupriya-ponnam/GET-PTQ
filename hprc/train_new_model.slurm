#!/bin/bash
#SBATCH --job-name=train-newmodel
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:t4:1
#SBATCH --time=10:00:00
#SBATCH --output=%x-%j.out
# Train (or resume) SDSeg / MedSegDiff-V2 on GET's split with the team's checkpoint selection.
#   sbatch hprc/train_new_model.slurm sdseg busi
#   sbatch hprc/train_new_model.slurm medsegdiff_v2 busi
# Resumes automatically: if a job hits the time limit, submit the same command again.
# Finished when <out>/done.json exists (the best checkpoint is best.ckpt / best_ema.pt).
set -euo pipefail
: "${1:?Usage: sbatch hprc/train_new_model.slurm sdseg|medsegdiff_v2 bus|busi|glas|kvasir-instrument}"
: "${2:?dataset}"
MODEL="$1"; DS="$2"
ENV_PREFIX="${ENV_PREFIX:-$SCRATCH/conda-envs/get-ptq-colab}"
REPO_DIR="${REPO_DIR:-$SCRATCH/GET-PTQ-newmodels}"
GET_DIR="${GET_DIR:-$SCRATCH/GET}"
CODE_DIR="${CODE_DIR:-$SCRATCH/new_models}"
CKPT_DIR="${CKPT_DIR:-$SCRATCH/new_models/checkpoints/$MODEL/$DS}"
SEED="${SEED:-0}"
BATCH="${BATCH:-4}"   # README / paper setting; only lower it (e.g. BATCH=2) if the T4 runs out of memory
export PATH="$ENV_PREFIX/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$REPO_DIR"
source hprc/common.sh
echo "=== $(hostname) $(code_version) $MODEL $DS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python hprc/versions.py

DATA="$GET_DIR/Dataset/$DS"
SPLIT=$(ls "$DATA"/*_train_test_names.pkl | head -1)
if [[ "$MODEL" == "sdseg" ]]; then
  SDS="$CODE_DIR/Stable-Diffusion-Seg"
  python scripts/train_sdseg.py --code_root "$SDS" --config "$SDS/configs/SDSeg/kseg-ldm-kl-8.yaml" \
    --unet_init "$CODE_DIR/weights/lsun_churches256/model.ckpt" --vae_ckpt "$CODE_DIR/weights/kl-f8/model.ckpt" \
    --data_dir "$DATA" --split_file "$SPLIT" --out "$CKPT_DIR" \
    --max_steps "${STEPS:-30000}" --eval_every "${EVAL_EVERY:-2000}" --seed "$SEED" --batch_size "$BATCH" --resume
else
  python scripts/train_medsegdiff.py --code_root "$CODE_DIR/MedSegDiff" --data_dir "$DATA" --split_file "$SPLIT" \
    --work_dir "$SCRATCH/new_models/work/$MODEL/$DS" --out "$CKPT_DIR" \
    --max_steps "${STEPS:-40000}" --save_interval "${EVAL_EVERY:-5000}" --val_steps 25 --seed "$SEED" --batch_size "$BATCH"
fi
