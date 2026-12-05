#!/usr/bin/env bash
# One-time setup for MedSegDiff-V2 / SDSeg on the cluster. Run on a login node (needs internet).
#   bash hprc/setup_new_models.sh
# Clones the two model repos at the pinned commits the pipeline was tested against, downloads the
# SDSeg initialisation weights, and lists the extra Python packages these two models need.
set -euo pipefail
ENV_PREFIX="${ENV_PREFIX:-$SCRATCH/conda-envs/get-ptq-colab}"
CODE_DIR="${CODE_DIR:-$SCRATCH/new_models}"
mkdir -p "$CODE_DIR" "$CODE_DIR/weights"

clone_pinned () {  # url dir commit
  [[ -d "$2" ]] || git clone -q "$1" "$2"
  git -C "$2" checkout -q "$3"
  echo "$2 @ $(git -C "$2" rev-parse --short HEAD)"
}
clone_pinned https://github.com/SuperMedIntel/MedSegDiff.git      "$CODE_DIR/MedSegDiff"           28b343fddd6bb6dc1bccdaed94ca7ebefe9142f3
clone_pinned https://github.com/lin-tianyu/Stable-Diffusion-Seg.git "$CODE_DIR/Stable-Diffusion-Seg" 0b0aa388a5e2def75abfbef90d7bcfc5c16f2704

W="$CODE_DIR/weights"
if [[ ! -f "$W/kl-f8/model.ckpt" ]]; then
  wget -q -O "$W/kl-f8.zip" https://ommer-lab.com/files/latent-diffusion/kl-f8.zip && unzip -q -o "$W/kl-f8.zip" -d "$W/kl-f8" && rm "$W/kl-f8.zip"
fi
if [[ ! -f "$W/lsun_churches256/model.ckpt" ]]; then
  wget -q -O "$W/lsun.zip" https://ommer-lab.com/files/latent-diffusion/lsun_churches.zip && unzip -q -o "$W/lsun.zip" -d "$W/lsun_churches256" && rm "$W/lsun.zip"
fi
ls -la "$W"/*/model.ckpt

export PATH="$ENV_PREFIX/bin:$PATH"
# Not needed: pytorch-lightning, taming-transformers, clip. The pipeline builds SDSeg's three networks
# straight from its ldm modules (never ldm/models/*.py, which import those) and reads the downloaded
# checkpoints without pytorch-lightning (get_ptq/adapters/base.py: torch_load).

# Never let installs change the validated stack: dry-run first and refuse if pip would install,
# upgrade or downgrade a core package.
PROTECTED='^(torch|torchvision|tensorrt.*|nvidia-modelopt.*|onnx|onnxruntime.*|numpy|scipy|pandas|opencv.*|pillow|nvidia-.*)$'
safe_install () {  # what="..." allow="regex" then pip args
  local what="$1" allow="$2"; shift 2
  local REPORT; REPORT=$(mktemp)
  if ! python -m pip install --dry-run --quiet --report "$REPORT" "$@"; then
    echo "REFUSING: pip could not resolve $what for this env (see the error above); nothing was installed."
    rm -f "$REPORT"; return 1
  fi
  local PLAN
  PLAN=$(python -c "import json,sys; r=json.load(open(sys.argv[1])); print('\n'.join(i['metadata']['name'].lower()+'=='+i['metadata']['version'] for i in r.get('install', [])))" "$REPORT")
  rm -f "$REPORT"
  echo "pip would install for $what: $(echo $PLAN | tr '\n' ' ')"
  local BAD; BAD=$(echo "$PLAN" | sed 's/==.*//' | grep -E "$PROTECTED" | grep -Ev "${allow:-^$}" || true)
  if [[ -n "$BAD" ]]; then
    echo "REFUSING: that would change core packages of $ENV_PREFIX: $(echo $BAD)"
    echo "Make a separate env instead:  conda create -p \$SCRATCH/conda-envs/get-ptq-newmodels --clone $ENV_PREFIX"
    echo "then run everything with  ENV_PREFIX=\$SCRATCH/conda-envs/get-ptq-newmodels"
    return 1
  fi
  if [[ "${INSTALL:-0}" == "1" ]]; then
    python -m pip install --quiet "$@" && echo "installed $what (core packages unchanged)"
  else
    echo "Safe to install (no core package changes). Re-run with INSTALL=1 to install it."
    NEED_INSTALL=1
  fi
}
NEED_INSTALL=0

# 1) torchvision, built for exactly this torch (MedSegDiff's data loading uses it)
if ! python -c "import torch, torchvision; torchvision.ops.nms(torch.zeros(1, 4), torch.zeros(1), 0.5)" 2>/dev/null; then
  TORCH_V=$(python -c "import torch; print(torch.__version__)")
  CU="${TORCH_V#*+}"; [[ "$CU" == "$TORCH_V" ]] && CU=cpu
  echo "torchvision missing or not built for torch $TORCH_V"
  safe_install "torchvision for torch $TORCH_V" '^torchvision$' \
    torchvision "torch==$TORCH_V" --index-url "https://download.pytorch.org/whl/$CU" || exit 1
fi

# 2) small pure-Python extras
MISSING=$(python - <<'PY'
import importlib
need = {"einops": "einops", "yaml": "pyyaml", "blobfile": "blobfile", "batchgenerators": "batchgenerators",
        "nibabel": "nibabel", "skimage": "scikit-image", "medpy": "medpy", "cv2": "opencv-python-headless"}
miss = []
for mod, pkg in need.items():
    try:
        importlib.import_module(mod)
    except Exception:
        miss.append(pkg)
print(" ".join(miss))
PY
)
if [[ -n "$MISSING" ]]; then
  echo "Missing in $ENV_PREFIX: $MISSING"
  safe_install "$MISSING" "" $MISSING || exit 1
fi

# 3) the two model repos import cleanly (after any installs)
[[ "$NEED_INSTALL" == "1" ]] || python - "$CODE_DIR" <<'PY' || exit 1
import os, sys
root = sys.argv[1]
sys.path.insert(0, os.getcwd())
from get_ptq.adapters.sdseg import import_ldm
import_ldm(os.path.join(root, "Stable-Diffusion-Seg"))
from get_ptq.adapters.medsegdiff_v2 import import_guided_diffusion
import_guided_diffusion(os.path.join(root, "MedSegDiff"))
print("SDSeg and MedSegDiff code import OK")
PY
python hprc/versions.py
if [[ "$NEED_INSTALL" == "1" ]]; then
  echo; echo "Next:  INSTALL=1 bash hprc/setup_new_models.sh"
else
  echo; echo "Setup complete."
fi
