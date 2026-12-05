"""Write MedSegDiff_SDSeg_PTQ_Colab.ipynb (train on GET's split, then run the PTQ experiments)."""
import json
import os

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""
# MedSegDiff-V2 and SDSeg: training on GET's splits + INT8 / mixed-precision PTQ

Same protocol as the GET / GMS / GSS runs (64 unlabeled training images for `max` calibration, seed 0;
TensorRT FP32 baseline with TF32 off; strongly typed FP16 and INT8 engines; whole test split;
Dice / IoU / HD95 at 224 x 224 against GET's ground truth). Output files are the same as theirs, so
`scripts/combine_results.py` puts all five models in one table.

| Model | Stages (one TensorRT engine each) | Inference |
|---|---|---|
| SDSeg | condition encoder → UNet → VAE decoder | one step (SDSeg's own "direct" sampler) |
| MedSegDiff-V2 | anchor network (once per image) → denoising UNet (every step) | DDIM, `DDIM_STEPS` steps, eta 0 |

Diffusion noise is fixed per image (seeded), so every precision gets the same noise and the
mask-agreement column measures quantization only.

Team protocol details: both INT8 variants are run, `none` (standard ModelOpt INT8) and `concat_aware`
(layers reading a Concat output stay unquantized, the rule that fixed GMS), each into its own results
folder; eval policy v1, timing protocol v1. Both models are trained here, so the checkpoint is chosen
like GSS's: 10% of GET's train split (at least 4 images, seed 0) is held out and the best validation
hard Dice wins (`train_val_split_hard_dice`). Calibration uses 64 images from the whole train split.

**Run:** *Runtime → Change runtime type → T4 GPU*, set **Settings**, then *Run all*. Training saves to
Google Drive and resumes, so if Colab disconnects just run everything again.
""")

md("## 1. Settings")
code("""
MODEL     = "sdseg"            # sdseg | medsegdiff_v2
DATASET   = "busi"             # bus | busi | glas | kvasir-instrument
TRAIN     = True               # train (or resume) on GET's train split; False = use an existing checkpoint
TRAIN_STEPS = {"sdseg": 30000, "medsegdiff_v2": 40000}[MODEL]   # optimizer steps, batch 4
EVAL_EVERY  = {"sdseg": 2000, "medsegdiff_v2": 5000}[MODEL]     # validation (checkpoint selection) interval
DDIM_STEPS  = 25               # MedSegDiff-V2 sampling steps (same for every precision)
CONFIGS   = None               # None = all configurations for the model
INT8_VARIANTS = ["none", "concat_aware"]   # same two variants as the GMS runs
N_CALIB, CALIB_METHOD, SEED = 64, "max", 0   # SEED: training split / selection seed
CALIB_SEEDS = [0]              # calibration-image seeds; the team's ablation used [0, 1, 2] on BUS
                               # (test noise stays fixed, so only the calibration images change)
MAX_TEST  = None               # None = WHOLE test set (what we report). Use e.g. 3 only for a dry run.

# This branch of GET-PTQ isn't on GitHub yet: upload the GET-PTQ folder to Drive and point here,
# or set a git URL + branch once it is pushed.
GET_PTQ_SRC    = "/content/drive/MyDrive/GET-PTQ"   # folder on Drive, or a git URL
GET_PTQ_BRANCH = "medsegdiff-sdseg"

RAW_DATA_DIR = None            # raw download on Drive for bus / glas / kvasir-instrument (BUSI downloads itself)
DRIVE_BASE   = "/content/drive/MyDrive/GET-PTQ-runs"
CKPT_DIR     = f"{DRIVE_BASE}/checkpoints/{MODEL}/{DATASET}"
""")

md("## 2. Install packages and get the code")
code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q "nvidia-modelopt[onnx]" tensorrt onnx medpy einops omegaconf gdown kagglehub tabulate opencv-python-headless
!pip install -q batchgenerators blobfile nibabel scikit-image   # MedSegDiff imports
""")
code("""
import os, sys, glob, shutil, subprocess
from google.colab import drive
drive.mount("/content/drive")
os.chdir("/content")
if not os.path.isdir("/content/GET-PTQ"):
    if GET_PTQ_SRC.startswith("http"):
        !git clone -q --depth 1 -b {GET_PTQ_BRANCH} {GET_PTQ_SRC} /content/GET-PTQ
    else:
        shutil.copytree(GET_PTQ_SRC, "/content/GET-PTQ", ignore=shutil.ignore_patterns("results", "work", ".git"))
# upstream code pinned to the commits the tests were run against (2026-12-05)
PINS = {"/content/MedSegDiff": ("https://github.com/SuperMedIntel/MedSegDiff.git", "28b343fddd6bb6dc1bccdaed94ca7ebefe9142f3"),
        "/content/Stable-Diffusion-Seg": ("https://github.com/lin-tianyu/Stable-Diffusion-Seg.git", "0b0aa388a5e2def75abfbef90d7bcfc5c16f2704"),
        "/content/GET": ("https://github.com/maklachur/GET.git", "1fb297acd0b59cc26b2dbb3742de59784771401b")}
for d, (url, sha) in PINS.items():
    if not os.path.isdir(d):
        !git clone -q {url} {d} && git -C {d} checkout -q {sha}
    got = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert got == sha, f"{d} is at {got}, expected {sha}"
sys.path.insert(0, "/content/GET-PTQ")
os.makedirs(CKPT_DIR, exist_ok=True)
for d in ("/content/GET-PTQ", "/content/MedSegDiff", "/content/Stable-Diffusion-Seg"):
    r = subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    print(f"{d}: {r.stdout.strip() or 'not a git checkout'}")
# Drive space: SDSeg needs ~12 GB free while training (5.1 GB resume state, written to a temporary
# file first, + 1.7 GB best.ckpt + the downloaded weights); MedSegDiff-V2 needs much less.
free = shutil.disk_usage("/content/drive/MyDrive").free / 1e9
print(f"free on Drive: {free:.1f} GB")
if TRAIN and MODEL == "sdseg" and free < 12:
    print("WARNING: less than 12 GB free on Drive; SDSeg checkpoints may fail to save")
""")

md("""
## 3. Dataset (GET layout and GET's train/test split)

`prepare_dataset.py` (from the GET runs) builds `images/<name>.png` + `masks/<name>.png` and checks
every name in GET's split file. Only the train split is used for training and calibration.
""")
code("""
GET_ROOT = "/content/GET"
DATA_DIR = f"{GET_ROOT}/Dataset/{DATASET}"
SPLIT = glob.glob(f"{DATA_DIR}/*_train_test_names.pkl")[0]
raw = RAW_DATA_DIR
if raw is None and DATASET == "busi":
    import kagglehub
    raw = kagglehub.dataset_download("aryashah2k/breast-ultrasound-images-dataset")
assert raw, "Set RAW_DATA_DIR to the raw download for this dataset (see GET-PTQ's README)."
!python /content/GET-PTQ/scripts/prepare_dataset.py --dataset {DATASET} --raw "{raw}" --get_root {GET_ROOT} --out {DATA_DIR}
print("split file:", SPLIT)
""")

md("""
## 4. Train (resumes from Drive)

* **SDSeg**: `scripts/train_sdseg.py` = SDSeg's training step in plain PyTorch (SDSeg's own trainer needs
  pytorch-lightning 1.4 / Python 3.8). Initialised from the LDM lsun_churches UNet and the kl-f8 VAE
  as in the paper. Output: `best.ckpt` (EMA weights of the best validation step).
* **MedSegDiff-V2**: `scripts/train_medsegdiff.py` runs the repo's own `segmentation_train.py` with its
  README settings on the fit part of GET's train split, fixes its resume bug, and scores each saved
  EMA checkpoint on the held-out images with the same DDIM sampler as the PTQ runs.
  Output: `best_ema.pt`.

Both print the validation Dice at each check, keep only the newest resume state on Drive, and delete
it when training finishes (`done.json` records the result; running the cell again then does nothing).
""")
code("""
SDS = "/content/Stable-Diffusion-Seg"
SDSEG_CONFIG = f"{SDS}/configs/SDSeg/kseg-ldm-kl-8.yaml"   # SDSeg's 2-class model settings (data section unused)
if MODEL == "sdseg":
    W = f"{DRIVE_BASE}/weights"
    os.makedirs(W, exist_ok=True)
    if not os.path.isfile(f"{W}/kl-f8/model.ckpt"):
        !wget -q -O /content/kl-f8.zip https://ommer-lab.com/files/latent-diffusion/kl-f8.zip && unzip -q -o /content/kl-f8.zip -d {W}/kl-f8 && rm /content/kl-f8.zip
    if not os.path.isfile(f"{W}/lsun_churches256/model.ckpt"):
        !wget -q -O /content/lsun_churches.zip https://ommer-lab.com/files/latent-diffusion/lsun_churches.zip && unzip -q -o /content/lsun_churches.zip -d {W}/lsun_churches256 && rm /content/lsun_churches.zip
    assert os.path.isfile(f"{W}/kl-f8/model.ckpt") and os.path.isfile(f"{W}/lsun_churches256/model.ckpt"), \\
        "weights didn't download; put kl-f8/model.ckpt and lsun_churches256/model.ckpt in " + W
    if TRAIN:
        !python /content/GET-PTQ/scripts/train_sdseg.py --code_root {SDS} --config {SDSEG_CONFIG} \\
            --unet_init {W}/lsun_churches256/model.ckpt --vae_ckpt {W}/kl-f8/model.ckpt \\
            --data_dir {DATA_DIR} --split_file {SPLIT} --out {CKPT_DIR} --max_steps {TRAIN_STEPS} \\
            --eval_every {EVAL_EVERY} --seed {SEED} --resume
    CKPT = f"{CKPT_DIR}/best.ckpt"
else:
    if TRAIN:
        !python /content/GET-PTQ/scripts/train_medsegdiff.py --code_root /content/MedSegDiff --data_dir {DATA_DIR} \\
            --split_file {SPLIT} --work_dir /content/work/{MODEL}/{DATASET} --out {CKPT_DIR} \\
            --max_steps {TRAIN_STEPS} --save_interval {EVAL_EVERY} --val_steps {DDIM_STEPS} --seed {SEED}
    CKPT = f"{CKPT_DIR}/best_ema.pt"
assert os.path.isfile(CKPT), f"no checkpoint at {CKPT}: training hasn't finished (run this cell again to resume)"
done = f"{CKPT_DIR}/done.json"
print("checkpoint:", CKPT, open(done).read() if os.path.isfile(done) else "(training not marked finished)")
""")

md("""
## 5. PTQ experiments on the whole test set

Export each stage → calibration inputs from the FP32 model on 64 train images → ModelOpt INT8 Q/DQ
(and FP16 AutoCast) → TensorRT engines → every test image through every configuration → metrics,
latency, engine sizes, figures. Engines are cached in `/content/work`.
""")
code("""
WORK = f"/content/work/{MODEL}/{DATASET}"   # FP32 / FP16 engines are built once and shared by both variants
OUTS = {}
for cseed in CALIB_SEEDS:
  for variant in INT8_VARIANTS:
    OUT = OUTS[(variant, cseed)] = f"/content/results/{MODEL}/{DATASET}_{variant}_seed{cseed}"
    wk = WORK if cseed == 0 else f"{WORK}_calib{cseed}"   # INT8 engines depend on the calibration images
    cmd = (f"python /content/GET-PTQ/scripts/run_model.py --model {MODEL} --ckpt {CKPT} --dataset {DATASET} "
           f"--data_dir {DATA_DIR} --split_file {SPLIT} --out {OUT} --work_dir {wk} "
           f"--n_calib {N_CALIB} --calib_method {CALIB_METHOD} --seed {cseed} --noise_seed 0 --int8_variant {variant}")
    cmd += f" --code_root {SDS} --config {SDSEG_CONFIG}" if MODEL == "sdseg" else f" --code_root /content/MedSegDiff --steps {DDIM_STEPS}"
    if CONFIGS: cmd += " --configs " + " ".join(CONFIGS)
    if MAX_TEST: cmd += f" --max_test {MAX_TEST}"
    print(cmd)
    !{cmd}
    !python /content/GET-PTQ/scripts/check_run.py {OUT}
    shutil.copytree(OUT, f"{DRIVE_BASE}/results/{MODEL}/{os.path.basename(OUT)}", dirs_exist_ok=True)  # save as we go
""")

md("## 6. Results")
code("""
import pandas as pd
from IPython.display import display, Markdown, Image as IPImage
for (variant, cseed), OUT in OUTS.items():
    display(Markdown(f"### INT8 variant `{variant}`, calibration seed {cseed}"))
    display(Markdown(open(f"{OUT}/summary.md").read()))
    display(pd.read_csv(f"{OUT}/engines.csv"))
    for p in sorted(glob.glob(f"{OUT}/figures/*.png")):
        print(p); display(IPImage(p))
""")

md("""
## 7. Results on Drive

Each run was copied to Drive as soon as it finished, with `checks.json` from `scripts/check_run.py`
(FAIL = don't report those numbers yet). Once all runs are done, one table for all
five models: `python scripts/combine_results.py --roots <folders> --variant gms=concat_aware --out tables/`
""")
code("""
print("\\n".join(sorted(glob.glob(f"{DRIVE_BASE}/results/{MODEL}/{DATASET}_*"))))
""")

nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "MedSegDiff_SDSeg_PTQ_Colab.ipynb")
with open(path, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", path)
