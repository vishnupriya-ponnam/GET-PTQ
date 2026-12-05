"""PTQ experiments for SDSeg and MedSegDiff-V2 (same protocol and output files as GET / GMS / GSS).

Examples:
  python scripts/run_model.py --model sdseg --code_root ../Stable-Diffusion-Seg \
      --config configs/sdseg_busi.yaml --ckpt checkpoints/sdseg/busi/last.ckpt \
      --dataset busi --data_dir ../GET/Dataset/busi \
      --split_file ../GET/Dataset/busi/busi_train_test_names.pkl --out results/sdseg/busi

  python scripts/run_model.py --model medsegdiff_v2 --code_root ../MedSegDiff \
      --ckpt checkpoints/medsegdiff_v2/busi/emasavedmodel_0.9999_040000.pt --steps 25 \
      --dataset busi --data_dir ../GET/Dataset/busi \
      --split_file ../GET/Dataset/busi/busi_train_test_names.pkl --out results/medsegdiff_v2/busi
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from get_ptq.adapters import MODELS, make_adapter  # noqa: E402
from get_ptq.multistage import default_configs, run_experiments  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--code_root", required=True, help="checkout of the model's own repo")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", help="SDSeg: yaml the model was trained with")
    ap.add_argument("--no_ema", action="store_true", help="SDSeg: use raw UNet weights instead of EMA")
    ap.add_argument("--steps", type=int, default=25, help="MedSegDiff-V2: DDIM steps")
    ap.add_argument("--hparams", default="{}", help="MedSegDiff-V2: JSON overrides of the README settings")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_dir", required=True, help="folder with images/ and masks/ (GET layout)")
    ap.add_argument("--split_file", required=True, help="GET's <dataset>_train_test_names.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work_dir")
    ap.add_argument("--configs", nargs="*", help="subset of configuration slugs (default: all)")
    ap.add_argument("--n_calib", type=int, default=64)
    ap.add_argument("--calib_method", default="max", choices=["max", "entropy"])
    ap.add_argument("--seed", type=int, default=0, help="calibration-image selection")
    ap.add_argument("--noise_seed", type=int, default=0, help="diffusion noise of the test images (keep fixed)")
    ap.add_argument("--int8_variant", default="none", choices=["none", "concat_aware"],
                    help="none: standard ModelOpt INT8. concat_aware: leave nodes that read a Concat output "
                         "unquantized (the team's GMS rule). Write each variant to its own --out folder.")
    ap.add_argument("--max_test", type=int, default=None, help="only for quick tests; omit for the whole test set")
    ap.add_argument("--no_figures", action="store_true")
    a = ap.parse_args()

    adapter = make_adapter(a.model, a.code_root, a.ckpt, config=a.config, steps=a.steps,
                           hparams=json.loads(a.hparams), use_ema=not a.no_ema)
    all_cfg = default_configs(adapter)
    configs = {k: all_cfg[k] for k in a.configs} if a.configs else all_cfg
    run_experiments(adapter, a.data_dir, a.split_file, a.out, a.dataset, work_dir=a.work_dir, configs=configs,
                    n_calib=a.n_calib, calib_method=a.calib_method, seed=a.seed, max_test=a.max_test,
                    argv=sys.argv, int8_variant=a.int8_variant,
                    noise_seed=a.noise_seed)
    if not a.no_figures:
        from get_ptq.figures import make_all_figures
        focus = [c for c in ("int8_all", "mix_int8_fp16", "fp16") if c in configs]
        for p in make_all_figures(a.out, a.data_dir, configs, focus or ["fp32"], dataset=a.dataset):
            print("figure:", p)


if __name__ == "__main__":
    main()
