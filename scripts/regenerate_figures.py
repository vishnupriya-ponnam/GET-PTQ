#!/usr/bin/env python3
"""Regenerate figures from completed PTQ results, without loading models or running inference."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, help='Existing result directory containing CSVs and predictions.npz')
    parser.add_argument('--data_dir', required=True, help='Dataset directory containing images/')
    parser.add_argument('--dataset', default='')
    args = parser.parse_args()

    import pandas as pd
    from get_ptq.figures import make_all_figures

    out = Path(args.out)
    summary = pd.read_csv(out/'summary.csv')
    configs = {row.config: (row.label,) for row in summary.itertuples() if row.config != 'pytorch_fp32'}
    focus = [slug for slug in ('int8_all', 'mix_int8_fp16', 'fp16') if slug in configs] or ['fp32']
    paths = make_all_figures(str(out), args.data_dir, configs, focus_configs=focus, dataset=args.dataset)
    for path in paths:
        print(path)
    # Clear the old warning only after every figure has been regenerated successfully.
    (out/'FIGURES_FAILED.txt').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
