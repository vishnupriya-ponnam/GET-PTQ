"""Make the folder MedSegDiff's trainer reads (images/*.png + masks/*.png) from GET's TRAIN split only
(minus the team's 10% validation slice, which scripts/train_medsegdiff.py uses to select the checkpoint).

MedSegDiff's CustomDataset globs <dir>/images/*.png and <dir>/masks/*.png and pairs them by sorted
order, so the folder must contain exactly the training images, with identical names in both
sub-folders. Files are symlinked (copied with --copy), never moved. Test images are never included.

  python scripts/make_split_folders.py --data_dir ../GET/Dataset/busi \
      --split_file ../GET/Dataset/busi/busi_train_test_names.pkl --out work/medsegdiff_v2/busi/train
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from get_ptq.multistage import check_files, load_split, train_val_split  # noqa: E402


def make_train_folder(data_dir, split_file, out, val_fraction=0.1, seed=0, copy=False):
    """Fill <out>/images and <out>/masks with the FIT part of GET's train split.

    val_fraction > 0 holds out the team's validation slice (train_val_split: max(4, round(10%)),
    seed 0) for checkpoint selection; 0 = the whole train split. Returns (fit_names, val_names).
    """
    train, test = load_split(split_file, "train"), load_split(split_file, "test")
    assert not set(train) & set(test), "train and test splits overlap"
    check_files(data_dir, train)
    fit, val = train_val_split(train, val_fraction, seed) if val_fraction > 0 else (train, [])
    for sub in ("images", "masks"):
        d = os.path.join(out, sub)
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        for n in fit:
            src, dst = os.path.abspath(os.path.join(data_dir, sub, n + ".png")), os.path.join(d, n + ".png")
            shutil.copyfile(src, dst) if copy else os.symlink(src, dst)
    assert not set(os.listdir(os.path.join(out, "images"))) & {n + ".png" for n in val + test}
    print(f"{len(fit)} training pairs in {out} (held out for selection: {len(val)}; test excluded: {len(test)})")
    return fit, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_fraction", type=float, default=0.1, help="0 = use the whole train split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="copy instead of symlink (e.g. on Google Drive)")
    a = ap.parse_args()
    make_train_folder(a.data_dir, a.split_file, a.out, a.val_fraction, a.seed, a.copy)


if __name__ == "__main__":
    main()
