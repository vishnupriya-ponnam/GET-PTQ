"""Test/calibration data loading that matches GET's Image_Dataset (test transform).

GET's test transform is: divide by 255, resize to 224 x 224 (bilinear for the image,
nearest for the mask). The image is then mapped to [-1, 1] and the mask is binarized
as mean(RGB) >= 0.5. We reproduce that here without the albumentations dependency.
"""
from __future__ import annotations

import os
import pickle

import cv2
import numpy as np
from PIL import Image

IMG_SIZE = 224
SPLIT_FILES = {
    "bus": "bus/bus_train_test_names.pkl",
    "busi": "busi/busi_train_test_names.pkl",
    "glas": "glas/glas_train_test_names.pkl",
    "ham10000": "ham10000/ham10000_train_test_names.pkl",
    "kvasir-instrument": "kvasir-instrument/kvasir_train_test_names.pkl",
}


def resolve_split_file(get_root: str | None, dataset: str, split_file: str | None = None) -> str:
    """Single source of truth for the split pickle path (explicit file wins over <get_root>/Dataset/<pkl>)."""
    if split_file:
        path = split_file
    elif get_root:
        if dataset not in SPLIT_FILES:
            raise ValueError(f"unknown dataset {dataset!r}; known: {sorted(SPLIT_FILES)}")
        path = os.path.join(get_root, "Dataset", SPLIT_FILES[dataset])
    else:
        raise ValueError("either split_file or get_root must be provided to resolve split names")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"split file not found: {path}")
    return path


def split_names(get_root: str | None, dataset: str, split: str, split_file: str | None = None) -> list[str]:
    """Ordered image IDs (strings) of a split. split_file overrides <get_root>/Dataset/<pkl>."""
    path = resolve_split_file(get_root, dataset, split_file)
    with open(path, "rb") as f:
        return [str(n) for n in pickle.load(f)[split]["name_list"]]


def load_pair(data_dir: str, name: str):
    """Return (image in [-1, 1] as (3, 224, 224) float32, GT mask (224, 224) uint8 {0,1})."""
    img = np.array(Image.open(os.path.join(data_dir, "images", name + ".png")).convert("RGB"), np.float32) / 255.0
    msk = np.array(Image.open(os.path.join(data_dir, "masks", name + ".png")).convert("RGB"), np.float32)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    msk = cv2.resize(msk, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    img = (2 * img - 1).transpose(2, 0, 1).copy()
    gt = ((msk / 255.0).mean(-1) >= 0.5).astype(np.uint8)
    return img, gt


def check_dataset(get_root: str | None, dataset: str, data_dir: str, split_file: str | None = None) -> dict:
    """Fail early on missing files, empty splits, duplicate IDs, or train/test overlap."""
    ids = {}
    missing = []
    for split in ("train", "test"):
        names = split_names(get_root, dataset, split, split_file)
        if not names:
            raise ValueError(f"{dataset}/{split}: split is empty")
        if len(set(names)) != len(names):
            raise ValueError(f"{dataset}/{split}: split contains duplicate sample IDs")
        ids[split] = names
        for n in names:
            for sub in ("images", "masks"):
                if not os.path.isfile(os.path.join(data_dir, sub, n + ".png")):
                    missing.append(f"{sub}/{n}.png")
    overlap = sorted(set(ids["train"]) & set(ids["test"]))
    if overlap:
        raise ValueError(f"{dataset}: train and test splits overlap on {len(overlap)} ID(s), e.g. {overlap[:5]}")
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} files missing in {data_dir} (e.g. {missing[:3]}). "
            "Run scripts/prepare_dataset.py on the raw download first.")
    return ids
