"""Check that two repositories (e.g. GET and GMS) use the SAME train/test images, in the SAME order.

Equal counts are not enough: this compares ordered IDs, uniqueness, train/test disjointness and (if
--data_dir_root is given) that every image/mask file exists. It writes <out>/<dataset>.json with the
ordered IDs and a hash, and exits non-zero on any mismatch.

  python scripts/check_splits.py --a ../GET --b ../GMS --out splits
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from get_ptq.data import SPLIT_FILES, split_names  # noqa: E402

DATASETS = ("bus", "busi", "glas", "kvasir-instrument")


def check(a_root, b_root, dataset, data_dir=None):
    problems = []
    ids = {}
    for tag, root in (("a", a_root), ("b", b_root)):
        ids[tag] = {s: split_names(root, dataset, s) for s in ("train", "test")}
        for s, v in ids[tag].items():
            if len(set(v)) != len(v):
                problems.append(f"{tag}/{s}: duplicate IDs")
        if set(ids[tag]["train"]) & set(ids[tag]["test"]):
            problems.append(f"{tag}: train and test overlap")
    for s in ("train", "test"):
        if ids["a"][s] != ids["b"][s]:
            same_set = set(ids["a"][s]) == set(ids["b"][s])
            problems.append(f"{s}: lists differ ({'same members, different order' if same_set else 'different members'}; "
                            f"{len(ids['a'][s])} vs {len(ids['b'][s])})")
    if data_dir:
        for s in ("train", "test"):
            for n in ids["a"][s]:
                for sub in ("images", "masks"):
                    if not os.path.isfile(os.path.join(data_dir, sub, n + ".png")):
                        problems.append(f"missing {sub}/{n}.png")
    digest = hashlib.sha256(json.dumps(ids["a"]).encode()).hexdigest()
    return problems, ids["a"], digest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="first repo root (authoritative, e.g. GET)")
    ap.add_argument("--b", required=True, help="second repo root (e.g. GMS)")
    ap.add_argument("--data_dir_root", help="directory holding <dataset>/images and masks (optional file check)")
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--out", default="splits")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bad = False
    for ds in a.datasets:
        dd = os.path.join(a.data_dir_root, ds) if a.data_dir_root else None
        problems, ids, digest = check(a.a, a.b, ds, dd)
        json.dump({"dataset": ds, "sha256": digest, **ids}, open(os.path.join(a.out, ds + ".json"), "w"))
        status = "OK" if not problems else "MISMATCH"
        print(f"{ds}: {status} train={len(ids['train'])} test={len(ids['test'])} sha256={digest[:12]}")
        for p in problems[:10]:
            print("   ", p)
        bad |= bool(problems)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
