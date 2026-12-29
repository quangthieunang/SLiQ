#!/usr/bin/env python3
"""CIFAR-100: extract and verify with torchvision, then write split_meta.json (Cell 3 of
kaggle_train_cifar100_t4x2.ipynb).

  python scripts/prepare_cifar100_local.py [--output-dir ../data/cifar100]

An archive already in the folder (scripts/fast_download.py cifar) is checked by MD5 and reused.
"""
import argparse
import hashlib
import json
import os

import numpy as np
from torchvision.datasets import CIFAR100


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=os.path.abspath(os.path.join(here, "..", "..", "data", "cifar100")))
    root = os.path.abspath(os.path.expanduser(ap.parse_args().output_dir))
    os.makedirs(root, exist_ok=True)
    train = CIFAR100(root, train=True, download=True)
    test = CIFAR100(root, train=False, download=True)
    per_train, per_test = np.bincount(train.targets), np.bincount(test.targets)

    def md5(name):
        with open(os.path.join(root, "cifar-100-python", name), "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    meta = {"dataset": "cifar100", "source": "torchvision", "source_label": "official split",
            "source_path": os.path.join(root, "cifar-100-python"), "split_ratio": None, "split_seed": None,
            "num_classes": len(train.classes), "train_images": len(train), "test_images": len(test),
            "min_train_per_class": int(per_train.min()), "max_train_per_class": int(per_train.max()),
            "min_test_per_class": int(per_test.min()), "max_test_per_class": int(per_test.max()),
            "train_md5": md5("train"), "test_md5": md5("test")}
    if (meta["num_classes"], len(train), len(test)) != (100, 50000, 10000):
        raise SystemExit(f"unexpected CIFAR-100 content: {meta}")
    with open(os.path.join(root, "split_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"OK: {root}  train={len(train)}  test={len(test)}  classes={meta['num_classes']}")


if __name__ == "__main__":
    main()
