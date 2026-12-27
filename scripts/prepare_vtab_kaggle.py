#!/usr/bin/env python
"""Build the ImageFolder layout ``utils/data.py::vtab`` reads, without copying images.

  <output>/train/<class folder>/<image>   (symlinks; hardlink / copy fallback for Windows)
  <output>/test/<class folder>/<image>

VTAB for class-incremental learning (the ``vtab-cil`` release used by PILOT / QKD) is already split:
``vtab-cil/vtab/{train,test}/`` with the same 50 class folders on both sides (5 datasets x 10
classes, about 1,800 train / 8,600 test images).  The split is linked as it is, never re-made.
``--input-dir`` (default ``/kaggle/input``, read-only) is searched for such a tree; when several
exist, a path naming VTAB wins, then the shallowest one.

ImageFolder numbers the classes of ``train/`` and ``test/`` separately, by sorted folder name, so
different folder names on the two sides would silently mislabel the test set: that is an error here.
Every class needs >= 2 train images (the class covariance of a single image is NaN).
Every run writes ``<output>/split_meta.json`` (source, counts, per-class min/max, SHA-256 of the
sorted train / test file lists, link types).
"""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import shutil
import sys

try:                                    # python scripts/prepare_vtab_kaggle.py
    import prepare_cub_kaggle as _cub
    import prepare_inr_kaggle as _inr
except ImportError:                     # from scripts import prepare_vtab_kaggle
    from scripts import prepare_cub_kaggle as _cub
    from scripts import prepare_inr_kaggle as _inr

Linker, link_split = _inr.Linker, _inr.link_split
_class_dirs, _check_no_overlap = _inr._class_dirs, _inr._check_no_overlap

EXPECT_CLASSES = 50
MIN_TRAIN = 2
SPLIT_META = "split_meta.json"


# ---------------------------------------------------------------- discovery
def find_split_trees(root: str, max_depth: int = 5) -> list[tuple[str, int, int]]:
    """Every folder under ``root`` with ``train/`` + ``test/`` -> (path, train classes, test classes)."""
    level, out = [os.path.abspath(root)], []
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            tr, te = os.path.join(d, "train"), os.path.join(d, "test")
            if os.path.isdir(tr) and os.path.isdir(te):
                out.append((d, len(_class_dirs(tr)), len(_class_dirs(te))))
                continue
            try:
                nxt += [os.path.join(d, e) for e in sorted(os.listdir(d))
                        if not e.startswith(".") and os.path.isdir(os.path.join(d, e))]
            except OSError:
                pass
        level = nxt
    return out


def pick_vtab(trees: list[tuple[str, int, int]], root: str, expect: int = EXPECT_CLASSES) -> str | None:
    root = os.path.abspath(root)
    keep = [d for d, n_train, n_test in trees if n_train == n_test == expect]
    # only the path below --input-dir and that folder's own name count, not its parents
    named = lambda d: "vtab" in os.path.relpath(d, os.path.dirname(root)).lower()
    return min(keep, key=lambda d: (not named(d), d.count(os.sep), d)) if keep else None


# ------------------------------------------------------------- verification
def verify(out: str, expect: int = EXPECT_CLASSES) -> tuple[dict, int]:
    """-> ({split: {class: [images]}}, images that are byte-identical under one name in both splits).

    Unlike the ImageNet-R check, a file name used on both sides is legal: the released split may
    number each side from 1.  Identical content is reported, not rejected: the split is not ours."""
    files = {s: _cub.split_files(out, s) for s in ("train", "test")}
    for split, classes in files.items():
        if len(classes) != expect:
            raise AssertionError(f"expected {expect} classes in {split}/, got {len(classes)}")
        for c, names in classes.items():
            for fn in names:
                p = os.path.join(out, split, c, fn)
                if not os.path.exists(p):
                    raise FileNotFoundError(f"broken link: {p} -> {os.readlink(p)}")
    odd = sorted(set(files["train"]) ^ set(files["test"]))
    if odd:
        raise AssertionError(f"train/ and test/ have different class folders (labels would not match), e.g. {odd[:4]}")
    small = sorted(c for c, v in files["train"].items() if len(v) < MIN_TRAIN)
    if small:
        raise AssertionError(f"{len(small)} class(es) with < {MIN_TRAIN} train images, e.g. {small[0]} "
                             "(the class covariance would be NaN)")
    leaked = sum(filecmp.cmp(os.path.join(out, "train", c, fn), os.path.join(out, "test", c, fn), shallow=False)
                 for c in files["train"] for fn in set(files["train"][c]) & set(files["test"][c]))
    return files, leaked


# ------------------------------------------------------------- split record
def write_split_meta(out: str, src: str, input_dir: str, links: dict, files: dict, leaked: int) -> dict:
    sizes = {s: [len(v) for v in files[s].values()] for s in files}
    meta = {
        "dataset": "vtab",
        "source": "split", "source_label": "pre-split",
        "source_path": os.path.abspath(src), "input_dir": os.path.abspath(input_dir),
        "split_ratio": None, "split_seed": None,
        "num_classes": len(files["train"]),
        "train_images": sum(sizes["train"]), "test_images": sum(sizes["test"]),
        "min_train_per_class": min(sizes["train"]), "max_train_per_class": max(sizes["train"]),
        "min_test_per_class": min(sizes["test"]), "max_test_per_class": max(sizes["test"]),
        "train_sha256": _cub.manifest_sha256(files["train"]), "test_sha256": _cub.manifest_sha256(files["test"]),
        "identical_train_test_images": leaked,
        "links": dict(links),
    }
    with open(os.path.join(out, SPLIT_META), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default="/kaggle/input")
    ap.add_argument("--output-dir", default="/kaggle/working/data/vtab")
    ap.add_argument("--expect-classes", type=int, default=EXPECT_CLASSES)
    a = ap.parse_args(argv)

    trees = find_split_trees(a.input_dir) if os.path.isdir(a.input_dir) else []
    src = pick_vtab(trees, a.input_dir, a.expect_classes)
    for d, n_train, n_test in trees:
        print(f"candidate: {n_train} train / {n_test} test classes  {d}" + ("  <- used" if d == src else ""))
    if src is None:
        print(f"ERROR: no VTAB under {a.input_dir}: need a folder with train/ and test/, {a.expect_classes} class "
              "folders in each (attach the vtab-cil release as a Kaggle dataset, or pass --input-dir)", file=sys.stderr)
        return 2
    _check_no_overlap(src, a.output_dir)
    os.makedirs(a.output_dir, exist_ok=True)
    for split in ("train", "test"):                # links of an earlier source must not linger
        shutil.rmtree(os.path.join(a.output_dir, split), ignore_errors=True)
    link = Linker()
    link_split(src, a.output_dir, link)
    files, leaked = verify(a.output_dir, a.expect_classes)
    if leaked:
        print(f"WARNING: {leaked} image(s) are byte-identical in train/ and test/ of the source", file=sys.stderr)
    meta = write_split_meta(a.output_dir, src, a.input_dir, link.counts, files, leaked)
    print(f"split_meta: {json.dumps(meta)}")
    print(f"links: {link.counts}")
    print(f"OK: {a.output_dir}  {meta['num_classes']} classes | train={meta['train_images']} "
          f"test={meta['test_images']} images")
    print(f"export VTAB_DATA_DIR={a.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
