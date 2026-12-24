#!/usr/bin/env python
"""Build the ImageFolder layout the repo expects for ImageNet-A without copying images.

  <output>/train/<n01498041>/<image>.jpg   (symlinks; hardlink / copy fallback)
  <output>/test/<n01498041>/<image>.jpg

The official ``imagenet-a.tar`` (~650 MB, ~7,500 images, 200 synset folders) has no split.
Sources recognised under ``--input-dir`` (default ``/kaggle/input``, read-only):
  A. an already split ``train/`` + ``test/`` ImageFolder tree (200 classes in each)
     -> linked as is (log: "pre-split")
  B. the raw release ``imagenet-a/`` = 200 class folders, no split
     -> fixed stratified split per class (log: "split 80/20"): files sorted by name, shuffled
        with ``--split-seed`` (per-class RNG), round(n * ratio) to train, the rest to test,
        clamped so that every class keeps >= ``--min-train`` (2) train images -- a class
        covariance from a single image is NaN and breaks the router alignment -- and
        >= ``--min-test`` (1) test images.  80/20 -> ~6,000 train / ~1,500 test images.
ImageNet-R has 200 synset folders too: a tree is accepted as ImageNet-A only if it holds at
most ``--max-images`` (12,000) images and its path does not name ImageNet-R; when several
candidates remain, a path naming ImageNet-A wins (pass ``--input-dir`` to pick one yourself).
``--download`` fetches the official tar into /kaggle/tmp (not /kaggle/working) when nothing is
found (needs Kaggle Internet).
Every run writes ``<output>/split_meta.json`` (source, ratio, seed, counts, per-class min/max).

NOTE: a type-B split is reproducible for a given seed but is NOT the exact file list of the
PILOT / QKD split; numbers are only strictly comparable with the paper on a type-A source
that carries that split.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import tarfile
import urllib.request

try:                                    # python scripts/prepare_ina_kaggle.py
    import prepare_inr_kaggle as _inr
except ImportError:                     # from scripts import prepare_ina_kaggle
    from scripts import prepare_inr_kaggle as _inr

# the helpers proven on ImageNet-R (same ImageFolder conventions)
Linker, verify, _images, _class_dirs = _inr.Linker, _inr.verify, _inr._images, _inr._class_dirs
_safe_extract, _check_no_overlap, USER_AGENT = _inr._safe_extract, _inr._check_no_overlap, _inr.USER_AGENT

INA_URL = "https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar"
EXPECT_CLASSES = 200
MAX_IMAGES = 12000          # ImageNet-A ~7,500; ImageNet-R 30,000 (train split alone ~24,000)
MIN_TRAIN, MIN_TEST = 2, 1
SPLIT_META = "split_meta.json"
_INA_NAME = re.compile(r"imagenet[-_ ]?a(?![a-z])|(?<![a-z])in[-_]?a(?![a-z])", re.I)
_INR_NAME = re.compile(r"imagenet[-_ ]?r(?![a-z])|(?<![a-z])inr(?![a-z])", re.I)


# ---------------------------------------------------------------- discovery
def _count(d: str) -> int:
    return sum(len(_images(os.path.join(d, c))) for c in _class_dirs(d))


def _kind(d: str, expect: int):
    """"split" | "raw" | None for one folder (exactly ``expect`` classes)."""
    tr, te = os.path.join(d, "train"), os.path.join(d, "test")
    if (os.path.isdir(tr) and os.path.isdir(te)
            and len(_class_dirs(tr)) == expect and len(_class_dirs(te)) == expect):
        return "split"
    if os.path.basename(os.path.normpath(d)) in ("train", "test", "val"):
        return None                     # one half of a split tree is not a raw release
    return "raw" if len(_class_dirs(d)) == expect else None


def find_candidates(root: str, expect: int = EXPECT_CLASSES, max_depth: int = 5) -> list:
    """Every (kind, path, n_images) tree under ``root``, breadth-first; a split tree hides
    its own ``train/`` / ``test/`` children."""
    root = os.path.abspath(root)
    level, out = [root], []
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            kind = _kind(d, expect)
            if kind == "split":
                out.append((kind, d, _count(os.path.join(d, "train")) + _count(os.path.join(d, "test"))))
                continue
            if kind == "raw":
                out.append((kind, d, _count(d)))
                continue
            try:
                nxt += [os.path.join(d, e) for e in sorted(os.listdir(d))
                        if not e.startswith(".") and os.path.isdir(os.path.join(d, e))]
            except OSError:
                pass
        level = nxt
    return out


def find_ina_source(root: str, expect: int = EXPECT_CLASSES, max_images: int = MAX_IMAGES,
                    verbose: bool = False):
    """-> ("split"|"raw", path) or None.  Rejects ImageNet-R-sized or ImageNet-R-named trees;
    prefers a path naming ImageNet-A, then a pre-split tree, then the shallowest one."""
    root_abs = os.path.abspath(root)
    cands = find_candidates(root, expect)
    keep = []
    for kind, path, n in cands:
        rel = os.path.relpath(path, os.path.dirname(root_abs))
        why = ("> %d images (ImageNet-R?)" % max_images if n > max_images
               else "path names ImageNet-R" if _INR_NAME.search(rel) and not _INA_NAME.search(rel) else "")
        if verbose:
            print(f"candidate {kind:5s} {n:6d} images  {path}" + (f"  -> skipped: {why}" if why else ""))
        if not why:
            keep.append((not _INA_NAME.search(rel), kind != "split", path.count(os.sep), path, kind))
    if not keep:
        return None
    best = min(keep)
    return best[4], best[3]


# ---------------------------------------------------------------- splitting
def split_class(files: list[str], cls: str, ratio: float, seed: int,
                min_train: int = MIN_TRAIN, min_test: int = MIN_TEST) -> tuple[list[str], list[str]]:
    """Deterministic per-class split: sorted -> shuffled by (seed, class) -> head to train,
    with ``min_train <= n_train <= n - min_test``."""
    files = sorted(files)
    n = len(files)
    if n < min_train + min_test:
        raise ValueError(f"class {cls!r} has {n} image(s); need >= {min_train + min_test} "
                         f"(>= {min_train} train + >= {min_test} test)")
    rng = random.Random(f"{seed}:{cls}")      # str seeds are stable across runs / PYTHONHASHSEED
    rng.shuffle(files)
    n_train = min(max(int(round(n * ratio)), min_train), n - min_test)
    return sorted(files[:n_train]), sorted(files[n_train:])


def link_raw(src: str, out: str, ratio: float, seed: int, link: Linker,
             min_train: int = MIN_TRAIN, min_test: int = MIN_TEST) -> None:
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"--split-ratio must be in (0, 1), got {ratio}")
    for cls in _class_dirs(src):
        train, test = split_class(_images(os.path.join(src, cls)), cls, ratio, seed, min_train, min_test)
        for split, files in (("train", train), ("test", test)):
            for fn in files:
                link(os.path.join(src, cls, fn), os.path.join(out, split, cls, fn))


def link_split(src: str, out: str, link: Linker) -> None:
    _inr.link_split(src, out, link)


# ------------------------------------------------------------- verification
def class_counts(out: str) -> dict:
    """{split: {class: n_images}} of a prepared tree."""
    res = {}
    for split in ("train", "test"):
        base = os.path.join(out, split)
        res[split] = {c: len([f for f in os.listdir(os.path.join(base, c)) if not f.startswith(".")])
                      for c in sorted(os.listdir(base)) if os.path.isdir(os.path.join(base, c))}
    return res


def verify_ina(out: str, expect_classes: int = EXPECT_CLASSES, min_train: int = MIN_TRAIN,
               min_test: int = MIN_TEST) -> dict:
    """``verify`` of the ImageNet-R script (class count, same class set, no broken link, no
    leakage) + every class keeps ``min_train`` / ``min_test`` images; adds per-class min/max."""
    stats = verify(out, expect_classes)
    per = class_counts(out)
    for split, need in (("train", min_train), ("test", min_test)):
        small = {c: n for c, n in per[split].items() if n < need}
        if small:
            c = sorted(small)[0]
            raise AssertionError(f"{len(small)} class(es) with < {need} {split} image(s), e.g. {c}: {small[c]} "
                                 + ("(a 1-image class covariance is NaN: use a raw source / other split)"
                                    if split == "train" else ""))
        vals = list(per[split].values())
        stats[split].update(min_per_class=min(vals), max_per_class=max(vals))
    return stats


def write_split_meta(out: str, kind: str, src: str, input_dir: str, stats: dict, links: dict,
                     ratio, seed, min_train: int, min_test: int) -> dict:
    meta = {
        "dataset": "imageneta",
        "source": kind, "source_label": "pre-split" if kind == "split" else f"split {_ratio_label(ratio)}",
        "source_path": os.path.abspath(src), "input_dir": os.path.abspath(input_dir),
        "split_ratio": ratio, "split_seed": seed,
        "min_train_required": min_train, "min_test_required": min_test,
        "num_classes": stats["train"]["classes"],
        "train_images": stats["train"]["images"], "test_images": stats["test"]["images"],
        "min_train_per_class": stats["train"]["min_per_class"],
        "max_train_per_class": stats["train"]["max_per_class"],
        "min_test_per_class": stats["test"]["min_per_class"],
        "max_test_per_class": stats["test"]["max_per_class"],
        "links": dict(links),
    }
    with open(os.path.join(out, SPLIT_META), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def _ratio_label(ratio) -> str:
    if ratio is None:
        return "?"
    a = int(round(ratio * 100))
    return f"{a}/{100 - a}"


# ----------------------------------------------------------------- download
def download_and_extract(download_dir: str, raw_dir: str, url: str = INA_URL,
                         expect: int = EXPECT_CLASSES) -> str:
    os.makedirs(download_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    tar_path = os.path.join(download_dir, "imagenet-a.tar")
    if not os.path.isfile(tar_path):
        print(f"downloading {url} -> {tar_path}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        part = tar_path + ".part"
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 22)
        os.replace(part, tar_path)
    if not find_candidates(raw_dir, expect):
        print(f"extracting -> {raw_dir}", flush=True)
        with tarfile.open(tar_path) as tar:
            _safe_extract(tar, raw_dir)
    return raw_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default="/kaggle/input")
    ap.add_argument("--output-dir", default="/kaggle/working/data/imageneta")
    ap.add_argument("--split-ratio", type=float, default=0.8, help="train fraction per class (raw source)")
    ap.add_argument("--split-seed", type=int, default=1993, help="per-class shuffle seed (raw source)")
    ap.add_argument("--min-train", type=int, default=MIN_TRAIN, help="train images every class keeps")
    ap.add_argument("--min-test", type=int, default=MIN_TEST, help="test images every class keeps")
    ap.add_argument("--download", action="store_true", help="download ImageNet-A if none is found")
    ap.add_argument("--download-dir", default="/kaggle/tmp/ina_download")
    ap.add_argument("--raw-dir", default="/kaggle/tmp/ina_raw")
    ap.add_argument("--expect-classes", type=int, default=EXPECT_CLASSES)
    ap.add_argument("--max-images", type=int, default=MAX_IMAGES,
                    help="larger 200-class trees are taken for ImageNet-R and skipped")
    a = ap.parse_args(argv)
    if a.min_train < 2 or a.min_test < 1:
        ap.error("--min-train must be >= 2 and --min-test >= 1")

    found = (find_ina_source(a.input_dir, a.expect_classes, a.max_images, verbose=True)
             if os.path.isdir(a.input_dir) else None)
    if found is None and a.download:
        found = find_ina_source(download_and_extract(a.download_dir, a.raw_dir, expect=a.expect_classes),
                                a.expect_classes, a.max_images, verbose=True)
    if found is None:
        print(f"ERROR: no ImageNet-A ({a.expect_classes} classes, <= {a.max_images} images) under "
              f"{a.input_dir} (attach a Kaggle dataset or use --download)", file=sys.stderr)
        return 2
    kind, src = found
    label = "pre-split" if kind == "split" else f"split {_ratio_label(a.split_ratio)}"
    print(f"source: {label} ({kind}) -> {src}")
    _check_no_overlap(src, a.output_dir)
    os.makedirs(a.output_dir, exist_ok=True)
    for split in ("train", "test"):                # a previous split (other seed) must not linger
        shutil.rmtree(os.path.join(a.output_dir, split), ignore_errors=True)
    link = Linker()
    if kind == "split":
        link_split(src, a.output_dir, link)
    else:
        print(f"split: ratio={a.split_ratio} seed={a.split_seed} min_train={a.min_train} "
              f"min_test={a.min_test} (stratified per class)")
        link_raw(src, a.output_dir, a.split_ratio, a.split_seed, link, a.min_train, a.min_test)
    stats = verify_ina(a.output_dir, a.expect_classes, a.min_train, a.min_test)
    total = stats["train"]["images"] + stats["test"]["images"]
    meta = write_split_meta(a.output_dir, kind, src, a.input_dir, stats, link.counts,
                            a.split_ratio if kind == "raw" else None,
                            a.split_seed if kind == "raw" else None, a.min_train, a.min_test)
    print(f"split_meta: {json.dumps(meta)}")
    print(f"links: {link.counts}")
    print(f"source = {label} | train={stats['train']['images']} test={stats['test']['images']} "
          f"(train fraction {stats['train']['images'] / max(total, 1):.3f}; ImageNet-A 80/20 ~6,000 / ~1,500)")
    print(f"min_train_per_class={stats['train']['min_per_class']} max_train_per_class="
          f"{stats['train']['max_per_class']} | min_test_per_class={stats['test']['min_per_class']} "
          f"max_test_per_class={stats['test']['max_per_class']}")
    print(f"OK: {a.output_dir}  ({stats['train']['classes']} classes in train/ and test/)")
    print(f"export IMAGENETA_DATA_DIR={a.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
