#!/usr/bin/env python
"""Build the ImageFolder layout the repo expects for ImageNet-R without copying images.

  <output>/train/<n01443537>/<image>.jpg   (symlinks; hardlink / copy fallback)
  <output>/test/<n01443537>/<image>.jpg

Sources recognised under ``--input-dir`` (default ``/kaggle/input``, read-only):
  A. an already split ``train/`` + ``test/`` ImageFolder tree (>= 200 classes in each)
     -> linked as is (keeps the split that came with the dataset)
  B. the raw release ``imagenet-r/`` = 200 class folders, no split
     -> fixed stratified split per class: files sorted by name, shuffled with
        ``--split-seed`` (per-class RNG), first round(n * ratio) to train, rest to test,
        at least one image on each side (80/20 -> ~24,000 / ~6,000 images)
``--download`` fetches the official ``imagenet-r.tar`` into /kaggle/tmp (not /kaggle/working)
when nothing is found (needs Kaggle Internet).
Every run writes ``<output>/split_meta.json`` (source raw|split, ratio, seed, image counts) so a
training run can record exactly which split it used.

NOTE: a type-B split is reproducible for a given seed but is NOT the exact file list of the
PILOT / QKD split; numbers are only strictly comparable with the paper on a type-A source
that carries that split.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tarfile
import urllib.request

INR_URL = "https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar"
USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/120.0 Safari/537.36")
# same extensions torchvision.datasets.ImageFolder accepts
IMG_EXT = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")
EXPECT_CLASSES = 200


# ---------------------------------------------------------------- discovery
def _images(d: str) -> list[str]:
    try:
        names = os.listdir(d)
    except OSError:
        return []
    return sorted(n for n in names if not n.startswith(".") and n.lower().endswith(IMG_EXT)
                  and os.path.isfile(os.path.join(d, n)))


def _class_dirs(d: str) -> list[str]:
    """Sub-folders of ``d`` that directly hold at least one image."""
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return []
    return [n for n in names if not n.startswith(".") and os.path.isdir(os.path.join(d, n))
            and _images(os.path.join(d, n))]


def _is_split_tree(d: str, expect: int) -> bool:
    tr, te = os.path.join(d, "train"), os.path.join(d, "test")
    return (os.path.isdir(tr) and os.path.isdir(te)
            and len(_class_dirs(tr)) >= expect and len(_class_dirs(te)) >= expect)


def _is_raw_tree(d: str, expect: int) -> bool:
    if os.path.basename(os.path.normpath(d)) in ("train", "test", "val"):
        return False            # one half of a split tree is not a raw release
    return len(_class_dirs(d)) >= expect


def find_inr_source(root: str, expect: int = EXPECT_CLASSES, max_depth: int = 5):
    """-> ("split"|"raw", path) or None; breadth-first, so shallow folders win and a split
    tree is found before its own ``train/`` child."""
    root = os.path.abspath(root)
    level = [root]
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            if _is_split_tree(d, expect):
                return "split", d
            if _is_raw_tree(d, expect):
                return "raw", d
            try:
                nxt += [os.path.join(d, e) for e in sorted(os.listdir(d))
                        if not e.startswith(".") and os.path.isdir(os.path.join(d, e))]
            except OSError:
                pass
        level = nxt
    return None


# ------------------------------------------------------------------ linking
class Linker:
    """symlink -> hardlink -> copy (Windows without the symlink privilege, cross-device)."""

    def __init__(self) -> None:
        self.counts = {"symlink": 0, "hardlink": 0, "copy": 0}

    def __call__(self, src: str, dst: str) -> None:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.lexists(dst):
            os.remove(dst)
        src = os.path.abspath(src)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"source image missing: {src}")
        try:
            os.symlink(src, dst)
            self.counts["symlink"] += 1
            return
        except (OSError, NotImplementedError):
            pass
        try:
            os.link(src, dst)
            self.counts["hardlink"] += 1
            return
        except OSError:
            pass
        shutil.copy2(src, dst)
        self.counts["copy"] += 1


def split_class(files: list[str], cls: str, ratio: float, seed: int) -> tuple[list[str], list[str]]:
    """Deterministic per-class split: sorted -> shuffled by (seed, class) -> head to train."""
    files = sorted(files)
    n = len(files)
    if n < 2:
        raise ValueError(f"class {cls!r} has {n} image(s); need >= 2 for a train/test split")
    rng = random.Random(f"{seed}:{cls}")      # str seeds are stable across runs / PYTHONHASHSEED
    rng.shuffle(files)
    n_train = min(max(int(round(n * ratio)), 1), n - 1)
    return sorted(files[:n_train]), sorted(files[n_train:])


def link_split(src: str, out: str, link: Linker) -> None:
    for split in ("train", "test"):
        base = os.path.join(src, split)
        for cls in _class_dirs(base):
            for fn in _images(os.path.join(base, cls)):
                link(os.path.join(base, cls, fn), os.path.join(out, split, cls, fn))


def link_raw(src: str, out: str, ratio: float, seed: int, link: Linker) -> None:
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"--split-ratio must be in (0, 1), got {ratio}")
    for cls in _class_dirs(src):
        train, test = split_class(_images(os.path.join(src, cls)), cls, ratio, seed)
        for split, files in (("train", train), ("test", test)):
            for fn in files:
                link(os.path.join(src, cls, fn), os.path.join(out, split, cls, fn))


def _check_no_overlap(src: str, out: str) -> None:
    s, o = os.path.realpath(src), os.path.realpath(out)
    if s == o or o.startswith(s + os.sep) or s.startswith(o + os.sep):
        raise ValueError(f"--output-dir {out} overlaps the source {src}")


# ------------------------------------------------------------- verification
def verify(out: str, expect_classes: int = EXPECT_CLASSES) -> dict:
    """200 classes on both sides, same class set, no broken link, no image in both splits."""
    stats, seen = {}, {}
    for split in ("train", "test"):
        base = os.path.join(out, split)
        if not os.path.isdir(base):
            raise FileNotFoundError(f"missing {base}")
        classes = [c for c in sorted(os.listdir(base)) if os.path.isdir(os.path.join(base, c))]
        names, targets, n = set(), set(), 0
        for c in classes:
            files = [f for f in os.listdir(os.path.join(base, c)) if not f.startswith(".")]
            if not files:
                raise AssertionError(f"empty class folder: {os.path.join(base, c)}")
            for fn in files:
                p = os.path.join(base, c, fn)
                if not os.path.exists(p):          # broken symlink
                    raise FileNotFoundError(f"broken link: {p} -> {os.readlink(p)}")
                names.add((c, fn))
                targets.add(os.path.realpath(p))
                n += 1
        stats[split] = {"classes": len(classes), "images": n}
        seen[split] = (set(classes), names, targets)
    for split in ("train", "test"):
        if stats[split]["classes"] != expect_classes:
            raise AssertionError(f"expected {expect_classes} classes, got {stats}")
    if seen["train"][0] != seen["test"][0]:
        raise AssertionError("train/ and test/ have different class folders")
    leak = (seen["train"][1] & seen["test"][1]) or (seen["train"][2] & seen["test"][2])
    if leak:
        raise AssertionError(f"{len(leak)} image(s) in both train and test, e.g. {sorted(leak)[0]}")
    return stats


SPLIT_META = "split_meta.json"


def write_split_meta(out: str, kind: str, src: str, input_dir: str, stats: dict, links: dict,
                     ratio, seed) -> dict:
    """``<out>/split_meta.json``: which split every later run trains on (``source`` = "split"
    keeps the dataset's own train/test lists, "raw" = our stratified per-class split)."""
    meta = {
        "source": kind, "source_path": os.path.abspath(src), "input_dir": os.path.abspath(input_dir),
        "split_ratio": ratio, "split_seed": seed,
        "num_classes": stats["train"]["classes"],
        "train_images": stats["train"]["images"], "test_images": stats["test"]["images"],
        "links": dict(links),
    }
    with open(os.path.join(out, SPLIT_META), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


# ----------------------------------------------------------------- download
def _safe_extract(tar: tarfile.TarFile, dest: str) -> None:
    root = os.path.abspath(dest) + os.sep
    members = []
    for m in tar.getmembers():
        if not (m.isfile() or m.isdir()):            # no links / devices from an archive
            continue
        if not os.path.abspath(os.path.join(dest, m.name)).startswith(root):
            raise RuntimeError(f"unsafe path in archive: {m.name}")
        members.append(m)
    extra = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}   # py >= 3.12 hardening
    tar.extractall(dest, members=members, **extra)


def download_and_extract(download_dir: str, raw_dir: str, url: str = INR_URL) -> str:
    os.makedirs(download_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    tar_path = os.path.join(download_dir, "imagenet-r.tar")
    if not os.path.isfile(tar_path):
        print(f"downloading {url} -> {tar_path}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        part = tar_path + ".part"
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 22)
        os.replace(part, tar_path)
    if find_inr_source(raw_dir) is None:
        print(f"extracting -> {raw_dir}", flush=True)
        with tarfile.open(tar_path) as tar:
            _safe_extract(tar, raw_dir)
    return raw_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default="/kaggle/input")
    ap.add_argument("--output-dir", default="/kaggle/working/data/imagenetr")
    ap.add_argument("--split-ratio", type=float, default=0.8, help="train fraction per class (raw source)")
    ap.add_argument("--split-seed", type=int, default=1993, help="per-class shuffle seed (raw source)")
    ap.add_argument("--download", action="store_true", help="download ImageNet-R if none is found")
    ap.add_argument("--download-dir", default="/kaggle/tmp/inr_download")
    ap.add_argument("--raw-dir", default="/kaggle/tmp/inr_raw")
    ap.add_argument("--expect-classes", type=int, default=EXPECT_CLASSES)
    a = ap.parse_args(argv)

    found = (find_inr_source(a.input_dir, a.expect_classes) if os.path.isdir(a.input_dir) else None)
    if found is None and a.download:
        found = find_inr_source(download_and_extract(a.download_dir, a.raw_dir), a.expect_classes)
    if found is None:
        print(f"ERROR: no ImageNet-R ({a.expect_classes} classes) under {a.input_dir} "
              "(attach a Kaggle dataset or use --download)", file=sys.stderr)
        return 2
    kind, src = found
    print(f"source: {kind} -> {src}")
    _check_no_overlap(src, a.output_dir)
    os.makedirs(a.output_dir, exist_ok=True)
    for split in ("train", "test"):                # a previous split (other seed) must not linger
        shutil.rmtree(os.path.join(a.output_dir, split), ignore_errors=True)
    link = Linker()
    if kind == "split":
        link_split(src, a.output_dir, link)
    else:
        print(f"split: ratio={a.split_ratio} seed={a.split_seed} (stratified per class)")
        link_raw(src, a.output_dir, a.split_ratio, a.split_seed, link)
    stats = verify(a.output_dir, a.expect_classes)
    total = stats["train"]["images"] + stats["test"]["images"]
    meta = write_split_meta(a.output_dir, kind, src, a.input_dir, stats, link.counts,
                            a.split_ratio if kind == "raw" else None,
                            a.split_seed if kind == "raw" else None)
    print(f"split_meta: {json.dumps(meta)}")
    print(f"links: {link.counts}")
    print(f"OK: {a.output_dir}  train={stats['train']}  test={stats['test']}  "
          f"(train fraction {stats['train']['images'] / max(total, 1):.3f}; full ImageNet-R 80/20 "
          "= ~24,000 / ~6,000)")
    print(f"export IMAGENETR_DATA_DIR={a.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
