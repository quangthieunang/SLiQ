#!/usr/bin/env python
"""Build the ImageFolder layout the repo expects for CUB-200 without copying images.

  <output>/train/<001.Class_name>/<image>.jpg   (symlinks)
  <output>/test/<001.Class_name>/<image>.jpg

Sources recognised under ``--input-dir`` (default ``/kaggle/input``, read-only):
  * original CUB_200_2011  (images/, images.txt, image_class_labels.txt, train_test_split.txt)
  * an already split ``train/`` + ``test/`` ImageFolder tree
Optionally ``--download`` fetches the official tarball (needs Kaggle Internet).
Every run writes ``<output>/split_meta.json`` (source, image counts, SHA-256 of the sorted
train / test file lists, and whether they are the official CUB-200-2011 split).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.request

CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
META = ("images.txt", "image_class_labels.txt", "train_test_split.txt")
SPLIT_META = "split_meta.json"
SOURCE_LABEL = {"raw": "raw CUB_200_2011", "split": "pre-split"}
# (images, SHA-256 of the sorted "<class folder>/<image>" list) of the released train_test_split.txt
OFFICIAL_SPLIT = {
    "train": (5994, "408872b4b0e1171d4494747d3c2f4d69cebac9e717caf70151d48a28b14e62f1"),
    "test": (5794, "0c4e769f00133fa16432b0ecb6ceb10a682ec0d2325c09187911422ee723b988"),
}


# ---------------------------------------------------------------- discovery
def _is_raw_cub(d: str) -> bool:
    return all(os.path.isfile(os.path.join(d, m)) for m in META) and os.path.isdir(os.path.join(d, "images"))


def _is_split_tree(d: str) -> bool:
    tr, te = os.path.join(d, "train"), os.path.join(d, "test")
    return os.path.isdir(tr) and os.path.isdir(te) and len(os.listdir(tr)) >= 200


def find_cub_source(root: str, max_depth: int = 5):
    """-> ("raw"|"split", path) or None; breadth-first, shallow dirs first."""
    root = os.path.abspath(root)
    level = [root]
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            if _is_raw_cub(d):
                return "raw", d
            if _is_split_tree(d):
                return "split", d
            try:
                nxt += [os.path.join(d, e) for e in sorted(os.listdir(d))
                        if os.path.isdir(os.path.join(d, e))]
            except OSError:
                pass
        level = nxt
    return None


# ------------------------------------------------------------------ linking
def _link(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def link_raw(src: str, out: str) -> None:
    def read(name):
        with open(os.path.join(src, name), encoding="utf-8") as f:
            return [line.split() for line in f if line.strip()]
    paths = {int(i): p for i, p in read("images.txt")}
    labels = {int(i): int(c) for i, c in read("image_class_labels.txt")}
    is_train = {int(i): int(t) for i, t in read("train_test_split.txt")}
    if not (paths.keys() == labels.keys() == is_train.keys()):
        raise ValueError("images.txt / image_class_labels.txt / train_test_split.txt disagree")
    for i, rel in paths.items():
        split = "train" if is_train[i] == 1 else "test"
        _link(os.path.join(src, "images", rel), os.path.join(out, split, rel))


def link_split(src: str, out: str) -> None:
    for split in ("train", "test"):
        base = os.path.join(src, split)
        for cls in sorted(os.listdir(base)):
            cdir = os.path.join(base, cls)
            if not os.path.isdir(cdir):
                continue
            for fn in sorted(os.listdir(cdir)):
                _link(os.path.join(cdir, fn), os.path.join(out, split, cls, fn))


# ------------------------------------------------------------- verification
def verify(out: str, expect_classes: int = 200) -> dict:
    stats = {}
    for split in ("train", "test"):
        base = os.path.join(out, split)
        if not os.path.isdir(base):
            raise FileNotFoundError(f"missing {base}")
        classes = [c for c in sorted(os.listdir(base)) if os.path.isdir(os.path.join(base, c))]
        n = 0
        for c in classes:
            for fn in os.listdir(os.path.join(base, c)):
                p = os.path.join(base, c, fn)
                if not os.path.exists(p):          # broken symlink
                    raise FileNotFoundError(f"broken link: {p} -> {os.readlink(p)}")
                n += 1
        stats[split] = {"classes": len(classes), "images": n}
    if stats["train"]["classes"] != expect_classes or stats["test"]["classes"] != expect_classes:
        raise AssertionError(f"expected {expect_classes} classes, got {stats}")
    return stats


# ------------------------------------------------------------- split record
def split_files(out: str, split: str) -> dict:
    """class folder -> sorted image names actually present in ``<out>/<split>``."""
    base = os.path.join(out, split)
    return {c: sorted(os.listdir(os.path.join(base, c))) for c in sorted(os.listdir(base))
            if os.path.isdir(os.path.join(base, c))}


def manifest_sha256(files: dict) -> str:
    """SHA-256 of the sorted "<class folder>/<image>" lines (names only, not the pixels)."""
    names = sorted(f"{c}/{f}" for c, fs in files.items() for f in fs)
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def write_split_meta(out: str, kind: str, src: str, input_dir: str) -> dict:
    """``<out>/split_meta.json``: the keys of the ImageNet-R / ImageNet-A scripts plus the
    manifests.  ``split_ratio`` / ``split_seed`` are null: CUB always uses a given split."""
    files = {s: split_files(out, s) for s in ("train", "test")}
    sizes = {s: [len(v) for v in files[s].values()] for s in files}
    sha = {s: manifest_sha256(files[s]) for s in files}
    n_train, n_test = sum(sizes["train"]), sum(sizes["test"])
    meta = {
        "dataset": "cub200",
        "source": kind, "source_label": SOURCE_LABEL[kind],
        "source_path": os.path.abspath(src), "input_dir": os.path.abspath(input_dir),
        "split_ratio": None, "split_seed": None,
        "num_classes": len(files["train"]),
        "num_train": n_train, "num_test": n_test,
        "train_images": n_train, "test_images": n_test,      # names used by the other two scripts
        "min_train_per_class": min(sizes["train"]), "max_train_per_class": max(sizes["train"]),
        "min_test_per_class": min(sizes["test"]), "max_test_per_class": max(sizes["test"]),
        "train_sha256": sha["train"], "test_sha256": sha["test"],
        "matches_official_split": all((sum(sizes[s]), sha[s]) == OFFICIAL_SPLIT[s] for s in files),
        "links": {"symlink": n_train + n_test, "hardlink": 0, "copy": 0},   # this script only symlinks
    }
    with open(os.path.join(out, SPLIT_META), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


# ----------------------------------------------------------------- download
def download_and_extract(dest: str) -> str:
    os.makedirs(dest, exist_ok=True)
    tgz = os.path.join(dest, "CUB_200_2011.tgz")
    if not os.path.isfile(tgz):
        print(f"downloading {CUB_URL} -> {tgz}")
        urllib.request.urlretrieve(CUB_URL, tgz)
    with tarfile.open(tgz) as tar:
        for m in tar.getmembers():                 # refuse path traversal
            if not os.path.abspath(os.path.join(dest, m.name)).startswith(os.path.abspath(dest) + os.sep):
                raise RuntimeError(f"unsafe path in archive: {m.name}")
        tar.extractall(dest)
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default="/kaggle/input")
    ap.add_argument("--output-dir", default="/kaggle/working/data/cub")
    ap.add_argument("--download", action="store_true", help="download CUB if none is found")
    ap.add_argument("--download-dir", default="/kaggle/tmp/cub_download")
    ap.add_argument("--expect-classes", type=int, default=200)
    a = ap.parse_args(argv)

    found = find_cub_source(a.input_dir) if os.path.isdir(a.input_dir) else None
    if found is None and a.download:
        found = find_cub_source(download_and_extract(a.download_dir))
    if found is None:
        print(f"ERROR: no CUB-200 found under {a.input_dir} (attach a Kaggle dataset or use --download)",
              file=sys.stderr)
        return 2
    kind, src = found
    print(f"source: {kind} -> {src}")
    os.makedirs(a.output_dir, exist_ok=True)
    (link_raw if kind == "raw" else link_split)(src, a.output_dir)
    stats = verify(a.output_dir, a.expect_classes)
    meta = write_split_meta(a.output_dir, kind, src, a.input_dir)
    print(f"split_meta: {json.dumps(meta)}")
    if not meta["matches_official_split"]:
        print("WARNING: the train/test file lists are not the official CUB-200-2011 split "
              "(5,994 / 5,794 images, original folder and file names)", file=sys.stderr)
    print(f"OK: {a.output_dir}  train={stats['train']}  test={stats['test']}")
    print(f"export CUB_DATA_DIR={a.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
