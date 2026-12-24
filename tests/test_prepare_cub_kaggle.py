"""scripts/prepare_cub_kaggle.py on a tiny fake CUB_200_2011 tree."""
import contextlib
import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

from scripts import prepare_cub_kaggle as prep

try:
    import _tmp
except ImportError:
    from tests import _tmp


N_CLS, PER_CLS = 3, 4


def _can_symlink() -> bool:
    with tempfile.TemporaryDirectory() as d:
        try:
            open(os.path.join(d, "a"), "w").close()
            os.symlink(os.path.join(d, "a"), os.path.join(d, "b"))
            return True
        except OSError:
            return False


REAL_SYMLINK = _can_symlink()


@contextlib.contextmanager
def _links_allowed():
    """Real symlinks if the OS allows them, else hardlinks (still zero-copy)."""
    if _can_symlink():
        yield "symlink"
    else:  # e.g. Windows without the symlink privilege
        with mock.patch("os.symlink", side_effect=lambda s, d: os.link(s, d)):
            yield "hardlink"


def make_raw_cub(root):
    cub = os.path.join(root, "kaggle_ds", "CUB_200_2011")
    ids, labels, split = [], [], []
    n = 0
    for c in range(1, N_CLS + 1):
        cls = f"{c:03d}.Bird_{c}"
        os.makedirs(os.path.join(cub, "images", cls))
        for k in range(PER_CLS):
            n += 1
            rel = f"{cls}/Bird_{c}_{k:04d}.jpg"
            with open(os.path.join(cub, "images", rel), "wb") as f:
                f.write(b"\xff\xd8fake-jpeg" + bytes([n]))
            ids.append(f"{n} {rel}")
            labels.append(f"{n} {c}")
            split.append(f"{n} {1 if k % 2 == 0 else 0}")
    for name, lines in (("images.txt", ids), ("image_class_labels.txt", labels),
                        ("train_test_split.txt", split)):
        with open(os.path.join(cub, name), "w") as f:
            f.write("\n".join(lines) + "\n")
    return os.path.join(root, "kaggle_ds"), cub


class PrepareCubTests(unittest.TestCase):
    def test_raw_cub_is_linked_not_copied(self):
        root = _tmp.tmpdir(self)
        inp, cub = make_raw_cub(root)
        out = os.path.join(root, "out")
        with _links_allowed() as kind:
            rc = prep.main(["--input-dir", inp, "--output-dir", out, "--expect-classes", str(N_CLS)])
        self.assertEqual(rc, 0)
        stats = prep.verify(out, N_CLS)
        self.assertEqual(stats["train"], {"classes": N_CLS, "images": N_CLS * PER_CLS // 2})
        self.assertEqual(stats["test"], {"classes": N_CLS, "images": N_CLS * PER_CLS // 2})
        # first image of every class is in train (k=0), second in test (k=1)
        tr = os.path.join(out, "train", "001.Bird_1", "Bird_1_0000.jpg")
        te = os.path.join(out, "test", "001.Bird_1", "Bird_1_0001.jpg")
        self.assertTrue(os.path.exists(tr) and os.path.exists(te))
        src = os.path.join(cub, "images", "001.Bird_1", "Bird_1_0000.jpg")
        if kind == "symlink":
            self.assertTrue(os.path.islink(tr))
            self.assertEqual(os.path.realpath(tr), os.path.realpath(src))
        else:  # same inode -> no data was copied
            self.assertTrue(os.path.samefile(tr, src))
            self.assertEqual(os.stat(src).st_nlink, 2)
        # torchvision ImageFolder can index it (class order = sorted dirs)
        from torchvision import datasets
        ds = datasets.ImageFolder(os.path.join(out, "train"), loader=lambda p: p)
        self.assertEqual(ds.classes[0], "001.Bird_1")
        self.assertEqual(len(ds), N_CLS * PER_CLS // 2)

    def test_real_symlinks_when_available(self):
        if not _can_symlink():
            self.skipTest("OS forbids symlink creation (hardlink path covered above)")
        root = _tmp.tmpdir(self)
        inp, _ = make_raw_cub(root)
        out = os.path.join(root, "out")
        prep.main(["--input-dir", inp, "--output-dir", out, "--expect-classes", str(N_CLS)])
        for split in ("train", "test"):
            for dp, _, files in os.walk(os.path.join(out, split)):
                for fn in files:
                    self.assertTrue(os.path.islink(os.path.join(dp, fn)))

    def test_presplit_tree_source(self):
        root = _tmp.tmpdir(self)
        src = os.path.join(root, "ds")
        for split in ("train", "test"):
            for c in range(200):
                d = os.path.join(src, split, f"{c + 1:03d}.C{c}")
                os.makedirs(d)
                open(os.path.join(d, "img.jpg"), "wb").write(b"x")
        self.assertEqual(prep.find_cub_source(root)[0], "split")
        out = os.path.join(root, "out")
        with _links_allowed():
            self.assertEqual(prep.main(["--input-dir", root, "--output-dir", out]), 0)
        self.assertEqual(prep.verify(out)["train"]["classes"], 200)
        m = self._meta(out)
        self.assertEqual((m["source"], m["source_label"], m["num_train"], m["num_test"]),
                         ("split", "pre-split", 200, 200))

    # ------------------------------------------------------------ split_meta.json
    KEYS = {"dataset", "source", "source_label", "source_path", "input_dir", "split_ratio", "split_seed",
            "num_classes", "num_train", "num_test", "train_images", "test_images",
            "min_train_per_class", "max_train_per_class", "min_test_per_class", "max_test_per_class",
            "train_sha256", "test_sha256", "matches_official_split", "links"}

    def _meta(self, out):
        with open(os.path.join(out, "split_meta.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_split_meta_raw_source(self):
        root = _tmp.tmpdir(self)
        inp, cub = make_raw_cub(root)
        out, again = os.path.join(root, "out"), os.path.join(root, "again")
        # uneven classes: one training image of class 1 moves to test
        p = os.path.join(cub, "train_test_split.txt")
        lines = open(p).read().split("\n")
        lines[0] = "1 0"
        with open(p, "w") as f:
            f.write("\n".join(lines))
        with _links_allowed():
            for o in (out, again):
                self.assertEqual(prep.main(["--input-dir", inp, "--output-dir", o, "--expect-classes", str(N_CLS)]), 0)
        m = self._meta(out)
        self.assertEqual(set(m), self.KEYS)
        self.assertEqual((m["dataset"], m["source"], m["source_label"]), ("cub200", "raw", "raw CUB_200_2011"))
        self.assertEqual(m["source_path"], os.path.abspath(cub))
        self.assertEqual((m["num_classes"], m["num_train"], m["num_test"]), (N_CLS, 5, 7))
        self.assertEqual((m["train_images"], m["test_images"]), (5, 7))
        self.assertEqual((m["min_train_per_class"], m["max_train_per_class"]), (1, 2))
        self.assertEqual((m["min_test_per_class"], m["max_test_per_class"]), (2, 3))
        want = sorted(f"{c:03d}.Bird_{c}/Bird_{c}_{k:04d}.jpg" for c in range(1, N_CLS + 1) for k in (0, 2)
                      if (c, k) != (1, 0))
        self.assertEqual(m["train_sha256"], hashlib.sha256("\n".join(want).encode()).hexdigest())
        self.assertNotEqual(m["train_sha256"], m["test_sha256"])
        self.assertIs(m["matches_official_split"], False)               # toy data
        b = self._meta(again)
        self.assertEqual((m["train_sha256"], m["test_sha256"]), (b["train_sha256"], b["test_sha256"]))
        # shared vocabulary with the ImageNet-R record
        from scripts import prepare_inr_kaggle as inr
        stats = {s: {"classes": 1, "images": 1} for s in ("train", "test")}
        self.assertLessEqual(set(inr.write_split_meta(root, "raw", root, root, stats, {}, 0.8, 1)), set(m))

    def test_official_split_flag(self):
        root = _tmp.tmpdir(self)
        inp, _ = make_raw_cub(root)
        out = os.path.join(root, "out")
        args = ["--input-dir", inp, "--output-dir", out, "--expect-classes", str(N_CLS)]
        with _links_allowed():
            prep.main(args)
            m = self._meta(out)
            fake = {s: (m[f"num_{s}"], m[f"{s}_sha256"]) for s in ("train", "test")}
            with mock.patch.object(prep, "OFFICIAL_SPLIT", fake):
                prep.main(args)
        self.assertIs(self._meta(out)["matches_official_split"], True)
        self.assertEqual({s: n for s, (n, _) in prep.OFFICIAL_SPLIT.items()}, {"train": 5994, "test": 5794})

    def test_errors_are_explicit(self):
        root = _tmp.tmpdir(self)
        self.assertEqual(prep.main(["--input-dir", root, "--output-dir", os.path.join(root, "o")]), 2)
        inp, cub = make_raw_cub(root)
        out = os.path.join(root, "out")
        with _links_allowed():
            with self.assertRaises(AssertionError):                    # 3 classes != 200
                prep.main(["--input-dir", inp, "--output-dir", out])
            prep.main(["--input-dir", inp, "--output-dir", out, "--expect-classes", str(N_CLS)])
        # a missing source image must be reported, never silently skipped
        os.remove(os.path.join(cub, "images", "002.Bird_2", "Bird_2_0002.jpg"))
        out2 = os.path.join(root, "out2")
        with _links_allowed():
            with self.assertRaises(FileNotFoundError):
                prep.main(["--input-dir", inp, "--output-dir", out2, "--expect-classes", str(N_CLS)])

    @unittest.skipUnless(REAL_SYMLINK, "needs real symlinks")
    def test_dangling_symlink_detected(self):
        root = _tmp.tmpdir(self)
        inp, cub = make_raw_cub(root)
        out = os.path.join(root, "out")
        prep.main(["--input-dir", inp, "--output-dir", out, "--expect-classes", str(N_CLS)])
        os.remove(os.path.join(cub, "images", "001.Bird_1", "Bird_1_0000.jpg"))
        with self.assertRaises(FileNotFoundError):
            prep.verify(out, N_CLS)


if __name__ == "__main__":
    unittest.main()
