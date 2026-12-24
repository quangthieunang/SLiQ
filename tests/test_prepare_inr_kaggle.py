"""scripts/prepare_inr_kaggle.py on tiny fake ImageNet-R trees (raw release and pre-split)."""
import contextlib
import os
import tempfile
import unittest
from unittest import mock

from scripts import prepare_inr_kaggle as prep

try:
    import _tmp
except ImportError:
    from tests import _tmp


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
def _no_symlink():
    """Simulate Windows without the symlink privilege: the hardlink / copy fallback must work."""
    with mock.patch("os.symlink", side_effect=OSError("symlink not permitted")):
        yield


def _write(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(payload)


def make_raw_inr(root, n_cls=5, sizes=(10, 7, 3, 2, 151)):
    """imagenet-r/<wnid>/<files>, like the official tarball (plus a README to ignore)."""
    src = os.path.join(root, "kaggle_ds", "imagenet-r")
    for c in range(n_cls):
        wnid = f"n{c + 1:08d}"
        for k in range(sizes[c % len(sizes)]):
            ext = ".png" if k % 5 == 4 else ".jpg"
            _write(os.path.join(src, wnid, f"{c}_{k:04d}{ext}"), b"\xff\xd8fake" + bytes([c, k % 256]))
    _write(os.path.join(src, "README.txt"), b"ImageNet-R")
    _write(os.path.join(src, "n00000001", ".DS_Store"), b"x")          # hidden files are skipped
    return os.path.join(root, "kaggle_ds"), src


def make_split_inr(root, n_cls=200, n_train=2, n_test=1):
    src = os.path.join(root, "ds", "imagenet-r-split")
    for c in range(n_cls):
        for split, n in (("train", n_train), ("test", n_test)):
            for k in range(n):
                _write(os.path.join(src, split, f"n{c:08d}", f"{split}_{k}.jpg"), b"x")
    return os.path.join(root, "ds"), src


def _all_files(d):
    return sorted(os.path.relpath(os.path.join(dp, f), d) for dp, _, fs in os.walk(d) for f in fs)


class FindSourceTests(unittest.TestCase):
    def test_raw_and_split_trees_are_recognised(self):
        root = _tmp.tmpdir(self)
        inp, raw = make_raw_inr(root)
        self.assertEqual(prep.find_inr_source(inp, expect=5), ("raw", raw))
        root2 = _tmp.tmpdir(self)
        inp2, split = make_split_inr(root2, n_cls=6)
        # the split tree wins over its own train/ child (which alone looks like a raw tree)
        self.assertEqual(prep.find_inr_source(inp2, expect=6), ("split", split))
        self.assertIsNone(prep.find_inr_source(inp, expect=200))       # 5 classes != 200

    def test_split_class_is_deterministic_stratified_and_non_empty(self):
        files = [f"img_{i:03d}.jpg" for i in range(150)]
        a = prep.split_class(list(reversed(files)), "n1", 0.8, 1993)
        b = prep.split_class(files, "n1", 0.8, 1993)
        self.assertEqual(a, b)                                    # input order does not matter
        self.assertEqual((len(a[0]), len(a[1])), (120, 30))
        self.assertFalse(set(a[0]) & set(a[1]))
        self.assertEqual(sorted(a[0] + a[1]), files)
        self.assertNotEqual(prep.split_class(files, "n1", 0.8, 1994), a)    # seed matters
        self.assertNotEqual(prep.split_class(files, "n2", 0.8, 1993), a)    # per-class RNG
        self.assertNotEqual(a[0], files[:120])                    # really shuffled
        for n in (2, 3, 4):                                       # >= 1 image on each side
            tr, te = prep.split_class(files[:n], "c", 0.8, 0)
            self.assertGreaterEqual(len(tr), 1)
            self.assertGreaterEqual(len(te), 1)
        with self.assertRaises(ValueError):
            prep.split_class(files[:1], "c", 0.8, 0)


class RawSourceTests(unittest.TestCase):
    """Case B: 200 class folders, no split -> 80/20 per class."""

    def _prepare(self, root, *extra):
        inp, raw = make_raw_inr(root)
        out = os.path.join(root, "out")
        rc = prep.main(["--input-dir", inp, "--output-dir", out, "--expect-classes", "5", *extra])
        self.assertEqual(rc, 0)
        return raw, out

    def _check_split(self, raw, out):
        stats = prep.verify(out, 5)
        self.assertEqual(stats["train"]["classes"], 5)
        self.assertEqual(stats["test"]["classes"], 5)
        for wnid in sorted(os.listdir(raw)):
            if not os.path.isdir(os.path.join(raw, wnid)):
                continue
            src = sorted(f for f in os.listdir(os.path.join(raw, wnid)) if not f.startswith("."))
            tr = sorted(os.listdir(os.path.join(out, "train", wnid)))
            te = sorted(os.listdir(os.path.join(out, "test", wnid)))
            self.assertEqual(sorted(tr + te), src)                # nothing lost, nothing extra
            self.assertFalse(set(tr) & set(te))                   # no leakage
            n = len(src)
            self.assertEqual(len(tr), min(max(round(n * 0.8), 1), n - 1))
            self.assertGreaterEqual(len(te), 1)
        n_tr, n_te = stats["train"]["images"], stats["test"]["images"]
        self.assertEqual(n_tr + n_te, 10 + 7 + 3 + 2 + 151)
        self.assertAlmostEqual(n_tr / (n_tr + n_te), 0.8, delta=0.02)
        return stats

    @unittest.skipUnless(REAL_SYMLINK, "OS forbids symlink creation (fallback covered below)")
    def test_80_20_split_with_real_symlinks(self):
        root = _tmp.tmpdir(self)
        raw, out = self._prepare(root)
        self._check_split(raw, out)
        for split in ("train", "test"):
            for dp, _, fs in os.walk(os.path.join(out, split)):
                for f in fs:
                    p = os.path.join(dp, f)
                    self.assertTrue(os.path.islink(p))
                    self.assertTrue(os.path.realpath(p).startswith(os.path.realpath(raw)))

    def test_80_20_split_with_link_fallback(self):
        root = _tmp.tmpdir(self)
        with _no_symlink():
            raw, out = self._prepare(root)
        self._check_split(raw, out)
        p = os.path.join(out, "train", "n00000001", sorted(os.listdir(os.path.join(out, "train", "n00000001")))[0])
        self.assertFalse(os.path.islink(p))
        self.assertTrue(os.path.samefile(p, os.path.join(raw, "n00000001", os.path.basename(p))))  # hardlink

    def test_copy_fallback_when_hardlinks_fail_too(self):
        root = _tmp.tmpdir(self)
        with _no_symlink(), mock.patch("os.link", side_effect=OSError("cross-device")):
            raw, out = self._prepare(root)
        self._check_split(raw, out)

    def test_same_seed_same_split_other_seed_replaces_it(self):
        root = _tmp.tmpdir(self)
        with _no_symlink():
            raw, out = self._prepare(root)
            first = _all_files(out)
            self._prepare(root)
            self.assertEqual(_all_files(out), first)              # idempotent
            self._prepare(root, "--split-seed", "7")
        second = _all_files(out)
        self.assertNotEqual(second, first)
        self._check_split(raw, out)                               # no stale files of seed 1993

    def test_torchvision_imagefolder_reads_it(self):
        from torchvision import datasets
        root = _tmp.tmpdir(self)
        with _no_symlink():
            _, out = self._prepare(root)
        for split in ("train", "test"):
            ds = datasets.ImageFolder(os.path.join(out, split), loader=lambda p: p)
            self.assertEqual(len(ds.classes), 5)
            self.assertEqual(ds.classes[0], "n00000001")

    def test_repo_dataset_class_reads_it(self):
        from utils.data import iImageNetR
        root = _tmp.tmpdir(self)
        with _no_symlink():
            _, out = self._prepare(root)
        d = iImageNetR({"model_name": "quan_adapter", "dataset": "imagenetr", "data_path": out})
        d.download_data()
        self.assertEqual(len(d.train_data) + len(d.test_data), 10 + 7 + 3 + 2 + 151)
        self.assertEqual(set(d.train_targets.tolist()), set(range(5)))
        self.assertEqual(set(d.test_targets.tolist()), set(range(5)))


class PreSplitSourceTests(unittest.TestCase):
    """Case A: train/ + test/ already present -> linked as is."""

    def test_presplit_tree_is_linked_unchanged(self):
        root = _tmp.tmpdir(self)
        inp, src = make_split_inr(root)
        out = os.path.join(root, "out")
        with _no_symlink():
            self.assertEqual(prep.main(["--input-dir", inp, "--output-dir", out]), 0)
        stats = prep.verify(out)
        self.assertEqual(stats, {"train": {"classes": 200, "images": 400},
                                 "test": {"classes": 200, "images": 200}})
        self.assertEqual([f for f in _all_files(out) if f != prep.SPLIT_META], _all_files(src))

    @unittest.skipUnless(REAL_SYMLINK, "needs real symlinks")
    def test_presplit_with_real_symlinks(self):
        root = _tmp.tmpdir(self)
        inp, src = make_split_inr(root)
        out = os.path.join(root, "out")
        self.assertEqual(prep.main(["--input-dir", inp, "--output-dir", out]), 0)
        p = os.path.join(out, "test", "n00000000", "test_0.jpg")
        self.assertTrue(os.path.islink(p))
        self.assertEqual(os.path.realpath(p), os.path.realpath(os.path.join(src, "test", "n00000000", "test_0.jpg")))


class SplitMetaTests(unittest.TestCase):
    """<output>/split_meta.json records which split a run trains on."""

    def _meta(self, out):
        import json
        with open(os.path.join(out, prep.SPLIT_META), encoding="utf-8") as f:
            return json.load(f)

    def test_raw_source(self):
        root = _tmp.tmpdir(self)
        inp, raw = make_raw_inr(root)
        out = os.path.join(root, "out")
        with _no_symlink():
            self.assertEqual(prep.main(["--input-dir", inp, "--output-dir", out, "--expect-classes", "5",
                                        "--split-seed", "7", "--split-ratio", "0.75"]), 0)
        m = self._meta(out)
        stats = prep.verify(out, 5)
        self.assertEqual(m["source"], "raw")
        self.assertEqual(os.path.realpath(m["source_path"]), os.path.realpath(raw))
        self.assertEqual(os.path.realpath(m["input_dir"]), os.path.realpath(inp))
        self.assertEqual((m["split_ratio"], m["split_seed"], m["num_classes"]), (0.75, 7, 5))
        self.assertEqual((m["train_images"], m["test_images"]),
                         (stats["train"]["images"], stats["test"]["images"]))
        self.assertEqual(m["train_images"] + m["test_images"], 10 + 7 + 3 + 2 + 151)
        self.assertEqual(sum(m["links"].values()), m["train_images"] + m["test_images"])
        # a new split replaces the record
        with _no_symlink():
            self.assertEqual(prep.main(["--input-dir", inp, "--output-dir", out, "--expect-classes", "5",
                                        "--split-seed", "1993"]), 0)
        self.assertEqual((self._meta(out)["split_seed"], self._meta(out)["split_ratio"]), (1993, 0.8))

    def test_presplit_source(self):
        root = _tmp.tmpdir(self)
        inp, src = make_split_inr(root)
        out = os.path.join(root, "out")
        with _no_symlink():
            self.assertEqual(prep.main(["--input-dir", inp, "--output-dir", out]), 0)
        m = self._meta(out)
        self.assertEqual(m["source"], "split")
        self.assertEqual(os.path.realpath(m["source_path"]), os.path.realpath(src))
        self.assertIsNone(m["split_ratio"])
        self.assertIsNone(m["split_seed"])
        self.assertEqual((m["num_classes"], m["train_images"], m["test_images"]), (200, 400, 200))
        self.assertEqual(prep.verify(out)["train"]["images"], 400)    # the record is not an image


class VerifyAndErrorTests(unittest.TestCase):
    def _out(self, root):
        out = os.path.join(root, "out")
        for split in ("train", "test"):
            for c in ("a", "b"):
                _write(os.path.join(out, split, c, f"{split}_{c}.jpg"), b"x")
        return out

    def test_verify_counts(self):
        out = self._out(_tmp.tmpdir(self))
        self.assertEqual(prep.verify(out, 2), {"train": {"classes": 2, "images": 2},
                                               "test": {"classes": 2, "images": 2}})
        with self.assertRaises(AssertionError):
            prep.verify(out, 200)

    def test_leak_between_train_and_test_is_rejected(self):
        out = self._out(_tmp.tmpdir(self))
        _write(os.path.join(out, "test", "a", "train_a.jpg"), b"x")   # same file name in both
        with self.assertRaises(AssertionError):
            prep.verify(out, 2)

    @unittest.skipUnless(REAL_SYMLINK, "needs real symlinks")
    def test_leak_via_two_links_to_one_image_is_rejected(self):
        root = _tmp.tmpdir(self)
        out = self._out(root)
        img = os.path.join(root, "img.jpg")
        _write(img, b"y")
        os.symlink(img, os.path.join(out, "train", "a", "x1.jpg"))
        os.symlink(img, os.path.join(out, "test", "a", "x2.jpg"))
        with self.assertRaises(AssertionError):
            prep.verify(out, 2)

    @unittest.skipUnless(REAL_SYMLINK, "needs real symlinks")
    def test_dangling_symlink_detected(self):
        root = _tmp.tmpdir(self)
        inp, raw = make_raw_inr(root)
        out = os.path.join(root, "out")
        prep.main(["--input-dir", inp, "--output-dir", out, "--expect-classes", "5"])
        victim = sorted(os.listdir(os.path.join(out, "train", "n00000001")))[0]
        os.remove(os.path.join(raw, "n00000001", victim))
        with self.assertRaises(FileNotFoundError):
            prep.verify(out, 5)

    def test_class_mismatch_and_empty_class_rejected(self):
        out = self._out(_tmp.tmpdir(self))
        os.makedirs(os.path.join(out, "test", "c"))
        os.makedirs(os.path.join(out, "train", "c"))
        with self.assertRaises(AssertionError):                       # empty class folder
            prep.verify(out, 3)
        os.rmdir(os.path.join(out, "test", "c"))
        _write(os.path.join(out, "train", "c", "x.jpg"), b"x")
        with self.assertRaises(AssertionError):                       # class only in train/
            prep.verify(out, 2)

    def test_explicit_errors(self):
        root = _tmp.tmpdir(self)
        self.assertEqual(prep.main(["--input-dir", root, "--output-dir", os.path.join(root, "o")]), 2)
        self.assertEqual(prep.main(["--input-dir", os.path.join(root, "missing"),
                                    "--output-dir", os.path.join(root, "o")]), 2)
        inp, raw = make_raw_inr(root)
        with self.assertRaises(ValueError):                           # output inside the source
            prep.main(["--input-dir", inp, "--output-dir", os.path.join(raw, "out"),
                       "--expect-classes", "5"])
        with self.assertRaises(ValueError):
            prep.main(["--input-dir", inp, "--output-dir", os.path.join(root, "o2"),
                       "--expect-classes", "5", "--split-ratio", "1.0"])

    def test_safe_extract_refuses_path_traversal_and_links(self):
        import io
        import tarfile
        root = _tmp.tmpdir(self)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo("../evil.jpg")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        buf.seek(0)
        with tarfile.open(fileobj=buf) as tar, self.assertRaises(RuntimeError):
            prep._safe_extract(tar, os.path.join(root, "dest"))
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            ok = tarfile.TarInfo("imagenet-r/n1/a.jpg")
            ok.size = 1
            tar.addfile(ok, io.BytesIO(b"x"))
            ln = tarfile.TarInfo("imagenet-r/n1/link.jpg")
            ln.type, ln.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(ln)
        buf.seek(0)
        dest = os.path.join(root, "dest2")
        with tarfile.open(fileobj=buf) as tar:
            prep._safe_extract(tar, dest)
        self.assertEqual(_all_files(dest), [os.path.join("imagenet-r", "n1", "a.jpg")])

    def test_download_uses_a_browser_user_agent_and_tmp_dirs(self):
        import io
        import tarfile
        root = _tmp.tmpdir(self)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for c in range(3):
                for k in range(3):
                    info = tarfile.TarInfo(f"imagenet-r/n{c:08d}/{k}.jpg")
                    info.size = 1
                    tar.addfile(info, io.BytesIO(b"x"))
        seen = {}

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            seen["ua"] = req.get_header("User-agent")
            seen["url"] = req.full_url
            return _Resp(buf.getvalue())

        dl, raw = os.path.join(root, "dl"), os.path.join(root, "raw")
        with mock.patch.object(prep.urllib.request, "urlopen", fake_urlopen), _no_symlink():
            rc = prep.main(["--input-dir", os.path.join(root, "none"), "--output-dir", os.path.join(root, "o"),
                            "--download", "--download-dir", dl, "--raw-dir", raw, "--expect-classes", "3"])
        self.assertEqual(rc, 0)
        self.assertIn("Mozilla", seen["ua"])
        self.assertEqual(seen["url"], prep.INR_URL)
        self.assertTrue(os.path.isfile(os.path.join(dl, "imagenet-r.tar")))
        self.assertEqual(prep.verify(os.path.join(root, "o"), 3)["train"]["images"], 6)

    def test_defaults_target_kaggle_paths(self):
        with open(prep.__file__, encoding="utf-8") as f:
            src = f.read()
        for s in ('"/kaggle/working/data/imagenetr"', '"/kaggle/tmp/inr_download"', '"/kaggle/tmp/inr_raw"',
                  "default=0.8", "default=1993"):
            self.assertIn(s, src)


if __name__ == "__main__":
    unittest.main()
