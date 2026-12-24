"""scripts/prepare_ina_kaggle.py on tiny fake ImageNet-A trees (raw release incl. classes with only
3-10 images, pre-split), with ImageNet-R look-alikes next to them.  CPU only, no real images."""
import contextlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from unittest import mock

from scripts import prepare_ina_kaggle as prep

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
# per-class image counts of the fake raw release: ImageNet-A has classes with only a few images
SIZES = (3, 4, 5, 7, 10, 13, 40)


@contextlib.contextmanager
def _no_symlink():
    """Simulate Windows without the symlink privilege: the hardlink / copy fallback must work."""
    with mock.patch("os.symlink", side_effect=OSError("symlink not permitted")):
        yield


def _write(path, payload=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(payload)


def make_raw(root, name="imagenet-a", sizes=SIZES, ds="kaggle_ds"):
    """<ds>/<name>/<wnid>/<files> like the official tarball (+ README and hidden files to ignore)."""
    src = os.path.join(root, ds, name)
    for c, n in enumerate(sizes):
        wnid = f"n{c + 1:08d}"
        for k in range(n):
            ext = ".png" if k % 5 == 4 else ".jpg"
            _write(os.path.join(src, wnid, f"{c}_{k:04d}{ext}"), b"\xff\xd8fake" + bytes([c, k % 256]))
    _write(os.path.join(src, "README.txt"), b"ImageNet-A")
    _write(os.path.join(src, "n00000001", ".DS_Store"))
    return os.path.join(root, ds), src


def make_split(root, n_cls=200, n_train=2, n_test=1, name="imagenet-a-split", ds="ds"):
    src = os.path.join(root, ds, name)
    for c in range(n_cls):
        for split, n in (("train", n_train), ("test", n_test)):
            for k in range(n):
                _write(os.path.join(src, split, f"n{c:08d}", f"{split}_{k}.jpg"))
    return os.path.join(root, ds), src


def _all_files(d):
    return sorted(os.path.relpath(os.path.join(dp, f), d) for dp, _, fs in os.walk(d) for f in fs)


def _meta(out):
    with open(os.path.join(out, prep.SPLIT_META), encoding="utf-8") as f:
        return json.load(f)


N = len(SIZES)


class FindSourceTests(unittest.TestCase):
    def test_raw_and_split_trees_are_recognised(self):
        root = _tmp.tmpdir(self)
        inp, raw = make_raw(root)
        self.assertEqual(prep.find_ina_source(inp, expect=N), ("raw", raw))
        self.assertIsNone(prep.find_ina_source(inp, expect=200))        # 7 classes != 200
        inp2, split = make_split(_tmp.tmpdir(self), n_cls=6)
        # the split tree wins over its own train/ child (which alone looks like a raw tree)
        self.assertEqual(prep.find_ina_source(inp2, expect=6), ("split", split))

    def test_imagenet_r_next_to_imagenet_a_is_not_taken(self):
        """Both datasets have 200 synset folders: size and name tell them apart."""
        root = _tmp.tmpdir(self)
        inp, ina = make_raw(root, "imagenet-a", ds="input")
        make_raw(root, "imagenet-r", sizes=(30,) * N, ds="input")              # named ImageNet-R
        make_raw(root, "aaa_big", sizes=(30,) * N, ds="input")                 # ImageNet-R sized
        found = prep.find_ina_source(inp, expect=N, max_images=150)
        self.assertEqual(found, ("raw", ina))
        # only ImageNet-R present -> nothing (never silently trains on the wrong dataset)
        root2 = _tmp.tmpdir(self)
        inp2, _ = make_raw(root2, "imagenet-r", ds="input")
        self.assertIsNone(prep.find_ina_source(inp2, expect=N))
        inp3, _ = make_raw(_tmp.tmpdir(self), "some-dataset", sizes=(30,) * N, ds="input")
        self.assertIsNone(prep.find_ina_source(inp3, expect=N, max_images=150))

    def test_a_named_tree_wins_over_an_unnamed_one(self):
        root = _tmp.tmpdir(self)
        inp, _ = make_raw(root, "aaa_unnamed", ds="input")
        _, ina = make_raw(root, "imagenet-a", ds="input")
        self.assertEqual(prep.find_ina_source(inp, expect=N), ("raw", ina))

    def test_split_class_keeps_two_train_and_one_test_image(self):
        files = [f"img_{i:03d}.jpg" for i in range(50)]
        a = prep.split_class(list(reversed(files)), "n1", 0.8, 1993)
        self.assertEqual(a, prep.split_class(files, "n1", 0.8, 1993))   # input order does not matter
        self.assertEqual((len(a[0]), len(a[1])), (40, 10))
        self.assertFalse(set(a[0]) & set(a[1]))
        self.assertEqual(sorted(a[0] + a[1]), files)
        self.assertNotEqual(prep.split_class(files, "n1", 0.8, 1994), a)    # seed matters
        self.assertNotEqual(prep.split_class(files, "n2", 0.8, 1993), a)    # per-class RNG
        for n, want in ((3, (2, 1)), (4, (3, 1)), (5, (4, 1)), (7, (6, 1)), (10, (8, 2)), (13, (10, 3))):
            tr, te = prep.split_class(files[:n], "c", 0.8, 0)
            self.assertEqual((len(tr), len(te)), want, n)
        tr, te = prep.split_class(files[:3], "c", 0.1, 0)                   # tiny ratio: still 2 train
        self.assertEqual((len(tr), len(te)), (2, 1))
        tr, te = prep.split_class(files[:4], "c", 0.99, 0)                  # huge ratio: still 1 test
        self.assertEqual((len(tr), len(te)), (3, 1))
        for n in (1, 2):
            with self.assertRaises(ValueError):
                prep.split_class(files[:n], "c", 0.8, 0)


class RawSourceTests(unittest.TestCase):
    """Case B: class folders, no split -> stratified 80/20 per class, >= 2 train / >= 1 test."""

    def _prepare(self, root, *extra):
        inp, raw = make_raw(root)
        out = os.path.join(root, "out")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = prep.main(["--input-dir", inp, "--output-dir", out, "--expect-classes", str(N), *extra])
        self.assertEqual(rc, 0)
        return raw, out, buf.getvalue()

    def _check_split(self, raw, out):
        stats = prep.verify_ina(out, N)
        self.assertEqual((stats["train"]["classes"], stats["test"]["classes"]), (N, N))
        for wnid in sorted(os.listdir(raw)):
            if not os.path.isdir(os.path.join(raw, wnid)):
                continue
            src = sorted(f for f in os.listdir(os.path.join(raw, wnid)) if not f.startswith("."))
            tr = sorted(os.listdir(os.path.join(out, "train", wnid)))
            te = sorted(os.listdir(os.path.join(out, "test", wnid)))
            self.assertEqual(sorted(tr + te), src)                # nothing lost, nothing extra
            self.assertFalse(set(tr) & set(te))                   # no leakage
            n = len(src)
            self.assertEqual(len(tr), min(max(round(n * 0.8), 2), n - 1))
            self.assertGreaterEqual(len(tr), 2)
            self.assertGreaterEqual(len(te), 1)
        self.assertEqual(stats["train"]["images"] + stats["test"]["images"], sum(SIZES))
        self.assertEqual((stats["train"]["min_per_class"], stats["test"]["min_per_class"]), (2, 1))
        self.assertEqual((stats["train"]["max_per_class"], stats["test"]["max_per_class"]), (32, 8))
        return stats

    @unittest.skipUnless(REAL_SYMLINK, "OS forbids symlink creation (fallback covered below)")
    def test_split_with_real_symlinks(self):
        raw, out, _ = self._prepare(_tmp.tmpdir(self))
        self._check_split(raw, out)
        for split in ("train", "test"):
            for dp, _, fs in os.walk(os.path.join(out, split)):
                for f in fs:
                    p = os.path.join(dp, f)
                    self.assertTrue(os.path.islink(p))
                    self.assertTrue(os.path.realpath(p).startswith(os.path.realpath(raw)))

    def test_split_with_hardlink_fallback(self):
        root = _tmp.tmpdir(self)
        with _no_symlink():
            raw, out, log = self._prepare(root)
        self._check_split(raw, out)
        cls_dir = os.path.join(out, "train", "n00000001")
        p = os.path.join(cls_dir, sorted(os.listdir(cls_dir))[0])
        self.assertFalse(os.path.islink(p))
        self.assertTrue(os.path.samefile(p, os.path.join(raw, "n00000001", os.path.basename(p))))
        self.assertIn("source: split 80/20 (raw)", log)
        self.assertIn("min_train_per_class=2", log)
        self.assertIn("min_test_per_class=1", log)
        self.assertIn("export IMAGENETA_DATA_DIR=", log)

    def test_copy_fallback_when_hardlinks_fail_too(self):
        root = _tmp.tmpdir(self)
        with _no_symlink(), mock.patch("os.link", side_effect=OSError("cross-device")):
            raw, out, _ = self._prepare(root)
        self._check_split(raw, out)

    def test_same_seed_same_split_other_seed_replaces_it(self):
        root = _tmp.tmpdir(self)
        with _no_symlink():
            raw, out, _ = self._prepare(root)
            first = _all_files(out)
            self._prepare(root)
            self.assertEqual(_all_files(out), first)              # idempotent
            self._prepare(root, "--split-seed", "7")
        self.assertNotEqual(_all_files(out), first)
        self._check_split(raw, out)                               # no stale files of seed 1993

    def test_class_too_small_to_split_is_rejected(self):
        root = _tmp.tmpdir(self)
        inp, raw = make_raw(root, sizes=(2,) + SIZES[1:])         # 2 images: cannot keep 2 + 1
        with _no_symlink(), self.assertRaises(ValueError) as cm, contextlib.redirect_stdout(io.StringIO()):
            prep.main(["--input-dir", inp, "--output-dir", os.path.join(root, "o"), "--expect-classes", str(N)])
        self.assertIn("need >= 3", str(cm.exception))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            prep.main(["--input-dir", inp, "--output-dir", os.path.join(root, "o"), "--min-train", "1"])

    def test_split_meta(self):
        root = _tmp.tmpdir(self)
        with _no_symlink():
            raw, out, _ = self._prepare(root, "--split-seed", "7")
        m = _meta(out)
        stats = prep.verify_ina(out, N)
        self.assertEqual((m["dataset"], m["source"], m["source_label"]), ("imageneta", "raw", "split 80/20"))
        self.assertEqual(os.path.realpath(m["source_path"]), os.path.realpath(raw))
        self.assertEqual((m["split_ratio"], m["split_seed"], m["num_classes"]), (0.8, 7, N))
        self.assertEqual((m["min_train_required"], m["min_test_required"]), (2, 1))
        self.assertEqual((m["train_images"], m["test_images"]),
                         (stats["train"]["images"], stats["test"]["images"]))
        self.assertEqual((m["min_train_per_class"], m["min_test_per_class"]), (2, 1))
        self.assertEqual((m["max_train_per_class"], m["max_test_per_class"]), (32, 8))
        self.assertEqual(sum(m["links"].values()), sum(SIZES))
        self.assertEqual(stats["train"]["images"] + stats["test"]["images"], sum(SIZES))  # meta is no image

    def test_repo_dataset_class_reads_it(self):
        from utils.data import iImageNetA
        root = _tmp.tmpdir(self)
        with _no_symlink():
            _, out, _ = self._prepare(root)
        d = iImageNetA({"model_name": "quan_adapter", "dataset": "imageneta", "data_path": out})
        d.download_data()
        self.assertEqual(len(d.train_data) + len(d.test_data), sum(SIZES))
        self.assertEqual(set(d.train_targets.tolist()), set(range(N)))
        self.assertEqual(set(d.test_targets.tolist()), set(range(N)))
        self.assertGreaterEqual(min((d.train_targets == c).sum() for c in range(N)), 2)


class PreSplitSourceTests(unittest.TestCase):
    """Case A: train/ + test/ already present -> linked as is."""

    def test_presplit_tree_is_linked_unchanged(self):
        root = _tmp.tmpdir(self)
        inp, src = make_split(root)
        out = os.path.join(root, "out")
        buf = io.StringIO()
        with _no_symlink(), contextlib.redirect_stdout(buf):
            self.assertEqual(prep.main(["--input-dir", inp, "--output-dir", out]), 0)
        stats = prep.verify_ina(out)
        self.assertEqual((stats["train"]["images"], stats["test"]["images"]), (400, 200))
        self.assertEqual([f for f in _all_files(out) if f != prep.SPLIT_META], _all_files(src))
        self.assertIn("source: pre-split (split)", buf.getvalue())
        m = _meta(out)
        self.assertEqual((m["source"], m["source_label"], m["split_ratio"], m["split_seed"]),
                         ("split", "pre-split", None, None))
        self.assertEqual((m["min_train_per_class"], m["min_test_per_class"]), (2, 1))

    def test_presplit_with_a_one_image_train_class_is_rejected(self):
        root = _tmp.tmpdir(self)
        inp, src = make_split(root)
        os.remove(os.path.join(src, "train", "n00000005", "train_1.jpg"))
        with _no_symlink(), self.assertRaises(AssertionError) as cm, contextlib.redirect_stdout(io.StringIO()):
            prep.main(["--input-dir", inp, "--output-dir", os.path.join(root, "out")])
        self.assertIn("n00000005", str(cm.exception))

    def test_presplit_imagenet_r_is_skipped(self):
        root = _tmp.tmpdir(self)
        inp, _ = make_split(root, n_train=40, n_test=10, name="imagenet-r-split")
        with _no_symlink(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = prep.main(["--input-dir", inp, "--output-dir", os.path.join(root, "out")])
        self.assertEqual(rc, 2)                                   # 10,000 images but named ImageNet-R

    @unittest.skipUnless(REAL_SYMLINK, "needs real symlinks")
    def test_presplit_with_real_symlinks(self):
        root = _tmp.tmpdir(self)
        inp, src = make_split(root)
        out = os.path.join(root, "out")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(prep.main(["--input-dir", inp, "--output-dir", out]), 0)
        p = os.path.join(out, "test", "n00000000", "test_0.jpg")
        self.assertTrue(os.path.islink(p))


class VerifyAndErrorTests(unittest.TestCase):
    def _out(self, root, n_train=2):
        out = os.path.join(root, "out")
        for c in ("a", "b"):
            for k in range(n_train):
                _write(os.path.join(out, "train", c, f"train_{c}{k}.jpg"))
            _write(os.path.join(out, "test", c, f"test_{c}.jpg"))
        return out

    def test_verify_counts_and_minimums(self):
        out = self._out(_tmp.tmpdir(self))
        s = prep.verify_ina(out, 2)
        self.assertEqual((s["train"]["images"], s["test"]["images"]), (4, 2))
        self.assertEqual((s["train"]["min_per_class"], s["train"]["max_per_class"]), (2, 2))
        with self.assertRaises(AssertionError):
            prep.verify_ina(out, 200)
        with self.assertRaises(AssertionError):                       # 1 train image per class
            prep.verify_ina(self._out(_tmp.tmpdir(self), n_train=1), 2)

    def test_leak_between_train_and_test_is_rejected(self):
        out = self._out(_tmp.tmpdir(self))
        _write(os.path.join(out, "test", "a", "train_a0.jpg"))       # same file name in both
        with self.assertRaises(AssertionError):
            prep.verify_ina(out, 2)

    @unittest.skipUnless(REAL_SYMLINK, "needs real symlinks")
    def test_leak_via_two_links_to_one_image_is_rejected(self):
        root = _tmp.tmpdir(self)
        out = self._out(root)
        img = os.path.join(root, "img.jpg")
        _write(img, b"y")
        os.symlink(img, os.path.join(out, "train", "a", "x1.jpg"))
        os.symlink(img, os.path.join(out, "test", "a", "x2.jpg"))
        with self.assertRaises(AssertionError):
            prep.verify_ina(out, 2)

    @unittest.skipUnless(REAL_SYMLINK, "needs real symlinks")
    def test_dangling_symlink_detected(self):
        root = _tmp.tmpdir(self)
        inp, raw = make_raw(root)
        out = os.path.join(root, "out")
        with contextlib.redirect_stdout(io.StringIO()):
            prep.main(["--input-dir", inp, "--output-dir", out, "--expect-classes", str(N)])
        victim = sorted(os.listdir(os.path.join(out, "train", "n00000005")))[0]
        os.remove(os.path.join(raw, "n00000005", victim))
        with self.assertRaises(FileNotFoundError):
            prep.verify_ina(out, N)

    def test_explicit_errors(self):
        root = _tmp.tmpdir(self)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(prep.main(["--input-dir", root, "--output-dir", os.path.join(root, "o")]), 2)
            self.assertEqual(prep.main(["--input-dir", os.path.join(root, "missing"),
                                        "--output-dir", os.path.join(root, "o")]), 2)
        inp, raw = make_raw(root)
        with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):   # output in the source
            prep.main(["--input-dir", inp, "--output-dir", os.path.join(raw, "out"), "--expect-classes", str(N)])
        with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
            prep.main(["--input-dir", inp, "--output-dir", os.path.join(root, "o2"),
                       "--expect-classes", str(N), "--split-ratio", "1.0"])

    def test_download_uses_browser_user_agent_official_url_and_tmp_dirs(self):
        root = _tmp.tmpdir(self)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for c in range(3):
                for k in range(4):
                    info = tarfile.TarInfo(f"imagenet-a/n{c:08d}/{k}.jpg")
                    info.size = 1
                    tar.addfile(info, io.BytesIO(b"x"))
            ln = tarfile.TarInfo("imagenet-a/n00000000/link.jpg")          # links are never extracted
            ln.type, ln.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(ln)
        seen = {}

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            seen["ua"], seen["url"] = req.get_header("User-agent"), req.full_url
            return _Resp(buf.getvalue())

        dl, raw = os.path.join(root, "dl"), os.path.join(root, "raw")
        with mock.patch.object(prep.urllib.request, "urlopen", fake_urlopen), _no_symlink(), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = prep.main(["--input-dir", os.path.join(root, "none"), "--output-dir", os.path.join(root, "o"),
                            "--download", "--download-dir", dl, "--raw-dir", raw, "--expect-classes", "3"])
        self.assertEqual(rc, 0)
        self.assertIn("Mozilla", seen["ua"])
        self.assertEqual(seen["url"], "https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar")
        self.assertTrue(os.path.isfile(os.path.join(dl, "imagenet-a.tar")))
        s = prep.verify_ina(os.path.join(root, "o"), 3)
        self.assertEqual((s["train"]["images"], s["test"]["images"]), (9, 3))   # 4 -> 3 + 1 per class
        self.assertFalse(os.path.lexists(os.path.join(raw, "imagenet-a", "n00000000", "link.jpg")))

    def test_defaults_target_kaggle_paths(self):
        with open(prep.__file__, encoding="utf-8") as f:
            src = f.read()
        for s in ('"/kaggle/working/data/imageneta"', '"/kaggle/tmp/ina_download"', '"/kaggle/tmp/ina_raw"',
                  '"/kaggle/input"', "default=0.8", "default=1993"):
            self.assertIn(s, src)


if __name__ == "__main__":
    unittest.main()
