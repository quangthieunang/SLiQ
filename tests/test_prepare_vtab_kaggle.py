"""CIFAR-100 / VTAB data path (config data_path > environment > legacy /datasets) and
scripts/prepare_vtab_kaggle.py on a fake 50-class release.  CPU-only, no download."""
import contextlib
import io
import json
import os
import types
import unittest
from unittest import mock

import numpy as np

try:
    import _tmp
except ImportError:  # python -m unittest tests.test_prepare_vtab_kaggle
    from tests import _tmp

from scripts import prepare_vtab_kaggle as pv
from utils import data as ud
from utils.data_manager import DataManager, _get_idata

CLASSES = [f"class_{c:02d}" for c in range(50)]


def _tree(root, classes=CLASSES, n_train=2, n_test=1, test_classes=None, shared_name=True):
    """train/ + test/; ``shared_name``: both sides number their files from 0 (different content)."""
    for split, n, cl in (("train", n_train, classes), ("test", n_test, test_classes or classes)):
        for c in cl:
            os.makedirs(os.path.join(root, split, c))
            for k in range(n):
                fn = f"{k}.jpg" if shared_name else f"{split}_{k}.jpg"
                with open(os.path.join(root, split, c, fn), "w") as f:
                    f.write(f"{split} {c} {k}")
    return root


def _env(**kw):
    """Environment with only the given data folders set."""
    clean = {k: v for k, v in os.environ.items() if not k.endswith("_DATA_DIR")}
    return mock.patch.dict(os.environ, {**clean, **kw}, clear=True)


class CifarPathTests(unittest.TestCase):
    ARGS = {"model_name": "quan_adapter", "dataset": "cifar224"}

    def _roots(self, key, args):
        """Folders the class asks torchvision for."""
        seen = []

        def fake(root, train, download):
            seen.append(root)
            n = 200 if train else 100
            return types.SimpleNamespace(data=np.zeros((n, 32, 32, 3), np.uint8), targets=[i % 100 for i in range(n)])
        with mock.patch.object(ud.datasets.cifar, "CIFAR100", fake):
            d = _get_idata(key, args)
            d.download_data()
        self.assertEqual((len(d.train_data), len(d.test_data)), (200, 100))
        return seen

    def test_priority(self):
        for key in ("cifar224", "cifar100"):
            with self.subTest(dataset=key):
                with _env(CIFAR_DATA_DIR="/from_env"):
                    self.assertEqual(self._roots(key, {**self.ARGS, "data_path": "/from_cli"}), ["/from_cli"] * 2)
                    self.assertEqual(self._roots(key, {**self.ARGS, "data_path": None}), ["/from_env"] * 2)
                with _env(VTAB_DATA_DIR="/other", CUB_DATA_DIR="/other"):
                    self.assertEqual(self._roots(key, dict(self.ARGS)), ["/datasets"] * 2)      # as before
        with _env():
            self.assertEqual(ud.cifar100_root(None), "/datasets")                   # iCIFAR100() without args

    def test_ten_tasks(self):
        fake = lambda root, train, download: types.SimpleNamespace(
            data=np.zeros((100, 32, 32, 3), np.uint8), targets=list(range(100)))
        with mock.patch.object(ud.datasets.cifar, "CIFAR100", fake):
            dm = DataManager("cifar224", True, 1993, 10, 10, {**self.ARGS, "data_path": "x"})
        self.assertEqual((dm.nb_classes, dm.nb_tasks), (100, 10))


class VtabPathTests(unittest.TestCase):
    ARGS = {"model_name": "quan_adapter", "dataset": "vtab"}

    def _first(self, args):
        d = _get_idata("vtab", args)
        with contextlib.redirect_stdout(io.StringIO()):
            d.download_data()
        return d.train_data[0], d.test_data[0]

    def test_priority_and_missing_folder(self):
        a, b = _tree(os.path.join(_tmp.tmpdir(self), "a")), _tree(os.path.join(_tmp.tmpdir(self), "b"))
        with _env(VTAB_DATA_DIR=b):
            self.assertTrue(all(p.startswith(a) for p in self._first({**self.ARGS, "data_path": a})))
            self.assertTrue(all(p.startswith(b) for p in self._first(dict(self.ARGS))))
            with self.assertRaisesRegex(FileNotFoundError, "nowhere"):
                self._first({**self.ARGS, "data_path": os.path.join(a, "nowhere")})
        seen = []
        with _env(CIFAR_DATA_DIR=b), mock.patch.object(ud.os.path, "isdir", lambda p: seen.append(p) or False):
            with self.assertRaisesRegex(FileNotFoundError, "VTAB_DATA_DIR"):
                self._first(dict(self.ARGS))
        self.assertEqual(seen, [os.path.join("/datasets/vtab-cil/vtab", "train")])              # as before

    def test_five_tasks(self):
        root = _tree(os.path.join(_tmp.tmpdir(self), "v"))
        with contextlib.redirect_stdout(io.StringIO()):
            dm = DataManager("vtab", True, 1993, 10, 10, {**self.ARGS, "data_path": root})
        self.assertEqual((dm.nb_classes, [dm.get_task_size(t) for t in range(dm.nb_tasks)]), (50, [10] * 5))


class PrepareVtabTests(unittest.TestCase):
    def _run(self, inp, out, *extra):
        o, e = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
            rc = pv.main(["--input-dir", inp, "--output-dir", out, *extra])
        return rc, o.getvalue(), e.getvalue()

    def test_links_the_release_split_and_records_it(self):
        tmp = _tmp.tmpdir(self)
        inp, out = os.path.join(tmp, "input"), os.path.join(tmp, "out")
        src = _tree(os.path.join(inp, "ds", "vtab-cil", "vtab"), n_train=3, n_test=2)
        rc, text, err = self._run(inp, out)
        self.assertEqual((rc, err), (0, ""))                         # same names, other content: no leak
        with open(os.path.join(out, "split_meta.json")) as f:
            meta = json.load(f)
        self.assertEqual((meta["dataset"], meta["num_classes"], meta["train_images"], meta["test_images"]),
                         ("vtab", 50, 150, 100))
        self.assertEqual((meta["min_train_per_class"], meta["max_test_per_class"], meta["identical_train_test_images"]),
                         (3, 2, 0))
        self.assertEqual(os.path.normcase(meta["source_path"]), os.path.normcase(os.path.abspath(src)))
        self.assertEqual(meta["links"]["copy"], 0)                   # nothing copied: symlink, or hardlink on Windows
        self.assertEqual(sum(meta["links"].values()), 250)
        for split in ("train", "test"):
            self.assertEqual(sorted(os.listdir(os.path.join(out, split))), CLASSES)
            for c in CLASSES:
                for fn in os.listdir(os.path.join(out, split, c)):
                    self.assertTrue(os.path.samefile(os.path.join(out, split, c, fn), os.path.join(src, split, c, fn)))
        # the dataset class reads the result
        d = _get_idata("vtab", {"model_name": "quan_adapter", "dataset": "vtab", "data_path": out})
        with contextlib.redirect_stdout(io.StringIO()):
            d.download_data()
        self.assertEqual((len(d.train_data), len(d.test_data), len(set(d.train_targets))), (150, 100, 50))
        self.assertIn("OK: ", text)
        first = meta["train_sha256"]
        self.assertEqual(self._run(inp, out)[0], 0)                  # rerun on an existing output folder
        with open(os.path.join(out, "split_meta.json")) as f:
            self.assertEqual(json.load(f)["train_sha256"], first)

    def test_copy_is_only_the_last_resort(self):
        tmp = _tmp.tmpdir(self)
        inp, out = _tree(os.path.join(tmp, "vtab")), os.path.join(tmp, "out")
        for broken, kind in ((("symlink",), "hardlink"), (("symlink", "link"), "copy")):
            with contextlib.ExitStack() as st:
                for fn in broken:
                    st.enter_context(mock.patch.object(pv._inr.os, fn, side_effect=OSError))
                self.assertEqual(self._run(inp, out)[0], 0)
            with open(os.path.join(out, "split_meta.json")) as f:
                self.assertEqual(json.load(f)["links"][kind], 150)

    def test_picks_the_50_class_tree_and_prefers_a_vtab_path(self):
        tmp = _tmp.tmpdir(self)
        inp = os.path.join(tmp, "input")
        _tree(os.path.join(inp, "a_other50"))
        _tree(os.path.join(inp, "cub"), classes=[f"c{i}" for i in range(60)])
        src = _tree(os.path.join(inp, "z", "deep", "VTAB"))
        self.assertEqual(pv.pick_vtab(pv.find_split_trees(inp), inp), os.path.abspath(src))

    def test_unusable_sources_are_errors(self):
        tmp = _tmp.tmpdir(self)
        out = os.path.join(tmp, "out")
        rc, _, err = self._run(os.path.join(tmp, "nothing"), out)
        self.assertEqual(rc, 2)
        self.assertIn("no VTAB under", err)
        rc, text, _ = self._run(_tree(os.path.join(tmp, "in49"), classes=CLASSES[:49]), out)
        self.assertEqual(rc, 2)
        self.assertIn("49 train / 49 test classes", text)            # says what it saw
        with self.assertRaisesRegex(AssertionError, "different class folders"):
            self._run(_tree(os.path.join(tmp, "names"), test_classes=[*CLASSES[:49], "other"]), out)
        with self.assertRaisesRegex(AssertionError, "< 2 train images"):
            self._run(_tree(os.path.join(tmp, "one"), n_train=1), out)
        src = _tree(os.path.join(tmp, "src"))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self._run(src, os.path.join(src, "out"))

    def test_broken_link_and_leak_are_found(self):
        tmp = _tmp.tmpdir(self)
        src = _tree(os.path.join(tmp, "src"))
        with open(os.path.join(src, "test", CLASSES[0], "0.jpg"), "w") as f:
            f.write(f"train {CLASSES[0]} 0")                         # the same image as in train/
        rc, _, err = self._run(src, os.path.join(tmp, "out"))
        self.assertEqual(rc, 0)
        self.assertIn("1 image(s) are byte-identical", err)
        gone = os.path.join(src, "train", CLASSES[3], "1.jpg")
        real = os.path.exists
        with mock.patch.object(pv.os.path, "exists", lambda p: False if p == gone else real(p)), \
                mock.patch.object(pv.os, "readlink", lambda p: "gone", create=True):
            with self.assertRaisesRegex(FileNotFoundError, "broken link"):
                pv.verify(src)


if __name__ == "__main__":
    unittest.main()
