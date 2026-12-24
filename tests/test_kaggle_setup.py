"""Kaggle T4x2 setup: configs, data-path override, AMP fp32 islands, output isolation, notebook."""
import ast
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

try:
    import _tmp
except ImportError:
    from tests import _tmp


REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CUB_CFGS = ["qkd_paper_kaggle", "stiefel_taylor_full_fp32", "stiefel_taylor_full_2bit",
            "stiefel_taylor_full_1bit"]


def _base():
    try:
        import test_stiefel_adapter as base
    except ImportError:
        from tests import test_stiefel_adapter as base
    return base


def _cfg(name):
    with open(os.path.join(REPO, "exps", "cub", name + ".json")) as f:
        return json.load(f)


def _source_text():
    chunks = []
    for pat in ("main.py", "trainer.py", "backbone/*.py", "models/*.py", "utils/*.py"):
        for p in glob.glob(os.path.join(REPO, pat)):
            chunks.append(open(p, encoding="utf-8").read())
    return "\n".join(chunks)


class ConfigTests(unittest.TestCase):
    def test_json_keys_are_consumed_by_the_codebase(self):
        src = _source_text()
        # keys inherited verbatim from the original qkd_paper.json (e.g. "pretrained",
        # "drop") are legacy no-ops; every key *added* here must really be read.
        legacy = set(_cfg("qkd_paper"))
        for name in CUB_CFGS:
            for key in _cfg(name):
                if key.startswith("_") or key in legacy:
                    continue
                self.assertTrue(re.search(r"""["']%s["']""" % re.escape(key), src),
                                f"{name}: key {key!r} is not read anywhere")

    def test_shared_hyperparameters_match_paper_baseline(self):
        base = _cfg("qkd_paper")
        for name in CUB_CFGS:
            c = _cfg(name)
            for key in ("dataset", "init_cls", "increment", "batch_size", "epochs", "init_lr",
                        "lambda_kd", "lambda_sparse", "qgtm_temperature", "kd_temperature",
                        "backbone_type", "optimizer", "scheduler", "training_routing"):
                self.assertEqual(c[key], base[key], (name, key))
            self.assertEqual(c["device"], ["0"])
            self.assertEqual(c["seed"], [1993])
            self.assertEqual(c["num_workers"], 2)
            self.assertFalse(c["use_amp"])
        self.assertEqual(len({_cfg(n)["prefix"] for n in CUB_CFGS}), 4)

    def test_recipe_flags(self):
        b = _cfg("qkd_paper_kaggle")
        self.assertNotIn("adapter_type", b)
        for name, bits in (("stiefel_taylor_full_fp32", None), ("stiefel_taylor_full_2bit", 2),
                           ("stiefel_taylor_full_1bit", 1)):
            c = _cfg(name)
            self.assertEqual(c["adapter_type"], "stiefel_taylor")
            self.assertEqual((c["stiefel_rank"], c["stiefel_intrinsic_rank"], c["taylor_order"]), (8, 4, 4))
            self.assertEqual(c["stiefel_lr"], 0.005)
            for flag in ("use_svd_free_qgtm", "use_lie_algebra_fusion", "use_lie_fusion_eval",
                         "use_dynamic_k", "dynamic_k_self_calibrate"):
                self.assertTrue(c[flag], (name, flag))
            self.assertFalse(c["lie_detach_alpha"])
            self.assertEqual(c["use_adaptive_bit_loading"], bits is not None)
            if bits:
                self.assertEqual((c["quant_mode"], c["quant_bits"], c["quant_kappa"], c["quant_group_size"]),
                                 ("qat", bits, 1.0, 128))

    def test_original_paper_config_untouched(self):
        self.assertEqual(_cfg("qkd_paper")["prefix"], "qkd_paper")
        self.assertNotIn("num_workers", _cfg("qkd_paper"))

    def test_every_config_builds_a_learner(self):
        from backbone import vit_quan_adapter as vq
        from functools import partial
        from torch import nn
        from models.quan_adapter import Learner

        def fake_vit(pretrained=False, **kw):                 # no checkpoint needed
            kw.pop("checkpoint_path", None)
            return vq.VisionTransformer(
                patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-6), **kw)

        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", fake_vit):
            for name in CUB_CFGS:
                args = _cfg(name)
                args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": 0,
                             "device": [torch.device("cpu")], "config": name})
                learner = Learner(args)
                bb = learner._network.backbone
                self.assertEqual(bb.use_svd_free_qgtm, "svd_free_qgtm" in name or "full" in name)
                self.assertEqual(bb.head.out_features, 200)
                self.assertEqual(learner.use_amp, False)


class DataPathTests(unittest.TestCase):
    def _tree(self):
        root = _tmp.tmpdir(self)
        for split in ("train", "test"):
            os.makedirs(os.path.join(root, split, "001.A"))
            open(os.path.join(root, split, "001.A", "x.jpg"), "wb").write(b"x")
        return root

    def test_priority_config_then_env_then_legacy_default(self):
        from utils.data import CUB, resolve_data_dir
        a, b = self._tree(), self._tree()
        with mock.patch.dict(os.environ, {"CUB_DATA_DIR": b}):
            d = CUB({"data_path": a}); d.download_data()
            self.assertTrue(d.train_data[0].startswith(a))          # config wins
            d = CUB({}); d.download_data()
            self.assertTrue(d.train_data[0].startswith(b))          # then env
            d = CUB(); d.download_data()
            self.assertTrue(d.train_data[0].startswith(b))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUB_DATA_DIR", None)
            self.assertEqual(resolve_data_dir({}, "data_path", "CUB_DATA_DIR", "/datasets/cub"),
                             "/datasets/cub")                       # legacy default kept
            if not os.path.isdir("/datasets/cub/train"):
                with self.assertRaises(FileNotFoundError):
                    CUB({}).download_data()


class AmpIslandTests(unittest.TestCase):
    """CPU bf16 autocast stands in for CUDA fp16: the islands must stay float32."""

    def test_fp32_islands_keep_orthogonality_and_dtype(self):
        from backbone.stiefel_adapter import (CompressedStiefelAdapter, StiefelSVDAdapter,
                                              batched_taylor_stiefel, orthogonality_error)
        from backbone.svd_free_qgtm import SVDFreeQGTM
        torch.manual_seed(0)
        a = StiefelSVDAdapter(768, rank=8, intrinsic_rank=4, order=4, init_scale=0.005)
        with torch.no_grad():
            a.lam.normal_(0, 0.5)
        x = torch.randn(4, 17, 768)
        ref = a(x, add_residual=False)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            # a plain matmul really is low precision here -> the test is meaningful
            self.assertEqual((x @ torch.randn(768, 8)).dtype, torch.bfloat16)
            xb = x.bfloat16()
            out = a(xb, add_residual=False)
            U = a.U_map.get_stiefel_matrix()
            Qb = batched_taylor_stiefel(a.U_map.get_strict_B().unsqueeze(0), 8, 4)
            q = SVDFreeQGTM(12, 3, 2)
            alpha, scores, ent = q(xb[:, 0], (torch.randn(2, 12, 768, 8).bfloat16(), torch.rand(2, 12, 8)))
        for t in (out, U, Qb, alpha, scores, ent):
            self.assertEqual(t.dtype, torch.float32)
            self.assertTrue(torch.isfinite(t).all())
        self.assertLess(orthogonality_error(U).item(), 1e-4)
        self.assertLess(orthogonality_error(Qb[0]).item(), 1e-4)
        self.assertLess((out - ref).abs().max().item(), 5e-2)       # only the bf16 *input* rounding

    def test_backward_under_autocast_is_finite(self):
        from backbone.stiefel_adapter import StiefelSVDAdapter
        torch.manual_seed(0)
        a = StiefelSVDAdapter(768, rank=8, intrinsic_rank=4, order=4)
        with torch.no_grad():
            a.lam.normal_(0, 0.5)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = a(torch.randn(2, 5, 768).bfloat16(), add_residual=False).float().square().mean()
        loss.backward()
        for p in a.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(a.lam.grad.abs().sum().item(), 0)

    def test_quantizer_and_compressed_adapter_stay_fp32(self):
        from backbone.lie_quantizer import AdaptiveLieQuantizer
        q = AdaptiveLieQuantizer(bits=2)
        B = torch.randn(768, 4) * 0.01
        bits = torch.full((24,), 2)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = q.fake_quant_ste(B.bfloat16(), bits)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())

    def test_use_amp_falls_back_cleanly_without_cuda(self):
        from functools import partial
        from torch import nn
        from backbone.vit_quan_adapter import VisionTransformer
        _tuning_config = _base()._tuning_config
        outs = []
        for amp in (False, True):
            torch.manual_seed(0)
            m = VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
                                  qkv_bias=True, num_classes=10, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                                  tuning_config=_tuning_config("stiefel_taylor", use_amp=amp))
            m.eval()
            torch.manual_seed(1)
            with torch.no_grad():
                outs.append(m(torch.randn(2, 3, 224, 224), test=False)["logits"])
        self.assertTrue(torch.equal(outs[0], outs[1]))               # CPU: identical FP32 path

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_real_fp16_forward_backward_on_cuda(self):
        from functools import partial
        from torch import nn
        from backbone.vit_quan_adapter import VisionTransformer
        _tuning_config = _base()._tuning_config
        cfg = _tuning_config("stiefel_taylor", use_amp=True, _device="cuda:0")
        m = VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
                              qkv_bias=True, num_classes=10, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              tuning_config=cfg).cuda()
        for n, p in m.named_parameters():
            p.requires_grad = "adapter" in n or "head" in n
        out = m(torch.randn(2, 3, 224, 224, device="cuda"), test=False)
        self.assertEqual(out["logits"].dtype, torch.float32)
        out["logits"].square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.cur_adapter.parameters()
                            if p.grad is not None))


class OutputIsolationTests(unittest.TestCase):
    def test_two_processes_write_to_separate_folders(self):
        root = _tmp.tmpdir(self)
        outs = [os.path.join(root, "gpu0_run"), os.path.join(root, "gpu1_run")]
        env = dict(os.environ, PYTHONPATH=REPO, CUDA_VISIBLE_DEVICES="")
        procs = [subprocess.Popen([sys.executable, os.path.join(REPO, "tests", "_fake_run.py"),
                                   o, f"cfg{i}"], cwd=root, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                 for i, o in enumerate(outs)]
        for p in procs:
            out, _ = p.communicate(timeout=120)
            self.assertEqual(p.returncode, 0, out.decode()[-800:])
        for i, o in enumerate(outs):
            self.assertEqual(sorted(os.listdir(o)),
                             ["final_seed1.pt", "metrics_seed1.json", "train.log"])
            log = open(os.path.join(o, "train.log"), encoding="utf-8").read()
            self.assertIn(f"cfg{i}", log)
            self.assertNotIn(f"cfg{1 - i}", log)                    # nothing leaked across runs
            self.assertEqual(torch.load(os.path.join(o, "final_seed1.pt"))["tag"], f"cfg{i}")
            self.assertEqual(json.load(open(os.path.join(o, "metrics_seed1.json")))["final_accuracy"], 85.0)
        self.assertFalse(os.path.exists(os.path.join(root, "logs")))   # legacy folder not used

    def test_cli_overrides_win_over_json(self):
        import main
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "c.json")
            json.dump({"use_amp": False, "prefix": "p"}, open(cfg, "w"))
            seen = {}
            with mock.patch.object(main, "train", lambda a: seen.update(a)), \
                    mock.patch.object(sys, "argv", ["main.py", "--config", cfg, "--amp",
                                                    "--output-dir", "/x/y", "--data-path", "/d"]):
                main.main()
            self.assertTrue(seen["use_amp"])
            self.assertEqual((seen["output_dir"], seen["data_path"]), ("/x/y", "/d"))
            seen.clear()
            with mock.patch.object(main, "train", lambda a: seen.update(a)), \
                    mock.patch.object(sys, "argv", ["main.py", "--config", cfg]):
                main.main()
            self.assertFalse(seen["use_amp"])                       # legacy invocation unchanged
            self.assertIsNone(seen["output_dir"])


# The notebook lives outside the repo, so it is absent when only the repo is cloned (Kaggle).
NB_PATH = os.path.abspath(os.path.join(REPO, "..", "kaggle_train_cub200_t4x2.ipynb"))
needs_notebook = unittest.skipUnless(os.path.isfile(NB_PATH), "notebook not next to the repo")


class PackageLayoutTests(unittest.TestCase):
    def test_import_roots_are_regular_packages(self):
        # Without __init__.py these are namespace packages and lose to any regular
        # package of the same name in site-packages (e.g. a stray "tests" on Kaggle).
        for pkg in ("tests", "scripts", "backbone", "models", "utils"):
            self.assertTrue(os.path.isfile(os.path.join(REPO, pkg, "__init__.py")), pkg)

    @needs_notebook
    def test_notebook_runs_tests_via_discover(self):
        nb = json.load(open(NB_PATH, encoding="utf-8"))
        cell4 = "".join(nb["cells"][3]["source"])
        self.assertIn('"discover"', cell4)
        self.assertNotIn('"tests.test_', cell4)


class NotebookTests(unittest.TestCase):
    NB = NB_PATH

    @needs_notebook
    def test_notebook_is_outside_the_repo_and_valid(self):
        self.assertTrue(os.path.isfile(self.NB), self.NB)
        self.assertFalse(self.NB.startswith(REPO + os.sep))
        nb = json.load(open(self.NB, encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 6)
        for i, cell in enumerate(nb["cells"], 1):
            self.assertEqual(cell["cell_type"], "code")
            src = "".join(cell["source"])
            src = "\n".join("pass" if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines())
            ast.parse(src, filename=f"cell{i}")

    def test_no_notebook_inside_repo(self):
        found = [os.path.join(dp, f) for dp, dn, fn in os.walk(REPO)
                 if ".git" not in dp.split(os.sep) for f in fn if f.endswith(".ipynb")]
        self.assertEqual(found, [])
        self.assertFalse(os.path.exists(os.path.join(REPO, "notebooks")))


if __name__ == "__main__":
    unittest.main()
