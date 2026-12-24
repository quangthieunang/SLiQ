"""10-task CUB Kaggle configs for the CA baseline (Run A) and the C3a recipe,
plus the pair selection of scripts/kaggle_run_cub_t4x2.sh.  CPU-only."""
import json
import os
import re
import shutil
import subprocess
import unittest
from unittest import mock

import torch

try:
    import test_kaggle_setup as ks
    import _tmp
except ImportError:  # run as ``python -m unittest tests.test_kaggle_c3a_configs``
    from tests import test_kaggle_setup as ks
    from tests import _tmp

BASE, FP32, BIT2 = "qkd_paper_ca_kaggle", "stiefel_c3a_fp32_kaggle", "stiefel_c3a_2bit_kaggle"
NEW = [BASE, FP32, BIT2]
REL_SCRIPT = "scripts/kaggle_run_cub_t4x2.sh"               # relative: works for Git Bash and Linux
SCRIPT = os.path.join(ks.REPO, *REL_SCRIPT.split("/"))

# the C3a recipe verified on 4-task CUB (seeds 1993/1994/1995)
C3A = {
    "method_variant": "paper_qkd", "adapter_type": "stiefel_taylor", "adapter_placement": "parallel_mlp",
    "stiefel_rank": 8, "stiefel_intrinsic_rank": 4, "taylor_order": 4, "stiefel_init_scale": 0.005,
    "stiefel_lr": 0.01, "stiefel_wd": 0.0, "stiefel_B_lr_mult": 0.5, "stiefel_qr_reorth": True,
    "use_svd_free_qgtm": True, "sparsity_mode": "entropy", "use_lie_algebra_fusion": True,
    "use_lie_fusion_eval": True, "lie_detach_alpha": True, "use_dynamic_k": False,
    "router_center_features": True, "router_fix_spectral": True, "router_use_proto_affinity": True,
    "router_learnable_temp": True, "router_init_temp": 0.1, "router_alignment": True,
    "router_align_epochs": 10, "router_align_lr": 0.01, "router_align_samples_per_class": 16,
}
QUANT = {"use_adaptive_bit_loading": True, "quant_mode": "qat", "quant_bits": 2, "quant_kappa": 1.0,
         "quant_group_size": 128, "quant_max_bits": 4, "zero_bit_mode": "zero",
         "quant_cache_unpacked": True}


def _diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k, object()) != b.get(k, object())}


class C3aKaggleConfigTests(unittest.TestCase):
    def test_json_keys_are_consumed_by_the_codebase(self):
        src = ks._source_text()
        legacy = set(ks._cfg("qkd_paper"))
        for name in NEW:
            for key in ks._cfg(name):
                if key.startswith("_") or key in legacy:
                    continue
                self.assertTrue(re.search(r"""["']%s["']""" % re.escape(key), src),
                                f"{name}: key {key!r} is not read anywhere")

    def test_full_10_task_protocol(self):
        paper = ks._cfg("qkd_paper")
        for name in NEW:
            c = ks._cfg(name)
            for key in ("dataset", "init_cls", "increment", "batch_size", "epochs", "init_lr",
                        "lambda_kd", "lambda_sparse", "qgtm_temperature", "kd_temperature",
                        "backbone_type", "optimizer", "scheduler", "training_routing",
                        "memory_size", "shuffle"):
                self.assertEqual(c[key], paper[key], (name, key))
            self.assertEqual((c["dataset"], c["init_cls"], c["increment"]), ("cub", 20, 20))  # 200 cls -> 10 tasks
            self.assertNotIn("max_tasks", c)
            self.assertTrue(c["classifier_alignment"] and c["save_final_checkpoint"]
                            and c["benchmark_inference"], name)
            self.assertEqual((c["seed"], c["device"], c["num_workers"], c["use_amp"]), ([1993], ["0"], 2, False))
        prefixes = {ks._cfg(n)["prefix"] for n in NEW + ks.CUB_CFGS}
        self.assertEqual(len(prefixes), len(NEW) + len(ks.CUB_CFGS))

    def test_baseline_is_run_a(self):
        a, old = ks._cfg(BASE), ks._cfg("qkd_paper_kaggle")
        self.assertEqual(_diff(a, old), {"prefix", "_note", "classifier_alignment", "benchmark_inference",
                                         "ca_feature_source", "ca_cov_offload", "save_ca_stats"})
        self.assertEqual(a["ca_feature_source"], "trained_adapter")      # same CA source as C3a
        self.assertNotIn("adapter_type", a)
        self.assertEqual(a["sparsity_mode"], "paper_exact")

    def test_c3a_recipe_and_2bit_differs_only_by_quantization(self):
        f, q = ks._cfg(FP32), ks._cfg(BIT2)
        for key, val in C3A.items():
            self.assertEqual(f[key], val, key)
            self.assertEqual(q[key], val, key)
        self.assertFalse(f["use_adaptive_bit_loading"])
        self.assertEqual(_diff(f, q), set(QUANT) | {"prefix", "_note"})
        for key, val in QUANT.items():
            self.assertEqual(q[key], val, key)

    def test_baseline_and_c3a_share_the_ca_setup_on_every_dataset(self):
        """No Kaggle config relies on a hidden default for the CA source / covariance offload."""
        for ds in ("cub", "inr", "ina"):
            folder = os.path.join(ks.REPO, "exps", ds)
            found = {"base": [], "c3a": []}
            for fn in sorted(os.listdir(folder)):
                kind = ("base" if fn.startswith("qkd_paper_ca") else
                        "c3a" if fn.startswith(("stiefel_c3a", "ablation_router")) else None)
                if kind is None or not fn.endswith(".json"):
                    continue
                with open(os.path.join(folder, fn), encoding="utf-8") as f:
                    c = json.load(f)
                found[kind].append(fn)
                with self.subTest(config=f"{ds}/{fn}"):
                    self.assertEqual(c.get("ca_feature_source"), "trained_adapter")
                    self.assertIs(c.get("ca_cov_offload"), True)
                    self.assertIs(c["classifier_alignment"], True)
            self.assertIn("qkd_paper_ca_kaggle.json", found["base"], ds)
            self.assertTrue(found["c3a"], ds)

    def test_original_configs_untouched(self):
        self.assertEqual(ks._cfg("qkd_paper")["prefix"], "qkd_paper")
        self.assertFalse(ks._cfg("qkd_paper_kaggle")["classifier_alignment"])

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
            for name in NEW:
                args = ks._cfg(name)
                args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": 0,
                             "device": [torch.device("cpu")], "config": name})
                learner = Learner(args)
                bb = learner._network.backbone
                self.assertEqual(bb.head.out_features, 200)
                if name == BASE:
                    self.assertIsNotNone(bb.qgtm)
                    self.assertIsNone(bb.svd_free_qgtm)
                else:
                    self.assertIsNone(bb.qgtm)
                    self.assertIsNotNone(bb.svd_free_qgtm)
                    self.assertTrue(bb.stiefel_qr_reorth and bb.lie_detach_alpha)
                    self.assertTrue(learner.router_alignment)
                    self.assertEqual(sum(p.numel() for p in bb.svd_free_qgtm.parameters()), 71)
                    self.assertEqual(bb.use_bit_loading, name == BIT2)


def _bash_can_read_repo():
    """A bash that can open the script from the checkout (Git Bash / Linux; not e.g. a bare WSL bash)."""
    if not shutil.which("bash"):
        return False
    try:
        r = subprocess.run(["bash", "-n", REL_SCRIPT], cwd=ks.REPO, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


@unittest.skipUnless(_bash_can_read_repo(), "needs a bash that can read the checkout")
class KaggleScriptPairTests(unittest.TestCase):
    def _run(self, *args, **env):
        tmp = _tmp.tmpdir(self)
        full_env = dict(os.environ, OUT_ROOT=os.path.join(tmp, "out"), TORCH_HOME=os.path.join(tmp, "t"),
                        HF_HOME=os.path.join(tmp, "h"), CUB_DATA_DIR=os.path.join(tmp, "no_cub"), **env)
        return subprocess.run(["bash", REL_SCRIPT, *args], env=full_env, cwd=ks.REPO,
                              capture_output=True, text=True, timeout=60)

    def test_syntax_and_lf_endings(self):
        r = subprocess.run(["bash", "-n", REL_SCRIPT], cwd=ks.REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        blob = subprocess.run(["git", "show", "HEAD:scripts/kaggle_run_cub_t4x2.sh"], cwd=ks.REPO,
                              capture_output=True)
        if blob.returncode == 0:                              # committed copy must stay LF
            self.assertNotIn(b"\r", blob.stdout)

    def test_default_pair_and_switches(self):
        with open(SCRIPT, encoding="utf-8") as f:
            text = f.read()
        for cfg in (BASE, FP32, BIT2):
            self.assertIn(f"exps/cub/{cfg}.json", text)
            self.assertTrue(os.path.isfile(os.path.join(ks.REPO, "exps", "cub", cfg + ".json")))
        self.assertIn('PAIR="${PAIR:-main}"', text)
        self.assertIn("benchmark_checkpoints.py", text)
        # every pair resolves to existing configs: the script gets past the config check
        # and stops only at the (absent) dataset
        for args, env in (((), {}), (("--pair", "2bit"), {}), (("--pair=legacy",), {}), ((), {"PAIR": "2bit"})):
            r = self._run(*args, **env)
            self.assertEqual(r.returncode, 2, (args, env, r.stderr))
            self.assertIn("CUB not prepared", r.stderr, (args, env))
        r = self._run("--pair", "nope")
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown pair", r.stderr)


if __name__ == "__main__":
    unittest.main()
