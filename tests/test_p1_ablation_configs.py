"""P1 ablation configs: 8 for ImageNet-R (Table 2 + Table 4a) and 4 for CUB-200 (Table 2).  Each one must
differ from its base only in the keys under test, build a Learner, and run with the existing seeded
runners.  CPU-only."""
import glob
import json
import os
import re
import subprocess
import unittest
from unittest import mock

import torch

try:
    import test_kaggle_setup as ks
    import test_kaggle_c3a_configs as kc
    import test_kaggle_inr_configs as ki
    import test_kaggle_ina_configs as kia
    import _tmp
except ImportError:  # python -m unittest tests.test_p1_ablation_configs
    from tests import test_kaggle_setup as ks
    from tests import test_kaggle_c3a_configs as kc
    from tests import test_kaggle_inr_configs as ki
    from tests import test_kaggle_ina_configs as kia
    from tests import _tmp

REPO = ks.REPO
NAMES = {"prefix", "_note"}
RF_HARD = "stiefel_c3a_fp32_argmax_rf_hard_kaggle"
OLD_C3A = {"inr": "stiefel_c3a_fp32_argmax_kaggle", "cub": "stiefel_c3a_fp32_argmax_s1993_kaggle"}
ROUTERS = ("attention", "linear", "mlp", "proto_cosine", "quantum_proto_only", "quantum_spectral_only")
ROUTER_KEYS = {"router_backend", "router_use_spectral", "router_use_proto_affinity", "router_learnable_temp",
               "router_mlp_hidden", "router_attn_dim"}
ROUTER_PARAMS = {"attention": 370, "linear": 17, "mlp": 70, "proto_cosine": 0, "quantum_proto_only": 35,
                 "quantum_spectral_only": 62}
# (dataset, new file) -> (base file, the only changed keys with their new value)
ONE_KEY = {
    ("inr", "ablation_rf_hard_no_qr"): (RF_HARD, {"stiefel_qr_reorth": False}),
    ("inr", "ablation_c3a_no_detach"): (OLD_C3A["inr"], {"lie_detach_alpha": False}),
    ("cub", "ablation_rf_hard_no_qr"): (RF_HARD, {"stiefel_qr_reorth": False}),
    ("cub", "ablation_rf_hard_spectral_only"): (RF_HARD, {"router_use_proto_affinity": False}),
    ("cub", "ablation_rf_soft"): (RF_HARD, {"teacher_routing": "soft"}),
    ("cub", "ablation_c3a_no_detach"): (OLD_C3A["cub"], {"lie_detach_alpha": False}),
}
ALL = [*ONE_KEY, *(("inr", f"ablation_rf_hard_router_{r}") for r in ROUTERS)]


def _cfg(ds, name):
    with open(os.path.join(REPO, "exps", ds, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def _learner(ds, name):
    from backbone import vit_quan_adapter as vq
    from models.quan_adapter import Learner
    args = _cfg(ds, name)
    args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": 0, "device": [torch.device("cpu")],
                 "config": name})
    with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", ki._fake_vit):
        return Learner(args)


class AblationConfigTests(unittest.TestCase):
    def test_twelve_configs(self):
        self.assertEqual((len(ALL), sum(ds == "inr" for ds, _ in ALL)), (12, 8))

    def test_only_the_key_under_test_differs_from_the_base(self):
        for (ds, name), (base, change) in ONE_KEY.items():
            with self.subTest(config=f"{ds}/{name}"):
                c, ref = _cfg(ds, name), _cfg(ds, base)
                self.assertEqual(kc._diff(c, ref), NAMES | set(change))
                for k, v in change.items():
                    self.assertEqual(c[k], v)
                    self.assertNotEqual(ref[k], v)

    def test_no_detach_uses_the_older_c3a(self):
        """teacher_routing='argmax' never reads lie_detach_alpha: on rf_hard this ablation would measure nothing."""
        for ds in ("inr", "cub"):
            c = _cfg(ds, "ablation_c3a_no_detach")
            self.assertNotEqual(c.get("teacher_routing", "soft"), "argmax")
            self.assertFalse(c.get("router_freeze_in_adapter_training", False))

    def test_router_configs_are_the_existing_ablation_on_the_rf_hard_base(self):
        rf = _cfg("inr", RF_HARD)
        for r in ROUTERS:
            with self.subTest(router=r):
                c, old = _cfg("inr", f"ablation_rf_hard_router_{r}"), _cfg("inr", f"ablation_router_{r}")
                self.assertEqual(kc._diff(c, old), NAMES | {"router_freeze_in_adapter_training", "teacher_routing",
                                                            "save_ca_stats"})
                self.assertIs(c["router_freeze_in_adapter_training"], True)
                self.assertEqual(c["teacher_routing"], "argmax")
                # next to rf_hard, only the router itself may differ
                self.assertLessEqual(kc._diff(c, rf) - NAMES, ROUTER_KEYS)
                self.assertTrue(kc._diff(c, rf) & ROUTER_KEYS)
                for k in ("inference_routing", "argmax_fast_path", "ca_feature_source", "ca_cov_offload",
                          "save_ca_stats", "benchmark_inference", "use_amp"):
                    self.assertEqual(c[k], rf[k], k)

    def test_the_older_router_files_keep_the_older_c3a_base(self):
        old = _cfg("inr", OLD_C3A["inr"])
        files = sorted(glob.glob(os.path.join(REPO, "exps", "inr", "ablation_router_*.json")))
        self.assertEqual([os.path.basename(f)[len("ablation_router_"):-5] for f in files], sorted(ROUTERS))
        for r in ROUTERS:
            c = _cfg("inr", f"ablation_router_{r}")
            self.assertLessEqual(kc._diff(c, old) - NAMES, ROUTER_KEYS)
            self.assertNotIn("teacher_routing", c)
            self.assertNotIn("router_freeze_in_adapter_training", c)

    def test_no_committed_config_was_edited(self):
        r = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", "exps", "backbone", "models"], cwd=REPO,
                           capture_output=True, text=True)
        if r.returncode:
            self.skipTest("no git metadata")
        edited = [f for f in r.stdout.split() if f.startswith(("backbone/", "models/", "exps/inr/ablation_router_"))
                  or f.endswith(("_kaggle.json", "quan_adapter.json"))]
        self.assertEqual(edited, [])

    def test_prefixes_are_unique_and_keys_are_read(self):
        prefixes = [json.loads(ki._read(p))["prefix"] for p in glob.glob(os.path.join(REPO, "exps", "*", "*.json"))]
        src, legacy = ks._source_text(), set(ks._cfg("qkd_paper"))
        for ds, name in ALL:
            c = _cfg(ds, name)
            self.assertEqual(c["prefix"], f"{ds}_{name}")
            self.assertEqual(prefixes.count(c["prefix"]), 1, name)
            for key in set(c) - legacy - {"_note"}:
                self.assertTrue(re.search(r"""["']%s["']""" % re.escape(key), src), (name, key))

    def test_every_config_builds_the_right_learner(self):
        for ds, name in ALL:
            with self.subTest(config=f"{ds}/{name}"):
                c, learner = _cfg(ds, name), _learner(ds, name)
                bb = learner._network.backbone
                self.assertEqual((learner.ca_feature_source, bb.inference_routing), ("trained_adapter", "argmax"))
                self.assertEqual((learner.use_amp, bb.use_amp), (ds == "inr",) * 2)
                self.assertEqual(bb.stiefel_qr_reorth, "no_qr" not in name)
                self.assertEqual(bb.lie_detach_alpha, "no_detach" not in name)
                self.assertEqual(learner.task_interaction_kd.detach_teacher, "no_detach" not in name)
                self.assertEqual(learner.router_freeze_in_adapter_training, "no_detach" not in name)
                self.assertEqual(bb.teacher_routing, c.get("teacher_routing", "soft"))
                n = sum(p.numel() for p in bb.svd_free_qgtm.parameters())
                router = name.replace("ablation_rf_hard_router_", "")
                self.assertEqual(n, ROUTER_PARAMS.get(router, 62 if "spectral_only" in name else 71))
                frozen = learner._freeze_router_for_adapter_training()      # also valid without parameters
                self.assertEqual(sum(p.numel() for p in frozen), 0 if "no_detach" in name else n)
                learner.get_optimizer(bb)


@unittest.skipUnless(ki._bash_can_read_repo(), "needs a bash that can read the checkout")
class ExistingRunnerTests(unittest.TestCase):
    """The P1 sessions of the checklist, as explicit configs of the two existing runners (stub python)."""
    SESSIONS = [
        ("inr", ["ablation_rf_hard_no_qr", "ablation_c3a_no_detach"]),
        ("inr", ["ablation_rf_hard_router_proto_cosine", "ablation_rf_hard_router_linear"]),
        ("cub", ["ablation_rf_hard_no_qr", "ablation_rf_hard_spectral_only"]),
        ("cub", ["ablation_c3a_no_detach", "ablation_rf_soft"]),
    ]

    def test_two_configs_two_run_folders(self):
        for ds, names in self.SESSIONS:
            with self.subTest(session=names):
                tmp = _tmp.tmpdir(self)
                for split in ("train", "test"):
                    os.makedirs(os.path.join(tmp, "data", split))
                stub = os.path.join(tmp, "stub_python")
                with open(stub, "w", newline="\n") as f:
                    f.write(kia.STUB)
                os.chmod(stub, 0o755)
                f = lambda *p: ki._fwd(os.path.join(tmp, *p))
                env = dict(os.environ, OUT_ROOT=f("out"), TORCH_HOME=f("t"), HF_HOME=f("h"), PYTHON=ki._fwd(stub),
                           STUB_LOG=f("calls.log"), POLL="1", CUB_DATA_DIR=f("data"), IMAGENETR_DATA_DIR=f("data"))
                cfgs = [f"exps/{ds}/{n}.json" for n in names]
                r = subprocess.run([ki.BASH, f"scripts/kaggle_run_{ds}_t4x2.sh", "--amp" if ds == "inr" else "--no-amp",
                                    "--save-ca-stats", "none", "--seed0", "1993", "--seed1", "1993", *cfgs], env=env,
                                   cwd=REPO, capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
                pre = {"inr": "inr", "cub": "cub200"}[ds]
                self.assertEqual(sorted(d for d in os.listdir(os.path.join(tmp, "out"))
                                        if os.path.isdir(os.path.join(tmp, "out", d))),
                                 sorted(f"{pre}_{n}_s1993" for n in names))
                main = [l for l in ki._read(os.path.join(tmp, "calls.log")).splitlines() if " main.py " in l]
                for gpu, cfg in enumerate(cfgs):
                    self.assertTrue(any(l.startswith(f"CVD={gpu} ") and f"--config {cfg} " in l
                                        and "--save-ca-stats none" in l for l in main), main)


if __name__ == "__main__":
    unittest.main()
