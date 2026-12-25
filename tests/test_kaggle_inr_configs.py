"""10-task ImageNet-R (B0-Inc20) Kaggle T4x2 setup: configs, data-path override, final-task
inference benchmark, --no-amp, eval modes, runtime estimator and scripts/kaggle_run_inr_t4x2.sh.
CPU-only."""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

try:
    import test_kaggle_setup as ks
    import test_kaggle_c3a_configs as kc
    import _tmp
except ImportError:  # python -m unittest tests.test_kaggle_inr_configs
    from tests import test_kaggle_setup as ks
    from tests import test_kaggle_c3a_configs as kc
    from tests import _tmp

REPO = ks.REPO
BASE, FP32, ARGMAX, BIT2 = ("qkd_paper_ca_kaggle", "stiefel_c3a_fp32_kaggle",
                            "stiefel_c3a_fp32_argmax_kaggle", "stiefel_c3a_2bit_kaggle")
INR_CFGS = [BASE, FP32, ARGMAX, BIT2]
ARGMAX_RF = "stiefel_c3a_fp32_argmax_rf_kaggle"      # ARGMAX + router frozen during adapter training
RF_HARD = "stiefel_c3a_fp32_argmax_rf_hard_kaggle"   # ARGMAX_RF + hard top-1 KD teacher
BASE_TA = {s: f"qkd_paper_ca_ta_s{s}_kaggle" for s in (1993, 1994, 1995)}   # 3-seed baseline, CA source of C3a
# the only keys an ImageNet-R config may change w.r.t. its verified CUB counterpart
INR_DELTA = {"prefix", "_note", "dataset", "batch_size", "weight_decay", "use_amp", "benchmark_inference",
             "save_ca_stats"}
REL_SCRIPT = "scripts/kaggle_run_inr_t4x2.sh"
SCRIPT = os.path.join(REPO, *REL_SCRIPT.split("/"))
NB_PATH = os.path.abspath(os.path.join(REPO, "..", "kaggle_train_inr_t4x2.ipynb"))


def _inr(name):
    with open(os.path.join(REPO, "exps", "inr", name + ".json")) as f:
        return json.load(f)


def _fake_vit(pretrained=False, **kw):                 # no pretrained checkpoint needed
    from functools import partial
    from torch import nn
    from backbone import vit_quan_adapter as vq
    kw.pop("checkpoint_path", None)
    return vq.VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
                                qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kw)


def _fwd(p):
    return p.replace("\\", "/")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _write_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


# --------------------------------------------------------------------------- configs
class InrConfigTests(unittest.TestCase):
    def test_all_configs_parse_and_keys_are_consumed(self):
        src = ks._source_text()
        legacy = set(ks._cfg("qkd_paper"))
        for name in INR_CFGS:
            for key in _inr(name):
                if key.startswith("_") or key in legacy:
                    continue
                self.assertTrue(re.search(r"""["']%s["']""" % re.escape(key), src),
                                f"{name}: key {key!r} is not read anywhere")

    def test_each_config_is_its_cub_counterpart_plus_imagenet_r_settings(self):
        for name in (BASE, FP32, BIT2):
            # the CUB baseline already carries these two (aligned with the CUB C3a argmax runs)
            shared = {"benchmark_inference", "save_ca_stats"} if name == BASE else set()
            self.assertEqual(kc._diff(_inr(name), ks._cfg(name)), INR_DELTA - shared, name)
        self.assertEqual(kc._diff(_inr(ARGMAX), _inr(FP32)),
                         {"prefix", "_note", "inference_routing", "argmax_fast_path"})
        self.assertEqual(_inr(ARGMAX)["inference_routing"], "argmax")
        self.assertEqual(_inr(FP32)["inference_routing"], "weighted_fusion")

    def test_imagenet_r_protocol_and_release_hyperparameters(self):
        release = _inr("quan_adapter")
        for name in INR_CFGS:
            c = _inr(name)
            for key in ("dataset", "init_cls", "increment", "epochs", "init_lr", "batch_size", "weight_decay",
                        "optimizer", "scheduler", "min_lr", "crct_epochs", "ca_lr", "memory_size", "shuffle",
                        "backbone_type", "ca_storage_efficient_method"):
                self.assertEqual(c[key], release[key], (name, key))
            self.assertEqual((c["dataset"], c["init_cls"], c["increment"]), ("imagenetr", 20, 20))
            self.assertEqual((c["seed"], c["device"], c["num_workers"]), ([1993], ["0"], 2))
            self.assertEqual(c["method_variant"], "paper_qkd")
            self.assertTrue(c["classifier_alignment"] and c["save_final_checkpoint"])
            self.assertIs(c["use_amp"], True)
            self.assertEqual(c["benchmark_inference"], "final")
            self.assertNotIn("data_path", c)                     # comes from IMAGENETR_DATA_DIR / --data-path
            self.assertNotIn("max_tasks_to_run", c)
        self.assertEqual(_inr(BASE)["ca_feature_source"], "trained_adapter")      # same CA source as C3a
        self.assertNotIn("adapter_type", _inr(BASE))

    def test_no_config_uses_the_legacy_ca_source(self):
        import glob
        for p in glob.glob(os.path.join(REPO, "exps", "*", "*.json")):
            self.assertNotEqual(json.loads(_read(p)).get("ca_feature_source"), "legacy", p)

    def test_baseline_seed_files_differ_only_in_the_seed(self):
        ref, c3a = _inr(BASE_TA[1993]), _inr(ARGMAX)
        self.assertEqual(kc._diff(ref, _inr(BASE)), {"prefix", "_note", "save_ca_stats"})
        for seed, name in BASE_TA.items():
            c = _inr(name)
            self.assertEqual(c["seed"], [seed])
            self.assertEqual(kc._diff(c, ref), set() if seed == 1993 else {"seed"}, name)
            self.assertEqual((c["ca_feature_source"], c["save_ca_stats"], c["inference_routing"]),
                             ("trained_adapter", "none", "weighted_fusion"))
            for key in ("classifier_alignment", "ca_cov_offload", "use_amp"):
                self.assertIs(c[key], True, key)
                self.assertEqual(c[key], c3a[key], key)

    def test_router_freeze_config_differs_only_in_the_freeze(self):
        c, ref = _inr(ARGMAX_RF), _inr(ARGMAX)
        self.assertEqual(kc._diff(c, ref), {"prefix", "_note", "save_ca_stats", "router_freeze_in_adapter_training"})
        self.assertIs(c["router_freeze_in_adapter_training"], True)
        self.assertEqual((c["save_ca_stats"], c["ca_feature_source"]), ("none", "trained_adapter"))
        self.assertNotIn("router_freeze_in_adapter_training", ref)          # finished runs stay reproducible

    def test_hard_teacher_config_differs_only_in_the_teacher(self):
        from backbone import vit_quan_adapter as vq
        from models.quan_adapter import Learner
        c, ref = _inr(RF_HARD), _inr(ARGMAX_RF)
        self.assertEqual(kc._diff(c, ref), {"prefix", "_note", "teacher_routing"})
        self.assertEqual((c["teacher_routing"], c["inference_routing"]), ("argmax", "argmax"))
        self.assertNotIn("teacher_routing", ref)
        # JSON -> inc_net -> backbone, and the default of every older config
        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", _fake_vit):
            for name, want in ((RF_HARD, "argmax"), (ARGMAX_RF, "soft")):
                args = _inr(name)
                args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": 0,
                             "device": [torch.device("cpu")], "config": name})
                learner = Learner(args)
                self.assertEqual((learner.teacher_routing, learner._network.backbone.teacher_routing), (want, want))
                self.assertTrue(learner.router_freeze_in_adapter_training)

    def test_storage_and_argmax_flags(self):
        for name in INR_CFGS:
            c = _inr(name)
            self.assertEqual(c["save_ca_stats"], "separate", name)        # ~13.5 MB final_seed*.pt
            self.assertIs(c["ca_cov_offload"], True, name)
            self.assertIs(c["use_amp"], True, name)
        a = _inr(ARGMAX)
        for key, val in (("inference_routing", "argmax"), ("argmax_fast_path", True), ("ca_cov_offload", True),
                         ("use_amp", True), ("use_adaptive_bit_loading", False), ("use_dynamic_k", False),
                         ("router_alignment", True)):
            self.assertEqual(a[key], val, key)
        for name in (BASE, FP32, BIT2):
            self.assertNotIn("argmax_fast_path", _inr(name))            # default (on) applies

    def test_c3a_recipe_flags(self):
        for name in (FP32, ARGMAX, BIT2):
            c = _inr(name)
            for key, val in kc.C3A.items():
                self.assertEqual(c[key], val, (name, key))
            self.assertTrue(c["classifier_alignment"])
            self.assertEqual(c["use_adaptive_bit_loading"], name == BIT2)
        for key, val in kc.QUANT.items():
            self.assertEqual(_inr(BIT2)[key], val, key)

    def test_prefixes_unique_and_release_config_untouched(self):
        import glob
        prefixes = [json.loads(_read(p))["prefix"] for p in glob.glob(os.path.join(REPO, "exps", "*", "*.json"))]
        for name in INR_CFGS:
            self.assertEqual(prefixes.count(_inr(name)["prefix"]), 1, name)
            self.assertTrue(_inr(name)["prefix"].startswith("inr_"))
        rel = _inr("quan_adapter")
        self.assertEqual((rel["prefix"], rel["batch_size"], rel["weight_decay"]), ("quan_adapter", 16, 0.005))
        self.assertNotIn("method_variant", rel)

    def test_every_config_builds_a_learner(self):
        from backbone import vit_quan_adapter as vq
        from models.quan_adapter import Learner
        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", _fake_vit):
            for name in [*INR_CFGS, BASE_TA[1994]]:
                args = _inr(name)
                args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": 0,
                             "device": [torch.device("cpu")], "config": name})
                learner = Learner(args)
                bb = learner._network.backbone
                self.assertEqual(learner.ca_feature_source, "trained_adapter", name)
                self.assertEqual(bb.head.out_features, 200)
                self.assertTrue(learner.use_amp and bb.use_amp)
                self.assertEqual(bb.inference_routing, "argmax" if name == ARGMAX else "weighted_fusion")
                self.assertTrue(learner.ca_cov_offload and bb.argmax_fast_path)
                self.assertEqual(learner.save_ca_stats, _inr(name)["save_ca_stats"])
                if name.startswith("qkd_paper"):
                    self.assertIsNotNone(bb.qgtm)
                    self.assertIsNone(bb.svd_free_qgtm)
                else:
                    self.assertIsNone(bb.qgtm)
                    self.assertIsNotNone(bb.svd_free_qgtm)
                    self.assertTrue(bb.stiefel_qr_reorth and bb.lie_detach_alpha and bb.use_lie_fusion_eval)
                    self.assertTrue(learner.router_alignment)
                    self.assertEqual(bb.use_bit_loading, name == BIT2)

    def test_argmax_fast_path_reaches_the_backbone(self):
        """utils/inc_net.py forwards the JSON key (it used to be dropped: always on)."""
        from backbone import vit_quan_adapter as vq
        from models.quan_adapter import Learner
        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", _fake_vit):
            for flag in (False, True):
                args = _inr(ARGMAX)
                args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": 0, "argmax_fast_path": flag,
                             "device": [torch.device("cpu")], "config": ARGMAX})
                self.assertIs(Learner(args)._network.backbone.argmax_fast_path, flag)

    def test_cub_configs_unchanged(self):
        for name in (BASE, FP32, BIT2):
            c = ks._cfg(name)
            self.assertEqual((c["dataset"], c["use_amp"], c["benchmark_inference"]), ("cub", False, "final" if name == BASE else True))


# ------------------------------------------------------------------------ data path
class InrDataPathTests(unittest.TestCase):
    def _tree(self):
        root = _tmp.tmpdir(self)
        for split in ("train", "test"):
            os.makedirs(os.path.join(root, split, "n01443537"))
            with open(os.path.join(root, split, "n01443537", "x.jpg"), "wb") as f:
                f.write(b"x")
        return root

    def test_priority_config_then_env_then_legacy_default(self):
        from utils.data import iImageNetR, resolve_data_dir
        a, b = self._tree(), self._tree()
        base = {"model_name": "quan_adapter", "dataset": "imagenetr"}
        with mock.patch.dict(os.environ, {"IMAGENETR_DATA_DIR": b}):
            d = iImageNetR(dict(base, data_path=a)); d.download_data()
            self.assertTrue(d.train_data[0].startswith(a))          # config / --data-path wins
            d = iImageNetR(dict(base)); d.download_data()
            self.assertTrue(d.train_data[0].startswith(b))          # then the environment
            self.assertTrue(d.test_data[0].startswith(b))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IMAGENETR_DATA_DIR", None)
            self.assertEqual(resolve_data_dir(base, "data_path", "IMAGENETR_DATA_DIR", "/datasets/imagenet-r"),
                             "/datasets/imagenet-r")                # legacy default kept
            if not os.path.isdir("/datasets/imagenet-r/train"):
                with self.assertRaises(FileNotFoundError) as cm:
                    iImageNetR(dict(base)).download_data()
                self.assertIn("IMAGENETR_DATA_DIR", str(cm.exception))

    def test_cub_env_does_not_leak_into_imagenet_r(self):
        from utils.data import iImageNetR
        cub = self._tree()
        with mock.patch.dict(os.environ, {"CUB_DATA_DIR": cub}):
            os.environ.pop("IMAGENETR_DATA_DIR", None)
            self.assertEqual(iImageNetR.__name__, "iImageNetR")
            if not os.path.isdir("/datasets/imagenet-r/train"):
                with self.assertRaises(FileNotFoundError):
                    iImageNetR({"model_name": "quan_adapter", "dataset": "imagenetr"}).download_data()

    def test_data_manager_builds_10_tasks_of_20_classes(self):
        from utils.data_manager import DataManager
        root = _tmp.tmpdir(self)
        for split, n in (("train", 2), ("test", 1)):
            for c in range(200):
                d = os.path.join(root, split, f"n{c:08d}")
                os.makedirs(d)
                for k in range(n):
                    with open(os.path.join(d, f"{k}.jpg"), "wb") as f:
                        f.write(b"x")
        args = {"model_name": "quan_adapter", "dataset": "imagenetr", "data_path": root}
        dm = DataManager("imagenetr", True, 1993, 20, 20, args)
        self.assertEqual((dm.nb_classes, dm.nb_tasks), (200, 10))
        self.assertEqual([dm.get_task_size(t) for t in range(10)], [20] * 10)


# ----------------------------------------------------------- benchmark_inference="final"
class BenchmarkModeTests(unittest.TestCase):
    def _should(self, mode, cur, nb=10, cap=None, missing=False):
        from models.quan_adapter import Learner
        args = {"nb_tasks": nb}
        if not missing:
            args["benchmark_inference"] = mode
        if cap is not None:
            args["max_tasks_to_run"] = cap
        return Learner._benchmark_this_task(types.SimpleNamespace(args=args, _cur_task=cur))

    def test_legacy_values_unchanged(self):
        for cur in range(10):
            self.assertTrue(self._should(None, cur, missing=True))     # default: every task
            self.assertTrue(self._should(True, cur))
            self.assertFalse(self._should(False, cur))

    def test_final_only_on_the_last_task(self):
        self.assertEqual([self._should("final", t) for t in range(10)], [False] * 9 + [True])
        self.assertEqual([self._should("final", t, cap=3) for t in range(3)], [False, False, True])
        self.assertTrue(self._should("final", 0, nb=None))           # unknown length: never skip silently
        with self.assertRaises(ValueError):
            self._should("sometimes", 0)


# ------------------------------------------------------------------------------ CLI
class MainCliTests(unittest.TestCase):
    def _args(self, *cli):
        import main
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "c.json")
            _write_json({"use_amp": True, "prefix": "p"}, cfg)
            seen = {}
            with mock.patch.object(main, "train", lambda a: seen.update(a)), \
                    mock.patch.object(sys, "argv", ["main.py", "--config", cfg, *cli]):
                main.main()
            return seen

    def test_seed_and_save_ca_stats_overrides(self):
        base = self._args()
        self.assertNotIn("save_ca_stats", {k: v for k, v in base.items() if v is not None})
        self.assertEqual(self._args("--seed", "1995")["seed"], [1995])
        self.assertEqual(self._args("--save-ca-stats", "none")["save_ca_stats"], "none")
        self.assertEqual(self._args("--save-ca-stats", "separate", "--seed", "7")["seed"], [7])
        with self.assertRaises(SystemExit):
            self._args("--save-ca-stats", "deploy")
        with self.assertRaises(SystemExit):
            self._args("--seed", "x")

    def test_json_seed_and_save_ca_stats_kept_without_flags(self):
        import main
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "c.json")
            _write_json({"seed": [1993, 1994], "save_ca_stats": "separate"}, cfg)
            seen = {}
            with mock.patch.object(main, "train", lambda a: seen.update(a)), \
                    mock.patch.object(sys, "argv", ["main.py", "--config", cfg]):
                main.main()
        self.assertEqual((seen["seed"], seen["save_ca_stats"]), ([1993, 1994], "separate"))

    def test_no_amp_overrides_the_json(self):
        self.assertTrue(self._args()["use_amp"])                       # JSON value kept by default
        self.assertFalse(self._args("--no-amp")["use_amp"])
        self.assertTrue(self._args("--amp")["use_amp"])
        with self.assertRaises(SystemExit):
            self._args("--amp", "--no-amp")


# ------------------------------------------------------------------------ eval modes
class EvalModeTests(unittest.TestCase):
    def _eval(self, mode, lie_eval, routing):
        from scripts import eval_checkpoint as ec
        seen = []

        class BB:
            pass
        bb = BB()
        bb.use_lie_fusion_eval, bb.inference_routing = lie_eval, routing
        bb._paper_task_weights = lambda f, r: (None, None)

        def net(x, test=True):
            seen.append((bb.use_lie_fusion_eval, bb.inference_routing))
            logits = torch.zeros(len(x), 40)
            logits[torch.arange(len(x)), torch.arange(len(x)) % 40] = 1.0
            return {"logits": logits}
        class Net:
            backbone = bb

            def eval(self):
                pass

            def __call__(self, x, test=True):
                return net(x, test)
        learner = types.SimpleNamespace(_network=Net(), _known_classes=40, topk=5)
        loader = [(None, torch.zeros(40, 3), torch.arange(40))]
        res = ec.evaluate_mode(learner, loader, mode, 20, 20, "cpu")
        self.assertEqual((bb.use_lie_fusion_eval, bb.inference_routing), (lie_eval, routing))  # restored
        return seen[0], res

    def test_as_trained_is_the_models_own_setting(self):
        from scripts import eval_checkpoint as ec
        self.assertEqual(ec.ALL_MODES["as_trained"], (None, None, None))
        for want in ("as_trained", "argmax", "uniform", "oracle", "backbone_only"):
            self.assertIn(want, ec.ALL_MODES)
        # baseline (no Lie pool) and the argmax C3a run are evaluated exactly as trained
        self.assertEqual(self._eval("as_trained", False, "weighted_fusion")[0], (False, "weighted_fusion"))
        self.assertEqual(self._eval("as_trained", True, "argmax")[0], (True, "argmax"))
        self.assertEqual(self._eval("as_trained", True, "weighted_fusion")[0], (True, "weighted_fusion"))
        seen, res = self._eval("argmax", True, "weighted_fusion")
        self.assertEqual(seen, (True, "argmax"))
        self.assertEqual(res["top1"], 100.0)


# ------------------------------------------------------------------------- estimator
class EstimatorTests(unittest.TestCase):
    def test_reproduces_the_cub_reference_runs(self):
        from scripts import estimate_kaggle_runtime as est
        b = est.estimate_hours("bottleneck", 39.72, est.CUB_TRAIN, est.CUB_TEST, True)
        self.assertAlmostEqual(b["total_h"], 2.71 + 0.23 + 0.88 + 1.64, places=6)   # 5.46 h measured
        c = est.estimate_hours("stiefel_taylor", 39.64, est.CUB_TRAIN, est.CUB_TEST, True)
        self.assertAlmostEqual(c["total_h"], 1.64 + 0.15 + 0.23 + 0.57, places=6)   # 2.59 h measured

    def test_scaling_with_data_speed_and_benchmark_mode(self):
        from scripts import estimate_kaggle_runtime as est
        slow = est.estimate_hours("bottleneck", 39.72, 24000, 6000, "final")
        fast = est.estimate_hours("bottleneck", 2 * 39.72, 24000, 6000, "final")
        self.assertAlmostEqual(fast["total_h"] * 2, slow["total_h"], places=6)
        self.assertAlmostEqual(slow["adapter_h"], 2.71 * 24000 / 5994, places=6)
        self.assertAlmostEqual(slow["bench_h"], 1.64 * 10 / 55, places=6)
        self.assertTrue(slow["over_budget"])                     # FP32-speed baseline would not fit
        none = est.estimate_hours("bottleneck", 39.72, 24000, 6000, False)
        self.assertEqual(none["bench_h"], 0.0)
        self.assertEqual(est.profile_for(_inr(BASE)), "bottleneck")
        for n in (FP32, ARGMAX, BIT2):
            self.assertEqual(est.profile_for(_inr(n)), "stiefel_taylor")
        with self.assertRaises(ValueError):
            est.estimate_hours("bottleneck", 0, 1, 1)

    def test_parse_probe_log_and_count_images(self):
        from scripts import estimate_kaggle_runtime as est
        root = _tmp.tmpdir(self)
        log = os.path.join(root, "train.log")
        with open(log, "w") as f:
            f.write("x => [ADAPTER TRAINING] Avg Epoch Time: 31.20s, Avg Throughput: 76.92 imgs/s\n"
                    "x =>   Peak Memory (Training): 3.661 GB\n")
        self.assertEqual(est.parse_probe_log(log), {"epoch_s": 31.2, "throughput": 76.92, "peak_train_gb": 3.661})
        with open(log, "w") as f:
            f.write("nothing\n")
        with self.assertRaises(RuntimeError):
            est.parse_probe_log(log)
        for split, n in (("train", 4), ("test", 1)):
            for c in ("a", "b"):
                os.makedirs(os.path.join(root, "d", split, c))
                for k in range(n):
                    open(os.path.join(root, "d", split, c, f"{k}.jpg"), "w").close()
        self.assertEqual(est.count_images(os.path.join(root, "d")), (8, 2))
        self.assertEqual(est.count_images(None), (24000, 6000))


# --------------------------------------------------------------------- T4x2 script
# Absolute path on purpose: on Windows a bare "bash" makes CreateProcess pick System32\bash.exe
# (WSL) before PATH, and WSL drops the environment this test relies on.  Git Bash / Linux bash work.
BASH = shutil.which("bash")


def _bash_can_read_repo():
    if not BASH:
        return False
    try:
        r = subprocess.run([BASH, "-c", 'bash -n "$0" && [ "$X_PROBE" = ok ]', REL_SCRIPT], cwd=REPO,
                           capture_output=True, timeout=30, env=dict(os.environ, X_PROBE="ok"))
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


STUB = r"""#!/usr/bin/env bash
# stand-in for python: records the call, fakes main.py / eval / benchmark outputs
echo "CVD=${CUDA_VISIBLE_DEVICES:-} $*" >> "$STUB_LOG"
[ "$1" = "-u" ] && shift
case "$1" in
  scripts/prefetch_pretrained.py) exit 0 ;;
  main.py)
    shift; out=""; cfg=""; seed=1993
    while [ $# -gt 0 ]; do
      case "$1" in --output-dir) out="$2"; shift ;; --config) cfg="$2"; shift ;; --seed) seed="$2"; shift ;; esac
      shift
    done
    mkdir -p "$out"; echo "training $cfg" > "$out/train.log"
    case "$cfg" in *fail*) exit 1 ;; esac
    echo ckpt > "$out/final_seed$seed.pt"; exit 0 ;;
  scripts/eval_checkpoint.py)
    shift; o=""; m=""
    while [ $# -gt 0 ]; do
      case "$1" in --out) o="$2"; shift ;; --modes) m="$2"; shift ;; esac; shift
    done
    echo "{\"modes\": \"$m\"}" > "$o"; exit 0 ;;
  scripts/benchmark_checkpoints.py) shift; echo "BENCH $*"; exit 0 ;;
esac
exit 9
"""


@unittest.skipUnless(_bash_can_read_repo(), "needs a bash that can read the checkout")
class InrScriptTests(unittest.TestCase):
    def _env(self, tmp, data=True, **extra):
        data_dir = os.path.join(tmp, "inr")
        if data:
            for split in ("train", "test"):
                os.makedirs(os.path.join(data_dir, split, "n0"), exist_ok=True)
        stub = os.path.join(tmp, "stub_python")
        with open(stub, "w", newline="\n") as f:
            f.write(STUB)
        os.chmod(stub, 0o755)
        env = dict(os.environ, OUT_ROOT=_fwd(os.path.join(tmp, "out")), TORCH_HOME=_fwd(os.path.join(tmp, "t")),
                   HF_HOME=_fwd(os.path.join(tmp, "h")), IMAGENETR_DATA_DIR=_fwd(data_dir),
                   PYTHON=_fwd(stub), STUB_LOG=_fwd(os.path.join(tmp, "calls.log")), POLL="1")
        env.update(extra)
        return env

    def _run(self, *args, **kw):
        tmp = _tmp.tmpdir(self)
        env = self._env(tmp, **kw)
        r = subprocess.run([BASH, REL_SCRIPT, *args], env=env, cwd=REPO, capture_output=True, text=True,
                           timeout=120)
        calls = _read(os.path.join(tmp, "calls.log")) if os.path.isfile(os.path.join(tmp, "calls.log")) else ""
        return r, os.path.join(tmp, "out"), calls, tmp

    def test_syntax_and_lf_endings(self):
        r = subprocess.run([BASH, "-n", REL_SCRIPT], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(SCRIPT, "rb") as f:
            self.assertNotIn(b"\r", f.read())
        attrs = subprocess.run(["git", "check-attr", "eol", "--", REL_SCRIPT], cwd=REPO,
                               capture_output=True, text=True)
        if attrs.returncode == 0:
            self.assertIn("eol: lf", attrs.stdout)

    def test_pairs_resolve_to_existing_configs(self):
        with open(SCRIPT, encoding="utf-8") as f:
            text = f.read()
        self.assertIn('PAIR="${PAIR:-1}"', text)
        for cfg in INR_CFGS:
            self.assertIn(f"$D/{cfg}.json", text)
        for k in ("OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2", "NUMEXPR_NUM_THREADS=2",
                  "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "/kaggle/tmp/cache/torch",
                  "/kaggle/tmp/cache/hf", "/kaggle/working/data/imagenetr"):
            self.assertIn(k, text)
        for args, env in (((), {}), (("--pair", "2"), {}), (("--pair=3",), {}), (("--pair", "argmax"), {}),
                          ((), {"PAIR": "2"}), (("--no-amp",), {}), (("--pair", "multiseed_a"), {}),
                          (("--pair", "multiseed_b"), {}), (("--pair", "base_s1995"), {}),
                          (("--pair", "base_12"), {}), (("--pair=base_3",), {})):
            r, _, calls, _ = self._run(*args, data=False, **env)
            self.assertEqual(r.returncode, 2, (args, env, r.stderr))
            self.assertIn("ImageNet-R not prepared", r.stderr, (args, env))
            self.assertEqual(calls, "")                               # nothing launched
        r, _, _, _ = self._run("--pair", "nope", data=False)
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown pair", r.stderr)
        for bad, msg in ((("--save-ca-stats", "deploy"), "--save-ca-stats must be"),
                         (("--seed0", "x1"), "seed must be an integer")):
            r, _, calls, _ = self._run(*bad)
            self.assertEqual(r.returncode, 2, bad)
            self.assertIn(msg, r.stderr)
            self.assertEqual(calls, "")

    def _calls(self, calls, what):
        return [l for l in calls.splitlines() if what in l]

    def test_full_flow_pair1_amp(self):
        r, out, calls, _ = self._run()
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        runs = ["inr_qkd_paper_ca_kaggle_s1993", "inr_stiefel_c3a_fp32_kaggle_s1993"]
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))), runs)
        self.assertEqual(len(self._calls(calls, "prefetch_pretrained.py")), 1)
        mains = self._calls(calls, " main.py ")
        self.assertEqual(len(mains), 2)
        self.assertTrue(any(l.startswith("CVD=0 ") and f"exps/inr/{BASE}.json" in l for l in mains), mains)
        self.assertTrue(any(l.startswith("CVD=1 ") and f"exps/inr/{FP32}.json" in l for l in mains), mains)
        self.assertTrue(all(l.rstrip().endswith("--amp") for l in mains), mains)       # AMP on both GPUs
        evals = self._calls(calls, "eval_checkpoint.py")
        self.assertEqual(len(evals), 2)
        self.assertTrue(all(l.startswith("CVD=0 ") and "--device cuda:0" in l and "--no-amp" not in l
                            for l in evals))
        for run in runs:
            ev = json.loads(_read(os.path.join(out, run, "eval_5modes.json")))
            self.assertEqual(ev["modes"].split(","), ["as_trained", "argmax", "uniform", "oracle", "backbone_only"])
            self.assertTrue(os.path.isfile(os.path.join(out, run, "eval_5modes.log")))
            self.assertEqual(_read(os.path.join(out, run, "benchmark.txt")),
                             _read(os.path.join(out, "benchmark.txt")))
        self.assertTrue(all("--seed 1993" in l for l in mains), mains)          # the JSON seed, explicit
        self.assertFalse(any("--save-ca-stats" in l for l in mains))           # config value applies
        bench = self._calls(calls, "benchmark_checkpoints.py")
        self.assertEqual(len(bench), 2)                                        # one call per run
        for run, b in zip(runs, bench):
            self.assertTrue(b.startswith("CVD=0 ") and "--amp" in b and run in b, b)
            self.assertNotIn("--inference-routing", b)                         # weighted_fusion configs
        bt = _read(os.path.join(out, "benchmark.txt"))
        self.assertIn("# inr_qkd_paper_ca_kaggle_s1993: exps/inr/qkd_paper_ca_kaggle.json | routing=config routing", bt)
        meta = json.loads(_read(os.path.join(out, "run_meta.json")))
        self.assertEqual((meta["pair"], meta["seed0"], meta["seed1"], meta["use_amp"]), ("1", 1993, 1993, True))
        self.assertEqual([j["run"] for j in meta["jobs"]], runs)
        self.assertIsNone(meta["split_meta"])                                  # no split_meta.json in the fake data
        self.assertIn("git_commit", meta)
        for run in runs:
            self.assertEqual(json.loads(_read(os.path.join(out, run, "run_meta.json"))), meta)
        self.assertLess(calls.index("main.py"), calls.index("eval_checkpoint.py"))
        self.assertLess(calls.index("eval_checkpoint.py"), calls.index("benchmark_checkpoints.py"))

    def test_no_amp_pair2_and_argmax_pair(self):
        r, out, calls, _ = self._run("--pair", "2", "--no-amp")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertEqual(sorted(os.listdir(out)), ["benchmark.txt", "inr_stiefel_c3a_2bit_kaggle_s1993",
                                                   "inr_stiefel_c3a_fp32_kaggle_s1993", "run_meta.json"])
        self.assertTrue(all(l.rstrip().endswith("--no-amp") for l in self._calls(calls, " main.py ")))
        self.assertTrue(all("--no-amp" in l for l in self._calls(calls, "eval_checkpoint.py")))
        self.assertNotIn("--amp", self._calls(calls, "benchmark_checkpoints.py")[0])
        r, out, calls, _ = self._run("--pair", "argmax")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertIn("inr_stiefel_c3a_fp32_argmax_kaggle_s1993", os.listdir(out))
        bench = self._calls(calls, "benchmark_checkpoints.py")
        self.assertNotIn("--inference-routing", bench[0])                      # baseline: own routing
        self.assertIn("--inference-routing argmax", bench[1])                  # argmax run
        self.assertIn("routing=argmax (argmax_fast_path on)", _read(os.path.join(out, "benchmark.txt")))

    def test_multiseed_presets_and_seed_overrides(self):
        r, out, calls, tmp = self._run("--pair", "multiseed_a", "--save-ca-stats", "none")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        a = ["inr_qkd_paper_ca_kaggle_s1994", "inr_stiefel_c3a_fp32_argmax_kaggle_s1993"]
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))), a)
        mains = self._calls(calls, " main.py ")
        self.assertTrue(any(l.startswith("CVD=0 ") and f"{BASE}.json" in l and "--seed 1994" in l for l in mains))
        self.assertTrue(any(l.startswith("CVD=1 ") and f"{ARGMAX}.json" in l and "--seed 1993" in l for l in mains))
        self.assertTrue(all("--save-ca-stats none" in l for l in mains), mains)
        self.assertTrue(os.path.isfile(os.path.join(out, a[0], "final_seed1994.pt")))
        meta = json.loads(_read(os.path.join(out, a[1], "run_meta.json")))
        self.assertEqual((meta["pair"], meta["seed0"], meta["seed1"], meta["save_ca_stats"]),
                         ("multiseed_a", 1994, 1993, "none"))
        self.assertIn("--save-ca-stats none", meta["command"])
        # same config on both GPUs, different seeds -> two folders, no overwrite
        r, out, calls, _ = self._run("--pair", "multiseed_b")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        b = ["inr_stiefel_c3a_fp32_argmax_kaggle_s1994", "inr_stiefel_c3a_fp32_argmax_kaggle_s1995"]
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))), b)
        self.assertEqual(len(self._calls(calls, "eval_checkpoint.py")), 2)
        self.assertTrue(all("--inference-routing argmax" in l for l in self._calls(calls, "benchmark_checkpoints.py")))
        # explicit seeds win over the preset; same config + same seed -> _gpu0/_gpu1
        r, out, calls, _ = self._run("--pair", "multiseed_b", "--seed0", "7", "--seed1=7")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))),
                         ["inr_stiefel_c3a_fp32_argmax_kaggle_s7_gpu0", "inr_stiefel_c3a_fp32_argmax_kaggle_s7_gpu1"])
        r, out, calls, _ = self._run("--seed1", "2000", SEED0="1999")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))),
                         ["inr_qkd_paper_ca_kaggle_s1999", "inr_stiefel_c3a_fp32_kaggle_s2000"])

    def test_trained_ca_baseline_pairs(self):
        r, out, calls, _ = self._run("--pair", "base_12")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        runs = ["inr_qkd_paper_ca_ta_s1993", "inr_qkd_paper_ca_ta_s1994"]
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))), runs)
        mains = self._calls(calls, " main.py ")
        self.assertEqual(len(mains), 2)
        for gpu, seed in enumerate((1993, 1994)):
            self.assertTrue(any(l.startswith(f"CVD={gpu} ") and f"exps/inr/{BASE_TA[seed]}.json" in l
                                and f"--seed {seed}" in l and l.rstrip().endswith("--amp") for l in mains), mains)
        for what in ("eval_checkpoint.py", "benchmark_checkpoints.py"):
            post = self._calls(calls, what)
            self.assertEqual(len(post), 2)
            self.assertTrue(all(l.startswith("CVD=0 ") and "--inference-routing" not in l for l in post), post)
        for run in runs:
            ev = json.loads(_read(os.path.join(out, run, "eval_5modes.json")))
            self.assertEqual(ev["modes"].split(","), ["as_trained", "argmax", "uniform", "oracle", "backbone_only"])
            self.assertEqual(_read(os.path.join(out, run, "benchmark.txt")),
                             _read(os.path.join(out, "benchmark.txt")))
            self.assertIn(f"MISSING  {run}: metrics_seed*.json\n", r.stdout)    # the stub writes no metrics file
        # single run: one process, GPU 0 only
        r, out, calls, _ = self._run("--pair", "base_3")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertEqual([d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))],
                         ["inr_qkd_paper_ca_ta_s1995"])
        mains = self._calls(calls, " main.py ")
        self.assertEqual(len(mains), 1)
        self.assertTrue(mains[0].startswith("CVD=0 ") and "--seed 1995" in mains[0], mains)
        self.assertNotIn("CVD=1", calls)
        # --seed0 names the folder, not the seed in the file name
        r, out, _, _ = self._run("--pair", "base_3", "--seed0", "7")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertIn("inr_qkd_paper_ca_ta_s7", os.listdir(out))

    def test_router_freeze_pairs(self):
        for pair, cfg, seeds in (("c3a_rf_12", ARGMAX_RF, (1993, 1994)), ("c3a_rf_3", ARGMAX_RF, (1995,)),
                                 ("c3a_rf_hard_s1994", RF_HARD, (1994,))):
            r, out, calls, _ = self._run("--pair", pair)
            self.assertEqual(r.returncode, 0, r.stderr[-1500:])
            self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))),
                             [f"inr_{cfg}_s{s}" for s in seeds])
            mains = self._calls(calls, " main.py ")
            self.assertEqual(len(mains), len(seeds))
            for gpu, seed in enumerate(seeds):
                self.assertTrue(any(l.startswith(f"CVD={gpu} ") and f"exps/inr/{cfg}.json" in l
                                    and f"--seed {seed}" in l for l in mains), mains)
            self.assertTrue(all("--inference-routing argmax" in l
                                for l in self._calls(calls, "benchmark_checkpoints.py")))

    def test_single_gpu_base_s1995_and_split_meta(self):
        tmp = _tmp.tmpdir(self)
        env = self._env(tmp)
        split = {"source": "raw", "split_ratio": 0.8, "split_seed": 1993, "num_classes": 200,
                 "train_images": 24002, "test_images": 5998}
        _write_json(split, os.path.join(env["IMAGENETR_DATA_DIR"], "split_meta.json"))
        r = subprocess.run([BASH, REL_SCRIPT, "--pair", "base_s1995"], env=env, cwd=REPO, capture_output=True,
                           text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        out = os.path.join(tmp, "out")
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))),
                         ["inr_qkd_paper_ca_kaggle_s1995"])
        calls = _read(os.path.join(tmp, "calls.log"))
        mains = self._calls(calls, " main.py ")
        self.assertEqual(len(mains), 1)
        self.assertTrue(mains[0].startswith("CVD=0 ") and "--seed 1995" in mains[0])
        meta = json.loads(_read(os.path.join(out, "inr_qkd_paper_ca_kaggle_s1995", "run_meta.json")))
        self.assertEqual((meta["seed0"], meta["seed1"], len(meta["jobs"])), (1995, None, 1))
        self.assertEqual(meta["split_meta"], split)
        self.assertTrue(os.path.isfile(os.path.join(out, "inr_qkd_paper_ca_kaggle_s1995", "eval_5modes.json")))
        self.assertTrue(os.path.isfile(os.path.join(out, "inr_qkd_paper_ca_kaggle_s1995", "benchmark.txt")))

    def test_failed_job_is_reported_and_skipped_in_post_processing(self):
        tmp = _tmp.tmpdir(self)
        bad = os.path.join(tmp, "will_fail.json")
        shutil.copy(os.path.join(REPO, "exps", "inr", FP32 + ".json"), bad)
        env = self._env(tmp)
        r = subprocess.run([BASH, REL_SCRIPT, f"exps/inr/{BASE}.json", _fwd(bad)], env=env, cwd=REPO,
                           capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("GPU1 FAILED", r.stderr)
        out = os.path.join(tmp, "out")
        self.assertTrue(os.path.isfile(os.path.join(out, "inr_" + BASE + "_s1993", "eval_5modes.json")))
        self.assertFalse(os.path.exists(os.path.join(out, "inr_will_fail_s1993", "eval_5modes.json")))
        calls = _read(os.path.join(tmp, "calls.log"))
        bench = self._calls(calls, "benchmark_checkpoints.py")
        self.assertEqual(len(bench), 1)
        self.assertNotIn("inr_will_fail", bench[0])


# ------------------------------------------------------------------------- notebook
needs_notebook = unittest.skipUnless(os.path.isfile(NB_PATH), "notebook not next to the repo")


class InrNotebookTests(unittest.TestCase):
    @needs_notebook
    def test_notebook_outside_repo_six_valid_cells(self):
        self.assertFalse(NB_PATH.startswith(REPO + os.sep))
        nb = json.loads(_read(NB_PATH))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 6)
        srcs = []
        for i, cell in enumerate(nb["cells"], 1):
            self.assertEqual(cell["cell_type"], "code")
            src = "".join(cell["source"])
            srcs.append(src)
            ast.parse("\n".join("pass" if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines()),
                      filename=f"cell{i}")
        self.assertIn("scripts/prepare_inr_kaggle.py", srcs[2])
        self.assertIn("DOWNLOAD = True", srcs[2])
        self.assertIn("IMAGENETR_DATA_DIR", srcs[2])
        self.assertIn("split_meta.json", srcs[2])
        self.assertIn('"discover"', srcs[3])
        self.assertIn("scripts/estimate_kaggle_runtime.py", srcs[3])
        # Cell 5: PAIR = a preset of the runner; PAIR = "" falls back to the RUN_SESSIONS of Cell 2
        ns = {}
        for src, names in ((srcs[1], {"RUN_SESSIONS"}), (srcs[4], {"BASE", "C3A", "SESSIONS", "PAIR", "PAIR_HOURS"})):
            keep = [n for n in ast.parse(src).body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
            exec(compile(ast.Module(body=keep, type_ignores=[]), "notebook", "exec"), ns)
        self.assertEqual(set(ns["PAIR_HOURS"]), {"c3a_rf_hard_s1994", "c3a_rf_12", "c3a_rf_3", "base_12", "base_3"})
        self.assertIn(ns["PAIR"], {"", *ns["PAIR_HOURS"]})
        self.assertIn('"--pair", PAIR', srcs[4])
        self.assertIn("inr_qkd_paper_ca_ta", srcs[5])
        self.assertIn(f"inr_{ARGMAX_RF}", srcs[5])
        self.assertIn(f"inr_{RF_HARD}", srcs[5])
        self.assertLessEqual(set(ns["RUN_SESSIONS"]), set(ns["SESSIONS"]))
        jobs = [j for cfg0, seed0, cfg1, seed1, _ in ns["SESSIONS"].values() for j in ((cfg0, seed0), (cfg1, seed1))]
        base, c3a = "exps/inr/qkd_paper_ca_kaggle.json", "exps/inr/stiefel_c3a_fp32_argmax_kaggle.json"
        self.assertEqual(sorted(jobs), [(base, 1993), (base, 1995), (c3a, 1994), (c3a, 1995)])
        for cfg, _ in jobs:
            self.assertTrue(os.path.isfile(os.path.join(REPO, cfg)), cfg)
        for flag in ("--seed0", "--seed1"):
            self.assertIn(flag, srcs[4])
        self.assertIn("USE_AMP = True", srcs[4])
        self.assertIn('SAVE_CA_STATS = "none"', srcs[4])
        self.assertIn("--save-ca-stats", srcs[4])
        self.assertIn("scripts/kaggle_run_inr_t4x2.sh", srcs[4])
        for ref in ("81.79", "77.67", "54.33", "eval_5modes.json", "benchmark.txt", "run_meta.json",
                    "split_meta", "argmax_fast_path"):
            self.assertIn(ref, srcs[5])

    def test_no_notebook_inside_repo(self):
        found = [os.path.join(dp, f) for dp, dn, fn in os.walk(REPO)
                 if ".git" not in dp.split(os.sep) for f in fn if f.endswith(".ipynb")]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
