"""20-task ImageNet-A (B0-Inc10) Kaggle T4x2 kit: configs, data-path override, small classes,
20-task model / checkpoint, eval --amp, scripts/kaggle_run_ina_t4x2.sh and the notebook. CPU-only."""
import ast
import json
import os
import re
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np
import torch

try:
    import test_kaggle_setup as ks
    import test_kaggle_c3a_configs as kc
    import test_kaggle_inr_configs as ki
    import _tmp
except ImportError:  # python -m unittest tests.test_kaggle_ina_configs
    from tests import test_kaggle_setup as ks
    from tests import test_kaggle_c3a_configs as kc
    from tests import test_kaggle_inr_configs as ki
    from tests import _tmp

REPO = ks.REPO
BASE = "qkd_paper_ca_kaggle"
BASE_TRAINED_CA = "qkd_paper_ca_trained_kaggle"      # control run: BASE with the CA source of C3a
C3A = {s: f"stiefel_c3a_fp32_argmax_s{s}_kaggle" for s in (1993, 1994, 1995)}
INA_CFGS = [BASE, *C3A.values()]
RF_HARD = "stiefel_c3a_fp32_argmax_rf_hard_kaggle"   # C3a argmax + frozen router + hard top-1 KD teacher, any seed
# the only keys an ImageNet-A config may change w.r.t. its verified ImageNet-R counterpart
INA_DELTA = {"prefix", "_note", "dataset", "init_cls", "increment", "batch_size", "use_amp"}
REL_SCRIPT = "scripts/kaggle_run_ina_t4x2.sh"
SCRIPT = os.path.join(REPO, *REL_SCRIPT.split("/"))
NB_PATH = os.path.abspath(os.path.join(REPO, "..", "kaggle_train_ina_t4x2.ipynb"))
_fake_vit = ki._fake_vit


def _ina(name):
    with open(os.path.join(REPO, "exps", "ina", name + ".json")) as f:
        return json.load(f)


def _inr(name):
    with open(os.path.join(REPO, "exps", "inr", name + ".json")) as f:
        return json.load(f)


def _learner(name, nb_tasks=20, **extra):
    from backbone import vit_quan_adapter as vq
    from models.quan_adapter import Learner
    args = _ina(name)
    args.update({"exp": "t", "nb_classes": 200, "nb_tasks": nb_tasks, "seed": 0, "num_workers": 0,
                 "device": [torch.device("cpu")], "config": f"exps/ina/{name}.json", **extra})
    with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", _fake_vit):
        return Learner(args)


def _finish_tasks(bb, n):
    """Freeze ``n`` non-trivial adapters into the history (what incremental_train does)."""
    for _ in range(n):
        for p in bb.cur_adapter.parameters():
            with torch.no_grad():
                p.add_(torch.randn_like(p) * (0.5 if p.ndim == 1 else 0.005))
        bb.add_adapter_to_list()


# --------------------------------------------------------------------------- configs
class InaConfigTests(unittest.TestCase):
    def test_all_configs_parse_and_keys_are_consumed(self):
        src = ks._source_text()
        legacy = set(ks._cfg("qkd_paper"))
        for name in INA_CFGS:
            for key in _ina(name):
                if key.startswith("_") or key in legacy:
                    continue
                self.assertTrue(re.search(r"""["']%s["']""" % re.escape(key), src),
                                f"{name}: key {key!r} is not read anywhere")

    def test_each_config_is_its_imagenet_r_counterpart_plus_imagenet_a_settings(self):
        self.assertEqual(kc._diff(_ina(BASE), _inr(BASE)), INA_DELTA)
        for seed, name in C3A.items():
            want = INA_DELTA if seed == 1993 else INA_DELTA | {"seed"}
            self.assertEqual(kc._diff(_ina(name), _inr("stiefel_c3a_fp32_argmax_kaggle")), want, name)

    def test_seed_files_differ_only_in_seed_and_prefix(self):
        ref = _ina(C3A[1993])
        for seed, name in C3A.items():
            c = _ina(name)
            self.assertEqual(c["seed"], [seed])
            self.assertEqual(c["prefix"], f"ina_stiefel_c3a_fp32_argmax_s{seed}_kaggle")
            self.assertEqual(kc._diff(c, ref), set() if seed == 1993 else {"seed", "prefix"}, name)

    def test_imagenet_a_protocol_and_release_hyperparameters(self):
        release = _ina("quan_adapter")
        for name in INA_CFGS:
            c = _ina(name)
            for key in ("dataset", "epochs", "init_lr", "batch_size", "weight_decay", "optimizer", "scheduler",
                        "min_lr", "crct_epochs", "ca_lr", "memory_size", "shuffle", "backbone_type",
                        "ca_storage_efficient_method"):
                self.assertEqual(c[key], release[key], (name, key))
            # QKD paper Table 1: IN-A B0-Inc10 (the release JSON says 20/20)
            self.assertEqual((c["dataset"], c["init_cls"], c["increment"]), ("imageneta", 10, 10))
            self.assertEqual((c["epochs"], c["batch_size"], c["init_lr"], c["weight_decay"]), (20, 32, 0.05, 0.005))
            self.assertEqual((c["device"], c["num_workers"]), (["0"], 2))
            self.assertEqual(c["method_variant"], "paper_qkd")
            self.assertTrue(c["classifier_alignment"] and c["save_final_checkpoint"])
            self.assertIs(c["use_amp"], False)
            self.assertEqual((c["save_ca_stats"], c["ca_cov_offload"]), ("separate", True))
            self.assertEqual(c["benchmark_inference"], "final")
            self.assertNotIn("data_path", c)                     # comes from IMAGENETA_DATA_DIR / --data-path
            self.assertNotIn("max_tasks_to_run", c)
        self.assertEqual(_ina(BASE)["seed"], [1993])
        self.assertEqual(_ina(BASE)["inference_routing"], "weighted_fusion")
        self.assertEqual(_ina(BASE)["ca_feature_source"], "trained_adapter")   # same CA source as C3a
        self.assertNotIn("adapter_type", _ina(BASE))

    def test_trained_ca_control_equals_the_baseline_now_that_both_use_the_trained_adapter(self):
        base, ctrl = _ina(BASE), _ina(BASE_TRAINED_CA)
        self.assertEqual({k for k in base.keys() | ctrl.keys() if base.get(k) != ctrl.get(k)},
                         {"prefix", "_note"})
        self.assertEqual(ctrl["ca_feature_source"], "trained_adapter")
        self.assertEqual(ctrl["seed"], [1993])

    def test_c3a_mandatory_flags(self):
        want = {"stiefel_qr_reorth": True, "use_dynamic_k": False, "use_adaptive_bit_loading": False,
                "use_lie_algebra_fusion": True, "use_lie_fusion_eval": True, "lie_detach_alpha": True,
                "router_center_features": True, "router_fix_spectral": True, "router_use_proto_affinity": True,
                "router_learnable_temp": True, "router_alignment": True, "inference_routing": "argmax",
                "classifier_alignment": True, "use_amp": False, "argmax_fast_path": True,
                "router_align_epochs": 10}
        for name in C3A.values():
            c = _ina(name)
            for key, val in {**kc.C3A, **want}.items():
                self.assertEqual(c[key], val, (name, key))
            for key in ("quant_bits", "quant_mode", "routing_top_k", "top_k"):    # no 2-/1-bit, no top-2
                self.assertNotIn(key, c, (name, key))

    def test_prefixes_unique_and_release_config_untouched(self):
        import glob
        prefixes = [json.loads(ki._read(p))["prefix"] for p in glob.glob(os.path.join(REPO, "exps", "*", "*.json"))]
        for name in [*INA_CFGS, BASE_TRAINED_CA]:
            self.assertEqual(prefixes.count(_ina(name)["prefix"]), 1, name)
            self.assertTrue(_ina(name)["prefix"].startswith("ina_"))
        rel = _ina("quan_adapter")
        self.assertEqual((rel["prefix"], rel["init_cls"], rel["increment"], rel["device"]),
                         ("quan_adapter", 20, 20, ["1"]))
        self.assertNotIn("method_variant", rel)
        self.assertEqual(sorted(os.listdir(os.path.join(REPO, "exps", "ina"))),
                         sorted(n + ".json" for n in ["quan_adapter", BASE_TRAINED_CA, RF_HARD, *INA_CFGS]))

    def test_rf_hard_config_is_c3a_argmax_plus_frozen_router_and_hard_teacher(self):
        c, base = _ina(RF_HARD), _ina(BASE)
        self.assertEqual(kc._diff(c, _ina(C3A[1993])),
                         {"prefix", "_note", "save_ca_stats", "router_freeze_in_adapter_training", "teacher_routing"})
        self.assertEqual(kc._diff(c, _inr(RF_HARD)), INA_DELTA)        # the ImageNet-R method, ImageNet-A protocol
        want = {"router_freeze_in_adapter_training": True, "teacher_routing": "argmax", "inference_routing": "argmax",
                "argmax_fast_path": True, "classifier_alignment": True, "ca_feature_source": "trained_adapter",
                "ca_cov_offload": True, "save_ca_stats": "none", "save_final_checkpoint": True,
                "benchmark_inference": "final", "use_amp": False, "router_align_epochs": 10, "seed": [1993]}
        self.assertEqual({k: c[k] for k in want}, want)
        # same protocol and CA statistics as the baseline it is paired with
        for key in ("dataset", "init_cls", "increment", "epochs", "batch_size", "init_lr", "weight_decay", "optimizer",
                    "scheduler", "crct_epochs", "ca_lr", "shuffle", "backbone_type", "ca_feature_source",
                    "ca_cov_offload", "ca_storage_efficient_method", "classifier_alignment", "use_amp"):
            self.assertEqual(c[key], base[key], key)
        prefixes = [_ina(n)["prefix"] for n in [*INA_CFGS, BASE_TRAINED_CA, RF_HARD]] + [_inr(RF_HARD)["prefix"]]
        self.assertEqual(len(set(prefixes)), len(prefixes))

    def test_rf_hard_config_builds_a_20_task_learner(self):
        learner = _learner(RF_HARD)
        bb = learner._network.backbone
        self.assertTrue(learner.router_freeze_in_adapter_training and learner.router_alignment)
        self.assertEqual((learner.teacher_routing, bb.teacher_routing, bb.inference_routing), ("argmax",) * 3)
        self.assertTrue(bb.argmax_fast_path and learner.ca_cov_offload)
        self.assertEqual((learner.save_ca_stats, learner.ca_feature_source), ("none", "trained_adapter"))
        self.assertFalse(learner.use_amp or bb.use_amp)
        self.assertEqual(bb.head.out_features, 200)
        self.assertEqual(sum(p.numel() for p in bb.svd_free_qgtm.parameters()), 71)

    def test_every_config_builds_a_20_task_learner(self):
        for name in INA_CFGS:
            learner = _learner(name)
            bb = learner._network.backbone
            self.assertEqual(bb.head.out_features, 200)
            self.assertFalse(learner.use_amp or bb.use_amp)
            self.assertTrue(learner.ca_cov_offload)
            self.assertEqual(learner.save_ca_stats, "separate")
            if name == BASE:
                self.assertEqual(bb.inference_routing, "weighted_fusion")
                self.assertIsNotNone(bb.qgtm)
                self.assertIsNone(bb.svd_free_qgtm)
            else:
                self.assertEqual(bb.inference_routing, "argmax")
                self.assertIsNone(bb.qgtm)
                self.assertIsNotNone(bb.svd_free_qgtm)
                self.assertTrue(bb.stiefel_qr_reorth and bb.lie_detach_alpha and bb.use_lie_fusion_eval)
                self.assertTrue(bb.argmax_fast_path and learner.router_alignment)
                self.assertFalse(bb.use_bit_loading)
                self.assertEqual(sum(p.numel() for p in bb.svd_free_qgtm.parameters()), 71)   # 20 tasks, same router


# ------------------------------------------------------------------------ data path
class InaDataPathTests(unittest.TestCase):
    def _tree(self, n_cls=1, n_train=1, n_test=1):
        root = _tmp.tmpdir(self)
        for split, n in (("train", n_train), ("test", n_test)):
            for c in range(n_cls):
                d = os.path.join(root, split, f"n{c:08d}")
                os.makedirs(d)
                for k in range(n):
                    open(os.path.join(d, f"{k}.jpg"), "wb").close()
        return root

    def test_priority_config_then_env_then_legacy_default(self):
        from utils.data import iImageNetA, resolve_data_dir
        a, b = self._tree(), self._tree()
        base = {"model_name": "quan_adapter", "dataset": "imageneta"}
        with mock.patch.dict(os.environ, {"IMAGENETA_DATA_DIR": b}):
            d = iImageNetA(dict(base, data_path=a)); d.download_data()
            self.assertTrue(d.train_data[0].startswith(a))          # config / --data-path wins
            d = iImageNetA(dict(base)); d.download_data()
            self.assertTrue(d.train_data[0].startswith(b))          # then the environment
            self.assertTrue(d.test_data[0].startswith(b))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IMAGENETA_DATA_DIR", None)
            self.assertEqual(resolve_data_dir(base, "data_path", "IMAGENETA_DATA_DIR", "/datasets/imagenet-a"),
                             "/datasets/imagenet-a")                # legacy default kept
            if not os.path.isdir("/datasets/imagenet-a/train"):
                with self.assertRaises(FileNotFoundError) as cm:
                    iImageNetA(dict(base)).download_data()
                self.assertIn("IMAGENETA_DATA_DIR", str(cm.exception))

    def test_other_datasets_env_does_not_leak_into_imagenet_a(self):
        from utils.data import iImageNetA, iImageNetR
        other = self._tree()
        with mock.patch.dict(os.environ, {"CUB_DATA_DIR": other, "IMAGENETR_DATA_DIR": other}):
            os.environ.pop("IMAGENETA_DATA_DIR", None)
            if not os.path.isdir("/datasets/imagenet-a/train"):
                with self.assertRaises(FileNotFoundError):
                    iImageNetA({"model_name": "quan_adapter", "dataset": "imageneta"}).download_data()
        ina = self._tree()
        with mock.patch.dict(os.environ, {"IMAGENETA_DATA_DIR": ina, "IMAGENETR_DATA_DIR": other}):
            d = iImageNetR({"model_name": "quan_adapter", "dataset": "imagenetr"}); d.download_data()
            self.assertTrue(d.train_data[0].startswith(other))      # ImageNet-R unaffected

    def test_data_manager_builds_20_tasks_of_10_classes(self):
        from utils.data_manager import DataManager
        root = self._tree(n_cls=200, n_train=2, n_test=1)
        dm = DataManager("imageneta", True, 1993, 10, 10, {"model_name": "quan_adapter", "dataset": "imageneta",
                                                            "data_path": root})
        self.assertEqual((dm.nb_classes, dm.nb_tasks), (200, 20))
        self.assertEqual([dm.get_task_size(t) for t in range(20)], [10] * 20)


# ---------------------------------------------- small classes (2 train images) + 20 tasks
class _FeatureSet(torch.utils.data.Dataset):
    def __init__(self, feats, label):
        self.feats, self.label = feats, label

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        return i, self.feats[i], self.label


class SmallClassTwentyTaskTests(unittest.TestCase):
    """ImageNet-A keeps only 2 train images in some classes after the 80/20 split (the minimum
    scripts/prepare_ina_kaggle.py allows): the class statistics, the classifier-alignment draws
    and the router alignment must stay finite over 20 tasks."""

    N_PER_CLASS = 2

    def _stats_for_all_tasks(self, learner, n_tasks):
        g = torch.Generator().manual_seed(0)
        centres = torch.randn(200, 768, generator=g) * 3
        feats = {c: centres[c] + torch.randn(self.N_PER_CLASS, 768, generator=g) for c in range(200)}

        class DM:
            def get_dataset(self, idx, source, mode, ret_data=False):
                c = int(idx[0])
                return None, None, _FeatureSet(feats[c], c)

        learner.data_manager = DM()
        learner._extract_ca_features = lambda model, x: x.float()
        learner._network.backbone.extract_router_features = lambda x: 0.5 * x.float()
        for t in range(n_tasks):
            learner._cur_task = t
            learner._known_classes, learner._total_classes = learner.get_cls_range(t)
            learner._compute_mean(learner._network)
        learner._known_classes = learner._total_classes

    def test_two_image_classes_give_finite_positive_definite_statistics(self):
        from torch.distributions.multivariate_normal import MultivariateNormal
        learner = _learner(C3A[1993])
        self._stats_for_all_tasks(learner, 20)
        self.assertEqual(len(learner.cls_cov), 200)
        self.assertEqual(len(learner.ref_cls_cov), 200)
        eye = torch.eye(768)
        for c in (0, 57, 199):
            for cov in (learner.cls_cov[c].float(), learner.ref_cls_cov[c].float()):
                self.assertTrue(torch.isfinite(cov).all(), c)
                torch.linalg.cholesky(cov + 1e-4 * eye)                    # router alignment's jitter
            MultivariateNormal(learner.cls_mean[c].float(), learner.cls_cov[c].float() + 1e-3 * eye).sample((4,))

    def test_router_alignment_over_20_tasks_with_two_image_classes(self):
        learner = _learner(C3A[1993])
        learner.router_align_epochs = 2
        bb = learner._network.backbone
        torch.manual_seed(0)
        _finish_tasks(bb, 20)
        self._stats_for_all_tasks(learner, 20)
        learner._update_router_references()
        self.assertEqual(bb.svd_free_qgtm.n_proto_tasks, 20)
        learner._align_router(learner._network)                            # Cholesky of 200 classes
        for p in bb.svd_free_qgtm.parameters():
            self.assertTrue(torch.isfinite(p).all())

    def test_20_task_forward_and_checkpoint_reload_as_the_benchmark_does(self):
        """benchmark_checkpoints.py rebuilds the model with scripts.common.load_args (nb_tasks=10):
        a 20-task checkpoint must still load and give identical logits."""
        from backbone import vit_quan_adapter as vq
        from scripts.common import load_args
        from utils.inc_net import get_backbone
        x = torch.randn(1, 3, 224, 224)
        for name in (BASE, C3A[1993]):
            learner = _learner(name)
            bb = learner._network.backbone
            torch.manual_seed(0)
            _finish_tasks(bb, 20)
            r = getattr(bb, "svd_free_qgtm", None)
            if r is not None and r.uses_reference_stats:
                r.set_reference_statistics([torch.randn(10, 768) for _ in range(20)])
            bb.eval()
            with torch.no_grad():
                out = bb(x, test=True)
            self.assertEqual(tuple(out["task_alpha"].shape), (1, 20), name)
            self.assertEqual(tuple(out["logits"].shape), (1, 200), name)
            self.assertTrue(torch.allclose(out["task_alpha"].sum(-1), torch.ones(1), atol=1e-5))
            self.assertTrue(torch.isfinite(out["logits"]).all())
            ckpt = os.path.join(_tmp.tmpdir(self), "final_seed1993.pt")
            bb.save_full_checkpoint(ckpt, include_backbone=True)
            args = load_args(os.path.join(REPO, "exps", "ina", name + ".json"), "cpu")
            self.assertEqual(args["nb_tasks"], 10)
            with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", _fake_vit):
                m2 = get_backbone(args)
            m2.load_full_checkpoint(ckpt, map_location="cpu")
            m2.eval()
            self.assertEqual(len(m2.adapter_list), 20)
            with torch.no_grad():
                out2 = m2(x, test=True)
            self.assertLess((out2["logits"] - out["logits"]).abs().max().item(), 1e-5, name)
            self.assertTrue(torch.equal(out2["predicted_tasks"], out["predicted_tasks"]))


# ------------------------------------------------------------------------ eval --amp
class EvalAmpFlagTests(unittest.TestCase):
    def test_amp_and_no_amp_flags(self):
        py = [sys.executable, os.path.join("scripts", "eval_checkpoint.py")]
        r = subprocess.run(py + ["--help"], cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--amp", r.stdout)
        self.assertIn("--no-amp", r.stdout)
        r = subprocess.run(py + ["some_run", "--amp", "--no-amp"], cwd=REPO, capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 2)
        self.assertIn("not allowed with", r.stderr)
        src = ki._read(os.path.join(REPO, "scripts", "eval_checkpoint.py"))
        self.assertIn('if a.amp:\n        args["use_amp"] = True', src.replace("\r\n", "\n"))


# --------------------------------------------------------------------- T4x2 script
BASH = ki.BASH
STUB = r"""#!/usr/bin/env bash
# stand-in for python: records the call, fakes main.py / eval / benchmark outputs
echo "CVD=${CUDA_VISIBLE_DEVICES:-} $*" >> "$STUB_LOG"
[ "$1" = "-u" ] && shift
case "$1" in
  scripts/prefetch_pretrained.py) exit 0 ;;
  main.py)
    shift; out=""; cfg=""; seed=""
    while [ $# -gt 0 ]; do
      case "$1" in --output-dir) out="$2"; shift ;; --config) cfg="$2"; shift ;; --seed) seed="$2"; shift ;; esac
      shift
    done
    [ -n "$seed" ] || seed=$(tr -d ' \t\r\n' < "$cfg" | sed -n 's/.*"seed":\[\([0-9]*\).*/\1/p')
    mkdir -p "$out"
    case "$cfg" in *s1993*|*s1994*) sleep "${STUB_SLEEP:-0}" ;; esac
    echo "x => CNN top1 curve: [np.float64(70.5), np.float64(55.25)]" > "$out/train.log"
    case "$cfg" in *fail*) echo "END $cfg" >> "$STUB_LOG"; exit 1 ;; esac
    if [ -n "${STUB_FAIL:-}" ] && [ "$(basename "$out")" = "$STUB_FAIL" ]; then echo "END $cfg" >> "$STUB_LOG"; exit 7; fi
    [ -z "${STUB_SLOW:-}" ] || case "$out" in *"$STUB_SLOW"*) sleep 4 ;; esac
    echo "{}" > "$out/metrics_seed$seed.json"
    echo ckpt > "$out/final_seed$seed.pt"
    echo "END $cfg" >> "$STUB_LOG"; exit 0 ;;
  scripts/eval_checkpoint.py)
    shift; o=""; m=""
    while [ $# -gt 0 ]; do
      case "$1" in --out) o="$2"; shift ;; --modes) m="$2"; shift ;; esac; shift
    done
    echo "{\"modes\": \"$m\"}" > "$o"
    echo "[as_trained] top1=55.25 task_correct=60.00 within_task=80.00 routing=70.0 (1.0s)"
    echo "[argmax] top1=55.90 task_correct=61.00 within_task=80.00 routing=70.0 (1.0s)"
    exit 0 ;;
  scripts/benchmark_checkpoints.py) shift; echo "BENCH $*"; exit 0 ;;
esac
exit 9
"""
PAIR1 = ["ina_c3a_argmax_s1993", "ina_qkd_paper_ca_s1993"]


@unittest.skipUnless(ki._bash_can_read_repo(), "needs a bash that can read the checkout")
class InaScriptTests(unittest.TestCase):
    def _env(self, tmp, data=True, **extra):
        data_dir = os.path.join(tmp, "ina")
        if data:
            for split in ("train", "test"):
                os.makedirs(os.path.join(data_dir, split, "n0"), exist_ok=True)
        stub = os.path.join(tmp, "stub_python")
        with open(stub, "w", newline="\n") as f:
            f.write(STUB)
        os.chmod(stub, 0o755)
        env = dict(os.environ, OUT_ROOT=ki._fwd(os.path.join(tmp, "out")), TORCH_HOME=ki._fwd(os.path.join(tmp, "t")),
                   HF_HOME=ki._fwd(os.path.join(tmp, "h")), IMAGENETA_DATA_DIR=ki._fwd(data_dir),
                   PYTHON=ki._fwd(stub), STUB_LOG=ki._fwd(os.path.join(tmp, "calls.log")), POLL="1")
        env.update(extra)
        return env

    def _run(self, *args, data=True, **kw):
        tmp = _tmp.tmpdir(self)
        env = self._env(tmp, data=data, **kw)
        r = subprocess.run([BASH, REL_SCRIPT, *args], env=env, cwd=REPO, capture_output=True, text=True,
                           timeout=180)
        log = os.path.join(tmp, "calls.log")
        calls = ki._read(log) if os.path.isfile(log) else ""
        return r, os.path.join(tmp, "out"), calls, tmp

    @staticmethod
    def _calls(calls, what):
        return [l for l in calls.splitlines() if what in l]

    @staticmethod
    def _runs(out):
        return sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d)))

    def test_syntax_and_lf_endings(self):
        r = subprocess.run([BASH, "-n", REL_SCRIPT], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(SCRIPT, "rb") as f:
            self.assertNotIn(b"\r", f.read())
        attrs = subprocess.run(["git", "check-attr", "eol", "--", REL_SCRIPT], cwd=REPO,
                               capture_output=True, text=True)
        if attrs.returncode == 0:
            self.assertIn("eol: lf", attrs.stdout)

    def test_presets_reference_existing_configs_and_kaggle_env(self):
        text = ki._read(SCRIPT)
        self.assertIn('PAIR="${PAIR:-1}"', text)
        self.assertIn("$D/qkd_paper_ca_kaggle.json", text)
        for s in (1993, 1994, 1995):
            self.assertIn(f"${{C3A}}_s{s}_kaggle.json", text)
            self.assertIn(f"ina_c3a_argmax_s{s}", text)
        for k in ("OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2", "NUMEXPR_NUM_THREADS=2",
                  "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "/kaggle/tmp/cache/torch",
                  "/kaggle/tmp/cache/hf", "/kaggle/working/data/imageneta", "/kaggle/working/outputs",
                  "nvidia-smi", "tail -n 1"):
            self.assertIn(k, text)

    def test_refuses_without_data_unknown_pair_and_max_tasks(self):
        for args in ((), ("--pair", "2"), ("--pair=c3a_all",), ("--pair", "sync1"), ("--pair=base_23",), ("--amp",)):
            r, _, calls, _ = self._run(*args, data=False)
            self.assertEqual(r.returncode, 2, (args, r.stderr))
            self.assertIn("ImageNet-A not prepared", r.stderr, args)
            self.assertEqual(calls, "")                               # nothing launched
        for args, msg in ((("--pair", "3"), "unknown pair"), (("--max-tasks", "3"), "--max-tasks is not supported"),
                          (("--bogus",), "unknown option")):
            r, _, calls, _ = self._run(*args)
            self.assertEqual(r.returncode, 2, args)
            self.assertIn(msg, r.stderr)
            self.assertEqual(calls, "")

    def test_pair1_fp32_full_flow(self):
        r, out, calls, tmp = self._run()
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-1500:])
        self.assertEqual(self._runs(out), PAIR1)
        self.assertEqual(len(self._calls(calls, "prefetch_pretrained.py")), 1)
        mains = self._calls(calls, " main.py ")
        self.assertEqual(len(mains), 2)
        self.assertTrue(any(l.startswith("CVD=0 ") and f"exps/ina/{BASE}.json" in l
                            and "ina_qkd_paper_ca_s1993" in l for l in mains), mains)
        self.assertTrue(any(l.startswith("CVD=1 ") and f"exps/ina/{C3A[1993]}.json" in l
                            and "ina_c3a_argmax_s1993" in l for l in mains), mains)
        data = ki._fwd(os.path.join(tmp, "ina"))
        for l in mains:
            self.assertTrue(l.rstrip().endswith("--no-amp"), l)          # FP32 on both GPUs by default
            self.assertIn(f"--data-path {data}", l)
            self.assertNotIn("--max-tasks", l)
        evals = self._calls(calls, "eval_checkpoint.py")
        self.assertEqual(len(evals), 2)
        for l in evals:
            self.assertTrue(l.startswith("CVD=0 ") and "--device cuda:0" in l and "--no-amp" in l, l)
        bench = self._calls(calls, "benchmark_checkpoints.py")
        self.assertEqual(len(bench), 2)
        for b in bench:
            self.assertTrue(b.startswith("CVD=0 ") and "--device cuda:0" in b and "--batch 32" in b, b)
            self.assertNotIn("--amp", b)
        self.assertNotIn("--inference-routing", next(b for b in bench if "qkd_paper" in b))
        self.assertIn("--inference-routing argmax", next(b for b in bench if "c3a_argmax" in b))
        for run in PAIR1:
            ev = json.loads(ki._read(os.path.join(out, run, "eval_5modes.json")))
            self.assertEqual(ev["modes"].split(","), ["as_trained", "argmax", "uniform", "oracle", "backbone_only"])
            log = ki._read(os.path.join(out, run, "eval_5modes.log"))
            self.assertIn(f"[check] {run}: T=2 A_B(train.log)=55.25 | as_trained=55.25 (|d|=0.00) | "
                          "argmax=55.90 (argmax-A_B=+0.65)", log)
            self.assertEqual(ki._read(os.path.join(out, run, "benchmark.txt")), ki._read(os.path.join(out, "benchmark.txt")))
            self.assertEqual(json.loads(ki._read(os.path.join(out, run, "run_meta.json"))),
                             json.loads(ki._read(os.path.join(out, "run_meta.json"))))
        bt = ki._read(os.path.join(out, "benchmark.txt"))
        self.assertIn("# ina_c3a_argmax_s1993: exps/ina/stiefel_c3a_fp32_argmax_s1993_kaggle.json | T=20 | "
                      "routing=argmax (argmax_fast_path on)", bt)
        meta = json.loads(ki._read(os.path.join(out, "run_meta.json")))
        self.assertEqual((meta["dataset"], meta["pair"], meta["use_amp"]), ("imageneta", "1", False))
        self.assertEqual(sorted(j["run"] for j in meta["jobs"]), PAIR1)
        self.assertEqual(sorted(j["seed"] for j in meta["jobs"]), [1993, 1993])
        self.assertIsNone(meta["split_meta"])
        for run in PAIR1:
            self.assertIn(f"  OK       {run}", r.stdout)
        self.assertLess(calls.index("main.py"), calls.index("eval_checkpoint.py"))
        self.assertLess(calls.rindex("eval_checkpoint.py"), calls.index("benchmark_checkpoints.py"))

    def test_pair2_amp_on_both_gpus(self):
        r, out, calls, _ = self._run("--pair", "2", "--amp")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertEqual(self._runs(out), ["ina_c3a_argmax_s1994", "ina_c3a_argmax_s1995"])
        mains = self._calls(calls, " main.py ")
        self.assertTrue(any(l.startswith("CVD=0 ") and "s1994" in l for l in mains))
        self.assertTrue(any(l.startswith("CVD=1 ") and "s1995" in l for l in mains))
        self.assertTrue(all(l.rstrip().endswith("--amp") for l in mains), mains)
        self.assertTrue(all("--amp" in l and "--no-amp" not in l for l in self._calls(calls, "eval_checkpoint.py")))
        self.assertTrue(all("--amp" in l and "--inference-routing argmax" in l
                            for l in self._calls(calls, "benchmark_checkpoints.py")))
        self.assertIs(json.loads(ki._read(os.path.join(out, "run_meta.json")))["use_amp"], True)

    def test_c3a_all_runs_two_waves(self):
        r, out, calls, _ = self._run("--pair", "c3a_all", STUB_SLEEP="2")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertEqual(self._runs(out), ["ina_c3a_argmax_s1993", "ina_c3a_argmax_s1994", "ina_c3a_argmax_s1995"])
        lines = calls.splitlines()
        idx = lambda pred: next(i for i, l in enumerate(lines) if pred(l))
        start95 = idx(lambda l: " main.py " in l and "s1995" in l)
        self.assertTrue(lines[start95].startswith("CVD=0 "))
        self.assertGreater(start95, idx(lambda l: l.startswith("END") and "s1993" in l))    # wave 2 after wave 1
        self.assertGreater(start95, idx(lambda l: l.startswith("END") and "s1994" in l))
        self.assertEqual(len(self._calls(calls, "eval_checkpoint.py")), 3)
        self.assertEqual(len(self._calls(calls, "benchmark_checkpoints.py")), 3)
        meta = json.loads(ki._read(os.path.join(out, "run_meta.json")))
        self.assertEqual([(j["gpu"], j["wave"], j["seed"]) for j in meta["jobs"]], [(0, 1, 1993), (1, 1, 1994), (0, 2, 1995)])

    def _assert_post_processing(self, out, calls, stdout, runs):
        for what in ("eval_checkpoint.py", "benchmark_checkpoints.py"):
            post = self._calls(calls, what)
            self.assertEqual(len(post), len(runs), what)
            self.assertTrue(all(l.startswith("CVD=0 ") and "--device cuda:0" in l for l in post), post)
        self.assertLess(calls.rindex("END "), calls.index("eval_checkpoint.py"))         # both GPUs finished first
        self.assertLess(calls.rindex("eval_checkpoint.py"), calls.index("benchmark_checkpoints.py"))
        for run in runs:
            ev = json.loads(ki._read(os.path.join(out, run, "eval_5modes.json")))
            self.assertEqual(ev["modes"].split(","), ["as_trained", "argmax", "uniform", "oracle", "backbone_only"])
            self.assertEqual(ki._read(os.path.join(out, run, "benchmark.txt")), ki._read(os.path.join(out, "benchmark.txt")))
            self.assertIn(f"  OK       {run}", stdout)

    def test_sync1_baseline_next_to_two_sequential_c3a_seeds(self):
        runs = ["ina_c3a_argmax_s1994", "ina_c3a_argmax_s1995", "ina_qkd_paper_ca_ta_s1993"]
        r, out, calls, _ = self._run("--pair", "sync1", STUB_SLOW="ina_qkd_paper_ca_ta_s1993")
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-1500:])
        self.assertEqual(self._runs(out), runs)
        mains = self._calls(calls, " main.py ")
        self.assertEqual(len(mains), 3)
        base = next(l for l in mains if "qkd_paper" in l)
        self.assertTrue(base.startswith("CVD=0 ") and f"exps/ina/{BASE}.json" in base and "--seed 1993" in base, base)
        self.assertNotIn("--save-ca-stats", " ".join(mains))                             # config value kept
        self.assertTrue(all(l.rstrip().endswith("--no-amp") for l in mains), mains)
        lines = calls.splitlines()
        start = {s: next(i for i, l in enumerate(lines) if " main.py " in l and f"ina_c3a_argmax_s{s} " in l) for s in (1994, 1995)}
        end = {s: next(i for i, l in enumerate(lines) if l.startswith("END") and f"_s{s}_" in l) for s in (1994, 1995)}
        end_base = next(i for i, l in enumerate(lines) if l.startswith("END") and "qkd_paper" in l)
        self.assertTrue(lines[start[1994]].startswith("CVD=1 ") and lines[start[1995]].startswith("CVD=1 "))
        self.assertLess(end[1994], start[1995])                                          # one after the other on GPU 1
        self.assertLess(start[1995], end_base)                                           # without waiting for GPU 0
        self._assert_post_processing(out, calls, r.stdout, runs)
        meta = json.loads(ki._read(os.path.join(out, "run_meta.json")))
        self.assertEqual([(j["gpu"], j["seed"], j["ca_feature_source"]) for j in meta["jobs"]],
                         [(0, 1993, "trained_adapter"), (1, 1994, "trained_adapter"), (1, 1995, "trained_adapter")])

    def test_sync1_failure_on_gpu1_stops_only_that_queue(self):
        r, out, calls, _ = self._run("--pair=sync1", STUB_FAIL="ina_c3a_argmax_s1994", STUB_SLOW="ina_qkd_paper_ca_ta_s1993")
        self.assertNotEqual(r.returncode, 0)
        mains = self._calls(calls, " main.py ")
        self.assertEqual(len(mains), 2, mains)                                           # s1995 never started
        self.assertNotIn("ina_c3a_argmax_s1995", " ".join(mains))
        self.assertIn("exit code GPU0=0 (ina_qkd_paper_ca_ta_s1993)", r.stdout)
        self.assertIn("exit code GPU1=7 (ina_c3a_argmax_s1994)", r.stdout)
        self.assertIn("queue GPU1 exit code=7", r.stdout)
        self.assertIn("GPU1 FAILED (ina_c3a_argmax_s1994)", r.stderr)
        self.assertIn("NOT FINISHED (ina_c3a_argmax_s1995)", r.stderr)
        self.assertEqual(len(self._calls(calls, "eval_checkpoint.py")), 1)               # the finished run is still evaluated
        self.assertIn("  OK       ina_qkd_paper_ca_ta_s1993", r.stdout)
        self.assertIn("MISSING  ina_c3a_argmax_s1995", r.stdout)

    def test_base_23_overrides_the_seed_of_the_baseline_config(self):
        runs = ["ina_qkd_paper_ca_ta_s1994", "ina_qkd_paper_ca_ta_s1995"]
        r, out, calls, _ = self._run("--pair", "base_23", "--save-ca-stats", "none")
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-1500:])
        self.assertEqual(self._runs(out), runs)
        mains = self._calls(calls, " main.py ")
        self.assertEqual(len(mains), 2)
        for gpu, seed in enumerate((1994, 1995)):
            l = next(l for l in mains if f"ina_qkd_paper_ca_ta_s{seed} " in l)
            self.assertTrue(l.startswith(f"CVD={gpu} ") and f"exps/ina/{BASE}.json" in l, l)
            self.assertIn(f"--seed {seed} --save-ca-stats none --no-amp", l)
            self.assertTrue(os.path.isfile(os.path.join(out, runs[gpu], f"final_seed{seed}.pt")))
        self._assert_post_processing(out, calls, r.stdout, runs)
        meta = json.loads(ki._read(os.path.join(out, "run_meta.json")))
        self.assertEqual(([j["seed"] for j in meta["jobs"]], meta["save_ca_stats"]), ([1994, 1995], "none"))
        for args in (("--save-ca-stats", "deploy"), ("--save-ca-stats=",)):
            r, _, calls, _ = self._run(*args)
            self.assertEqual(r.returncode, 2, args)
            self.assertIn("--save-ca-stats must be", r.stderr)
            self.assertEqual(calls, "")

    def test_rf_hard_presets(self):
        cfg = {BASE: f"exps/ina/{BASE}.json", RF_HARD: f"exps/ina/{RF_HARD}.json"}
        for pair, amp, jobs in (("ina_rf_hard_pair1", "--no-amp", [(BASE, "ina_qkd_paper_ca_ta_s1993", 1993),
                                                                   (RF_HARD, "ina_c3a_rf_hard_s1993", 1993)]),
                                ("ina_rf_hard_pair2", "--amp", [(RF_HARD, "ina_c3a_rf_hard_s1994", 1994),
                                                                (RF_HARD, "ina_c3a_rf_hard_s1995", 1995)])):
            r, out, calls, _ = self._run("--pair", pair, amp, "--save-ca-stats", "none")
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-1500:])
            runs = [run for _, run, _ in jobs]
            self.assertEqual(self._runs(out), sorted(runs))
            mains = self._calls(calls, " main.py ")
            self.assertEqual(len(mains), 2)
            for gpu, (name, run, seed) in enumerate(jobs):
                l = next(l for l in mains if f"--exp {run} " in l)
                self.assertTrue(l.startswith(f"CVD={gpu} ") and cfg[name] in l, l)
                self.assertIn(f"--seed {seed} --save-ca-stats none {amp}", l)
                self.assertTrue(os.path.isfile(os.path.join(out, run, f"final_seed{seed}.pt")))
            self._assert_post_processing(out, calls, r.stdout, runs)
            meta = json.loads(ki._read(os.path.join(out, "run_meta.json")))
            self.assertEqual([(j["gpu"], j["seed"], j["run"]) for j in meta["jobs"]],
                             [(g, seed, run) for g, (_, run, seed) in enumerate(jobs)])
            self.assertEqual([j["ca_feature_source"] for j in meta["jobs"]], ["trained_adapter"] * 2)

    def test_one_config_with_two_seeds_gets_two_folders(self):
        cfg = f"exps/ina/{RF_HARD}.json"
        r, out, calls, _ = self._run("--seed0", "1994", "--seed1=1995", cfg, cfg)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-1500:])
        runs = [f"ina_stiefel_c3a_fp32_argmax_rf_hard_s{s}" for s in (1994, 1995)]
        self.assertEqual(self._runs(out), runs)
        mains = self._calls(calls, " main.py ")
        for gpu, seed in enumerate((1994, 1995)):
            l = next(l for l in mains if f"--exp {runs[gpu]} " in l)
            self.assertTrue(l.startswith(f"CVD={gpu} ") and f"--seed {seed} " in l, l)
        self._assert_post_processing(out, calls, r.stdout, runs)
        r, out, _, _ = self._run("--pair", "2", SEED0="7", SEED1="8")      # the environment never changes a preset
        self.assertEqual((r.returncode, self._runs(out)), (0, ["ina_c3a_argmax_s1994", "ina_c3a_argmax_s1995"]))
        for args, msg in ((("--seed0", "x1", cfg), "seed must be an integer"), (("--seed1=", cfg, cfg), "seed must be"),
                          (("--seed0", "1994"), "need an explicit config"),
                          (("--seed1", "1995", cfg), "need an explicit config")):
            r, _, calls, _ = self._run(*args)
            self.assertEqual(r.returncode, 2, args)
            self.assertIn(msg, r.stderr, args)
            self.assertEqual(calls, "")

    def test_out_root_data_path_and_split_meta(self):
        tmp = _tmp.tmpdir(self)
        env = self._env(tmp, data=False)
        env.pop("IMAGENETA_DATA_DIR")
        data, out = os.path.join(tmp, "elsewhere"), os.path.join(tmp, "custom_out")
        for split in ("train", "test"):
            os.makedirs(os.path.join(data, split, "n0"))
        split = {"dataset": "imageneta", "source": "raw", "source_label": "split 80/20", "train_images": 6002,
                 "test_images": 1498, "min_train_per_class": 2, "min_test_per_class": 1}
        ki._write_json(split, os.path.join(data, "split_meta.json"))
        r = subprocess.run([BASH, REL_SCRIPT, "--out-root", ki._fwd(out), "--data-path=" + ki._fwd(data)], env=env,
                           cwd=REPO, capture_output=True, text=True, timeout=180)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertEqual(self._runs(out), PAIR1)
        calls = ki._read(os.path.join(tmp, "calls.log"))
        self.assertTrue(all(f"--data-path {ki._fwd(data)}" in l for l in self._calls(calls, " main.py ")))
        self.assertTrue(all(f"--data-path {ki._fwd(data)}" in l for l in self._calls(calls, "eval_checkpoint.py")))
        meta = json.loads(ki._read(os.path.join(out, PAIR1[0], "run_meta.json")))
        self.assertEqual(meta["split_meta"], split)
        self.assertEqual(meta["imageneta_data_dir"], ki._fwd(data))

    def test_failed_job_is_reported_skipped_and_listed_as_missing(self):
        tmp = _tmp.tmpdir(self)
        bad = os.path.join(tmp, "will_fail.json")
        with open(bad, "w") as f:
            f.write(ki._read(os.path.join(REPO, "exps", "ina", C3A[1994] + ".json")))
        env = self._env(tmp)
        r = subprocess.run([BASH, REL_SCRIPT, f"exps/ina/{BASE}.json", ki._fwd(bad)], env=env, cwd=REPO,
                           capture_output=True, text=True, timeout=180)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("GPU1 FAILED (ina_will_fail_s1994)", r.stderr)
        out = os.path.join(tmp, "out")
        self.assertEqual(self._runs(out), ["ina_qkd_paper_ca_s1993", "ina_will_fail_s1994"])
        self.assertTrue(os.path.isfile(os.path.join(out, "ina_qkd_paper_ca_s1993", "eval_5modes.json")))
        self.assertFalse(os.path.exists(os.path.join(out, "ina_will_fail_s1994", "eval_5modes.json")))
        calls = ki._read(os.path.join(tmp, "calls.log"))
        bench = self._calls(calls, "benchmark_checkpoints.py")
        self.assertEqual(len(bench), 1)
        self.assertNotIn("ina_will_fail", bench[0])
        self.assertIn("  OK       ina_qkd_paper_ca_s1993", r.stdout)
        self.assertRegex(r.stdout, r"MISSING  ina_will_fail_s1994: metrics_seed\*\.json final_seed\*\.pt")


# ------------------------------------------------------------------------- notebook
needs_notebook = unittest.skipUnless(os.path.isfile(NB_PATH), "notebook not next to the repo")


def _code_cells():
    nb = json.loads(ki._read(NB_PATH))
    return nb, ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


class InaNotebookTests(unittest.TestCase):
    @needs_notebook
    def test_notebook_outside_repo_six_valid_code_cells(self):
        self.assertFalse(NB_PATH.startswith(REPO + os.sep))
        nb, srcs = _code_cells()
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(srcs), 6)
        kinds = [c["cell_type"] for c in nb["cells"]]
        self.assertEqual(kinds, ["markdown", "code"] * 6)                 # a short title before every cell
        for i, src in enumerate(srcs, 1):
            ast.parse(src, filename=f"cell{i}")
            self.assertNotRegex(src, r"(?m)^\s*(!\S|%[A-Za-z])")          # plain Python, no shell magics
        self.assertIn('REPO_BRANCH = "main"', srcs[1])
        self.assertIn("REPO_INPUT_DIR", srcs[1])
        self.assertIn("scripts/prepare_ina_kaggle.py", srcs[2])
        self.assertIn("DOWNLOAD = True", srcs[2])
        self.assertIn("IMAGENETA_DATA_DIR", srcs[2])
        self.assertIn("min_train_per_class", srcs[2])
        self.assertIn('"discover"', srcs[3])
        self.assertIn("scripts/estimate_kaggle_runtime.py", srcs[3])
        self.assertIn('PAIR = "sync1"', srcs[4])
        self.assertIn('"base_23"', srcs[4])
        self.assertIn('"c3a_all"', srcs[4])
        self.assertIn("USE_AMP = False", srcs[4])
        runner = ki._read(SCRIPT)
        for preset in ("ina_rf_hard_pair1", "ina_rf_hard_pair2"):
            self.assertIn(f'"{preset}"', srcs[4])
            self.assertIn(f"    {preset})", runner)
        self.assertIn("scripts/kaggle_run_ina_t4x2.sh", srcs[4])
        for ref in ("65.77", "55.56", "63.00", "49.00", "60.03", "49.24", "eval_5modes", "benchmark.txt",
                    "RouterAlign", "synth_acc", "summary_ina_20tasks.md", "summary_ina_20tasks.json",
                    "ina_20tasks_logs_and_eval.zip", "factor_U"):
            self.assertIn(ref, srcs[5])

    @needs_notebook
    def test_cell6_reports_the_ca_source_and_mean_std_over_2_or_3_seeds(self):
        import contextlib
        import io
        src = _code_cells()[1][5]
        old = ("ina_qkd_paper_ca_s1993", 1993, 10.0, "legacy")
        two = [("ina_qkd_paper_ca_ta_s1993", 1993, 50.0, "trained_adapter"),
               ("ina_qkd_paper_ca_ta_s1994", 1994, 52.0, "trained_adapter")]
        c3a = [("ina_c3a_argmax_s1994", 1994, 60.0, None)]                # runs before the explicit key: no line
        for bases in (two, two + [("ina_qkd_paper_ca_ta_s1995", 1995, 54.0, "trained_adapter")]):
            tmp = _tmp.tmpdir(self)
            out = os.path.join(tmp, "outputs")
            for run, seed, acc, ca in [old, *bases, *c3a]:
                os.makedirs(os.path.join(out, run))
                ki._write_json({"seed": seed, "config": "c.json", "top1_curve": [acc] * 20, "final_accuracy": acc,
                                "average_accuracy": acc, "forgetting": 1.0}, os.path.join(out, run, f"metrics_seed{seed}.json"))
                with open(os.path.join(out, run, "train.log"), "w") as f:
                    f.write("2026-12-25 00:00:00,1 [trainer.py] => seed: 1\n"
                            + (f"2026-12-25 00:00:01,1 [trainer.py] => ca_feature_source: {ca}\n" if ca else ""))
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                exec(compile(src.replace("/kaggle/working", ki._fwd(tmp)), "cell6", "exec"), {"__name__": "cell6"})
            text = text.getvalue()
            self.assertRegex(text, r"ina_qkd_paper_ca_s1993: .*ca_feature_source=legacy")
            self.assertRegex(text, r"ina_qkd_paper_ca_ta_s1994: .*ca_feature_source=trained_adapter")
            self.assertRegex(text, r"ina_c3a_argmax_s1994: .*ca_feature_source=trained_adapter")
            rep = json.loads(ki._read(os.path.join(out, "summary_ina_20tasks.json")))
            accs = [b[2] for b in bases]
            self.assertEqual(rep["Baseline_mean_std"]["seeds"], len(bases))        # the legacy run is left out
            self.assertAlmostEqual(rep["Baseline_mean_std"]["A_B"][0], sum(accs) / len(accs))
            self.assertNotIn("C3a_mean_std", rep)                                  # one seed: no std
            self.assertEqual(rep["runs"][old[0]]["group"], "Baseline (legacy CA)")

    @needs_notebook
    def test_cell4_projection_is_linear_for_the_baseline_and_flat_for_c3a(self):
        _, srcs = _code_cells()
        tree = ast.parse(srcs[3])

        def literal(node):
            try:
                ast.literal_eval(node)
                return True
            except ValueError:
                return False
        # the pure functions + their literal constants (CAL, EVAL_SPEEDUP, ...), nothing that runs jobs
        keep = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets)
                    and literal(n.value))]
        ns = {}
        exec(compile(ast.Module(body=keep, type_ignores=[]), "cell4", "exec"), ns)
        f = ns["task_factor"]
        self.assertEqual([f("base", t, worst_case=True) for t in range(20)], [float(t + 1) for t in range(20)])
        self.assertEqual(sum(f("base", t, worst_case=True) for t in range(20)), 210.0)   # sum_{t=0}^{19} (t+1)
        flat = [f("c3a", t) for t in range(1, 20)]
        self.assertEqual(len(set(flat)), 1)                                             # O(1) per task
        lin = [f("base", t) for t in range(20)]
        steps = {round(b - a, 9) for a, b in zip(lin[1:], lin[2:])}
        self.assertEqual(len(steps), 1)                                                 # O(T) per task
        p = ns["project_hours"]
        base = p("base", 40.0, 6000, 1500)
        worst = p("base", 40.0, 6000, 1500, worst_case=True)
        c3a = p("c3a", 40.0, 6000, 1500)
        self.assertEqual(len(base["per_task_min"]), 20)
        self.assertGreater(worst["total_h"], base["total_h"])
        self.assertGreater(base["total_h"], c3a["total_h"])
        self.assertAlmostEqual(worst["adapter_h"], 20 * 300 / 40.0 * 210 / 3600, places=6)
        fast = p("base", 80.0, 6000, 1500)
        self.assertAlmostEqual(fast["adapter_h"] * 2, base["adapter_h"], places=6)

    def test_no_notebook_inside_repo(self):
        found = [os.path.join(dp, f) for dp, dn, fn in os.walk(REPO)
                 if ".git" not in dp.split(os.sep) for f in fn if f.endswith(".ipynb")]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
