"""CIFAR-100 (B0-Inc10, 10 tasks, AMP) and VTAB (B0-Inc10, 5 tasks, FP32) Kaggle T4x2 kits: the 4 configs,
scripts/kaggle_run_{cifar,vtab}_t4x2.sh with a stub python.  Notebooks: test_kaggle_cifar_vtab_notebooks.py.
CPU-only."""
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
    import test_kaggle_inr_configs as ki
    import test_kaggle_ina_configs as kia
    import _tmp
except ImportError:  # python -m unittest tests.test_kaggle_cifar_vtab
    from tests import test_kaggle_setup as ks
    from tests import test_kaggle_inr_configs as ki
    from tests import test_kaggle_ina_configs as kia
    from tests import _tmp

REPO = ks.REPO
BASE_TA, RF_HARD = "qkd_paper_ca_ta_kaggle", "stiefel_c3a_fp32_argmax_rf_hard_kaggle"
INR_SOURCE = {BASE_TA: "qkd_paper_ca_ta_s1993_kaggle", RF_HARD: RF_HARD}
KITS = {"cifar": dict(amp=True, tasks=10, classes=100, env="CIFAR_DATA_DIR", nb="kaggle_train_cifar100_t4x2.ipynb",
                      paper=("94.08", "90.20"), out="cifar100"),
        "vtab": dict(amp=False, tasks=5, classes=50, env="VTAB_DATA_DIR", nb="kaggle_train_vtab_t4x2.ipynb",
                     paper=("95.81", "92.20"), out="vtab")}
MODES = "as_trained,argmax,uniform,oracle,backbone_only"
SEEDS = (1993, 1994, 1995)


def _path(ds, name):
    return f"exps/{ds}/{name}.json"


def _run_name(ds, name, seed):
    return f"{ds}_{name[:-len('_kaggle')]}_s{seed}"


def _cfg(ds, name):
    return json.loads(ki._read(os.path.join(REPO, _path(ds, name))))


def _rel(ds):
    return f"scripts/kaggle_run_{ds}_t4x2.sh"


# --------------------------------------------------------------------------- configs
class KitConfigTests(unittest.TestCase):
    def test_method_from_imagenet_r_and_hyperparameters_from_the_release(self):
        for ds, kit in KITS.items():
            rel = json.loads(ki._read(os.path.join(REPO, _path(ds, "quan_adapter"))))
            for name, src in INR_SOURCE.items():
                with self.subTest(config=_path(ds, name)):
                    c, inr = _cfg(ds, name), ki._inr(src)
                    self.assertEqual(set(c), set(inr))
                    for k, v in c.items():
                        if k in ("prefix", "_note", "use_amp"):
                            continue
                        if k in rel and k != "device":              # vtab's release file names GPU 1
                            self.assertEqual(v, rel[k], k)
                        else:
                            self.assertEqual(v, inr[k], k)
                    want = {"use_amp": kit["amp"], "device": ["0"], "seed": [1993], "num_workers": 2, "init_cls": 10,
                            "increment": 10, "classifier_alignment": True, "ca_feature_source": "trained_adapter",
                            "ca_cov_offload": True, "save_ca_stats": "none", "save_final_checkpoint": True,
                            "benchmark_inference": "final", "prefix": f"{ds}_{name}"}
                    self.assertEqual({k: c[k] for k in want}, want)
        self.assertEqual([_cfg("cifar", BASE_TA)[k] for k in ("dataset", "batch_size", "init_lr", "weight_decay", "ffn_num")],
                         ["cifar224", 48, 0.03, 0.0005, 64])
        self.assertEqual([_cfg("vtab", BASE_TA)[k] for k in ("dataset", "batch_size", "init_lr", "weight_decay", "ffn_num")],
                         ["vtab", 16, 0.03, 0.005, 16])

    def test_both_arms_share_the_protocol(self):
        for ds in KITS:
            a, b = _cfg(ds, BASE_TA), _cfg(ds, RF_HARD)
            self.assertEqual({k for k in a if a[k] != b.get(k)}, {"prefix", "_note", "sparsity_mode", "inference_routing"})
            want = {"router_freeze_in_adapter_training": True, "teacher_routing": "argmax", "inference_routing": "argmax",
                    "argmax_fast_path": True, "stiefel_qr_reorth": True, "lie_detach_alpha": True}
            self.assertEqual({k: b[k] for k in want}, want)

    def test_prefixes_unique(self):
        prefixes = [json.loads(ki._read(p))["prefix"] for p in glob.glob(os.path.join(REPO, "exps", "*", "*.json"))]
        for ds in KITS:
            for name in INR_SOURCE:
                self.assertEqual(prefixes.count(f"{ds}_{name}"), 1)

    def test_configs_build_the_right_learner_and_its_checkpoint_loads_at_the_default_class_count(self):
        """benchmark_checkpoints.py builds its model with 200 classes / 10 tasks: the 100- and 50-class
        checkpoints must still load there."""
        from backbone import vit_quan_adapter as vq
        from models.quan_adapter import Learner
        from utils.inc_net import get_backbone
        tmp = _tmp.tmpdir(self)
        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", ki._fake_vit):
            for ds, kit in KITS.items():
                for name in INR_SOURCE:
                    with self.subTest(config=_path(ds, name)):
                        args = _cfg(ds, name)
                        args.update({"exp": "t", "nb_classes": kit["classes"], "nb_tasks": kit["tasks"], "seed": 0,
                                     "device": [torch.device("cpu")], "config": name})
                        learner = Learner(args)
                        bb, hard = learner._network.backbone, name == RF_HARD
                        self.assertEqual((learner.use_amp, bb.head.out_features), (kit["amp"], kit["classes"]))
                        self.assertEqual((bb.qgtm is None, bb.svd_free_qgtm is None), (hard, not hard))
                        self.assertEqual((learner.router_freeze_in_adapter_training, bb.teacher_routing),
                                         (True, "argmax") if hard else (False, "soft"))
                        for _ in range(2):
                            bb.add_adapter_to_list()
                        ck = os.path.join(tmp, f"{ds}_{name}.pt")
                        bb.save_full_checkpoint(ck, include_backbone=False)
                        other = get_backbone({**args, "nb_classes": 200, "nb_tasks": 10})
                        other.load_full_checkpoint(ck)
                        self.assertEqual((other.head.out_features, len(other.adapter_list)), (kit["classes"], 2))
                        os.remove(ck)


# --------------------------------------------------------------------------- runners
@unittest.skipUnless(ki._bash_can_read_repo(), "needs a bash that can read the checkout")
class RunnerTests(unittest.TestCase):
    def _run(self, ds, *args, prepared=True, meta=True, **extra):
        tmp = _tmp.tmpdir(self)
        data = os.path.join(tmp, "data")
        if prepared and ds == "cifar":
            os.makedirs(os.path.join(data, "cifar-100-python"))
            for f in ("train", "test", "meta"):
                open(os.path.join(data, "cifar-100-python", f), "w").close()
        elif prepared:
            for f in ("train", "test"):
                os.makedirs(os.path.join(data, f))
        if prepared and meta:
            ki._write_json({"dataset": ds, "train_images": 7}, os.path.join(data, "split_meta.json"))
        stub = os.path.join(tmp, "stub_python")
        with open(stub, "w", newline="\n") as f:
            f.write(kia.STUB)
        os.chmod(stub, 0o755)
        f = lambda *p: ki._fwd(os.path.join(tmp, *p))
        env = dict(os.environ, OUT_ROOT=f("out"), TORCH_HOME=f("t"), HF_HOME=f("h"), PYTHON=ki._fwd(stub),
                   STUB_LOG=f("calls.log"), POLL="1")
        for k in ("PAIR", "SEEDS", "USE_AMP", "EVAL", "BENCH", "EVAL_MODES", "SAVE_CA_STATS", "CIFAR_DATA_DIR", "VTAB_DATA_DIR"):
            env.pop(k, None)
        env.update(extra)
        r = subprocess.run([ki.BASH, _rel(ds), "--data-path", ki._fwd(data), *args], env=env, cwd=REPO,
                           capture_output=True, text=True, timeout=180)
        log = os.path.join(tmp, "calls.log")
        lines = ki._read(log).splitlines() if os.path.isfile(log) else []
        calls = {k: [l for l in lines if w in l] for k, w in (("prefetch", "prefetch_pretrained.py"), ("main", " main.py "),
                                                             ("eval", "eval_checkpoint.py"), ("bench", "benchmark_checkpoints.py"))}
        return r, os.path.join(tmp, "out"), calls, lines, ki._fwd(data)

    def _check(self, ds, res, jobs, amp):
        """jobs = (gpu, config name, seed) in launch order per GPU."""
        r, out, calls, lines, data = res
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-1500:])
        names = [_run_name(ds, c, s) for _, c, s in jobs]
        self.assertEqual(len(set(names)), len(jobs))
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))), sorted(names))
        self.assertEqual([len(calls[k]) for k in ("prefetch", "main", "eval", "bench")], [1] + [len(jobs)] * 3)
        flag = "--amp" if amp else "--no-amp"
        for gpu in (0, 1):                                         # the order inside each GPU's queue
            got = [re.search(r"--config (\S+) .*--seed (\d+)", l).groups() for l in calls["main"] if l.startswith(f"CVD={gpu} ")]
            self.assertEqual(got, [(_path(ds, c), str(s)) for g, c, s in jobs if g == gpu])
        for (gpu, c, seed), run in zip(jobs, names):
            line = next(l for l in calls["main"] if f"--exp {run} " in l)
            self.assertTrue(line.endswith(f"/{run} --data-path {data} --seed {seed} --save-ca-stats none {flag}"), line)
            d = os.path.join(out, run)
            for f in (f"metrics_seed{seed}.json", f"final_seed{seed}.pt", "eval_5modes.json", "eval_5modes.log", "benchmark.txt",
                      "split_meta.json"):
                self.assertTrue(os.path.isfile(os.path.join(d, f)), (run, f))
            self.assertEqual(json.loads(ki._read(os.path.join(d, "eval_5modes.json")))["modes"], MODES)
            meta = json.loads(ki._read(os.path.join(d, "run_meta.json")))
            self.assertEqual((meta["use_amp"], meta["save_ca_stats"], meta["split_meta"]["train_images"]), (amp, "none", 7))
            self.assertEqual([(j["gpu"], j["config"], j["seed"], j["run"]) for j in meta["jobs"]],
                             [(g, _path(ds, c), s, n) for (g, c, s), n in zip(jobs, names)])
            self.assertIn(f"  OK       {run}\n", r.stdout)
            bench = next(l for l in calls["bench"] if f"/{run} " in l)
            self.assertEqual("--inference-routing argmax" in bench, c == RF_HARD)
            self.assertEqual(bench.count("--amp"), int(amp))
        for l in calls["eval"] + calls["bench"]:
            self.assertTrue(l.startswith("CVD=0 ") and "--device cuda:0" in l, l)
        self.assertTrue(all(l.endswith(flag) and f"--data-path {data} " in l for l in calls["eval"]))
        # post-processing starts after the last training job has ended, eval before benchmark
        kind = ["end" if l.startswith("END ") else "eval" if "eval_checkpoint" in l else "bench" if "benchmark_ch" in l else ""
                for l in lines]
        self.assertEqual([k for k in kind if k], ["end"] * len(jobs) + ["eval"] * len(jobs) + ["bench"] * len(jobs))

    def test_syntax_and_lf(self):
        for ds in KITS:
            self.assertEqual(subprocess.run([ki.BASH, "-n", _rel(ds)], cwd=REPO, capture_output=True).returncode, 0)
            with open(os.path.join(REPO, *_rel(ds).split("/")), "rb") as f:
                text = f.read()
            self.assertEqual(text.count(b"\r"), 0)
            for v in (b"OMP_NUM_THREADS=2", b"MKL_NUM_THREADS=2", b"OPENBLAS_NUM_THREADS=2", b"NUMEXPR_NUM_THREADS=2", b"nvidia-smi"):
                self.assertIn(v, text)
            r = subprocess.run([ki.BASH, _rel(ds), "--help"], cwd=REPO, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0)
            self.assertTrue(all(l.startswith("#") for l in r.stdout.splitlines()), r.stdout)
            self.assertIn("EVAL_MODES, PYTHON.", r.stdout)

    def test_cifar_presets(self):
        B, R = BASE_TA, RF_HARD
        for preset, jobs in {"pair1": [(0, B, 1993), (1, R, 1993)], "rf_hard_23": [(0, R, 1994), (1, R, 1995)],
                             "base_23": [(0, B, 1994), (1, B, 1995)]}.items():
            with self.subTest(preset=preset):
                self._check("cifar", self._run("cifar", "--pair", preset, "--save-ca-stats", "none"), jobs, True)

    def test_cifar_explicit_configs_and_seeds(self):
        cfgs = [_path("cifar", BASE_TA), _path("cifar", BASE_TA)]          # session F1 of the checklist, in FP32
        self._check("cifar", self._run("cifar", "--no-amp", "--save-ca-stats=none", "--seed0", "1993", "--seed1=1994", *cfgs),
                    [(0, BASE_TA, 1993), (1, BASE_TA, 1994)], False)
        r, out, calls, _, _ = self._run("cifar", _path("cifar", RF_HARD), EVAL="0", BENCH="0")       # GPU1 idle
        self.assertEqual((r.returncode, len(calls["main"]), calls["eval"], calls["bench"]), (0, 1, [], []))
        r, out, _, _, _ = self._run("cifar", *cfgs, EVAL="0", BENCH="0")                              # same config + seed
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))),
                         [_run_name("cifar", BASE_TA, 1993) + g for g in ("_gpu0", "_gpu1")])

    def test_vtab_runs_three_seeds_in_a_row_on_each_gpu(self):
        jobs = [(0, BASE_TA, s) for s in SEEDS] + [(1, RF_HARD, s) for s in SEEDS]
        self._check("vtab", self._run("vtab", "--save-ca-stats", "none"), jobs, False)

    def test_vtab_other_seeds_and_configs(self):
        res = self._run("vtab", "--amp", "--seeds", "7,8", "--save-ca-stats", "none", _path("vtab", RF_HARD), _path("vtab", BASE_TA))
        self._check("vtab", res, [(0, RF_HARD, 7), (0, RF_HARD, 8), (1, BASE_TA, 7), (1, BASE_TA, 8)], True)

    def test_a_failed_vtab_seed_stops_its_queue_only(self):
        bad = _run_name("vtab", BASE_TA, 1994)
        r, out, calls, _, _ = self._run("vtab", STUB_FAIL=bad)
        self.assertEqual(r.returncode, 1)
        self.assertIn(f"exit code GPU0=7 ({bad})", r.stdout)
        self.assertIn(f"GPU0 FAILED ({bad})", r.stderr)
        self.assertIn(f"GPU0 NOT FINISHED ({_run_name('vtab', BASE_TA, 1995)})", r.stderr)
        self.assertIn("4/6 finished", r.stdout)
        self.assertEqual((len(calls["main"]), len(calls["eval"]), len(calls["bench"])), (5, 4, 4))
        self.assertIn(f"  MISSING  {bad}", r.stdout)
        self.assertIn(f"  OK       {_run_name('vtab', RF_HARD, 1995)}", r.stdout)

    def test_a_failed_cifar_gpu_is_reported(self):
        for gpu, name in enumerate((BASE_TA, RF_HARD)):
            r, _, calls, _, _ = self._run("cifar", STUB_FAIL=_run_name("cifar", name, 1993))
            self.assertEqual((r.returncode, len(calls["eval"])), (1, 1))
            self.assertIn(f"GPU{gpu} FAILED", r.stderr)

    def test_bad_arguments_or_data_launch_nothing(self):
        for ds, args, kw, msg in (
                ("cifar", ("--pair", "x"), {}, "unknown pair"), ("cifar", ("--seed0", "a"), {}, "seed must be an integer"),
                ("cifar", ("--seed1", "5", _path("cifar", BASE_TA)), {}, "--seed1 needs a config"),
                ("cifar", (), {"prepared": False}, "CIFAR-100 not prepared"), ("vtab", (), {"prepared": False}, "VTAB not prepared"),
                ("vtab", ("--seeds", "1993 1993"), {}, "repeated seed"), ("vtab", ("--seeds", ""), {}, "at least one integer"),
                ("vtab", ("--seeds", "1 b"), {}, "seed must be an integer"), ("vtab", ("nope.json",), {}, "config not found"),
                ("vtab", ("--save-ca-stats", "deploy"), {}, "--save-ca-stats must be"), ("vtab", ("--sedes", "1"), {}, "unknown option")):
            with self.subTest(ds=ds, args=args):
                r, _, _, lines, _ = self._run(ds, *args, **kw)
                self.assertEqual((r.returncode, lines), (2, []))
                self.assertIn(msg, r.stderr)


if __name__ == "__main__":
    unittest.main()
