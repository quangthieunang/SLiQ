"""10-task CUB-200 rf_hard kit (C3a argmax, frozen router, hard KD teacher, next to the baseline with the
same CA source): the two configs, explicit configs + seeds in scripts/kaggle_run_cub_t4x2.sh (with a stub
python) and the notebook next to the repo.  CPU-only."""
import ast
import contextlib
import io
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
except ImportError:  # python -m unittest tests.test_kaggle_cub_rf_hard
    from tests import test_kaggle_setup as ks
    from tests import test_kaggle_c3a_configs as kc
    from tests import test_kaggle_inr_configs as ki
    from tests import test_kaggle_ina_configs as kia
    from tests import _tmp

REPO = ks.REPO
BASE_TA, RF_HARD = "qkd_paper_ca_ta_kaggle", "stiefel_c3a_fp32_argmax_rf_hard_kaggle"
P_BASE, P_RF = f"exps/cub/{BASE_TA}.json", f"exps/cub/{RF_HARD}.json"
RUN_BASE, RUN_RF = "cub200_qkd_paper_ca_ta_s{}", "cub200_stiefel_c3a_fp32_argmax_rf_hard_s{}"
MODES = "as_trained,argmax,uniform,oracle,backbone_only"
REL_SCRIPT = "scripts/kaggle_run_cub_t4x2.sh"
# notebook preset -> (config, seed, run folder) of GPU0 and GPU1
PRESETS = {
    "cub_rf_hard_pair1": [(P_BASE, 1993, RUN_BASE.format(1993)), (P_RF, 1993, RUN_RF.format(1993))],
    "cub_rf_hard_pair2": [(P_RF, 1994, RUN_RF.format(1994)), (P_RF, 1995, RUN_RF.format(1995))],
    "cub_base_pair2": [(P_BASE, 1994, RUN_BASE.format(1994)), (P_BASE, 1995, RUN_BASE.format(1995))],
}


# --------------------------------------------------------------------------- configs
class RfHardConfigTests(unittest.TestCase):
    FAIR = {"dataset": "cub", "init_cls": 20, "increment": 20, "use_amp": False, "classifier_alignment": True,
            "ca_feature_source": "trained_adapter", "ca_cov_offload": True, "save_ca_stats": "none",
            "save_final_checkpoint": True, "benchmark_inference": "final", "seed": [1993], "device": ["0"]}

    def test_rf_hard_is_the_cub_c3a_argmax_plus_frozen_router_and_hard_teacher(self):
        c = ks._cfg(RF_HARD)
        self.assertEqual(kc._diff(c, ks._cfg("stiefel_c3a_fp32_argmax_s1993_kaggle")),
                         {"prefix", "_note", "save_ca_stats", "router_freeze_in_adapter_training", "teacher_routing"})
        # the ImageNet-R / ImageNet-A method with the CUB protocol
        self.assertEqual(kc._diff(c, ki._inr(RF_HARD)),
                         {"prefix", "_note", "dataset", "batch_size", "weight_decay", "use_amp"})
        self.assertEqual(kc._diff(c, kia._ina(RF_HARD)),
                         {"prefix", "_note", "dataset", "init_cls", "increment", "weight_decay"})
        want = {**self.FAIR, "router_freeze_in_adapter_training": True, "teacher_routing": "argmax",
                "inference_routing": "argmax", "argmax_fast_path": True, "router_alignment": True,
                "router_align_epochs": 10}
        self.assertEqual({k: c[k] for k in want}, want)

    def test_baseline_differs_from_the_older_file_only_in_name_and_saved_statistics(self):
        c = ks._cfg(BASE_TA)
        self.assertEqual(kc._diff(c, ks._cfg("qkd_paper_ca_kaggle")), {"prefix", "_note", "save_ca_stats"})
        self.assertEqual({k: c[k] for k in self.FAIR}, self.FAIR)
        self.assertNotIn("adapter_type", c)

    def test_both_arms_share_the_protocol(self):
        a, b = ks._cfg(BASE_TA), ks._cfg(RF_HARD)
        method = {"prefix", "_note", "sparsity_mode", "inference_routing"}      # keys only C3a has are its method
        self.assertEqual({k for k in a if a[k] != b.get(k)}, method)

    def test_configs_build_the_right_learner(self):
        from backbone import vit_quan_adapter as vq
        from models.quan_adapter import Learner
        for name in (BASE_TA, RF_HARD):
            args = ks._cfg(name)
            args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": 0,
                         "device": [torch.device("cpu")], "config": name})
            with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", ki._fake_vit):
                learner = Learner(args)
            bb, hard = learner._network.backbone, name == RF_HARD
            self.assertEqual((learner.save_ca_stats, learner.ca_feature_source, learner.ca_cov_offload),
                             ("none", "trained_adapter", True))
            self.assertFalse(learner.use_amp or bb.use_amp)
            self.assertEqual((learner.router_freeze_in_adapter_training, bb.teacher_routing),
                             (True, "argmax") if hard else (False, "soft"))
            self.assertEqual((bb.qgtm is None, bb.svd_free_qgtm is None), (hard, not hard))


# ---------------------------------------------------------------------------- runner
@unittest.skipUnless(ki._bash_can_read_repo(), "needs a bash that can read the checkout")
class CubRunnerTests(unittest.TestCase):
    def _run(self, *args, **extra):
        tmp = _tmp.tmpdir(self)
        os.makedirs(os.path.join(tmp, "cub", "train"))
        ki._write_json({"dataset": "cub200", "num_train": 5994}, os.path.join(tmp, "cub", "split_meta.json"))
        stub = os.path.join(tmp, "stub_python")
        with open(stub, "w", newline="\n") as f:
            f.write(kia.STUB)
        os.chmod(stub, 0o755)
        env = dict(os.environ, OUT_ROOT=ki._fwd(os.path.join(tmp, "out")), TORCH_HOME=ki._fwd(os.path.join(tmp, "t")),
                   HF_HOME=ki._fwd(os.path.join(tmp, "h")), CUB_DATA_DIR=ki._fwd(os.path.join(tmp, "cub")),
                   PYTHON=ki._fwd(stub), STUB_LOG=ki._fwd(os.path.join(tmp, "calls.log")), POLL="1")
        for k in ("PAIR", "EVAL", "BENCH", "EVAL_MODES"):
            env.pop(k, None)
        env.update(extra)
        r = subprocess.run([ki.BASH, REL_SCRIPT, *args], env=env, cwd=REPO, capture_output=True, text=True, timeout=120)
        log = os.path.join(tmp, "calls.log")
        calls = ki._read(log).splitlines() if os.path.isfile(log) else []
        return r, os.path.join(tmp, "out"), {k: [c for c in calls if w in c] for k, w in (
            ("main", " main.py "), ("eval", "eval_checkpoint.py"), ("bench", "benchmark_checkpoints.py"))}

    def test_lf_endings_in_the_working_tree(self):
        with open(os.path.join(REPO, *REL_SCRIPT.split("/")), "rb") as f:
            self.assertNotIn(b"\r", f.read())

    def _check_preset(self, args, jobs):
        r, out, calls = self._run(*args)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-1500:])
        runs = [run for _, _, run in jobs]
        self.assertEqual(len(set(runs)), 2)
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))), sorted(runs))
        self.assertEqual((len(calls["main"]), len(calls["eval"]), len(calls["bench"])), (2, 2, 1))
        for gpu, (cfg, seed, run) in enumerate(jobs):
            l = next(l for l in calls["main"] if f"--exp {run} " in l)
            self.assertTrue(l.startswith(f"CVD={gpu} ") and f"--config {cfg} " in l, l)
            self.assertTrue(l.endswith(f"/{run} --seed {seed} --save-ca-stats none --no-amp"), l)
            for f in (f"metrics_seed{seed}.json", f"final_seed{seed}.pt", "eval_5modes.json", "benchmark.txt"):
                self.assertTrue(os.path.isfile(os.path.join(out, run, f)), (run, f))
            self.assertEqual(json.loads(ki._read(os.path.join(out, run, "eval_5modes.json")))["modes"], MODES)
            meta = json.loads(ki._read(os.path.join(out, run, "run_meta.json")))
            self.assertEqual((meta["use_amp"], meta["save_ca_stats"], meta["split_meta"]["num_train"]), (False, "none", 5994))
            self.assertEqual([(j["gpu"], j["config"], j["seed"], j["run"]) for j in meta["jobs"]],
                             [(g, *j) for g, j in enumerate(jobs)])
            self.assertIn(f"  OK       {run}", r.stdout)
        for l in calls["eval"] + calls["bench"]:
            self.assertTrue(l.startswith("CVD=0 ") and "--device cuda:0" in l, l)
        self.assertTrue(all(l.endswith("--no-amp") for l in calls["eval"]))
        self.assertNotIn("amp", calls["bench"][0])                               # benchmark: FP32 is its default
        # argmax runs are timed with the fast path on and off; two baselines have nothing to compare
        self.assertEqual("--argmax-fast-path both" in calls["bench"][0], any(cfg == P_RF for cfg, _, _ in jobs))

    def test_explicit_configs_with_seeds(self):
        for preset, jobs in PRESETS.items():
            with self.subTest(preset=preset):
                (c0, s0, _), (c1, s1, _) = jobs
                self._check_preset(["--no-amp", "--save-ca-stats", "none", "--seed0", str(s0), f"--seed1={s1}", c0, c1], jobs)

    def test_named_presets_keep_their_commands_and_folders(self):
        for args, names in (((), ("qkd_paper_ca_kaggle", "stiefel_c3a_fp32_kaggle")),
                            (("--pair", "2bit", "--amp"), ("stiefel_c3a_fp32_kaggle", "stiefel_c3a_2bit_kaggle"))):
            r, out, calls = self._run(*args)
            self.assertEqual(r.returncode, 0, r.stderr[-1500:])
            root, amp = ki._fwd(out), " --amp" if "--amp" in args else ""
            self.assertEqual(sorted(calls["main"]), [
                f"CVD={g} -u main.py --config exps/cub/{n}.json --exp {n} --output-dir {root}/{n}{amp}"
                for g, n in enumerate(names)])
            self.assertEqual(calls["eval"], [])                                  # as before: benchmark only
            self.assertEqual(calls["bench"], [
                f"CVD=0 scripts/benchmark_checkpoints.py {root}/{names[0]} {root}/{names[1]} --device cuda:0{amp}"])

    def test_same_file_never_shares_a_folder(self):
        for args, want in (((P_RF, P_RF), [f"{RF_HARD}_gpu0", f"{RF_HARD}_gpu1"]),
                           (("--seed0", "7", "--seed1", "7", P_RF, P_RF), [RUN_RF.format(7) + "_gpu0", RUN_RF.format(7) + "_gpu1"]),
                           (("--seed1", "1995", P_RF, P_RF), sorted([RF_HARD, RUN_RF.format(1995)]))):
            r, out, _ = self._run(*args, EVAL="0", BENCH="0")
            self.assertEqual(r.returncode, 0, r.stderr[-1500:])
            self.assertEqual(sorted(os.listdir(out)), want)

    def test_a_failed_run_is_skipped_and_the_other_one_post_processed(self):
        jobs = PRESETS["cub_rf_hard_pair1"]
        r, out, calls = self._run("--seed0", "1993", "--seed1", "1993", P_BASE, P_RF, STUB_FAIL=jobs[1][2])
        self.assertEqual(r.returncode, 1)
        self.assertIn("GPU1 FAILED", r.stderr)
        self.assertEqual((len(calls["eval"]), len(calls["bench"])), (1, 1))
        self.assertNotIn(jobs[1][2], calls["eval"][0] + calls["bench"][0])
        self.assertIn(f"  OK       {jobs[0][2]}", r.stdout)
        self.assertIn(f"  MISSING  {jobs[1][2]}", r.stdout)

    def test_bad_arguments_launch_nothing(self):
        for args, msg in ((("--seed0", "x1", P_RF), "seed must be an integer"), (("--seed1",), "seed must be an integer"),
                          (("--save-ca-stats", "deploy"), "--save-ca-stats must be")):
            r, _, calls = self._run(*args)
            self.assertEqual(r.returncode, 2, args)
            self.assertIn(msg, r.stderr, args)
            self.assertEqual(calls["main"], [])


# -------------------------------------------------------------------------- notebook
@unittest.skipUnless(os.path.isfile(ks.NB_PATH), "notebook not next to the repo")
class CubNotebookTests(unittest.TestCase):
    def setUp(self):
        self.cells = ["".join(c["source"]) for c in json.loads(ki._read(ks.NB_PATH))["cells"]]

    def _command(self, preset=None, pair=None):
        """The command Cell 5 launches, without launching it."""
        src = self.cells[4]
        if preset is not None:
            src, n = re.subn(r'(?m)^PRESET = "[^"]*"', f'PRESET = "{preset}"', src)
            self.assertEqual(n, 1)
        if pair is not None:
            src = re.sub(r"(?m)^PAIR = \d+", f"PAIR = {pair}", src)
        proc = mock.Mock(stdout=[], wait=lambda: 0)
        cwd = os.getcwd()
        os.chdir(REPO)
        try:
            with mock.patch.object(subprocess, "Popen", return_value=proc) as popen, \
                    contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, "cell5", "exec"), {"__name__": "cell5"})
        finally:
            os.chdir(cwd)
        return popen.call_args[0][0]

    def test_cells_parse_and_pin_the_repo(self):
        self.assertEqual(len(self.cells), 6)
        for i, src in enumerate(self.cells, 1):
            ast.parse(src, filename=f"cell{i}")
        self.assertRegex(self.cells[1], r'(?m)^REPO_COMMIT = "([0-9a-f]{40})?"$')
        self.assertIn('REPO_BRANCH = "main"', self.cells[1])
        self.assertIn("split_meta.json", self.cells[2])
        self.assertIn("USE_AMP = False", self.cells[4])

    @unittest.skipUnless(ki._bash_can_read_repo(), "needs a bash that can read the checkout")
    def test_every_preset_runs_on_two_gpus_in_two_folders(self):
        runner = CubRunnerTests()
        self.addCleanup(runner.doCleanups)
        for preset, jobs in PRESETS.items():
            with self.subTest(preset=preset):
                cmd = self._command(preset)
                self.assertEqual(cmd[:2], ["bash", REL_SCRIPT])
                runner._check_preset(cmd[2:], jobs)

    def test_empty_preset_falls_back_to_the_older_pairs(self):
        self.assertEqual(self._command("", 1), ["bash", REL_SCRIPT, "exps/cub/qkd_paper_ca_kaggle.json",
                                                "exps/cub/stiefel_c3a_fp32_kaggle.json"])
        self.assertEqual(self._command("", 2), ["bash", REL_SCRIPT, "exps/cub/stiefel_c3a_fp32_kaggle.json",
                                                "exps/cub/stiefel_c3a_2bit_kaggle.json"])

    def _report(self, broken=False):
        """Run Cell 6 on a fake baseline + rf_hard session; -> (text, verdict line per run)."""
        tmp = _tmp.tmpdir(self)
        out = os.path.join(tmp, "outputs")
        table = "%s 10 %s %s %s %s 0.40 0.60\n"
        bench = (table % (RUN_BASE.format(1993), "weighted_fusion", "n/a", 200.0, 4000.0)
                 + table % (RUN_RF.format(1993), "argmax", "on", 40.0, 800.0)
                 + table % (RUN_RF.format(1993), "argmax", "off", 80.0, 2400.0)
                 + f"{RUN_RF.format(1993)} 2.00x 3.00x 1.00e-05 0/0\n")          # comparison table, not a timing row
        for run, cfg, routing, acc in ((RUN_BASE.format(1993), P_BASE, "weighted_fusion", 89.0),
                                       (RUN_RF.format(1993), P_RF, "argmax", 90.0)):
            d, hard = os.path.join(out, run), cfg == P_RF
            os.makedirs(d)
            n = 9 if broken and hard else 10
            ki._write_json({"seed": 1993, "config": cfg, "top1_curve": [acc] * n, "final_accuracy": acc,
                            "average_accuracy": acc + 3, "forgetting": 4.0}, os.path.join(d, "metrics_seed1993.json"))
            top = {"as_trained": acc, "argmax": acc if hard else acc - 1, "uniform": 88.0, "oracle": 91.0, "backbone_only": 87.0}
            ki._write_json({"results": [{"mode": k, "top1": v, "routing_acc": 88.0 if k == "as_trained" else None}
                                        for k, v in top.items()]}, os.path.join(d, "eval_5modes.json"))
            log = ["=> use_amp: " + str(broken and hard), f"=> inference_routing: {routing}",
                   "=> ca_feature_source: " + ("legacy" if broken and hard else "trained_adapter")]
            if hard:
                log.append("=> router_freeze_in_adapter_training: True")
            for t in range(10):
                g = "1.200e-03" if broken and t == 4 else "0.000e+00"
                loss = "nan" if broken and hard and t == 7 else "0.03"
                log.append(f"Task {t}, Epoch 20/20 => Loss {loss} [CE 0.030, QKD 0.000, Sparse {0.0 if hard else 0.05:.3f}, "
                           "Route 0.000]" + (f" [Alpha_mean [1.0], QGTM_grad {g}]" if t else ""))
            with open(os.path.join(d, "train.log"), "w") as f:
                f.write("\n".join(log))
            with open(os.path.join(d, "benchmark.txt"), "w") as f:
                f.write(bench)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            exec(compile(self.cells[5].replace("/kaggle/working", ki._fwd(tmp)), "cell6", "exec"), {"__name__": "cell6"})
        self.assertTrue(os.path.isfile(os.path.join(tmp, "cub200_logs_and_eval.zip")))
        text = text.getvalue()
        verdicts = text.split("## 5. Health")[1].splitlines()
        return text, [next(l for l in verdicts if l.startswith(f"| {r.format(1993)} ")) for r in (RUN_BASE, RUN_RF)]

    def test_report_of_a_healthy_session(self):
        text, verdicts = self._report()
        for v in verdicts:
            self.assertTrue(v.endswith("| OK |"), v)
        self.assertIn("| T1-T9 |", verdicts[1])
        self.assertIn("QKD paper: A_avg 93.54 / A_B 90.12", text)
        self.assertRegex(text, r"034ef65, 3 seeds\): A_B 89\.35 ± 0\.10 \| .*oracle 90\.85 ± 0\.38")
        self.assertIn("rf_hard s1993 - older C3a s1993: A_B +0.65, A_avg -0.06, oracle +0.54", text)
        self.assertIn("rf_hard s1993 - baseline s1993: A_B +1.00, A_avg +1.00", text)
        self.assertIn("speed-up off / on | x2.00 | x3.00 |", text)

    def test_report_names_every_problem(self):
        _, (base, hard) = self._report(broken=True)
        self.assertTrue(base.endswith("| OK |"), base)
        for problem in ("9/10 tasks", "NaN/Inf", "use_amp=True", "ca_feature_source=legacy", "router not frozen", "NOT at T4"):
            self.assertIn(problem, hard)


if __name__ == "__main__":
    unittest.main()
