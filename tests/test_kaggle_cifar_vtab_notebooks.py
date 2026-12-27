"""The CIFAR-100 and VTAB Kaggle notebooks next to the repo: structure, the runtime projection of Cell 4, the
command of Cell 5 (run through the real runner with a stub python) and the report of Cell 6.  CPU-only."""
import ast
import contextlib
import glob
import io
import json
import os
import re
import subprocess
import time
import unittest
from unittest import mock

try:
    import test_kaggle_cifar_vtab as kit
    import test_kaggle_inr_configs as ki
    import _tmp
except ImportError:  # python -m unittest tests.test_kaggle_cifar_vtab_notebooks
    from tests import test_kaggle_cifar_vtab as kit
    from tests import test_kaggle_inr_configs as ki
    from tests import _tmp

REPO, KITS, SEEDS = kit.REPO, kit.KITS, kit.SEEDS
BASE_TA, RF_HARD = kit.BASE_TA, kit.RF_HARD
_path, _rel, _run_name = kit._path, kit._rel, kit._run_name


def _nb(ds):
    return os.path.abspath(os.path.join(REPO, "..", KITS[ds]["nb"]))


@unittest.skipUnless(all(os.path.isfile(_nb(ds)) for ds in KITS), "notebooks not next to the repo")
class NotebookTests(unittest.TestCase):
    def _cells(self, ds):
        nb = json.loads(ki._read(_nb(ds)))
        self.assertEqual([c["cell_type"] for c in nb["cells"]], ["code"] * 6)
        return ["".join(c["source"]) for c in nb["cells"]]

    def test_six_cells_that_parse(self):
        for ds, info in KITS.items():
            cells = self._cells(ds)
            for i, src in enumerate(cells, 1):
                ast.parse(src, filename=f"{ds} cell{i}")
                self.assertTrue(src.startswith(f"# Cell {i} "), (ds, i))
                self.assertNotRegex(src, r"(?m)^\s*(!\S|%[A-Za-z])")
            self.assertRegex(cells[1], r'(?m)^REPO_COMMIT = "([0-9a-f]{40})?"')
            for path in re.findall(r'"((?:scripts|exps)/[^"]+)"', cells[1]):
                self.assertTrue(os.path.isfile(os.path.join(REPO, path)), path)
            for pat in re.findall(r'"(test_\w+\.py)"', cells[3]):
                self.assertTrue(os.path.isfile(os.path.join(REPO, "tests", pat)), pat)
            self.assertIn("split_meta.json", cells[2])
            self.assertRegex(cells[3], rf"(?m)^PROBE_AMP = {info['amp']}\b")
            self.assertRegex(cells[4], rf"(?m)^USE_AMP = {info['amp']}\b")
            self.assertRegex(cells[4], r'(?m)^SAVE_CA_STATS = "none"')
            for ref in info["paper"]:
                self.assertIn(ref, cells[5])

    def test_no_notebook_inside_the_repo(self):
        self.assertEqual([f for f in glob.glob(os.path.join(REPO, "**", "*.ipynb"), recursive=True)], [])

    def _cell4_namespace(self, ds):
        keep = [n for n in ast.parse(self._cells(ds)[3]).body if isinstance(n, ast.FunctionDef)
                or (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in ("CAL", "EVAL_SPEEDUP"))]
        ns = {}
        exec(compile(ast.Module(body=keep, type_ignores=[]), "cell4", "exec"), ns)
        return ns

    def test_projection_reproduces_the_finished_imagenet_r_runs(self):
        """Measured on Kaggle (AMP, 24,002 / 5,998 images, 10 x 20 epochs), seed 1993: Base-TA 118.1 img/s at Task 0,
        adapter 3.28 h, run 3.73 h; rf_hard 94.5 img/s, 2.29 h, 2.57 h."""
        for ds in KITS:
            p = self._cell4_namespace(ds)["project_hours"]
            for method, thr, adapter, run in (("base", 118.1, 3.28, 3.73), ("rf_hard", 94.5, 2.29, 2.57)):
                r = p(method, thr, 24002, 5998, 10, 20, True)
                self.assertLess(abs(r["adapter_h"] / adapter - 1), 0.15, (method, r))
                self.assertLess(abs(r["train_h"] / run - 1), 0.20, (method, r))

    def test_projection_uses_the_real_images_tasks_and_seeds(self):
        ns = self._cell4_namespace("vtab")
        p, session = ns["project_hours"], ns["session_hours"]
        a, b = p("rf_hard", 40.0, 1800, 8600, 5, 20, False), p("rf_hard", 40.0, 3600, 8600, 5, 20, False)
        self.assertAlmostEqual(b["adapter_h"], 2 * a["adapter_h"])
        self.assertAlmostEqual(a["adapter_h"], 20 * 360 / 40 * (1 + 4 * 2.07) / 3600)
        proj = {"base": p("base", 40.0, 1800, 8600, 5, 20, False), "rf_hard": a}
        one, three = (session(proj, ["base"] * n, ["rf_hard"] * n) for n in (1, 3))
        self.assertAlmostEqual(three, 3 * one)
        self.assertAlmostEqual(one, max(proj["base"]["train_h"], a["train_h"]) + proj["base"]["post_h"] + a["post_h"])

    def _command(self, ds, edits=(), **ns):
        """The command Cell 5 launches, without launching it."""
        src = self._cells(ds)[4]
        for pat, new in edits:
            src, n = re.subn(pat, new, src)
            self.assertEqual(n, 1, pat)
        proc, cwd = mock.Mock(stdout=[], wait=lambda: 0), os.getcwd()
        os.chdir(REPO)
        try:
            with mock.patch.object(subprocess, "Popen", return_value=proc) as popen, \
                    mock.patch.dict(os.environ, {KITS[ds]["env"]: "DATA"}), contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, "cell5", "exec"), {"__name__": "cell5", "NOTEBOOK_T0": time.time(), **ns})
        finally:
            os.chdir(cwd)
        return popen.call_args[0][0]

    @unittest.skipUnless(ki._bash_can_read_repo(), "needs a bash that can read the checkout")
    def test_cell5_commands_run(self):
        runner = kit.RunnerTests()
        self.addCleanup(runner.doCleanups)

        def launch(ds, cmd):
            self.assertEqual(cmd[:2], ["bash", _rel(ds)])
            i = cmd.index("--data-path")
            self.assertEqual(cmd[i + 1], "DATA")
            return runner._run(ds, *cmd[2:i], *cmd[i + 2:])          # _run passes its own data folder
        runner._check("vtab", launch("vtab", self._command("vtab")),
                      [(0, BASE_TA, s) for s in SEEDS] + [(1, RF_HARD, s) for s in SEEDS], False)
        runner._check("cifar", launch("cifar", self._command("cifar")), [(0, BASE_TA, 1993), (1, RF_HARD, 1993)], True)
        self.assertIn("base_23", self._command("cifar", [(r'(?m)^PRESET = "pair1"', 'PRESET = "base_23"')]))

    def test_cell5_refuses_a_session_projected_beyond_the_limit(self):
        proj = {m: {"train_h": 6.0, "post_h": 0.5} for m in ("base", "rf_hard")}
        for ds, ok in (("cifar", True), ("vtab", False)):            # 6 + 1 h; 3 x 6 + 3 h
            ns = {"proj": proj, "session_hours": self._cell4_namespace(ds)["session_hours"]}
            if ok:
                self._command(ds, **ns)
            else:
                with self.assertRaisesRegex(AssertionError, "12 h limit"):
                    self._command(ds, **ns)
                self._command(ds, [(r"(?m)^FORCE_RUN = False", "FORCE_RUN = True")], **ns)

    def test_cell3_cifar_writes_split_meta(self):
        tmp = _tmp.tmpdir(self)

        class Fake:
            def __init__(self, root, train, download):
                os.makedirs(os.path.join(root, "cifar-100-python"), exist_ok=True)
                with open(os.path.join(root, "cifar-100-python", "train" if train else "test"), "w") as f:
                    f.write("x")
                self.targets, self.classes = [i % 100 for i in range(50000 if train else 10000)], list(range(100))

            def __len__(self):
                return len(self.targets)
        src = self._cells("cifar")[2].replace("/kaggle/working", ki._fwd(tmp))
        with mock.patch("torchvision.datasets.CIFAR100", Fake), mock.patch.dict(os.environ), \
                contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, "cell3", "exec"), {"__name__": "cell3"})
        meta = json.loads(ki._read(os.path.join(tmp, "data", "cifar100", "split_meta.json")))
        self.assertEqual([meta[k] for k in ("num_classes", "train_images", "test_images", "min_train_per_class")],
                         [100, 50000, 10000, 500])

    def _report(self, ds, seeds, broken=None, skip=None):
        """Cell 6 on fake runs of both methods -> (text, raised assertion or None)."""
        info, tmp = KITS[ds], _tmp.tmpdir(self)
        out, n_tasks = os.path.join(tmp, "outputs"), info["tasks"]
        jobs = [(_run_name(ds, c, s), c, s) for c in (BASE_TA, RF_HARD) for s in seeds]
        meta = {"git_commit": "abc", "split_meta": {"num_classes": info["classes"], "train_images": 1, "test_images": 2},
                "jobs": [{"run": r} for r, _, _ in jobs]}
        os.makedirs(out)
        ki._write_json(meta, os.path.join(out, "run_meta.json"))
        for run, c, seed in jobs:
            d, hard, bad = os.path.join(out, run), c == RF_HARD, run == broken
            os.makedirs(d)
            if run == skip:
                continue
            acc = (91.0 if hard else 90.0) + (seed - 1994)
            n = n_tasks - bad
            ki._write_json(meta, os.path.join(d, "run_meta.json"))
            ki._write_json({"seed": seed, "config": _path(ds, c), "top1_curve": [acc] * n, "final_accuracy": acc,
                            "average_accuracy": acc + 3, "forgetting": 4.0}, os.path.join(d, f"metrics_seed{seed}.json"))
            top = {"as_trained": acc, "argmax": acc - (not hard) - bad, "uniform": 88.0, "oracle": 95.0, "backbone_only": 87.0}
            ki._write_json({"results": [{"mode": k, "top1": v, "routing_acc": 80.0 if k == "as_trained" else None}
                                        for k, v in top.items()]}, os.path.join(d, "eval_5modes.json"))
            log = [f"=> use_amp: {info['amp'] != bad}", "=> ca_feature_source: trained_adapter",
                   f"=> inference_routing: {'argmax' if hard else 'weighted_fusion'}"]
            log += ["=> router_freeze_in_adapter_training: True", "=> teacher_routing: argmax"] if hard else []
            for t in range(n_tasks):
                g = "1.200e-03" if bad and t == 2 else "0.000e+00"
                log.append(f"Task {t}, Epoch 20/20 => Loss {'nan' if bad else '0.2'} [CE 0.030, QKD 0.000, Sparse "
                           f"{0.0 if hard else 1.0:.3f}, Route 0.000]" + (f" [Alpha_mean [1.0], QGTM_grad {g}]" if t else ""))
            with open(os.path.join(d, "train.log"), "w") as f:
                f.write("\n".join(log))
            with open(os.path.join(d, "benchmark.txt"), "w") as f:
                f.write(f"{run} {n_tasks} {'argmax on' if hard else 'weighted_fusion n/a'} {40.0 if hard else 100.0} 800.0 0.40 0.60\n")
        text, err = io.StringIO(), None
        with contextlib.redirect_stdout(text):
            try:
                exec(compile(self._cells(ds)[5].replace("/kaggle/working", ki._fwd(tmp)), "cell6", "exec"), {"__name__": "cell6"})
            except AssertionError as e:
                err = str(e)
        self.assertTrue(os.path.isfile(os.path.join(out, f"summary_{info['out']}.md")))
        self.assertTrue(os.path.isfile(os.path.join(tmp, f"{info['out']}_logs_and_eval.zip")))
        return text.getvalue(), err

    @staticmethod
    def _verdict(text, run):
        return next(l for l in text.split("## 5. Health")[1].splitlines() if l.startswith(f"| {run} "))

    def test_cell6_healthy_vtab_session_has_the_three_seed_table(self):
        text, err = self._report("vtab", SEEDS)
        self.assertIsNone(err)
        for s in SEEDS:
            for c in (BASE_TA, RF_HARD):
                self.assertTrue(self._verdict(text, _run_name("vtab", c, s)).endswith("| OK |"), text)
        self.assertIn("| T1-T4 |", self._verdict(text, _run_name("vtab", RF_HARD, 1993)))
        self.assertIn("| A_B | 90.00 ± 1.00 (n=3) | 91.00 ± 1.00 (n=3) | 1.00 ± 0.00 (n=3) | 92.20 |", text)
        self.assertIn("| eval oracle | 95.00 ± 0.00 (n=3) |", text)
        self.assertIn("| ms/img b=1 | 100.00 ± 0.00 (n=3) | 40.00 ± 0.00 (n=3) | -60.00 ± 0.00 (n=3) |", text)
        self.assertIn("QKD paper: A_avg 95.81 / A_B 92.20", text)

    def test_cell6_healthy_cifar_pair(self):
        text, err = self._report("cifar", (1993,))
        self.assertIsNone(err)
        self.assertIn("| T1-T9 |", self._verdict(text, _run_name("cifar", RF_HARD, 1993)))
        self.assertIn("| A_B | 89.00 (n=1) | 90.00 (n=1) | 1.00 (n=1) | 90.20 |", text)
        self.assertIn("QKD paper: A_avg 94.08 / A_B 90.20", text)

    def test_cell6_names_every_problem(self):
        run = _run_name("cifar", RF_HARD, 1993)
        text, _ = self._report("cifar", (1993,), broken=run)
        for problem in ("9/10 tasks", "NaN/Inf", "use_amp=False", "argmax 89.00 != final 90.00", "NOT at T2"):
            self.assertIn(problem, self._verdict(text, run))
        self.assertTrue(self._verdict(text, _run_name("cifar", BASE_TA, 1993)).endswith("| OK |"))
        gone = _run_name("vtab", BASE_TA, 1995)
        text, err = self._report("vtab", SEEDS, skip=gone)
        self.assertIn(f"NOT FINISHED: {gone}", text)
        self.assertIn(gone, err)                                     # raised only after the report was written
        self.assertIn("(n=2)", text)


if __name__ == "__main__":
    unittest.main()
