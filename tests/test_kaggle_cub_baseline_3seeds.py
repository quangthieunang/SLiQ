"""10-task CUB-200 baseline QKD + CA, 3 seeds, two Kaggle T4x2 sessions: the seed configs, the runner
scripts/kaggle_run_cub_baseline_3seeds_t4x2.sh (with a stub python) and the notebook next to the
repo.  CPU-only."""
import ast
import json
import os
import subprocess
import sys
import unittest
from unittest import mock

import torch

try:
    import test_kaggle_setup as ks
    import test_kaggle_c3a_configs as kc
    import test_kaggle_cub_c3a_3seeds as k3
    import _tmp
except ImportError:  # python -m unittest tests.test_kaggle_cub_baseline_3seeds
    from tests import test_kaggle_setup as ks
    from tests import test_kaggle_c3a_configs as kc
    from tests import test_kaggle_cub_c3a_3seeds as k3
    from tests import _tmp

REPO, BASH, SEEDS = ks.REPO, k3.BASH, (1993, 1994, 1995)
NAMES = {s: f"qkd_paper_ca_ta_s{s}_kaggle" for s in SEEDS}
RUN = {s: f"cub200_qkd_paper_ca_ta_s{s}" for s in SEEDS}
REL_SCRIPT = "scripts/kaggle_run_cub_baseline_3seeds_t4x2.sh"
NB_PATH = os.path.abspath(os.path.join(REPO, "..", "kaggle_train_cub200_baseline_3seeds_t4x2.ipynb"))
# what makes C3a a different method; every other key must agree between baseline and C3a
METHOD = set(kc.C3A) - {"method_variant"} | {
    "inference_routing", "argmax_fast_path", "stiefel_use_nonlinearity", "use_adaptive_bit_loading",
    "dynamic_k_metric", "dynamic_k_probe_batches", "dynamic_k_levels", "dynamic_k_thresholds",
    "dynamic_k_init", "dynamic_k_self_calibrate"}
_cfg, _read, _fwd, _diff = k3._cfg, k3._read, k3._fwd, k3._diff


class BaselineSeedConfigTests(unittest.TestCase):
    def test_seed_files_differ_only_in_seed(self):
        ref = _cfg(NAMES[1993])
        for s in SEEDS:
            c = _cfg(NAMES[s])
            self.assertEqual(c["seed"], [s])
            self.assertEqual(_diff(ref, c), set() if s == 1993 else {"seed"}, s)
        self.assertEqual(_diff(ref, _cfg("qkd_paper_ca_kaggle")), {"prefix", "_note"})

    def test_fair_to_the_finished_c3a_runs(self):
        want = {"use_amp": False, "classifier_alignment": True, "ca_feature_source": "trained_adapter",
                "ca_cov_offload": True, "save_ca_stats": "separate", "save_final_checkpoint": True}
        for s in SEEDS:
            base, c3a = _cfg(NAMES[s]), _cfg(k3.NAMES[s])
            self.assertEqual({k: base[k] for k in want}, want)
            # "auto" (absent key) resolves to trained_adapter for paper_qkd
            self.assertLessEqual(_diff(base, c3a) - {"prefix", "_note", "ca_feature_source"}, METHOD, s)
            self.assertIn(c3a.get("ca_feature_source", "auto"), ("auto", "trained_adapter"))
            self.assertNotIn("adapter_type", base)
            self.assertNotIn("max_tasks_to_run", base)

    def test_config_builds_the_bottleneck_baseline(self):
        from functools import partial
        from torch import nn
        from backbone import vit_quan_adapter as vq
        from models.quan_adapter import Learner

        def fake_vit(pretrained=False, **kw):                 # no pretrained checkpoint needed
            kw.pop("checkpoint_path", None)
            return vq.VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
                                        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kw)

        args = _cfg(NAMES[1994])
        args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": 1994,
                     "device": [torch.device("cpu")], "config": NAMES[1994]})
        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", fake_vit):
            learner = Learner(args)
        bb = learner._network.backbone
        self.assertIsNotNone(bb.qgtm)
        self.assertIsNone(bb.svd_free_qgtm)
        self.assertEqual((learner.ca_feature_source, learner.save_ca_stats, learner.ca_cov_offload),
                         ("trained_adapter", "separate", True))
        self.assertFalse(learner.use_amp or bb.use_amp)


# the C3a stub plus the ablation call (writes --json); it already fakes main.py / eval / benchmark
STUB = k3.STUB.replace(
    '    shift; echo "run tasks routing"',
    '    shift; js=""; prev=""\n'
    '    for x in "$@"; do [ "$prev" = "--json" ] && js="$x"; prev="$x"; done\n'
    '    [ -n "$js" ] && { [ -n "${STUB_ABL_FAIL:-}" ] && exit 6; echo "{}" > "$js"; echo "ablation row"; exit 0; }\n'
    '    echo "run tasks routing"')


def _repo_bash():
    return k3._bash_can_read_repo()


@unittest.skipUnless(_repo_bash(), "needs a bash that can read the checkout")
class BaselineRunnerTests(unittest.TestCase):
    def _run(self, *args, tmp=None, split_meta=True, **extra):
        tmp = tmp or _tmp.tmpdir(self)
        data = os.path.join(tmp, "cub")
        for split in ("train", "test"):
            os.makedirs(os.path.join(data, split, "001.A"), exist_ok=True)
        if split_meta:
            with open(os.path.join(data, "split_meta.json"), "w") as f:
                f.write('{"dataset": "cub200"}')
        stub = os.path.join(tmp, "stub_python")
        with open(stub, "w", newline="\n") as f:
            f.write(STUB)
        os.chmod(stub, 0o755)
        env = dict(os.environ, OUT_ROOT=_fwd(os.path.join(tmp, "out")), TORCH_HOME=_fwd(os.path.join(tmp, "t")),
                   HF_HOME=_fwd(os.path.join(tmp, "h")), CUB_DATA_DIR=_fwd(data), PYTHON=_fwd(stub), POLL="1",
                   STUB_LOG=_fwd(os.path.join(tmp, "calls.log")), STUB_REAL_PY=_fwd(sys.executable), **extra)
        r = subprocess.run([BASH, REL_SCRIPT, *args], env=env, cwd=REPO, capture_output=True, text=True, timeout=180)
        log = os.path.join(tmp, "calls.log")
        return r, os.path.join(tmp, "out"), (_read(log).splitlines() if os.path.isfile(log) else []), tmp

    def _ckpts(self, *rel):
        d = _tmp.tmpdir(self)
        for p in rel:
            os.makedirs(os.path.dirname(os.path.join(d, p)), exist_ok=True)
            with open(os.path.join(d, p), "w") as f:
                f.write("ckpt")
        return d

    def test_syntax_lf_and_kaggle_environment(self):
        r = subprocess.run([BASH, "-n", REL_SCRIPT], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(REPO, *REL_SCRIPT.split("/")), "rb") as f:
            raw = f.read()
        self.assertNotIn(b"\r", raw)
        for k in ("OMP_NUM_THREADS=2", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "nvidia-smi --query-gpu",
                  "scripts/prefetch_pretrained.py"):
            self.assertIn(k, raw.decode("utf-8"))

    def test_bad_arguments_launch_nothing(self):
        empty = _fwd(self._ckpts("x/readme.txt"))
        only_base = _fwd(self._ckpts("cub200_qkd_paper_ca_ta_s1993/final_seed1993.pt"))
        for args, msg in (((), "--session must be"), (("--session", "3"), "--session must be"),
                          (("--session",), "--session must be"),
                          (("--session", "1", "--gpu1-config", "x.json"), "only for --session 2"),
                          (("--session", "2", "--gpu1-config", "exps/cub/nope.json"), "config not found"),
                          (("--session", "2", "--gpu1-config", "exps/inr/qkd_paper_ca_kaggle.json"), "not a CUB config"),
                          (("--session", "2", "--gpu1-config", f"exps/cub/{NAMES[1995]}.json"), "both GPUs would write"),
                          (("--session", "2", "--c3a-ckpt-dir", empty + "/none"), "--c3a-ckpt-dir not found"),
                          (("--session", "2", "--c3a-ckpt-dir", empty), "no C3a final_seed"),
                          (("--session", "2", "--c3a-ckpt-dir", only_base), "no C3a final_seed"),
                          (("--bogus",), "unknown argument")):
            r, _, calls, _ = self._run(*args)
            self.assertEqual(r.returncode, 2, (args, r.stderr))
            self.assertIn(msg, r.stderr, args)
            self.assertEqual(calls, [], args)

    def test_session_1_trains_two_seeds_in_parallel_then_postprocesses_on_gpu0(self):
        r, out, calls, tmp = self._run("--session", "1")
        self.assertEqual(r.returncode, 0, r.stdout[-2500:] + r.stderr[-1500:])
        self.assertEqual(sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))),
                         [RUN[1993], RUN[1994]])
        kind = ["prefetch" if "prefetch" in c else "main" if " main.py " in c else "eval" if "eval_checkpoint" in c
                else "bench" for c in calls]
        self.assertEqual(kind, ["prefetch", "main", "main", "eval", "eval", "bench", "bench"])
        for gpu, s in enumerate((1993, 1994)):
            m = [c for c in calls if " main.py " in c and f"exps/cub/{NAMES[s]}.json" in c]
            self.assertEqual(len(m), 1)
            self.assertTrue(m[0].startswith(f"CVD={gpu} ") and m[0].endswith("--no-amp"), m)
            self.assertIn(f"--output-dir {_fwd(out)}/{RUN[s]} ", m[0])
            d = os.path.join(out, RUN[s])
            ev = json.loads(_read(os.path.join(d, f"eval_5modes_seed{s}.json")))
            self.assertEqual(ev["modes"], "as_trained,argmax,uniform,oracle,backbone_only")
            meta = json.loads(_read(os.path.join(d, "run_meta.json")))
            self.assertEqual((meta["session"], meta["gpu"], meta["seed"], meta["use_amp"]), (1, gpu, s, False))
            self.assertIn(RUN[s] + " 10 ", _read(os.path.join(d, "benchmark.txt")))
            self.assertIn(RUN[s] + " 10 ", _read(os.path.join(out, "benchmark.txt")))
            self.assertIn(f"[check] {RUN[s]}: eval as_trained = 89.35 | training A_B = 89.35", r.stdout)
        post = [c for c, k in zip(calls, kind) if k in ("eval", "bench")]
        self.assertTrue(all(c.startswith("CVD=0 ") and "--device cuda:0" in c for c in post))
        self.assertFalse(any("--inference-routing" in c for c in post))     # the baseline keeps its own routing
        self.assertEqual(_read(os.path.join(out, "split_meta.json")), '{"dataset": "cub200"}')
        self.assertEqual(r.stdout.count("[ok]"), 2 * 5 + 2)
        self.assertNotIn("[MISSING]", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(out, "c3a_fast_path_ablation.txt")))

        # same OUT_ROOT again: nothing is retrained; --force retrains
        for extra, n in (((), 0), (("--force",), 2)):
            os.remove(os.path.join(tmp, "calls.log"))
            r, _, calls, _ = self._run("--session=1", *extra, tmp=tmp)
            self.assertEqual(r.returncode, 0, r.stderr[-1500:])
            self.assertEqual(sum(" main.py " in c for c in calls), n)

    def test_session_2_single_gpu_and_fast_path_ablation(self):
        # C3a files nested, next to a baseline file of the same name that must not be picked
        d = self._ckpts(*(f"outputs/cub200_c3a_argmax_s{s}/final_seed{s}.pt" for s in SEEDS),
                        "outputs/cub200_qkd_paper_ca_ta_s1993/final_seed1993.pt")
        r, out, calls, _ = self._run("--session", "2", "--c3a-ckpt-dir", _fwd(d))
        self.assertEqual(r.returncode, 0, r.stdout[-2500:] + r.stderr[-1500:])
        mains = [c for c in calls if " main.py " in c]
        self.assertEqual(len(mains), 1)
        self.assertTrue(mains[0].startswith("CVD=0 ") and NAMES[1995] in mains[0])
        abl = calls[-1]                                                      # after training, eval and benchmark
        self.assertTrue(abl.startswith("CVD=0 ") and "--argmax-fast-path both" in abl, abl)
        self.assertIn("--config exps/cub/stiefel_c3a_fp32_argmax_s{seed}_kaggle.json", abl)
        self.assertEqual(abl.count("/cub200_c3a_argmax_s"), 3)
        self.assertNotIn("qkd_paper", abl)
        self.assertNotIn("--amp", abl)
        self.assertIn("ablation row", _read(os.path.join(out, "c3a_fast_path_ablation.txt")))
        self.assertTrue(os.path.isfile(os.path.join(out, "c3a_fast_path_ablation.json")))
        self.assertEqual(r.stdout.count("[ok]"), 5 + 2 + 2)

    def test_session_2_flat_partial_checkpoints_and_gpu1_job(self):
        d = self._ckpts("final_seed1993.pt", "final_seed1995.pt")
        r, out, calls, _ = self._run("--session", "2", "--c3a-ckpt-dir", _fwd(d), "--gpu1-config",
                                     f"exps/cub/{k3.NAMES[1993]}.json")
        self.assertEqual(r.returncode, 0, r.stdout[-2500:] + r.stderr[-1500:])
        self.assertIn("no C3a final_seed1994.pt", r.stderr)
        self.assertEqual(calls[-1].count("/final_seed"), 2)
        extra = "cub200_stiefel_c3a_fp32_argmax_s1993"
        self.assertTrue(any(c.startswith("CVD=1 ") and " main.py " in c and f"/{extra} " in c for c in calls), calls)
        bench = [c for c in calls if "benchmark_checkpoints" in c and "--json" not in c]
        self.assertEqual(["--inference-routing argmax" in c for c in bench], [False, True])

    def test_failures_are_reported(self):
        r, _, calls, _ = self._run("--session", "1", STUB_FAIL_SEED="1994")
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAILED: GPU1 seed 1994", r.stderr)
        self.assertEqual(sum("eval_checkpoint" in c for c in calls), 1)      # the other seed is still evaluated
        self.assertIn("[MISSING]", r.stdout)
        r, _, _, _ = self._run("--session", "2", STUB_EVAL_FAIL="1")
        self.assertEqual(r.returncode, 4)
        d = self._ckpts("final_seed1993.pt")
        r, _, _, _ = self._run("--session", "2", "--c3a-ckpt-dir", _fwd(d), STUB_ABL_FAIL="1")
        self.assertEqual(r.returncode, 4)
        self.assertIn("fast-path ablation failed", r.stderr)
        r, _, _, _ = self._run("--session", "2", split_meta=False)           # data prepared by an older script
        self.assertEqual(r.returncode, 4)
        self.assertIn("[MISSING] split_meta.json", r.stdout)


class BaselineNotebookTests(unittest.TestCase):
    @unittest.skipUnless(os.path.isfile(NB_PATH), "notebook not next to the repo")
    def test_six_valid_code_cells(self):
        code = ["".join(c["source"]) for c in json.loads(_read(NB_PATH))["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 6)
        for i, src in enumerate(code, 1):
            ast.parse(src, filename=f"cell{i}")
        self.assertIn('REPO_BRANCH = "Quang"', code[1])
        self.assertIn("scripts/prepare_cub_kaggle.py", code[2])
        self.assertIn("split_meta.json", code[2])
        self.assertIn("SESSION = 1", code[4])
        self.assertIn('C3A_CKPT_DIR = ""', code[4])
        self.assertIn(REL_SCRIPT, code[4])
        for ref in ("c3a_fast_path_ablation", "eval_5modes_seed", "benchmark.txt", "split_meta.json", "ZIP_DEFLATED"):
            self.assertIn(ref, code[5])


if __name__ == "__main__":
    unittest.main()
