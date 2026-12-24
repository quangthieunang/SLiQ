"""10-task CUB-200 C3a FP32 argmax, 3 seeds on Kaggle T4x2: the seed configs, the two-wave runner
scripts/kaggle_run_cub_c3a_3seeds_t4x2.sh (with a stub python) and the notebook next to the repo.
CPU-only."""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from unittest import mock

import torch

try:
    import test_kaggle_setup as ks
    import test_kaggle_c3a_configs as kc
    import _tmp
except ImportError:  # python -m unittest tests.test_kaggle_cub_c3a_3seeds
    from tests import test_kaggle_setup as ks
    from tests import test_kaggle_c3a_configs as kc
    from tests import _tmp

REPO = ks.REPO
SEEDS = (1993, 1994, 1995)
NAMES = {s: f"stiefel_c3a_fp32_argmax_s{s}_kaggle" for s in SEEDS}
BASE_FP32 = "stiefel_c3a_fp32_kaggle"
# keys (and values) a seed config may change w.r.t. the verified C3a FP32 config
DELTA = {"inference_routing": "argmax", "save_ca_stats": "separate",
         "argmax_fast_path": True, "benchmark_inference": "final"}
LOCKED = {"ca_cov_offload": True, "ca_feature_source": "trained_adapter", "dataset": "cub", "init_cls": 20, "increment": 20, "batch_size": 32, "epochs": 20, "device": ["0"],
          "num_workers": 2, "use_amp": False, "stiefel_qr_reorth": True, "use_dynamic_k": False,
          "use_adaptive_bit_loading": False, "use_lie_algebra_fusion": True, "use_lie_fusion_eval": True,
          "lie_detach_alpha": True, "router_center_features": True, "router_fix_spectral": True,
          "router_use_proto_affinity": True, "router_learnable_temp": True, "router_alignment": True,
          "router_align_epochs": 10, "inference_routing": "argmax", "classifier_alignment": True,
          "stiefel_rank": 8, "stiefel_intrinsic_rank": 4, "save_final_checkpoint": True}
REL_SCRIPT = "scripts/kaggle_run_cub_c3a_3seeds_t4x2.sh"
SCRIPT = os.path.join(REPO, *REL_SCRIPT.split("/"))
NB_PATH = os.path.abspath(os.path.join(REPO, "..", "kaggle_train_cub200_c3a_3seeds_t4x2.ipynb"))
RUN = {s: f"cub200_c3a_argmax_s{s}" for s in SEEDS}


def _cfg(name):
    with open(os.path.join(REPO, "exps", "cub", name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _fwd(p):
    return p.replace("\\", "/")


def _diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k, object()) != b.get(k, object())}


# --------------------------------------------------------------------------- configs
class SeedConfigTests(unittest.TestCase):
    def test_seed_configs_differ_only_in_seed_and_prefix(self):
        cfgs = {s: _cfg(NAMES[s]) for s in SEEDS}
        for s, c in cfgs.items():
            self.assertEqual(c["seed"], [s])
            self.assertEqual(c["prefix"], NAMES[s])
        for s in SEEDS[1:]:
            self.assertEqual(_diff(cfgs[SEEDS[0]], cfgs[s]), {"seed", "prefix"}, s)

    def test_training_hyperparameters_are_the_verified_c3a_fp32(self):
        base = _cfg(BASE_FP32)
        for s in SEEDS:
            c = _cfg(NAMES[s])
            expected = set(DELTA) | {"prefix", "_note"} | ({"seed"} if [s] != base["seed"] else set())
            self.assertEqual(_diff(base, c), expected, s)
            for k, v in DELTA.items():
                self.assertEqual(c[k], v, (s, k))
            for k, v in kc.C3A.items():
                self.assertEqual(c[k], v, (s, k))

    def test_locked_flags_full_10_tasks(self):
        for s in SEEDS:
            c = _cfg(NAMES[s])
            for k, v in LOCKED.items():
                self.assertEqual(c[k], v, (s, k))
            self.assertNotIn("max_tasks_to_run", c)
            self.assertNotIn("max_tasks", c)

    def test_keys_are_consumed_and_prefixes_unique(self):
        src = ks._source_text()
        legacy = set(ks._cfg("qkd_paper"))
        for s in SEEDS:
            for key in _cfg(NAMES[s]):
                if key.startswith("_") or key in legacy:
                    continue
                self.assertTrue(re.search(r"""["']%s["']""" % re.escape(key), src), (s, key))
        d = os.path.join(REPO, "exps", "cub")
        # logs / outputs are named <prefix>_<seed>: per-seed files may share a prefix, never prefix + seed
        cfgs = [json.loads(_read(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith(".json")]
        runs = [(c["prefix"], seed) for c in cfgs for seed in c["seed"]]
        self.assertEqual(len(runs), len(set(runs)))

    def test_older_configs_untouched(self):
        base = _cfg(BASE_FP32)
        self.assertEqual((base["prefix"], base["inference_routing"], base["benchmark_inference"]),
                         (BASE_FP32, "weighted_fusion", True))
        self.assertNotIn("save_ca_stats", base)
        self.assertEqual(ks._cfg("qkd_paper")["prefix"], "qkd_paper")

    def test_every_seed_config_builds_a_learner(self):
        from backbone import vit_quan_adapter as vq
        from functools import partial
        from torch import nn
        from models.quan_adapter import Learner

        def fake_vit(pretrained=False, **kw):                 # no pretrained checkpoint needed
            kw.pop("checkpoint_path", None)
            return vq.VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
                                        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kw)

        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", fake_vit):
            for s in SEEDS:
                args = _cfg(NAMES[s])
                args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": s,
                             "device": [torch.device("cpu")], "config": NAMES[s]})
                learner = Learner(args)
                bb = learner._network.backbone
                self.assertEqual(bb.head.out_features, 200)
                self.assertEqual(bb.inference_routing, "argmax")
                self.assertTrue(bb.argmax_fast_path and bb.use_lie_fusion_eval and bb.use_lie_algebra_fusion)
                self.assertTrue(bb.stiefel_qr_reorth and bb.lie_detach_alpha)
                self.assertFalse(learner.use_amp or bb.use_amp or bb.use_bit_loading)
                self.assertEqual(learner.save_ca_stats, "separate")
                self.assertTrue(learner.ca_cov_offload and learner.router_alignment)
                self.assertIsNone(bb.qgtm)
                self.assertEqual(sum(p.numel() for p in bb.svd_free_qgtm.parameters()), 71)


# --------------------------------------------------------------------- runner script
BASH = shutil.which("bash")   # absolute: a bare "bash" on Windows can resolve to WSL (drops the env)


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
# stand-in for python: records the call and fakes the outputs of main.py / eval / benchmark;
# "python -" (the runner's argmax-vs-A_B check) runs on the real interpreter
[ "$1" = "-" ] && exec "$STUB_REAL_PY" "$@"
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
    [ -n "$seed" ] || seed="$(tr -d ' \t\r\n' < "$cfg" | sed -n 's/.*"seed":\[\([0-9]*\).*/\1/p')"
    mkdir -p "$out"
    printf 'x => CNN top1 curve: [np.float64(96.8), np.float64(%s)]\n' "${STUB_AB:-89.35}" > "$out/train.log"
    [ "$seed" = "${STUB_FAIL_SEED:-none}" ] && exit 7
    echo "{\"seed\": $seed, \"top1_curve\": [96.8, ${STUB_AB:-89.35}], \"final_accuracy\": ${STUB_AB:-89.35}}" \
      > "$out/metrics_seed$seed.json"
    echo ckpt > "$out/final_seed$seed.pt"; exit 0 ;;
  scripts/eval_checkpoint.py)
    shift; o=""; m=""
    while [ $# -gt 0 ]; do
      case "$1" in --out) o="$2"; shift ;; --modes) m="$2"; shift ;; esac; shift
    done
    [ -n "${STUB_EVAL_FAIL:-}" ] && exit 5
    a="${STUB_ARGMAX:-89.35}"
    echo "{\"modes\": \"$m\", \"results\": [{\"mode\": \"as_trained\", \"top1\": $a}, {\"mode\": \"argmax\", \"top1\": $a}]}" > "$o"
    echo "eval done"; exit 0 ;;
  scripts/benchmark_checkpoints.py)
    shift; echo "run tasks routing"; echo "$(basename "$1") 10 argmax on 40.00 430.0 0.62 1.10"; exit 0 ;;
esac
exit 9
"""


@unittest.skipUnless(_bash_can_read_repo(), "needs a bash that can read the checkout")
class RunnerScriptTests(unittest.TestCase):
    def _env(self, tmp, data=True, **extra):
        data_dir = os.path.join(tmp, "cub")
        if data:
            for split in ("train", "test"):
                os.makedirs(os.path.join(data_dir, split, "001.A"), exist_ok=True)
        stub = os.path.join(tmp, "stub_python")
        with open(stub, "w", newline="\n") as f:
            f.write(STUB)
        os.chmod(stub, 0o755)
        env = dict(os.environ, OUT_ROOT=_fwd(os.path.join(tmp, "out")), TORCH_HOME=_fwd(os.path.join(tmp, "t")),
                   HF_HOME=_fwd(os.path.join(tmp, "h")), CUB_DATA_DIR=_fwd(data_dir), PYTHON=_fwd(stub),
                   STUB_LOG=_fwd(os.path.join(tmp, "calls.log")), STUB_REAL_PY=_fwd(sys.executable), POLL="1")
        env.update(extra)
        return env

    def _run(self, *args, tmp=None, data=True, **extra):
        tmp = tmp or _tmp.tmpdir(self)
        env = self._env(tmp, data=data, **extra)
        r = subprocess.run([BASH, REL_SCRIPT, *args], env=env, cwd=REPO, capture_output=True, text=True,
                           timeout=180)
        log = os.path.join(tmp, "calls.log")
        calls = _read(log) if os.path.isfile(log) else ""
        return r, os.path.join(tmp, "out"), calls, tmp

    @staticmethod
    def _calls(calls, what):
        return [l for l in calls.splitlines() if what in l]

    @staticmethod
    def _dirs(out):
        return sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d)))

    def test_syntax_lf_and_kaggle_environment(self):
        r = subprocess.run([BASH, "-n", REL_SCRIPT], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(SCRIPT, "rb") as f:
            raw = f.read()
        self.assertNotIn(b"\r", raw)
        attrs = subprocess.run(["git", "check-attr", "eol", "--", REL_SCRIPT], cwd=REPO,
                               capture_output=True, text=True)
        if attrs.returncode == 0:
            self.assertIn("eol: lf", attrs.stdout)
        text = raw.decode("utf-8")
        for k in ("OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2", "NUMEXPR_NUM_THREADS=2",
                  "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "/kaggle/tmp/cache/torch",
                  "/kaggle/tmp/cache/hf", "/kaggle/working/data/cub", "/kaggle/working/outputs",
                  "scripts/prefetch_pretrained.py"):
            self.assertIn(k, text)
        for s in SEEDS:
            self.assertTrue(os.path.isfile(os.path.join(REPO, "exps", "cub", NAMES[s] + ".json")))

    def test_bad_arguments_and_missing_data_launch_nothing(self):
        for args, msg in ((("--wave", "3"), "--wave must be"), (("--wave2-gpu1-seed", "x"), "must be an integer"),
                          (("--bogus",), "unknown argument"), (("--wave2-gpu1-seed", "7"), "needs --wave2-gpu1-cfg"),
                          (("--wave2-gpu1-cfg", "exps/cub/nope.json"), "config not found")):
            r, _, calls, _ = self._run(*args)
            self.assertEqual(r.returncode, 2, (args, r.stderr))
            self.assertIn(msg, r.stderr, args)
            self.assertEqual(calls, "", args)
        r, _, calls, _ = self._run(data=False)
        self.assertEqual(r.returncode, 2)
        self.assertIn("CUB not prepared", r.stderr)
        self.assertEqual(calls, "")

    def test_wave_all_trains_3_seeds_then_evaluates_and_benchmarks(self):
        r, out, calls, tmp = self._run()
        self.assertEqual(r.returncode, 0, r.stdout[-2500:] + r.stderr[-1500:])
        self.assertEqual(self._dirs(out), sorted(RUN.values()))
        self.assertEqual(len(self._calls(calls, "prefetch_pretrained.py")), 1)
        mains = self._calls(calls, " main.py ")
        self.assertEqual(len(mains), 3)
        expect = {1993: "CVD=0 ", 1994: "CVD=1 ", 1995: "CVD=0 "}
        for s, cvd in expect.items():
            hit = [l for l in mains if f"exps/cub/{NAMES[s]}.json" in l]
            self.assertEqual(len(hit), 1, s)
            self.assertTrue(hit[0].startswith(cvd), hit[0])
            self.assertIn(f"--output-dir {_fwd(out)}/{RUN[s]} ", hit[0])
            self.assertIn("--data-path " + _fwd(os.path.join(tmp, "cub")), hit[0])
            self.assertTrue(hit[0].rstrip().endswith("--no-amp"), hit[0])
            self.assertNotIn("--max-tasks", hit[0])
            self.assertNotIn("--seed", hit[0])                  # the config pins the seed
        lines = calls.splitlines()
        idx = {s: next(i for i, l in enumerate(lines) if NAMES[s] in l and " main.py " in l) for s in SEEDS}
        self.assertGreater(idx[1995], max(idx[1993], idx[1994]))   # wave 2 after wave 1
        evals = self._calls(calls, "eval_checkpoint.py")
        benches = self._calls(calls, "benchmark_checkpoints.py")
        self.assertEqual((len(evals), len(benches)), (3, 3))
        first_post = next(i for i, l in enumerate(lines) if "eval_checkpoint.py" in l)
        self.assertGreater(first_post, idx[1995])                   # post-processing after ALL training
        self.assertLess(max(i for i, l in enumerate(lines) if "eval_checkpoint.py" in l),
                        min(i for i, l in enumerate(lines) if "benchmark_checkpoints.py" in l))
        for s in SEEDS:
            d = os.path.join(out, RUN[s])
            ev = [l for l in evals if f"/{RUN[s]} " in l][0]
            self.assertTrue(ev.startswith("CVD=0 ") and "--device cuda:0" in ev and "--no-amp" in ev, ev)
            self.assertIn(f"--out {_fwd(d)}/eval_5modes_seed{s}.json", ev)
            res = json.loads(_read(os.path.join(d, f"eval_5modes_seed{s}.json")))
            self.assertEqual(res["modes"].split(","), ["as_trained", "argmax", "uniform", "oracle", "backbone_only"])
            self.assertIn("eval done", _read(os.path.join(d, "eval_5modes.log")))
            self.assertIn(f"[check] {RUN[s]}: eval argmax top-1 = 89.35 | train.log A_B (task 1) = 89.35", r.stdout)
            b = [l for l in benches if RUN[s] in l][0]
            self.assertTrue(b.startswith("CVD=0 ") and "--device cuda:0" in b and "--batch 32" in b, b)
            self.assertIn("--inference-routing argmax", b)
            self.assertNotIn("--amp", b)
            bt = _read(os.path.join(d, "benchmark.txt"))
            self.assertIn(f"# {RUN[s]}: exps/cub/{NAMES[s]}.json | routing=argmax (argmax_fast_path on) | amp=0", bt)
            self.assertIn(f"{RUN[s]} 10 argmax on 40.00", bt)
            self.assertEqual(sum(RUN[o] + " 10 argmax" in bt for o in SEEDS), 1)   # only its own row
            meta = json.loads(_read(os.path.join(d, "run_meta.json")))
            self.assertEqual((meta["seed"], meta["wave"], meta["use_amp"]), (s, 2 if s == 1995 else 1, False))
            self.assertEqual(meta["config"], f"exps/cub/{NAMES[s]}.json")
        allbt = _read(os.path.join(out, "benchmark.txt"))
        for s in SEEDS:
            self.assertIn(f"{RUN[s]} 10 argmax on 40.00", allbt)
        self.assertEqual(r.stdout.count("[ok]"), 3 * 6)
        self.assertNotIn("[MISSING]", r.stdout)
        self.assertIn("RESULT: all runs complete", r.stdout)

    def test_amp_single_waves_extra_gpu1_job_and_skip_existing(self):
        r, out, calls, _ = self._run("--wave", "1", "--amp")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertEqual(self._dirs(out), ["cub200_c3a_argmax_amp_s1993", "cub200_c3a_argmax_amp_s1994"])
        self.assertTrue(all(l.rstrip().endswith("--amp") for l in self._calls(calls, " main.py ")))
        self.assertFalse(any("--no-amp" in l for l in self._calls(calls, "eval_checkpoint.py")))
        self.assertTrue(all("--amp" in l for l in self._calls(calls, "benchmark_checkpoints.py")))

        tmp = _tmp.tmpdir(self)
        r, out, calls, _ = self._run("--wave", "2", "--wave2-gpu1-cfg", "exps/cub/qkd_paper_ca_kaggle.json",
                                     "--wave2-gpu1-seed", "1994", tmp=tmp)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        extra = "cub200_qkd_paper_ca_kaggle_s1994"
        self.assertEqual(self._dirs(out), sorted([RUN[1995], extra]))
        mains = self._calls(calls, " main.py ")
        self.assertTrue(any(l.startswith("CVD=0 ") and NAMES[1995] in l and "--seed" not in l for l in mains), mains)
        self.assertTrue(any(l.startswith("CVD=1 ") and "qkd_paper_ca_kaggle.json" in l and "--seed 1994" in l
                            for l in mains), mains)
        self.assertEqual(len(self._calls(calls, "eval_checkpoint.py")), 2)
        bench = {RUN[1995]: None, extra: None}
        for l in self._calls(calls, "benchmark_checkpoints.py"):
            for k in bench:
                if k in l:
                    bench[k] = l
        self.assertIn("--inference-routing argmax", bench[RUN[1995]])
        self.assertNotIn("--inference-routing", bench[extra])             # the baseline keeps its own routing
        self.assertTrue(os.path.isfile(os.path.join(out, extra, "final_seed1994.pt")))

        # same OUT_ROOT again: trained folders are kept, post-processing reruns; --force retrains
        os.remove(os.path.join(tmp, "calls.log"))
        r, out, calls, _ = self._run("--wave", "2", tmp=tmp)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertEqual(self._calls(calls, " main.py "), [])
        self.assertIn(f"[skip] GPU0 {RUN[1995]}: already trained", r.stdout)
        self.assertEqual(len(self._calls(calls, "eval_checkpoint.py")), 1)
        self.assertIn(extra, _read(os.path.join(out, "benchmark.txt")))    # collected over all cub200_* runs
        r, out, calls, _ = self._run("--wave", "2", "--force", tmp=tmp)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertEqual(len(self._calls(calls, " main.py ")), 1)

    def test_failed_seed_is_reported_and_other_seeds_continue(self):
        r, out, calls, _ = self._run(STUB_FAIL_SEED="1994")
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAILED: wave 1 GPU1 seed 1994", r.stderr)
        self.assertIn("exit code wave 1 GPU1 seed 1994 = 7", r.stdout)
        self.assertEqual(len(self._calls(calls, " main.py ")), 3)           # wave 2 still runs
        evals = self._calls(calls, "eval_checkpoint.py")
        self.assertEqual(len(evals), 2)
        self.assertFalse(any(RUN[1994] in l for l in evals + self._calls(calls, "benchmark_checkpoints.py")))
        self.assertIn("[MISSING]", r.stdout)
        self.assertIn("at least one training FAILED", r.stderr)

    def test_argmax_mismatch_warns_and_post_failure_exit_code(self):
        r, _, _, _ = self._run("--wave", "2", STUB_ARGMAX="88.00")
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertIn("|diff| = 1.35  WARNING: differs by more than 0.1 point", r.stdout)
        r, _, calls, _ = self._run("--wave", "2", STUB_EVAL_FAIL="1")
        self.assertEqual(r.returncode, 4, r.stderr[-1500:])
        self.assertIn("eval failed for", r.stderr)
        self.assertEqual(len(self._calls(calls, "benchmark_checkpoints.py")), 1)


# ------------------------------------------------------------------------- notebook
needs_notebook = unittest.skipUnless(os.path.isfile(NB_PATH), "notebook not next to the repo")


class NotebookTests(unittest.TestCase):
    @needs_notebook
    def test_notebook_outside_repo_six_valid_code_cells(self):
        self.assertFalse(NB_PATH.startswith(REPO + os.sep))
        nb = json.loads(_read(NB_PATH))
        self.assertEqual(nb["nbformat"], 4)
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 6)
        srcs = []
        for i, cell in enumerate(code, 1):
            src = "".join(cell["source"])
            srcs.append(src)
            ast.parse("\n".join("pass" if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines()),
                      filename=f"cell{i}")
        self.assertIn("nvidia-smi", srcs[0])
        self.assertIn('REPO_BRANCH = "Quang"', srcs[1])
        self.assertIn("REPO_INPUT_DIR", srcs[1])
        self.assertIn("/kaggle/tmp/cache", srcs[1])
        self.assertIn("scripts/prepare_cub_kaggle.py", srcs[2])
        self.assertIn("DOWNLOAD = False", srcs[2])
        self.assertIn('"discover"', srcs[3])
        for s in SEEDS:
            self.assertIn("stiefel_c3a_fp32_argmax_s{s}_kaggle.json", srcs[3])
        self.assertIn('WAVE = "all"', srcs[4])
        self.assertIn("USE_AMP = False", srcs[4])
        self.assertIn('WAVE2_GPU1_CFG = ""', srcs[4])
        self.assertIn(REL_SCRIPT, srcs[4])
        for ref in ("92.91", "89.18", "93.54", "90.12", "summary_c3a_cub200_3seeds",
                    "cub200_c3a_3seeds_logs_and_eval.zip", "eval_5modes_seed", "benchmark.txt", "factor_U",
                    "RouterAlign"):
            self.assertIn(ref, srcs[5])

    def test_no_notebook_inside_repo(self):
        found = [os.path.join(dp, f) for dp, dn, fn in os.walk(REPO)
                 if ".git" not in dp.split(os.sep) for f in fn if f.endswith(".ipynb")]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
