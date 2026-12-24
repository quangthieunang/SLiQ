"""scripts/benchmark_checkpoints.py --argmax-fast-path auto|on|off|both.  CPU, no dataset."""
import contextlib
import io
import json
import os
import unittest
from unittest import mock

import torch

try:
    import test_argmax_fast_path as fp
    import test_kaggle_inr_configs as kinr
    import test_router_upgrade as ru
    import _tmp
except ImportError:  # python -m unittest tests.test_benchmark_fast_path
    from tests import test_argmax_fast_path as fp
    from tests import test_kaggle_inr_configs as kinr
    from tests import test_router_upgrade as ru
    from tests import _tmp

from backbone import vit_quan_adapter as vq
from scripts import benchmark_checkpoints as bench

CUB = os.path.join(kinr.REPO, "exps", "cub")
C3A = os.path.join(CUB, "stiefel_c3a_fp32_argmax_s{seed}_kaggle.json")
FAST = ["--device", "cpu", "--batch", "2", "--warmup", "0", "--iters", "1"]


def _main(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = bench.main([*args, *FAST])
    return rc, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    """Which code path each flag selects (no model)."""

    def _fast_flag(self, *flags):
        row = {"run": "r", "tasks": 1, "routing": "argmax", "fast_path": "on", "ms_batch1": 1.0, "ms_batch2": 2.0,
               "peak_gb_batch1": 0.0, "peak_gb_batch2": 0.0}
        with mock.patch.object(bench, "bench_run", return_value=row) as run, \
                mock.patch.object(bench, "compare_fast_path") as compare:
            rc, out, _ = _main("run_dir", *flags)
        self.assertEqual(rc, 0)
        compare.assert_not_called()
        self.assertNotIn("speedup", out)
        return run.call_args.args[7]

    def test_defaults_and_old_flag_unchanged(self):
        self.assertIs(self._fast_flag(), True)
        self.assertIs(self._fast_flag("--no-argmax-fast-path"), False)
        self.assertIs(self._fast_flag("--argmax-fast-path", "auto"), True)
        self.assertIs(self._fast_flag("--argmax-fast-path", "auto", "--no-argmax-fast-path"), False)
        self.assertIs(self._fast_flag("--argmax-fast-path", "on"), True)
        self.assertIs(self._fast_flag("--argmax-fast-path", "off"), False)

    def test_contradicting_flags_are_rejected(self):
        for v in ("on", "both"):
            with self.assertRaises(SystemExit) as e:
                _main("run_dir", "--no-argmax-fast-path", "--argmax-fast-path", v)
            self.assertEqual(e.exception.code, 2)

    def test_resolve_run(self):
        d = _tmp.tmpdir(self)
        run = os.path.join(d, "my run")
        os.makedirs(run)
        ck = os.path.join(run, "final_seed1994.pt")
        self.assertIsNone(bench.resolve_run(run))                       # unfinished folder: skipped as before
        open(ck, "w").close()
        self.assertIsNone(bench.resolve_run(run))
        with self.assertRaises(SystemExit):                             # a file needs a config from somewhere
            bench.resolve_run(ck)
        self.assertEqual(bench.resolve_run(ck, "a_s{seed}.json"), ("my_run/final_seed1994", ck, "a_s1994.json"))
        with open(os.path.join(run, "metrics_seed1994.json"), "w") as f:
            json.dump({"config": "c.json"}, f)
        self.assertEqual(bench.resolve_run(run)[2], "c.json")
        self.assertEqual(bench.resolve_run(ck)[2], "c.json")


class CompareTests(unittest.TestCase):
    """The comparison on a real C3a checkpoint (3 tasks, random ViT)."""

    def _seeded_vit(self, pretrained=False, **kw):
        torch.manual_seed(0)
        return kinr._fake_vit(pretrained, **kw)

    def test_both_times_on_and_off_with_equal_logits(self):
        d = _tmp.tmpdir(self)
        ck = os.path.join(d, "final_seed1993.pt")
        self._c3a_model(3).save_full_checkpoint(ck, include_backbone=False)     # ViT: same fixed seed on reload
        js = os.path.join(d, "abl.json")
        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", self._seeded_vit), \
                mock.patch.object(vq.VisionTransformer, "forward_with_selected_task", autospec=True,
                                  side_effect=vq.VisionTransformer.forward_with_selected_task) as fast:
            rc, out, err = _main(ck, "--config", C3A, "--argmax-fast-path", "both", "--json", js)
        self.assertEqual(rc, 0, err)
        self.assertGreater(fast.call_count, 0)
        res = json.load(open(js))
        self.assertEqual([r["fast_path"] for r in res["rows"]], ["on", "off"])
        c = res["comparisons"][0]
        self.assertEqual((c["tasks"], c["config"]), (3, C3A.replace("{seed}", "1993")))
        self.assertLess(c["max_abs_diff"], 1e-4)
        self.assertEqual((c["pred_mismatch"], c["route_mismatch"]), (0, 0))
        for b in (1, 2):
            self.assertAlmostEqual(c[f"speedup_batch{b}"], c[f"off_ms_batch{b}"] / c[f"on_ms_batch{b}"])
        self.assertIn("max_abs_diff", out)
        self.assertRegex(out, r"final_seed1993\s+3 argmax\s+on\s")
        self.assertRegex(out, r"final_seed1993\s+3 argmax\s+off\s")

    def _c3a_model(self, n_tasks):
        """The seed config's own model with ``n_tasks`` frozen adapters and router references."""
        from scripts.common import load_args
        from utils.inc_net import get_backbone
        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", self._seeded_vit):
            model = get_backbone(load_args(C3A.replace("{seed}", "1993"), "cpu"))
        torch.manual_seed(1)
        for _ in range(n_tasks):
            fp.ArgmaxFastPathTests._finish_task(None, model)
        model.svd_free_qgtm.set_reference_statistics(ru._class_means(n_tasks, 20))
        return model.eval()

    def test_baseline_is_na_and_reported_as_nothing_to_compare(self):
        class Baseline:
            inference_routing, use_lie_fusion_eval, adapter_list = "weighted_fusion", False, [0, 1]
        timing = {f"{k}_batch{b}": 1.0 for k in ("ms", "peak_gb") for b in (1, 2)}
        with mock.patch.object(bench, "load_model", return_value=(Baseline(), torch.device("cpu"))), \
                mock.patch.object(bench, "measure", return_value=timing) as measure:
            rc, out, err = _main("x/final_seed1.pt", "--config", "c.json", "--argmax-fast-path", "both")
        self.assertEqual(rc, 1)
        self.assertEqual(measure.call_count, 1)
        self.assertRegex(out, r"weighted_fusion\s+n/a")
        self.assertIn("nothing to compare", err)

    def test_comparison_batch(self):
        a, src = bench.comparison_batch(2)
        self.assertEqual((tuple(a.shape), src), ((2, 3, 224, 224), "noise images"))
        self.assertTrue(torch.equal(a, bench.comparison_batch(2)[0]))
        from PIL import Image
        d = _tmp.tmpdir(self)
        for c in range(3):
            os.makedirs(os.path.join(d, "test", f"{c}"))
            Image.new("RGB", (300, 260), (80 * c, 0, 0)).save(os.path.join(d, "test", f"{c}", "a.png"))
        x, src = bench.comparison_batch(2, d)
        self.assertEqual((tuple(x.shape), src), ((2, 3, 224, 224), "test images"))
        self.assertAlmostEqual(x[1, 0].mean().item(), 160 / 255, places=2)   # first and last image


if __name__ == "__main__":
    unittest.main()
