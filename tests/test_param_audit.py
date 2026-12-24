"""Bookkeeping fixes: end-of-run parameter audit (no empty adapter, compressed
history counted from metadata, per-task K'_t) and the qgtm-None / SVD-free
paths of the ViT (``freeze()``, no redundant SVD bank).  CPU-only."""
import json
import os
import types
import unittest
from unittest import mock

import torch

try:
    import test_stiefel_adapter as base
    import test_dynamic_k_and_bit_loading as step4
    import _tmp
except ImportError:  # run as ``python -m unittest tests.test_param_audit``
    from tests import test_stiefel_adapter as base
    from tests import test_dynamic_k_and_bit_loading as step4
    from tests import _tmp

from backbone.paper_qkd import TaskRepresentationBank
from backbone.stiefel_adapter import CompressedStiefelAdapter
from utils.toolkit import count_parameters_breakdown

D, K, L = 768, 8, 12


def _expected_task_params(k):
    """Stiefel-Taylor adapter set with intrinsic rank k: B_U, B_V [d, k] + lam [K]."""
    nominal = L * (2 * D * k + K)
    effective = L * (2 * sum(D - 1 - j for j in range(k)) + K)
    return nominal, effective


class EndOfRunAuditTests(unittest.TestCase):
    _build = step4.FullPipelineStep4Tests._build
    _train_three_tasks = step4.FullPipelineStep4Tests._train_three_tasks
    _vit = base.PipelineSmokeTests._vit
    _learner_stub = base.PipelineSmokeTests._learner_stub
    K_SEQ = step4.FullPipelineStep4Tests.K_SEQ           # [2, 1, 4]

    @classmethod
    def setUpClass(cls):
        cls.models = {}
        for label, bits in (("fp32", None), ("2-bit", 2)):
            helper = cls()
            m = helper._build(bits)
            helper._train_three_tasks(m)
            cls.models[label] = m

    def test_formula_reference_values(self):
        self.assertEqual(_expected_task_params(4), (73824, 73584))   # CLAUDE.md: K=8, K'=4

    def test_counts_after_last_task_fp32_and_compressed(self):
        expected = [_expected_task_params(k) for k in self.K_SEQ]
        for label, m in self.models.items():
            with self.subTest(label):
                self.assertEqual(m.task_intrinsic_ranks, self.K_SEQ)
                if label == "2-bit":
                    self.assertTrue(all(isinstance(a, CompressedStiefelAdapter)
                                        for s in m.adapter_list for a in s))
                bd = count_parameters_breakdown(m, include_current=False)
                self.assertEqual(bd["num_stored_adapters"], 3)
                self.assertEqual(bd["adapter_params_per_task_list"], [n for n, _ in expected])
                self.assertEqual(bd["adapter_params_per_task_effective_list"], [e for _, e in expected])
                self.assertEqual(bd["total_adapter_params"], sum(n for n, _ in expected))
                self.assertEqual(bd["total_adapter_params_effective"], sum(e for _, e in expected))
                # per-task values describe the last stored task (K'=4), not the empty adapter
                self.assertEqual((bd["adapter_params_per_task"], bd["adapter_params_per_task_effective"]),
                                 expected[-1])
                # the fresh adapter is not trainable work: only router + head remain
                self.assertEqual(bd["total_trainable_params"],
                                 bd["router_params"] + bd["classifier_params"])
                # storage follows the whole adapter_list (FP32 equivalent = nominal * 4 bytes)
                self.assertAlmostEqual(bd["adapter_storage_fp32_kb"],
                                       4 * sum(n for n, _ in expected) / 1024.0, places=6)

    def test_compressed_storage_is_smaller_but_counts_match(self):
        fp = count_parameters_breakdown(self.models["fp32"], include_current=False)
        q = count_parameters_breakdown(self.models["2-bit"], include_current=False)
        for key in ("total_adapter_params", "total_adapter_params_effective",
                    "adapter_params_per_task_list", "backbone_params", "router_params"):
            self.assertEqual(fp[key], q[key], key)
        self.assertEqual(fp["compression_ratio"], 1.0)
        self.assertGreater(q["compression_ratio"], 8)
        self.assertLess(q["adapter_storage_actual_kb"], fp["adapter_storage_actual_kb"])

    def test_training_time_audit_keeps_current_adapter(self):
        m = self.models["2-bit"]
        cur_n = sum(p.numel() for p in m.cur_adapter.parameters())
        during = count_parameters_breakdown(m)                  # default: include_current=True
        after = count_parameters_breakdown(m, include_current=False)
        self.assertEqual(during["adapter_params_per_task"], cur_n)
        self.assertEqual(during["total_adapter_params"], after["total_adapter_params"] + cur_n)
        self.assertEqual(during["adapter_params_per_task_list"], after["adapter_params_per_task_list"])

    def test_trainer_metrics_use_end_of_run_audit(self):
        import trainer
        m = self.models["2-bit"]
        out_dir = _tmp.tmpdir(self)
        model = types.SimpleNamespace(_network=types.SimpleNamespace(backbone=m))
        args = {"prefix": "audit", "seed": 7, "save_final_checkpoint": False}
        trainer._save_run_outputs(args, model, {"top1": [90.0, 80.0, 70.0]}, 1.0, out_dir)
        with open(os.path.join(out_dir, "metrics_seed7.json")) as f:
            bd = json.load(f)["param_breakdown"]
        self.assertEqual(bd, count_parameters_breakdown(m, include_current=False))
        self.assertEqual(bd["total_adapter_params"],
                         sum(_expected_task_params(k)[0] for k in self.K_SEQ))


class RouterNonePathTests(unittest.TestCase):
    _vit = base.PipelineSmokeTests._vit

    def _svd_free(self):
        return self._vit(base._tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                             use_svd_free_qgtm=True))

    def test_freeze_with_svd_free_router(self):
        m = self._svd_free()
        self.assertIsNone(m.qgtm)
        m.freeze()                                            # used to raise AttributeError
        trainable = {n for n, p in m.named_parameters() if p.requires_grad}
        self.assertTrue(trainable)
        self.assertTrue(all(n.startswith(("cur_adapter.", "svd_free_qgtm.")) for n in trainable))
        self.assertTrue(all(p.requires_grad for p in m.svd_free_qgtm.parameters()))
        self.assertTrue(all(p.requires_grad for p in m.cur_adapter.parameters()))

    def test_freeze_unchanged_for_qgtm_and_anchor_router(self):
        for cfg, router in ((base._tuning_config("stiefel_taylor", method_variant="paper_qkd"), "qgtm"),
                            (base._tuning_config("bottleneck"), "quantum_identifier")):
            with self.subTest(router):
                m = self._vit(cfg)
                m.freeze()
                self.assertTrue(all(p.requires_grad for p in getattr(m, router).parameters()))
                trainable = {n.split(".")[0] for n, p in m.named_parameters() if p.requires_grad}
                self.assertEqual(trainable, {"cur_adapter", router})

    def test_svd_free_skips_representation_bank(self):
        m = self._svd_free()
        with torch.no_grad():
            for p in m.cur_adapter.parameters():
                p.add_(0.01)
        with mock.patch.object(TaskRepresentationBank, "encode_adapters",
                               side_effect=AssertionError("redundant SVD")), \
                mock.patch.object(TaskRepresentationBank, "append",
                                  side_effect=AssertionError("redundant bank append")):
            self.assertIsNone(m.refresh_current_task_representation())
            m.add_adapter_to_list()
            m.add_adapter_to_list()
        self.assertEqual(len(m.task_representation_bank), 0)
        self.assertEqual(m.factor_U.shape[0], 2)              # the router cache still grows
        self.assertEqual(m.factor_lam.shape[0], 2)

    def test_qgtm_path_still_fills_bank(self):
        m = self._vit(base._tuning_config("stiefel_taylor", method_variant="paper_qkd"))
        with torch.no_grad():
            for p in m.cur_adapter.parameters():
                p.add_(0.01)
        self.assertEqual(m.refresh_current_task_representation().shape, (D,))
        m.add_adapter_to_list()
        self.assertEqual(m.task_representation_bank.get().shape, (1, D))

    def test_old_checkpoint_with_bank_entries_still_loads(self):
        m = self._svd_free()
        m.add_adapter_to_list()
        # a checkpoint written before this fix carries one SVD bank row per task
        m.task_representation_bank.representations = torch.randn(1, D)
        path = os.path.join(_tmp.tmpdir(self), "old.pt")
        m.save_full_checkpoint(path, include_backbone=False)
        fresh = self._svd_free()
        fresh.load_full_checkpoint(path)
        self.assertEqual(fresh.task_representation_bank.get().shape, (1, D))
        self.assertEqual(fresh.factor_U.shape[0], 1)


if __name__ == "__main__":
    unittest.main()
