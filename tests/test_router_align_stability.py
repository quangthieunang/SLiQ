"""``router_freeze_in_adapter_training``: adapter training must not undo the router alignment.

With ``lie_detach_alpha=True`` the KD term gives the router no gradient; what is left is
``lambda_sparse * H(alpha)``, which rewards confidence whatever the task is.  CPU-only.
"""
import glob
import json
import os
import unittest
from unittest import mock

import torch

try:
    import test_classifier_alignment as ca
    import test_router_upgrade as ru
except ImportError:  # python -m unittest tests.test_router_align_stability
    from tests import test_classifier_alignment as ca
    from tests import test_router_upgrade as ru

N = ca.N_PER_TASK
OVER = dict(stiefel_qr_reorth=True, router_alignment=True, router_align_epochs=2,
            router_align_samples_per_class=4, use_adaptive_bit_loading=False,
            lie_detach_alpha=True, epochs=1, nb_classes=3 * N, nb_tasks=3, **ru.FULL)


def _state(router):
    return {k: v.detach().clone() for k, v in router.named_parameters()}


def _second_to_third_task(**over):
    """Learner after two learned + aligned tasks, about to train the adapter of the third
    (two old tasks: the first time alpha is not the constant 1)."""
    learner = ca._build_learner("stiefel_taylor_full_fp32", **{**OVER, **over})
    learner.data_manager = ca._StubDM(3 * N)
    for _ in range(2):
        ca._begin_task(learner)
        ca._finish_task(learner)
        learner._post_task_alignment()
        learner.after_task()
    ca._begin_task(learner)
    return learner


def _train_adapter(learner):
    """The real ``Learner._train`` up to (not including) the post-task alignment."""
    ds = learner.data_manager.get_dataset(range(learner._known_classes, learner._total_classes))
    loader = torch.utils.data.DataLoader(ds, batch_size=4)
    with mock.patch.object(learner, "_post_task_alignment", lambda: None):
        learner._train(loader, loader)


class RouterFreezeTests(unittest.TestCase):
    def setUp(self):                       # the learner calls these unconditionally
        cuda = {k: (lambda *a, **kw: 0) for k in
                ("synchronize", "reset_peak_memory_stats", "max_memory_allocated")}
        patcher = mock.patch.multiple(torch.cuda, **cuda)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_adapter_training_leaves_the_aligned_router_untouched(self):
        learner = _second_to_third_task(router_freeze_in_adapter_training=True)
        bb = learner._network.backbone
        before = _state(bb.svd_free_qgtm)
        lam0 = [a.lam.detach().clone() for a in bb.cur_adapter]
        seen = {}
        orig = learner.get_optimizer

        def spy(model):
            opt = orig(model)
            seen["ids"] = {id(p) for g in opt.param_groups for p in g["params"]}
            return opt

        with mock.patch.object(learner, "get_optimizer", spy):
            _train_adapter(learner)
        self.assertFalse(seen["ids"] & {id(p) for p in bb.svd_free_qgtm.parameters()})
        for k, v in _state(bb.svd_free_qgtm).items():
            self.assertTrue(torch.equal(v, before[k]), k)
        # the adapter itself did train, and the router is trainable again for RouterAlign
        self.assertTrue(any(not torch.equal(a.lam, l) for a, l in zip(bb.adapter_list[-1], lam0)))
        self.assertTrue(all(p.requires_grad for p in bb.svd_free_qgtm.parameters()))
        learner._post_task_alignment()
        self.assertTrue(any(not torch.equal(v, before[k]) for k, v in _state(bb.svd_free_qgtm).items()))

    def test_default_keeps_the_old_behaviour(self):
        learner = _second_to_third_task()
        self.assertFalse(learner.router_freeze_in_adapter_training)
        before = _state(learner._network.backbone.svd_free_qgtm)
        _train_adapter(learner)
        after = _state(learner._network.backbone.svd_free_qgtm)
        self.assertTrue(any(not torch.equal(after[k], before[k]) for k in before))

    def test_freeze_without_alignment_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "router_freeze_in_adapter_training"):
            ca._build_learner("stiefel_taylor_full_fp32",
                              **{**OVER, "router_alignment": False,
                                 "router_freeze_in_adapter_training": True})


if __name__ == "__main__":
    unittest.main()
