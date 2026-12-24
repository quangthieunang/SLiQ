"""Classifier alignment (CA) must take its class statistics from the adapter that was just trained.

Bug fixed here: ``_compute_mean`` ran after ``add_adapter_to_list()``; at that point
``cur_adapter`` is the NEW zero-init adapter, so ``cls_mean`` / ``cls_cov`` described (almost)
raw-backbone features while inference runs the trained adapters.
CPU-only, random-weight ViT-B/16, a stub data manager.
"""
import json
import os
import unittest
from functools import partial
from unittest import mock

import numpy as np
import torch
from torch import nn

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
N_PER_TASK = 5          # tiny "CUB": 2 tasks x 5 classes, 3 images per class


def _cfg(name):
    with open(os.path.join(REPO, "exps", "cub", name + ".json")) as f:
        return json.load(f)


class _DS(torch.utils.data.Dataset):
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return i, self.x[i], self.y[i]


class _StubDM:
    """Deterministic images per class (the same tensors every call)."""
    def __init__(self, n_classes, per_cls=3):
        g = torch.Generator().manual_seed(7)
        self.x = torch.randn(n_classes, per_cls, 3, 224, 224, generator=g)

    def get_dataset(self, indices, source="train", mode="test", ret_data=False):
        idx = np.asarray(indices)
        x = torch.cat([self.x[c] for c in idx])
        y = torch.cat([torch.full((self.x.shape[1],), int(c)) for c in idx])
        ds = _DS(x, y)
        return (x, y, ds) if ret_data else ds


def _build_learner(cfg_name, **over):
    from backbone import vit_quan_adapter as vq
    from models.quan_adapter import Learner

    def fake_vit(pretrained=False, **kw):                 # random weights, no checkpoint file
        kw.pop("checkpoint_path", None)
        torch.manual_seed(0)
        return vq.VisionTransformer(
            patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), **kw)

    args = _cfg(cfg_name)
    args.update({"exp": "t", "nb_classes": 2 * N_PER_TASK, "nb_tasks": 2, "seed": 0,
                 "device": [torch.device("cpu")], "config": cfg_name,
                 "init_cls": N_PER_TASK, "increment": N_PER_TASK, "batch_size": 4,
                 "num_workers": 0, "crct_epochs": 2, "classifier_alignment": True,
                 "use_dynamic_k": False})
    args.update(over)
    with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", fake_vit):
        learner = Learner(args)
    learner.data_manager = _StubDM(2 * N_PER_TASK)
    return learner


def _finish_task(learner):
    """What Learner._train does between adapter training and CA: make the adapter non-trivial,
    freeze it and open a new (zero-init) one."""
    bb = learner._network.backbone
    torch.manual_seed(100 + learner._cur_task)
    with torch.no_grad():
        for n, p in bb.cur_adapter.named_parameters():
            if n.endswith(".lam"):
                p.normal_(0, 0.5)
            elif n.endswith("B_K"):
                p.add_(torch.randn_like(p) * 0.01)
    bb.add_adapter_to_list()


def _begin_task(learner):
    learner._cur_task += 1
    learner._total_classes = learner._known_classes + N_PER_TASK


LIE_CFGS = ("stiefel_taylor_full_fp32", "stiefel_taylor_full_2bit")


class CAFeatureSourceTests(unittest.TestCase):
    def test_features_come_from_the_trained_adapter_not_the_fresh_one(self):
        for name in LIE_CFGS:
            with self.subTest(cfg=name):
                learner = _build_learner(name)
                bb = learner._network.backbone
                self.assertTrue(bb.use_lie_algebra_fusion)
                _begin_task(learner)
                _finish_task(learner)
                x = learner.data_manager.x[0]
                bb.eval()
                with torch.no_grad():
                    raw = bb._features_from_embedded(bb._embed_input(x), None)
                    legacy = learner._network(x, test=False)["features"]
                    new = bb.extract_adapter_features(x)
                    ref = bb._features_from_embedded(bb._embed_input(x), bb.adapter_list[-1])
                # legacy = fresh zero-init adapter = backbone (the bug)
                self.assertLess((legacy - raw).abs().max().item(), 1e-4)
                # the fix = trained adapter: exactly adapter_list[-1] and different from backbone
                self.assertTrue(torch.equal(new, ref))
                self.assertGreater((new - raw).abs().max().item(), 1e-3)
                self.assertTrue(torch.isfinite(new).all())

    def test_no_teacher_or_router_branch_is_run(self):
        learner = _build_learner("stiefel_taylor_full_fp32")
        bb = learner._network.backbone
        _begin_task(learner); _finish_task(learner)
        _begin_task(learner); _finish_task(learner)
        boom = mock.Mock(side_effect=AssertionError("teacher / router branch must not run"))
        with mock.patch.object(bb, "_lie_train_tail", boom), \
                mock.patch.object(bb, "_paper_task_weights", boom), \
                mock.patch.object(bb, "forward_with_lie_fusion", boom):
            out = bb.extract_adapter_features(learner.data_manager.x[0])
        self.assertEqual(out.shape, (3, 768))
        boom.assert_not_called()
        self.assertFalse(out.requires_grad)

    def test_auto_source_keeps_the_released_baseline_legacy(self):
        self.assertEqual(_build_learner("stiefel_taylor_full_fp32").ca_feature_source,
                         "trained_adapter")
        self.assertEqual(_build_learner("quan_adapter").ca_feature_source, "legacy")
        self.assertEqual(_build_learner("quan_adapter", ca_feature_source="trained_adapter")
                         .ca_feature_source, "trained_adapter")
        with self.assertRaises(ValueError):
            _build_learner("quan_adapter", ca_feature_source="nope")


class CATwoTaskRunTests(unittest.TestCase):
    """2 tasks with classifier_alignment=True: paper_qkd + stiefel_taylor + SVDFreeQGTM + Lie fusion."""

    def _run(self, cfg_name):
        learner = _build_learner(cfg_name)
        net, bb = learner._network, learner._network.backbone
        self.assertTrue(learner.paper_qkd and learner.use_svd_free_qgtm and bb.use_lie_algebra_fusion)
        self.assertEqual(bb.adapter_type if hasattr(bb, "adapter_type") else "stiefel_taylor",
                         "stiefel_taylor")
        with mock.patch.object(torch.cuda, "synchronize", lambda *a, **k: None):
            for t in range(2):
                _begin_task(learner)
                _finish_task(learner)
                learner._compute_mean(net)
                if t > 0:
                    frozen = {n: p.detach().clone() for n, p in net.named_parameters()
                              if not n.startswith("backbone.head.")}
                    head0 = net.backbone.head.weight.detach().clone()
                    learner.classifer_align(net)
                    for n, p in net.named_parameters():
                        if n in frozen:
                            self.assertTrue(torch.equal(p.detach(), frozen[n]), f"{n} changed by CA")
                            self.assertIsNone(p.grad, f"{n} got a gradient in CA")
                    self.assertFalse(torch.allclose(net.backbone.head.weight, head0))
                    self.assertTrue(torch.isfinite(net.backbone.head.weight).all())
                    self.assertTrue(torch.isfinite(net.backbone.head.bias).all())
                learner.after_task()
        return learner

    def test_fp32_two_tasks_run_and_only_head_changes(self):
        learner = self._run("stiefel_taylor_full_fp32")
        self.assertEqual(sorted(learner.cls_mean), list(range(2 * N_PER_TASK)))
        for c in range(2 * N_PER_TASK):
            self.assertEqual(tuple(learner.cls_mean[c].shape), (768,))
            self.assertEqual(tuple(learner.cls_cov[c].shape), (768, 768))
            self.assertTrue(torch.isfinite(learner.cls_mean[c]).all())

    def test_2bit_two_tasks_run(self):
        learner = self._run("stiefel_taylor_full_2bit")
        self.assertEqual(sorted(learner.cls_mean), list(range(2 * N_PER_TASK)))

    def test_stored_statistics_match_the_trained_adapter(self):
        learner = _build_learner("stiefel_taylor_full_fp32")
        net, bb = learner._network, learner._network.backbone
        _begin_task(learner); _finish_task(learner)
        learner._compute_mean(net)
        bb.eval()
        with torch.no_grad():
            for c in range(N_PER_TASK):
                trained = bb.extract_adapter_features(learner.data_manager.x[c]).mean(0)
                raw = bb._features_from_embedded(
                    bb._embed_input(learner.data_manager.x[c]), None).mean(0)
                self.assertLess((learner.cls_mean[c] - trained).abs().max().item(), 1e-4)
                self.assertGreater((learner.cls_mean[c] - raw).abs().max().item(), 1e-3)

    def test_legacy_mode_still_reproduces_old_statistics(self):
        learner = _build_learner("stiefel_taylor_full_fp32", ca_feature_source="legacy")
        net, bb = learner._network, learner._network.backbone
        _begin_task(learner); _finish_task(learner)
        learner._compute_mean(net)
        bb.eval()
        with torch.no_grad():
            raw = bb._features_from_embedded(bb._embed_input(learner.data_manager.x[0]), None).mean(0)
        self.assertLess((learner.cls_mean[0] - raw).abs().max().item(), 1e-4)


class MaxTasksFlagTests(unittest.TestCase):
    def _args(self, argv):
        import main
        with mock.patch.object(main, "train") as tr, \
                mock.patch("sys.argv", ["main.py", "--config", os.path.join(
                    REPO, "exps", "cub", "qkd_paper_kaggle.json")] + argv):
            main.main()
        return tr.call_args[0][0]

    def test_default_does_not_set_a_limit(self):
        self.assertNotIn("max_tasks_to_run", self._args([]))

    def test_flag_sets_max_tasks_to_run(self):
        self.assertEqual(self._args(["--max-tasks", "4"])["max_tasks_to_run"], 4)

    def test_invalid_value_is_rejected(self):
        with self.assertRaises(SystemExit):
            self._args(["--max-tasks", "0"])


if __name__ == "__main__":
    unittest.main()
