"""Cosine classifier (``use_cosine_head``) and prototype push (``lambda_proto_push``).

Both are off by default: the head is then the plain ``nn.Linear`` and nothing else changes.
CPU-only (one AMP check needs CUDA), random-weight ViT-B/16 cut to 3 blocks, stub data manager.
"""
import json
import os
import sys
import types
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    import test_classifier_alignment as ca
    import _tmp
except ImportError:  # python -m unittest tests.test_cosine_head_and_proto_push
    from tests import test_classifier_alignment as ca
    from tests import _tmp

from backbone.cosine_head import CosineHead
from models import quan_adapter as qa
from models.quan_adapter import prototype_push_loss
from utils.inc_net import QuanAdapterNet

N = ca.N_PER_TASK
D = 768
CFG = "stiefel_taylor_full_fp32"
SMALL = dict(epochs=1, crct_epochs=1, batch_size=8)
NEW_KEYS = dict(use_cosine_head=False, cosine_head_scale=20.0, lambda_proto_push=0.0,
                proto_push_margin=0.5)


class _DM(ca._StubDM):
    nb_classes, nb_tasks = 2 * N, 2

    def get_task_size(self, task):
        return N


def _shallow_vit():
    """3 blocks instead of 12: nothing tested here depends on the depth."""
    from backbone import vit_quan_adapter as vq
    real = vq.VisionTransformer
    return mock.patch.object(vq, "VisionTransformer", lambda **kw: real(**{**kw, "depth": 3}))


def _build(cfg, **over):
    with _shallow_vit():
        return ca._build_learner(cfg, **over)


def _no_cuda_calls():
    """``Learner._train`` calls torch.cuda unconditionally."""
    return mock.patch.multiple(torch.cuda, synchronize=lambda *a, **k: None,
                               reset_peak_memory_stats=lambda *a, **k: None,
                               max_memory_allocated=lambda *a, **k: 0)


def _train(cfg=CFG, tasks=2, seed=11, **over):
    """The real ``incremental_train`` (adapter training + class statistics + CA)."""
    learner = _build(cfg, **{**SMALL, **over})
    dm = _DM(2 * N)
    torch.manual_seed(seed)
    np.random.seed(seed)
    with _no_cuda_calls():
        for _ in range(tasks):
            learner.incremental_train(dm)
            learner.after_task()
    return learner


def _eval(learner, x):
    learner._network.eval()
    with torch.no_grad():
        return learner._network(x, test=True)


# --------------------------------------------------------------------------- defaults
class DefaultRegressionTests(unittest.TestCase):
    def test_default_head_is_the_linear_layer(self):
        for cfg in ("quan_adapter", CFG):
            with self.subTest(cfg=cfg):
                learner = _build(cfg)
                bb = learner._network.backbone
                self.assertIs(type(bb.head), nn.Linear)
                self.assertEqual([n for n, _ in bb.head.named_parameters()], ["weight", "bias"])
                self.assertEqual(learner.lambda_proto_push, 0.0)
                x = torch.randn(4, D)
                with torch.no_grad():
                    self.assertTrue(torch.equal(learner._network(x, fc_only=True)["logits"],
                                                F.linear(x, bb.head.weight, bb.head.bias)))
                    self.assertTrue(torch.equal(bb._frozen_head_logits(x), bb.head(x)))

    def test_default_optimizer_groups_are_unchanged(self):
        o = _build("quan_adapter")
        groups = o.get_optimizer(o._network.backbone).param_groups
        self.assertEqual([(round(g["lr"], 6), g["weight_decay"]) for g in groups],
                         [(o.init_lr, o.weight_decay), (round(o.init_lr * 0.1, 6), o.weight_decay)])
        s = _build(CFG)
        sgd = s.get_optimizer(s._network.backbone).optimizers[0]
        self.assertEqual(len(sgd.param_groups), 1)
        self.assertEqual([id(p) for p in sgd.param_groups[0]["params"]],
                         [id(p) for p in s._network.backbone.head.parameters()])

    def test_missing_keys_equal_explicit_defaults(self):
        """Same training trajectory, RNG consumption, logits and log lines."""
        with self.assertLogs(level="INFO") as log:
            a = _train()
        rng_a = torch.get_rng_state()
        self.assertFalse([l for l in log.output if "ProtoPush" in l])
        b = _train(**NEW_KEYS)
        self.assertTrue(torch.equal(rng_a, torch.get_rng_state()))
        sa, sb = a._network.state_dict(), b._network.state_dict()
        self.assertEqual(list(sa), list(sb))
        self.assertTrue(all(torch.equal(sa[k], sb[k]) for k in sa))
        x = _DM(2 * N).x[:, 0]
        self.assertTrue(torch.equal(_eval(a, x)["logits"], _eval(b, x)["logits"]))

    def test_cosine_head_does_not_shift_the_random_init_of_the_rest(self):
        a = _build(CFG)._network.state_dict()
        b = _build(CFG, use_cosine_head=True)._network.state_dict()
        self.assertEqual(set(a) ^ set(b), {"backbone.head.bias", "backbone.head.scale"})
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a if k in b))


# --------------------------------------------------------------------------- CosineHead
class CosineHeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.head = CosineHead(D, 12, 20.0)
        self.x = torch.randn(6, D)

    def test_formula_and_scale_invariance(self):
        out = self.head(self.x)
        ref = 20.0 * F.cosine_similarity(self.x.unsqueeze(1), self.head.weight.unsqueeze(0), dim=-1)
        self.assertEqual(out.shape, (6, 12))
        self.assertLess((out - ref).abs().max().item(), 1e-5)
        self.assertLess((self.head(5 * self.x) - out).abs().max().item(), 1e-5)
        with torch.no_grad():
            self.head.weight.mul_(torch.linspace(0.1, 9.0, 12).unsqueeze(1))
        self.assertLess((self.head(self.x) - out).abs().max().item(), 1e-5)
        self.assertEqual([n for n, _ in self.head.named_parameters()], ["weight", "scale"])

    def test_scale_is_clamped_and_validated(self):
        with torch.no_grad():
            self.head.scale.fill_(-3.0)
        self.assertLessEqual(self.head(self.x).abs().max().item(), 1.0 + 1e-6)
        self.assertGreater(F.cosine_similarity(self.head(self.x)[0], CosineHead(
            D, 12, 1.0, init_weight=self.head.weight)(self.x)[0], dim=0).item(), 0.999)
        with self.assertRaises(ValueError):
            CosineHead(D, 12, 0.5)

    def test_zero_vector_is_finite(self):
        self.assertTrue(torch.isfinite(self.head(torch.zeros(2, D))).all())

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_amp_runs_in_fp32(self):
        head, x = self.head.cuda(), self.x.cuda()
        x[0] = 0
        with torch.autocast("cuda", dtype=torch.float16):
            out = head(x.half())
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())

    def test_gradient_reaches_weight_and_scale(self):
        F.cross_entropy(self.head(self.x), torch.arange(6)).backward()
        for n, p in self.head.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), n)
            self.assertGreater(p.grad.abs().sum().item(), 0, n)

    def test_update_fc_keeps_old_rows_and_scale(self):
        def net(head, cosine):
            bb = nn.Module()
            bb.head, bb.use_cosine_head = head, cosine
            stub = types.SimpleNamespace(backbone=bb)
            stub.update_fc = types.MethodType(QuanAdapterNet.update_fc, stub)
            return stub

        with torch.no_grad():
            self.head.scale.fill_(13.7)
        old_w, old_out = self.head.weight.detach().clone(), self.head(self.x).detach()
        n = net(self.head, True)
        n.update_fc(12)
        self.assertIs(n.backbone.head, self.head)              # already large enough
        n.update_fc(20)
        new = n.backbone.head
        self.assertEqual((tuple(new.weight.shape), new.out_features), ((20, D), 20))
        self.assertTrue(torch.equal(new.weight[:12], old_w))
        self.assertTrue(torch.equal(new.scale, self.head.scale))
        self.assertTrue(new.weight.requires_grad and new.scale.requires_grad)
        self.assertGreater(new.weight[12:].abs().min(dim=1).values.max().item(), 0)
        self.assertLess((new(self.x)[:, :12] - old_out).abs().max().item(), 1e-5)
        linear = net(nn.Linear(D, 12), False)
        linear.update_fc(12)
        with self.assertRaises(NotImplementedError):
            linear.update_fc(20)

    def test_optimizer_groups(self):
        """weight + scale train with the head's optimizer; only the scale has no weight decay."""
        for cfg, over in (("quan_adapter", {}), (CFG, {})):
            with self.subTest(cfg=cfg):
                learner = _build(cfg, use_cosine_head=True, **over)
                head = learner._network.backbone.head
                opt = learner.get_optimizer(learner._network.backbone)
                if cfg == CFG:
                    opt = opt.optimizers[0]                     # SGD of the head
                where = {id(p): g for g in opt.param_groups for p in g["params"]}
                self.assertAlmostEqual(where[id(head.weight)]["lr"], learner.init_lr * 0.1)
                self.assertAlmostEqual(where[id(head.scale)]["lr"], learner.init_lr * 0.1)
                self.assertEqual(where[id(head.weight)]["weight_decay"], learner.weight_decay)
                self.assertEqual(where[id(head.scale)]["weight_decay"], 0.0)


# --------------------------------------------------------------------------- push loss
class ProtoPushLossTests(unittest.TestCase):
    def setUp(self):
        self.means = F.normalize(torch.eye(8)[:3], dim=-1)

    def _feature(self, cos):
        f = torch.zeros(1, 8)
        f[0, 0], f[0, 7] = cos, (1 - cos ** 2) ** 0.5
        return (4.0 * f).requires_grad_(True)                   # the norm must not matter

    def test_zero_below_the_margin(self):
        for cos in (-0.9, 0.0, 0.49):
            f = self._feature(cos)
            loss, sim = prototype_push_loss(f, self.means, 0.5)
            loss.backward()
            self.assertEqual(loss.item(), 0.0)
            self.assertEqual(f.grad.abs().sum().item(), 0.0)
            self.assertAlmostEqual(sim.item(), max(cos, 0.0), places=5)

    def test_positive_above_the_margin_and_descent_lowers_the_cosine(self):
        f = self._feature(0.8)
        means = self.means.clone().requires_grad_(False)
        loss, sim = prototype_push_loss(f, means, 0.5)
        self.assertAlmostEqual(loss.item(), 0.3, places=5)
        loss.backward()
        self.assertGreater(f.grad.abs().sum().item(), 0)
        self.assertIsNone(means.grad)
        _, after = prototype_push_loss(f.detach() - f.grad, means, 0.5)
        self.assertLess(after.item(), sim.item())


class ProtoPushActivationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.learner = _build(CFG, lambda_proto_push=0.5, proto_push_margin=-1.0)

    def setUp(self):
        l = self.learner
        l.lambda_proto_push, l._cur_task, l._known_classes, l._total_classes = 0.5, 1, N, 2 * N
        l.cls_mean = {c: 3.0 * torch.randn(D) for c in range(N)}

    def test_active_only_for_later_tasks_with_statistics(self):
        l = self.learner
        means = l._old_class_means_for_push()
        self.assertEqual(means.shape, (N, D))
        self.assertLess((means.norm(dim=-1) - 1).abs().max().item(), 1e-5)
        self.assertFalse(means.requires_grad)
        l.lambda_proto_push = 0.0
        self.assertIsNone(l._old_class_means_for_push())
        l.lambda_proto_push, l._cur_task, l._known_classes = 0.5, 0, 0
        self.assertIsNone(l._old_class_means_for_push())
        l._cur_task, l._known_classes, l.cls_mean = 1, N, {}
        with self.assertLogs(level="WARNING"):
            self.assertIsNone(l._old_class_means_for_push())

    def test_multi_centroid_means_are_all_used(self):
        l = self.learner
        l.cls_mean = {c: [torch.randn(D, dtype=torch.float64) for _ in range(3)] for c in range(N)}
        means = l._old_class_means_for_push()
        self.assertEqual((means.shape, means.dtype), ((3 * N, D), torch.float32))

    def test_gradient_reaches_the_current_adapter_only(self):
        l, bb = self.learner, self.learner._network.backbone
        torch.manual_seed(1)
        with torch.no_grad():                                   # lam = 0 at init blocks B_K
            for n, p in bb.cur_adapter.named_parameters():
                if n.endswith(".lam"):
                    p.normal_(0, 0.5)
        means = l._old_class_means_for_push()
        before = means.clone()
        out = l._network(_DM(2 * N).x[0], test=False)
        loss, _ = prototype_push_loss(out["features"], means, l.proto_push_margin)
        self.assertGreater(loss.item(), 0)
        l._network.zero_grad()
        loss.backward()
        for n, p in bb.cur_adapter.named_parameters():
            if p.requires_grad:
                self.assertGreater(p.grad.abs().sum().item(), 0, n)
        self.assertTrue(all(p.grad is None for p in bb.head.parameters()))
        self.assertIsNone(means.grad)
        self.assertTrue(torch.equal(means, before))
        l._network.zero_grad()

    def test_fused_training_exposes_the_current_adapter_feature(self):
        """include_current_fused: CE sees the fused feature, the push the current adapter's."""
        l = _build("quanta_qkd_uniform_3task", use_cosine_head=True)
        bb = l._network.backbone
        self.assertEqual(bb.training_routing, "include_current_fused")
        ca._begin_task(l)
        with torch.no_grad():
            for p in bb.cur_adapter.parameters():
                p.add_(0.05 * torch.randn_like(p))
        bb.add_adapter_to_list()
        bb.eval()
        x = _DM(2 * N).x[0]
        out = l._network(x, test=False)
        with torch.no_grad():
            own = bb._features_from_embedded(bb._embed_input(x), bb.cur_adapter)
        self.assertLess((out["student_features"] - own).abs().max().item(), 1e-5)
        self.assertGreater((out["features"] - own).abs().max().item(), 1e-3)

    def test_legacy_class_means_are_rejected(self):
        with self.assertRaises(ValueError):
            _build("quan_adapter", lambda_proto_push=0.5)
        _build("quan_adapter", lambda_proto_push=0.5, ca_feature_source="trained_adapter")


# --------------------------------------------------------------------------- 2-task runs
class TwoTaskTests(unittest.TestCase):
    """Real training of 2 tasks with both options on, checkpoint, both checkpoint scripts."""
    OVER = dict(use_cosine_head=True, cosine_head_scale=16.0, lambda_proto_push=0.5,
                proto_push_margin=0.1)

    @classmethod
    def setUpClass(cls):
        cls.ca_log = []
        real_align = qa.Learner.classifer_align

        def spy(self, model):
            head = model.backbone.head
            w, s = head.weight.detach().clone(), head.scale.detach().clone()
            with mock.patch.object(qa.optim, "SGD", wraps=torch.optim.SGD) as sgd:
                real_align(self, model)
            cls.ca_log.append(dict(w=w, s=s, w1=head.weight.detach().clone(),
                                   s1=head.scale.detach().clone(), groups=sgd.call_args[0][0]))

        case = cls("test_push_is_logged_for_the_second_task_only")
        with mock.patch.object(qa.Learner, "classifer_align", spy), case.assertLogs(level="INFO") as log:
            cls.learner = _train(**cls.OVER)
        cls.log = log.output
        cls.x = _DM(2 * N).x[:, 0]
        cls.ref = _eval(cls.learner, cls.x)

    def _save(self, seed=1):
        folder = _tmp.tmpdir(self)
        path = os.path.join(folder, f"final_seed{seed}.pt")
        self.learner.save_full_checkpoint(path, include_backbone=False)
        return folder, path

    def test_push_is_logged_for_the_second_task_only(self):
        lines = [l for l in self.log if "ProtoPush" in l]
        self.assertEqual(len(lines), SMALL["epochs"])
        self.assertIn("Task 1, Epoch 1/1 => Push", lines[0])
        self.assertIn("max_cos_old", lines[0])

    def test_push_enters_the_training_loss(self):
        """Same seed without the push: another adapter for task 1, the same one for task 0."""
        off = _train(**{**self.OVER, "lambda_proto_push": 0.0})
        a, b = self.learner._network.backbone.adapter_list, off._network.backbone.adapter_list
        same = [all(torch.equal(p, q) for p, q in zip(a[t].parameters(), b[t].parameters()))
                for t in range(2)]
        self.assertEqual(same, [True, False])

    def test_alignment_updates_weight_and_scale(self):
        self.assertEqual(len(self.ca_log), 1)
        r = self.ca_log[0]
        self.assertFalse(torch.equal(r["w"], r["w1"]))
        self.assertFalse(torch.equal(r["s"], r["s1"]))
        self.assertTrue(torch.isfinite(r["w1"]).all() and torch.isfinite(r["s1"]))
        self.assertGreater(r["s1"].item(), 1.0)
        head = self.learner._network.backbone.head
        self.assertEqual([([id(p) for p in g["params"]], g["weight_decay"]) for g in r["groups"]],
                         [([id(head.weight)], self.learner.weight_decay), ([id(head.scale)], 0.0)])

    def test_checkpoint_round_trip(self):
        _, path = self._save()
        meta = torch.load(path, map_location="cpu", weights_only=False)["meta"]
        self.assertEqual((meta["use_cosine_head"], meta["cosine_head_scale"]), (True, 16.0))
        # another initial scale and class count: the checkpoint's own values win
        fresh = _build(CFG, **{**SMALL, **self.OVER, "cosine_head_scale": 30.0,
                                          "nb_classes": 7 * N})
        fresh.load_full_checkpoint(path)
        bb = fresh._network.backbone
        self.assertIsInstance(bb.head, CosineHead)
        self.assertEqual((bb.head.out_features, bb.cosine_head_scale), (2 * N, 16.0))
        self.assertTrue(torch.equal(bb.head.scale, self.learner._network.backbone.head.scale))
        out = _eval(fresh, self.x)
        self.assertLess((out["logits"] - self.ref["logits"]).abs().max().item(), 1e-5)
        self.assertLess((out["task_alpha"] - self.ref["task_alpha"]).abs().max().item(), 1e-5)

    def test_head_type_mismatch_and_old_checkpoints(self):
        folder, path = self._save()
        with self.assertRaisesRegex(ValueError, "use_cosine_head"):
            _build(CFG, **SMALL).load_full_checkpoint(path)
        # a checkpoint written before the two keys existed is a linear-head checkpoint
        linear = _build(CFG, **SMALL)
        ca._begin_task(linear)
        ca._finish_task(linear)
        old = os.path.join(folder, "old.pt")
        linear.save_full_checkpoint(old, include_backbone=False)
        ckpt = torch.load(old, map_location="cpu", weights_only=False)
        for k in ("use_cosine_head", "cosine_head_scale"):
            del ckpt["meta"][k]
        torch.save(ckpt, old)
        fresh = _build(CFG, **SMALL)
        fresh.load_full_checkpoint(old)
        self.assertIs(type(fresh._network.backbone.head), nn.Linear)
        self.assertTrue(torch.equal(_eval(fresh, self.x)["logits"], _eval(linear, self.x)["logits"]))
        with self.assertRaisesRegex(ValueError, "use_cosine_head"):
            _build(CFG, **{**SMALL, **self.OVER}).load_full_checkpoint(old)

    def _run_dir(self):
        folder, _ = self._save()
        cfg = os.path.join(folder, "cfg.json")
        with open(cfg, "w") as f:
            json.dump({k: v for k, v in self.learner.args.items() if k != "device"}, f)
        with open(os.path.join(folder, "metrics_seed1.json"), "w") as f:
            json.dump({"config": cfg, "seed": 1, "top1_curve": [0.0, 0.0]}, f)
        return folder, cfg

    def _fake_vit(self):
        from backbone import vit_quan_adapter as vq

        def build(**kw):
            kw.pop("checkpoint_path", None)
            torch.manual_seed(0)                                # the frozen "pretrained" ViT
            return vq.VisionTransformer(
                patch_size=16, embed_dim=D, depth=3, num_heads=12, mlp_ratio=4, qkv_bias=True,
                norm_layer=ca.partial(nn.LayerNorm, eps=1e-6), **kw)

        return mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", build)

    def test_eval_checkpoint_script(self):
        from scripts import eval_checkpoint as ec
        folder, cfg = self._run_dir()
        # the config in the checkout lost the flag: the checkpoint metadata decides
        with open(cfg) as f:
            args = json.load(f)
        del args["use_cosine_head"]
        with open(cfg, "w") as f:
            json.dump(args, f)
        argv = ["eval_checkpoint.py", folder, "--device", "cpu", "--num-workers", "0",
                "--modes", "as_trained,backbone_only"]
        with self._fake_vit(), mock.patch("utils.data_manager.DataManager",
                                          lambda *a, **k: _DM(2 * N, per_cls=1)), \
                mock.patch.object(sys, "argv", argv):
            ec.main()
        with open(os.path.join(folder, "eval_modes_seed1.json")) as f:
            res = json.load(f)
        self.assertEqual([r["mode"] for r in res["results"]], ["as_trained", "backbone_only"])
        want = 100.0 * (_eval(self.learner, _DM(2 * N, per_cls=1).x[:, 0])["logits"].argmax(1)
                        == torch.arange(2 * N)).float().mean().item()
        self.assertAlmostEqual(res["results"][0]["top1"], want, places=1)

    def test_benchmark_checkpoints_script(self):
        from scripts import benchmark_checkpoints as bench
        folder, _ = self._run_dir()
        with self._fake_vit():                                  # built with 200 classes, then resized
            row = bench.bench_run(folder, "cpu", batch=2, warmup=0, iters=1, amp=False)
            model, _ = bench.load_model(*bench.resolve_run(folder)[1:], "cpu", False)
        self.assertEqual(row["tasks"], 2)
        self.assertGreater(row["ms_batch1"], 0)
        with torch.no_grad():
            out = model(self.x, test=True)["logits"]
        self.assertLess((out - self.ref["logits"]).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
