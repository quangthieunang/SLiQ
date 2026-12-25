"""``teacher_routing="argmax"``: the KD teacher is the router's top-1 frozen adapter, read from
the cached (U, V, lam) like ``inference_routing="argmax"``.  Reference = the same model with
``argmax_fast_path=False`` (one-hot alpha through ``LieFusionPool``).  CPU, plus one AMP test on CUDA."""
import unittest
from unittest import mock

import torch

try:
    import test_argmax_fast_path as fp
    import test_router_align_stability as rs
except ImportError:  # python -m unittest tests.test_teacher_routing
    from tests import test_argmax_fast_path as fp
    from tests import test_router_align_stability as rs

import backbone.stiefel_adapter as sa
from backbone.paper_qkd import TaskInteractionDistillation, sparsity_regularization

base = fp.base


class ArgmaxTeacherTests(unittest.TestCase):
    _vit = base.PipelineSmokeTests._vit
    _finish_task = base.SVDFreeWiringTests._finish_task
    _model = fp.ArgmaxFastPathTests._model
    C3A = fp.ArgmaxFastPathTests.C3A

    def _train_model(self, n_old, fast=True, teacher="argmax", **extra):
        """``n_old`` frozen tasks, router frozen, adapter + head trainable (as the learner sets it)."""
        extra = extra if teacher is None else {"teacher_routing": teacher, **extra}
        model = self._model(n_old, fast, **extra)
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith(("cur_adapter.", "head.")))
        return model.train()

    @staticmethod
    def _kd(out):
        return TaskInteractionDistillation()(out["student_logits"], out["teacher_logits"], out["teacher_alpha"])

    def test_soft_is_the_default_and_bit_identical(self):
        x = torch.randn(2, 3, 224, 224)
        for n_old in (1, 3):
            default, soft = self._train_model(n_old, teacher=None), self._train_model(n_old, teacher="soft")
            soft.load_state_dict(default.state_dict())
            self.assertEqual(default.teacher_routing, "soft")
            a, b = default(x), soft(x)
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assertTrue(torch.equal(a[k], b[k]), k)
            self.assertEqual(len(default._argmax_cache), 0)      # the soft path never reads the cache

    def test_cached_teacher_matches_one_hot_lie_fusion(self):
        x = torch.randn(6, 3, 224, 224)
        print()
        for n_old in (1, 2, 4):
            fast, ref = self._train_model(n_old), self._train_model(n_old, fast=False)
            ref.load_state_dict(fast.state_dict())
            a, b = fast(x), ref(x)
            self.assertTrue(torch.equal(a["task_alpha"], b["task_alpha"]))
            self.assertEqual(tuple(a["teacher_logits"].shape), (6, 1, 10))
            for k in ("teacher_features", "teacher_logits"):
                self.assertTrue(torch.isfinite(a[k]).all())
                err = (a[k] - b[k]).abs().max().item()
                print(f"  T_old={n_old}: max |{k} cache - one-hot Lie| = {err:.2e}")
                self.assertLess(err, 1e-4)
            self.assertEqual((len(fast._argmax_cache), len(ref._argmax_cache)), (1, 0))

    def test_each_sample_gets_the_adapter_it_was_routed_to(self):
        model = self._train_model(3)
        x, want = torch.randn(4, 3, 224, 224), torch.tensor([2, 0, 1, 2])
        soft = torch.full((4, 3), 0.25).scatter_(1, want[:, None], 0.5)       # clearly not one-hot
        with mock.patch.object(model, "_paper_task_weights", lambda h, pool: (soft.log(), soft)):
            out = model(x)
        self.assertTrue(torch.equal(out["task_alpha"], torch.nn.functional.one_hot(want, 3).float()))
        with torch.no_grad():
            emb = model._embed_input(x)
            per = torch.stack([model._features_from_embedded(emb[i:i + 1], model.adapter_list[int(t)])[0]
                               for i, t in enumerate(want)])
        self.assertLess((out["teacher_features"] - per).abs().max().item(), 1e-4)

    def test_teacher_is_what_inference_argmax_runs(self):
        model = self._train_model(3)
        x = torch.randn(4, 3, 224, 224)
        out = model(x)
        model.eval()
        with torch.no_grad():
            ev = model(x, test=True)
        self.assertTrue(torch.equal(out["task_alpha"].argmax(-1), ev["predicted_tasks"]))
        self.assertTrue(torch.equal(out["teacher_logits"][:, 0], ev["logits"]))

    def test_gradient_reaches_only_the_current_adapter_and_head(self):
        x, y = torch.randn(2, 3, 224, 224), torch.tensor([1, 2])
        for n_old in (1, 2):
            model = self._train_model(n_old)
            # even a router left trainable gets nothing from the hard teacher
            model.svd_free_qgtm.requires_grad_(True)
            out = model(x)
            for k in ("task_scores", "task_alpha", "teacher_logits", "teacher_features"):
                self.assertFalse(out[k].requires_grad, k)
            sparse = sparsity_regularization(out["task_alpha"], "entropy")
            self.assertEqual(sparse.item(), 0.0)
            kd = self._kd(out)
            kd.backward(retain_graph=True)                       # KD alone reaches the student
            self.assertTrue(all(a.lam.grad.abs().sum() > 0 for a in model.cur_adapter))
            model.zero_grad()
            (torch.nn.functional.cross_entropy(out["logits"], y) + kd + 0.05 * sparse).backward()
            for n, p in model.named_parameters():
                if n.startswith("cur_adapter."):
                    self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all(), n)
                elif not n.startswith("head."):
                    self.assertIsNone(p.grad, n)

    def test_no_taylor_or_qr_for_the_teacher_after_the_cache_is_built(self):
        model = self._train_model(3)
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            emb = model._embed_input(x)
            model._argmax_teacher(emb, None)
        boom = mock.Mock(side_effect=AssertionError("Taylor/QR called for the teacher"))
        with mock.patch.object(sa, "_qr_reorth", boom), mock.patch.object(sa, "batched_taylor_stiefel", boom), \
                mock.patch.object(sa.StiefelTaylorMap, "get_stiefel_matrix", boom):
            model._argmax_teacher(emb, None)

    def test_invalid_settings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "teacher_routing"):
            self._model(0, teacher_routing="hard")
        with self.assertRaisesRegex(ValueError, "use_lie_algebra_fusion"):
            self._model(0, teacher_routing="argmax", use_lie_algebra_fusion=False)
        with self.assertRaisesRegex(ValueError, "router_freeze_in_adapter_training"):
            rs.ca._build_learner("stiefel_taylor_full_fp32", **{**rs.OVER, "teacher_routing": "argmax"})

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_amp_training_step_on_cuda(self):
        x, y = torch.randn(4, 3, 224, 224).cuda(), torch.tensor([1, 2, 3, 4]).cuda()
        for n_old in (1, 3):
            outs = {}
            for fast in (True, False):
                model = self._train_model(n_old, fast=fast, use_amp=True).cuda()
                scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
                out = outs[fast] = model(x)
                self.assertEqual(out["teacher_logits"].dtype, torch.float32)
                loss = torch.nn.functional.cross_entropy(out["logits"], y) + self._kd(out)
                self.assertTrue(torch.isfinite(loss))
                scaler.scale(loss).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.cur_adapter.parameters()))
                self.assertTrue(all(a.lam.grad.abs().sum() > 0 for a in model.cur_adapter))
                self.assertTrue(all(p.grad is None for p in model.svd_free_qgtm.parameters()))
            self.assertTrue(torch.equal(outs[True]["task_alpha"], outs[False]["task_alpha"]))
            # half-precision ViT blocks: the two paths round differently
            self.assertLess((outs[True]["teacher_logits"] - outs[False]["teacher_logits"]).abs().max().item(), 2e-2)


class ArgmaxTeacherLearnerTests(unittest.TestCase):
    setUp = rs.RouterFreezeTests.setUp

    def test_real_training_loop(self):
        """Task 3 of the real ``Learner._train``: hard teacher, zero entropy term, router untouched."""
        learner = rs._second_to_third_task(router_freeze_in_adapter_training=True, teacher_routing="argmax")
        bb = learner._network.backbone
        before = rs._state(bb.svd_free_qgtm)
        lam0 = [a.lam.detach().clone() for a in bb.cur_adapter]
        with self.assertLogs(level="INFO") as logs:
            rs._train_adapter(learner)
        text = "\n".join(logs.output)
        self.assertIn("teacher_routing=argmax", text)
        self.assertRegex(text, r"QKD \d+\.\d{3}, Sparse 0\.000, .*QGTM_grad 0\.000e\+00")
        for k, v in rs._state(bb.svd_free_qgtm).items():
            self.assertTrue(torch.equal(v, before[k]), k)
        self.assertTrue(any(not torch.equal(a.lam, l) for a, l in zip(bb.adapter_list[-1], lam0)))


if __name__ == "__main__":
    unittest.main()
