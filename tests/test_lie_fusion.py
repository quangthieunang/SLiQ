"""Step 3 tests: Lie-algebra fusion (one ViT pass instead of T_old branches)."""
import statistics
import time
import unittest

import torch

try:
    import test_stiefel_adapter as base
except ImportError:  # run as ``python -m unittest tests.test_lie_fusion``
    from tests import test_stiefel_adapter as base

_tuning_config = base._tuning_config

from backbone.paper_qkd import TaskInteractionDistillation, sparsity_regularization
from backbone.stiefel_adapter import (FusedStiefelLayer, LieFusionPool, StiefelSVDAdapter,
                                      batched_taylor_stiefel)

try:
    import _tmp
except ImportError:
    from tests import _tmp


D = 768


def _adapters(n_layers, ranks, init_scale=0.005, order=3, seed=0):
    torch.manual_seed(seed)
    out = []
    for k in ranks:
        layer_set = []
        for _ in range(n_layers):
            a = StiefelSVDAdapter(D, rank=8, intrinsic_rank=k, order=order, init_scale=init_scale)
            with torch.no_grad():
                a.lam.normal_(0, 0.5)
            layer_set.append(a)
        out.append(layer_set)
    return out


def _fro_err(Q):  # [B, d, K] -> [B]
    eye = torch.eye(Q.shape[-1])
    return torch.linalg.norm(Q.transpose(1, 2) @ Q - eye, dim=(1, 2))


class LieFusionMathTests(unittest.TestCase):
    def test_batched_taylor_matches_single(self):
        a = StiefelSVDAdapter(D, rank=8, intrinsic_rank=4, init_scale=0.01)
        B = a.U_map.get_strict_B()
        Q = batched_taylor_stiefel(B.unsqueeze(0).repeat(3, 1, 1), 8, 3)
        self.assertTrue(torch.allclose(Q[1], a.U_map.get_stiefel_matrix(), atol=1e-6))

    def test_2_geodesic_orthogonality_preserved(self):
        print()
        torch.manual_seed(1)
        for order, scale in ((3, 0.005), (4, 0.005), (4, 0.02)):
            sets = _adapters(1, [4, 4, 4, 4], init_scale=scale, order=order)
            pool = LieFusionPool(1, D, 8)
            for s in sets:
                pool.append(s)
            alpha = torch.distributions.Dirichlet(torch.ones(4)).sample((6,))
            bu, bv, _ = pool.fuse_layer(alpha, 0)
            U = batched_taylor_stiefel(bu, 8, order)
            V = batched_taylor_stiefel(bv, 8, order)
            Qs = torch.stack([s[0].U_map.get_stiefel_matrix() for s in sets])      # [T,d,K]
            naive = torch.einsum("bt,tdk->bdk", alpha, Qs)
            e_u, e_v, e_n = _fro_err(U).max().item(), _fro_err(V).max().item(), _fro_err(naive).max().item()
            print(f"  order={order} init_scale={scale}: lie-fused ||UtU-I||={e_u:.2e} ||VtV-I||={e_v:.2e}"
                  f" | naive sum_i a_i U_i = {e_n:.2e}")
            if scale == 0.005:
                self.assertLess(max(e_u, e_v), 1e-4)
                self.assertGreater(e_n, 10 * e_u)

    def test_3_mismatched_intrinsic_rank_zero_padding(self):
        sets = _adapters(2, [1, 4, 8])
        pool = LieFusionPool(2, D, 8)
        for s in sets:
            pool.append(s)
        self.assertEqual(pool.BU.shape, (3, 2, D, 8))
        self.assertTrue(torch.equal(pool.BU[0, :, :, 1:], torch.zeros(2, D, 7)))
        x = torch.randn(3, 5, D)
        for j in range(3):
            alpha = torch.nn.functional.one_hot(torch.full((3,), j), 3).float()
            fused = FusedStiefelLayer(pool, 1, alpha, order=3)(x, add_residual=False)
            ref = sets[j][1](x, add_residual=False)
            self.assertLess((fused - ref).abs().max().item(), 1e-5, f"task {j}")
        alpha = torch.softmax(torch.randn(3, 3), -1)
        out = FusedStiefelLayer(pool, 0, alpha, order=3)(x, add_residual=False)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())
        # appending a larger-K' task after smaller ones re-pads old entries exactly
        pool2 = LieFusionPool(2, D, 8)
        for s in sets[:2]:
            pool2.append(s)
        self.assertEqual(pool2.BU.shape[-1], 4)
        pool2.append(sets[2])
        self.assertTrue(torch.equal(pool2.BU, pool.BU))

    def test_flag_validation(self):
        v = base.PipelineSmokeTests._vit
        with self.assertRaises(ValueError):
            v(self_stub(), _tuning_config("bottleneck", method_variant="paper_qkd",
                                          use_lie_algebra_fusion=True))
        with self.assertRaises(ValueError):
            v(self_stub(), _tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                          use_lie_algebra_fusion=True,
                                          training_routing="include_current_fused"))


def self_stub():
    return unittest.TestCase()


class LieFusionModelTests(unittest.TestCase):
    _vit = base.PipelineSmokeTests._vit
    _learner_stub = base.PipelineSmokeTests._learner_stub
    _finish_task = base.SVDFreeWiringTests._finish_task
    _prep = base.CleanRoutingAndCheckpointTests._prep
    _roundtrip = base.CleanRoutingAndCheckpointTests._roundtrip
    _train_loss = base.SVDFreeWiringTests._train_loss

    def _model(self, **extra):
        cfg = _tuning_config("stiefel_taylor", method_variant="paper_qkd",
                             use_svd_free_qgtm=True, use_lie_algebra_fusion=True,
                             use_lie_fusion_eval=True, **extra)
        return self._vit(cfg)

    def test_1_one_hot_equivalence_four_tasks(self):
        model = self._model()
        for _ in range(4):
            self._finish_task(model)
        self.assertEqual(len(model.lie_pool), 4)
        x = torch.randn(2, 3, 224, 224)
        model.eval()
        with torch.no_grad():
            emb = model._embed_input(x)
            outs = []
            for j in range(4):
                alpha = torch.nn.functional.one_hot(torch.full((2,), j), 4).float()
                fused = model.forward_with_lie_fusion(emb, alpha)
                ref = model._features_from_embedded(emb, model.adapter_list[j])
                self.assertLess((fused - ref).abs().max().item(), 1e-5, f"task {j}")
                outs.append(ref)
            self.assertGreater((outs[0] - outs[1]).abs().max().item(), 1e-4)  # tasks differ

    def test_4_gradient_flows_through_alpha_to_router(self):
        model = self._model()
        self._prep(model)
        x, y = torch.randn(2, 3, 224, 224), torch.tensor([1, 2])
        self._finish_task(model)
        self._finish_task(model)                      # T_old = 2 (task 3)
        model.train()
        out = model(x)
        self.assertEqual(tuple(out["task_alpha"].shape), (2, 2))
        self.assertEqual(tuple(out["teacher_logits"].shape), (2, 1, 10))
        self.assertTrue(out["teacher_logits"].requires_grad)
        kd = TaskInteractionDistillation(detach_teacher=False)(
            out["student_logits"], out["teacher_logits"], out["teacher_alpha"])
        kd.backward()                                  # L_QKD only
        q = model.svd_free_qgtm
        for name, prm in (("theta", q.theta), ("angle_proj.weight", q.angle_proj.weight),
                          ("pqk_head.weight", q.pqk_head.weight)):
            self.assertIsNotNone(prm.grad, name)
            self.assertGreater(prm.grad.abs().sum().item(), 0, name)
        for ad in model.adapter_list:                  # frozen history gets nothing
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in ad.parameters()))
        self.assertFalse(model.lie_pool.BU.requires_grad)
        # the default (detaching) KD must NOT reach the router through the teacher
        model.zero_grad()
        out = model(x)
        TaskInteractionDistillation(detach_teacher=True)(
            out["student_logits"], out["teacher_logits"], out["teacher_alpha"]).backward()
        self.assertTrue(q.theta.grad is None or q.theta.grad.abs().sum().item() == 0)

    def test_detach_alpha_teacher_branch_is_no_grad(self):
        x = torch.randn(2, 3, 224, 224)
        outs = {}
        for detach in (False, True):
            model = self._model(lie_detach_alpha=detach)
            self._prep(model)
            for _ in range(2):
                self._finish_task(model)           # T_old = 2
            torch.manual_seed(3)
            model.train()
            outs[detach] = (model, model(x))
        model, out = outs[True]
        self.assertFalse(out["teacher_logits"].requires_grad)
        self.assertIsNone(out["teacher_logits"].grad_fn)
        self.assertFalse(out["teacher_features"].requires_grad)
        self.assertIsNone(out["teacher_features"].grad_fn)
        self.assertTrue(out["task_alpha"].requires_grad)        # router graph is kept
        # same weights -> same teacher as the non-detached branch
        ref_model, ref = outs[False]
        model.load_state_dict(ref_model.state_dict(), strict=False)
        model.eval(); ref_model.eval()
        with torch.no_grad():
            a = model(x)["teacher_logits"]
            b = ref_model(x)["teacher_logits"]
        self.assertLess((a - b).abs().max().item(), 1e-5)
        # KD alone must not reach the router; sparsity (entropy) still does
        model.train()
        out = model(x)
        kd = TaskInteractionDistillation(detach_teacher=False)(
            out["student_logits"], out["teacher_logits"], out["teacher_alpha"])
        kd.backward()
        q = model.svd_free_qgtm
        for prm in (q.theta, q.angle_proj.weight, q.pqk_head.weight):
            self.assertTrue(prm.grad is None or prm.grad.abs().sum().item() == 0)
        model.zero_grad()
        sparsity_regularization(model(x)["task_alpha"], "entropy").backward()
        self.assertGreater(q.theta.grad.abs().sum().item()
                           + q.angle_proj.weight.grad.abs().sum().item(), 0)

    def test_5_scaling_benchmark(self):
        model = self._model()
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        rows, lie_t, old_t = [], {}, {}

        def bench(flag):
            model.use_lie_fusion_eval = flag
            with torch.no_grad():
                model(x, test=True)
                ts = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    model(x, test=True)
                    ts.append((time.perf_counter() - t0) * 1000)
            return statistics.median(ts)

        for T in range(1, 11):
            self._finish_task(model)
            if T in (2, 5, 10):
                old_t[T], lie_t[T] = bench(False), bench(True)
        print("\n  eval forward, CPU, batch=2 (ms/batch)")
        print("  %-4s %14s %14s %9s" % ("T", "O(T) branches", "Lie fusion O(1)", "speedup"))
        for T in (2, 5, 10):
            print("  %-4d %14.0f %14.0f %8.2fx" % (T, old_t[T], lie_t[T], old_t[T] / lie_t[T]))
        self.assertLess(lie_t[10], 1.6 * lie_t[2])
        self.assertLess(lie_t[10], old_t[10])
        self.assertGreater(old_t[10], 2.0 * old_t[2])

    def test_6_checkpoint_roundtrip_with_lie_fusion(self):
        model, fresh = self._roundtrip(adapter_type="stiefel_taylor", use_svd_free_qgtm=True,
                                       use_lie_algebra_fusion=True, use_lie_fusion_eval=True)
        self.assertEqual(len(fresh.lie_pool), 2)
        self.assertTrue(torch.equal(fresh.lie_pool.BU, model.lie_pool.BU))
        self.assertTrue(fresh.use_lie_fusion_eval)
        import os, tempfile
        path = os.path.join(_tmp.tmpdir(self), "c.pt")
        model.save_full_checkpoint(path)
        no_lie = self._vit(_tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                          use_svd_free_qgtm=True))
        with self.assertRaises(ValueError):
            no_lie.load_full_checkpoint(path)

    def test_eval_one_task_and_argmax(self):
        for mode in ("weighted_fusion", "argmax"):
            model = self._model(inference_routing=mode)
            model.eval()
            x = torch.randn(2, 3, 224, 224)
            for n in (1, 2, 3):
                self._finish_task(model)
                with torch.no_grad():
                    out = model(x, test=True)
                self.assertEqual(out["task_alpha"].shape, (2, n))
                self.assertTrue(torch.isfinite(out["logits"]).all())


if __name__ == "__main__":
    unittest.main()
