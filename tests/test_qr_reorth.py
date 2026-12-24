"""``stiefel_qr_reorth``: thin QR (sign-pinned by diag R) right after the Taylor map.

CPU unit tests (an extra AMP-FP16 check runs only when CUDA is available).
"""
import math
import unittest

import torch

try:
    import test_stiefel_adapter as base
except ImportError:  # run as ``python -m unittest tests.test_qr_reorth``
    from tests import test_stiefel_adapter as base

from backbone.stiefel_adapter import (FusedStiefelLayer, LieFusionPool, StiefelSVDAdapter,
                                      StiefelTaylorMap, _qr_reorth, batched_taylor_stiefel,
                                      forward_fused_stiefel, taylor_stiefel)

_tuning_config = base._tuning_config
ShapeRecorder = base.ShapeRecorder

D, K, ORDER = 768, 8, 4
NORMS = (0.3, 1.5, 3.0, 10.0)
INTRINSIC = (1, 4, 8)


def _strict_B(k, norm, seed=0, d=D):
    g = torch.Generator().manual_seed(seed)
    B = torch.randn(d, k, generator=g) * torch.tril(torch.ones(d, k), diagonal=-1)
    return B * (norm / B.norm())


def _ortho_err(Q):
    eye = torch.eye(Q.shape[-1], dtype=Q.dtype)
    return torch.linalg.norm(Q.transpose(-1, -2) @ Q - eye, dim=(-2, -1))


def _qr_adapters(n_layers, ranks, seed=0, scale=0.3):
    torch.manual_seed(seed)
    out = []
    for k in ranks:
        layer_set = []
        for _ in range(n_layers):
            a = StiefelSVDAdapter(D, rank=K, intrinsic_rank=k, order=ORDER, init_scale=0.005,
                                  stiefel_qr_reorth=True)
            with torch.no_grad():
                a.lam.normal_(0, 0.5)
                for m in (a.U_map, a.V_map):
                    m.B_K.copy_(_strict_B(k, scale, seed=int(torch.randint(0, 10**6, ()))))
            layer_set.append(a)
        out.append(layer_set)
    return out


class QRReorthMathTests(unittest.TestCase):
    def test_orthogonality_all_norms_and_intrinsic_ranks(self):
        rows = []
        for kp in INTRINSIC:
            for norm in NORMS:
                B = _strict_B(kp, norm, seed=kp * 100 + int(norm * 10))
                with self.subTest(kp=kp, norm=norm):
                    q_single = taylor_stiefel(B, K, ORDER, stiefel_qr_reorth=True)
                    q_batch = batched_taylor_stiefel(torch.stack((B, 0.5 * B)), K, ORDER,
                                                     stiefel_qr_reorth=True)
                    raw = taylor_stiefel(B, K, ORDER)
                    self.assertEqual(tuple(q_single.shape), (D, K))
                    self.assertEqual(tuple(q_batch.shape), (2, D, K))
                    self.assertLess(_ortho_err(q_single).item(), 1e-5)
                    self.assertLess(_ortho_err(q_batch).max().item(), 1e-5)
                    # the module path (StiefelTaylorMap) agrees with the functional one
                    m = StiefelTaylorMap(D, K, kp, ORDER, stiefel_qr_reorth=True)
                    with torch.no_grad():
                        m.B_K.copy_(B)
                    self.assertLess((m.get_stiefel_matrix() - q_single).abs().max().item(), 1e-5)
                    # QR spans the Taylor columns: Q R = Q_raw with diag(R) > 0
                    R = q_single.t() @ raw
                    rel = (q_single @ R - raw).abs().max() / raw.abs().max()
                    self.assertLess(rel.item(), 1e-5)
                    self.assertTrue((torch.diagonal(R) > 0).all())
                    rows.append((kp, norm, _ortho_err(raw).item(), _ortho_err(q_single).item()))
        print("\n  K'  ||B||_F   ||Q^TQ-I|| Taylor    + QR")
        for kp, norm, e_raw, e_qr in rows:
            print(f"  {kp:<3d} {norm:6.1f}   {e_raw:14.3e}   {e_qr:9.2e}")

    def test_zero_B_is_exactly_E_K(self):
        E = torch.eye(D, K)
        for kp in INTRINSIC:
            B = torch.zeros(D, kp)
            q = taylor_stiefel(B, K, ORDER, stiefel_qr_reorth=True)
            qb = batched_taylor_stiefel(torch.zeros(3, D, kp), K, ORDER, stiefel_qr_reorth=True)
            self.assertLess((q - E).abs().max().item(), 1e-6)
            self.assertLess((qb - E).abs().max().item(), 1e-6)
            # no column sign flip: diagonal is +1
            self.assertTrue(torch.all(torch.diagonal(q[:K]) > 0.999))
        # adapters still start as an exact no-op with QR enabled
        a = StiefelSVDAdapter(D, rank=K, intrinsic_rank=4, order=ORDER, stiefel_qr_reorth=True)
        x = torch.randn(2, 5, D)
        self.assertLess(a(x, add_residual=False).abs().max().item(), 1e-6)

    def test_sign_convention_is_continuous(self):
        """Small B -> Q close to E_K (no random column flips from LAPACK)."""
        B = _strict_B(4, 1e-3)
        q = taylor_stiefel(B, K, ORDER, stiefel_qr_reorth=True)
        self.assertLess((q - torch.eye(D, K)).abs().max().item(), 1e-2)
        q2 = _qr_reorth(-torch.eye(D, K))     # R diag negative -> flipped back
        self.assertLess((q2 + torch.eye(D, K)).abs().max().item(), 1e-6)

    def test_gradient_through_qr_and_no_dd_tensor(self):
        m = StiefelTaylorMap(D, K, 4, ORDER, init_scale=0.05, stiefel_qr_reorth=True)
        with ShapeRecorder() as rec:
            (m.get_stiefel_matrix() * torch.linspace(-1, 1, K)).sum().backward()
        g = m.B_K.grad
        self.assertIsNotNone(g)
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(g.abs().sum().item(), 0)
        self.assertNotIn((D, D), rec.shapes)
        self.assertLessEqual(max(math.prod(s) for s in rec.shapes), D * K)
        # batched path too
        B = _strict_B(4, 1.0).unsqueeze(0).repeat(2, 1, 1).requires_grad_(True)
        with ShapeRecorder() as rec:
            batched_taylor_stiefel(B, K, ORDER, stiefel_qr_reorth=True).square().mul(
                torch.arange(K, dtype=torch.float32)).sum().backward()
        self.assertTrue(torch.isfinite(B.grad).all() and B.grad.abs().sum() > 0)
        self.assertNotIn((2, D, D), rec.shapes)
        self.assertNotIn((D, D), rec.shapes)

    def test_default_is_unchanged(self):
        B = _strict_B(4, 1.5)
        self.assertTrue(torch.equal(taylor_stiefel(B, K, ORDER),
                                    batched_taylor_stiefel(B.unsqueeze(0), K, ORDER)[0]))
        m = StiefelTaylorMap(D, K, 4, ORDER)
        self.assertFalse(m.stiefel_qr_reorth)
        self.assertFalse(LieFusionPool(2, D, K).stiefel_qr_reorth)


class QRLieFusionPoolTests(unittest.TestCase):
    def test_one_hot_matches_each_adapter_with_zero_padding(self):
        L = 2
        tasks = _qr_adapters(L, INTRINSIC, seed=1)
        pool = LieFusionPool(L, D, K, stiefel_qr_reorth=True)
        for adapters in tasks:
            pool.append(adapters)
        self.assertEqual(tuple(pool.BU.shape), (3, L, D, 8))       # K' = [1, 4, 8] padded to 8
        x = torch.randn(len(INTRINSIC), 6, D)
        for j, adapters in enumerate(tasks):
            alpha = torch.nn.functional.one_hot(torch.full((x.shape[0],), j), 3).float()
            for layer in range(L):
                fused = FusedStiefelLayer(pool, layer, alpha, ORDER)
                self.assertTrue(fused.stiefel_qr_reorth)               # follows the pool
                ref = adapters[layer](x, add_residual=False)
                out = fused(x, add_residual=False)
                self.assertLess((out - ref).abs().max().item(), 1e-5, f"task {j} layer {layer}")
        # without QR in the fused path the same pool would NOT match QR adapters
        alpha = torch.nn.functional.one_hot(torch.zeros(x.shape[0], dtype=torch.long), 3).float()
        off = FusedStiefelLayer(pool, 0, alpha, ORDER, stiefel_qr_reorth=False)(x, add_residual=False)
        self.assertGreater((off - tasks[0][0](x, add_residual=False)).abs().max().item(), 1e-6)

    def test_gradient_reaches_B_and_alpha(self):
        T = 3
        BU = torch.stack([_strict_B(8, s, seed=i) for i, s in enumerate((0.5, 2.0, 6.0))]).requires_grad_(True)
        BV = torch.stack([_strict_B(8, s, seed=10 + i) for i, s in enumerate((0.5, 2.0, 6.0))]).requires_grad_(True)
        lam = torch.randn(T, K, requires_grad=True)
        logits = torch.randn(4, T, requires_grad=True)
        alpha = logits.softmax(-1)
        bu = torch.einsum("bt,tdk->bdk", alpha, BU)
        bv = torch.einsum("bt,tdk->bdk", alpha, BV)
        lf = torch.einsum("bt,tk->bk", alpha, lam)
        x = torch.randn(4, 5, D)
        out = forward_fused_stiefel(x, bu, bv, lf, K, ORDER, stiefel_qr_reorth=True)
        self.assertTrue(torch.isfinite(out).all())
        (out.square().mean()).backward()
        for name, t in (("BU", BU), ("BV", BV), ("lam", lam), ("alpha logits", logits)):
            self.assertIsNotNone(t.grad, name)
            self.assertTrue(torch.isfinite(t.grad).all(), name)
            self.assertGreater(t.grad.abs().sum().item(), 0, name)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA for AMP FP16")
    def test_amp_fp16_fused_layer(self):
        dev = torch.device("cuda")
        tasks = _qr_adapters(1, (4, 8), seed=3, scale=3.0)
        pool = LieFusionPool(1, D, K, stiefel_qr_reorth=True).to(dev)
        for adapters in tasks:
            pool.append([a.to(dev) for a in adapters])
        x = torch.randn(4, 9, D, device=dev)
        alpha = torch.softmax(torch.randn(4, 2, device=dev), -1).requires_grad_(True)
        ref = FusedStiefelLayer(pool, 0, alpha, ORDER)(x, add_residual=False)
        with torch.autocast("cuda", dtype=torch.float16):
            out = FusedStiefelLayer(pool, 0, alpha, ORDER)(x.half(), add_residual=False)
        self.assertEqual(out.dtype, torch.float32)       # fp32 region
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess((out - ref).abs().max().item(), 1e-2)
        out.float().square().mean().backward()
        self.assertTrue(torch.isfinite(alpha.grad).all())


class QRModelTests(unittest.TestCase):
    _vit = base.PipelineSmokeTests._vit
    _learner_stub = base.PipelineSmokeTests._learner_stub
    _finish_task = base.SVDFreeWiringTests._finish_task
    _prep = base.CleanRoutingAndCheckpointTests._prep
    _roundtrip = base.CleanRoutingAndCheckpointTests._roundtrip
    _train_loss = base.SVDFreeWiringTests._train_loss

    def test_flag_wiring_and_cached_factors_are_orthonormal(self):
        model = self._vit(_tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                         use_svd_free_qgtm=True, use_lie_algebra_fusion=True,
                                         use_lie_fusion_eval=True, stiefel_qr_reorth=True,
                                         taylor_order=ORDER))
        self.assertTrue(model.stiefel_qr_reorth and model.lie_pool.stiefel_qr_reorth)
        self.assertTrue(all(a.U_map.stiefel_qr_reorth and a.V_map.stiefel_qr_reorth
                            for a in model.cur_adapter))
        for _ in range(2):
            with torch.no_grad():
                for a in model.cur_adapter:
                    a.lam.normal_(0, 0.5)
                    for m in (a.U_map, a.V_map):
                        m.B_K.copy_(_strict_B(4, 3.0, seed=int(torch.randint(0, 10**6, ()))))
            model.add_adapter_to_list()
        self.assertLess(_ortho_err(model.factor_U.flatten(0, 1)).max().item(), 1e-5)
        x = torch.randn(2, 3, 224, 224)
        model.eval()
        with torch.no_grad():
            emb = model._embed_input(x)
            for j in range(2):
                alpha = torch.nn.functional.one_hot(torch.full((2,), j), 2).float()
                fused = model.forward_with_lie_fusion(emb, alpha)
                ref = model._features_from_embedded(emb, model.adapter_list[j])
                self.assertLess((fused - ref).abs().max().item(), 1e-5)

    def test_qr_requires_stiefel(self):
        with self.assertRaises(ValueError):
            self._vit(_tuning_config("bottleneck", stiefel_qr_reorth=True))

    def test_checkpoint_roundtrip_with_qr_and_lie_fusion(self):
        model, fresh = self._roundtrip(adapter_type="stiefel_taylor", use_svd_free_qgtm=True,
                                       use_lie_algebra_fusion=True, use_lie_fusion_eval=True,
                                       stiefel_qr_reorth=True)
        self.assertTrue(fresh.stiefel_qr_reorth)
        self.assertTrue(torch.equal(fresh.factor_U, model.factor_U))
        import os
        path = os.path.join(base._tmp.tmpdir(self), "c.pt")
        model.save_full_checkpoint(path)
        self.assertTrue(torch.load(path, weights_only=False)["meta"]["stiefel_qr_reorth"])
        no_qr = self._vit(_tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                         use_svd_free_qgtm=True, use_lie_algebra_fusion=True,
                                         use_lie_fusion_eval=True))
        with self.assertRaises(ValueError):           # QR model weights must not load into a non-QR model
            no_qr.load_full_checkpoint(path)

    def test_old_checkpoint_without_key_loads_as_false(self):
        import os
        model = self._vit(_tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                         use_svd_free_qgtm=True))
        self._finish_task(model)
        path = os.path.join(base._tmp.tmpdir(self), "old.pt")
        model.save_full_checkpoint(path)
        ck = torch.load(path, weights_only=False)
        del ck["meta"]["stiefel_qr_reorth"]
        del ck["meta"]["router_config"]
        torch.save(ck, path)
        fresh = self._vit(_tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                         use_svd_free_qgtm=True))
        fresh.load_full_checkpoint(path)
        self.assertFalse(fresh.stiefel_qr_reorth)
        qr = self._vit(_tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                      use_svd_free_qgtm=True, stiefel_qr_reorth=True))
        with self.assertRaises(ValueError):
            qr.load_full_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
