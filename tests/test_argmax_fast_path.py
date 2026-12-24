"""Eval ``inference_routing='argmax'`` on the Lie-fusion path reads the cached (U, V, lam)
of the selected task (``argmax_fast_path``, default on) instead of Lie-fusing a one-hot
alpha.  Reference = the same model with ``argmax_fast_path=False`` (one-hot Lie fusion)."""
import unittest
from unittest import mock

import torch

try:
    import test_stiefel_adapter as base
except ImportError:  # python -m unittest tests.test_argmax_fast_path
    from tests import test_stiefel_adapter as base

import backbone.stiefel_adapter as sa
from backbone.stiefel_adapter import SelectedStiefelLayer, StiefelSVDAdapter

_tuning_config = base._tuning_config
D = 768


class ArgmaxFastPathTests(unittest.TestCase):
    _vit = base.PipelineSmokeTests._vit
    _finish_task = base.SVDFreeWiringTests._finish_task
    _prep = base.CleanRoutingAndCheckpointTests._prep

    # C3a recipe: Taylor P=4 + QR, upgraded router, Lie fusion with detached alpha
    C3A = dict(use_svd_free_qgtm=True, use_lie_algebra_fusion=True, use_lie_fusion_eval=True,
               lie_detach_alpha=True, stiefel_qr_reorth=True, taylor_order=4,
               router_center_features=True, router_fix_spectral=True, router_learnable_temp=True)

    def _model(self, n_tasks, fast=True, routing="argmax", **extra):
        cfg = _tuning_config("stiefel_taylor", method_variant="paper_qkd", inference_routing=routing,
                             argmax_fast_path=fast, **{**self.C3A, **extra})
        model = self._vit(cfg)
        torch.manual_seed(1)
        for _ in range(n_tasks):
            self._finish_task(model)
        return model

    def _pair(self, n_tasks, **extra):
        fast, ref = self._model(n_tasks, True, **extra), self._model(n_tasks, False, **extra)
        ref.load_state_dict(fast.state_dict())        # identical weights / buffers
        fast.eval(), ref.eval()
        return fast, ref

    def test_layer_matches_adapter_and_has_no_dd_tensor(self):
        torch.manual_seed(0)
        a = StiefelSVDAdapter(D, rank=8, intrinsic_rank=4, order=4, init_scale=0.01,
                              stiefel_qr_reorth=True)
        with torch.no_grad():
            a.lam.normal_(0, 0.5)
        U, lam, V = a.get_stiefel_factors_uv()
        x = torch.randn(3, 197, D)
        rec = base.ShapeRecorder()
        layer = SelectedStiefelLayer(U.expand(3, -1, -1), V.expand(3, -1, -1), lam.expand(3, -1))
        with rec:
            out = layer(x, add_residual=False)
        self.assertLess((out - a(x, add_residual=False)).abs().max().item(), 1e-5)
        self.assertFalse(any(s[-2:] == (D, D) for s in rec.shapes if len(s) >= 2))
        self.assertLessEqual(max(int(torch.Size(s).numel()) for s in rec.shapes), 3 * 197 * D)
        x2 = torch.randn(3, D)                         # 2-D probes keep their shape
        self.assertEqual(layer(x2).shape, x2.shape)

    def test_logits_match_one_hot_lie_fusion(self):
        print()
        x = torch.randn(6, 3, 224, 224)
        for n_tasks in (2, 3, 4):
            fast, ref = self._pair(n_tasks)
            with torch.no_grad():
                a, b = fast(x, test=True), ref(x, test=True)
            err = (a["logits"] - b["logits"]).abs().max().item()
            print(f"  T={n_tasks}: max |logits_fast - logits_lie_one_hot| = {err:.2e}")
            self.assertLess(err, 1e-4)
            self.assertLess((a["task_alpha"] - b["task_alpha"]).abs().max().item(), 1e-5)
            self.assertTrue(torch.equal(a["predicted_tasks"], b["predicted_tasks"]))

    def test_per_sample_selection_with_forced_tasks(self):
        fast, ref = self._pair(4)
        emb = fast._embed_input(torch.randn(4, 3, 224, 224))
        idx = torch.tensor([3, 0, 2, 1])
        with torch.no_grad():
            got = fast.forward_with_selected_task(emb, idx)
            want = ref.forward_with_lie_fusion(emb, torch.nn.functional.one_hot(idx, 4).float())
            per = torch.stack([fast._features_from_embedded(emb[i:i + 1], fast.adapter_list[int(t)])[0]
                               for i, t in enumerate(idx)])
        self.assertLess((got - want).abs().max().item(), 1e-4)
        self.assertLess((got - per).abs().max().item(), 1e-4)

    def test_no_taylor_or_qr_after_cache_and_no_extra_dd_tensor(self):
        fast, _ = self._pair(3)
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            fast(x, test=True)                         # builds the cache once
        boom = mock.Mock(side_effect=AssertionError("Taylor/QR called on the fast path"))
        with mock.patch.object(sa, "_qr_reorth", boom), \
                mock.patch.object(sa, "batched_taylor_stiefel", boom), \
                mock.patch.object(sa.StiefelTaylorMap, "get_stiefel_matrix", boom), \
                torch.no_grad():
            rec = base.ShapeRecorder()
            with rec:
                fast(x, test=True)
            plain = base.ShapeRecorder()               # the frozen ViT alone
            with plain:
                fast._features_from_embedded(fast._embed_input(x), None)
        dd = lambda r: sum(1 for s in r.shapes if len(s) >= 2 and s[-2:] == (D, D))
        # two ViT passes (router h_ref + selected task): no [d, d] beyond the backbone's own
        self.assertLessEqual(dd(rec), 2 * dd(plain))

    def test_cache_follows_new_tasks(self):
        fast, ref = self._pair(2)
        x = torch.randn(3, 3, 224, 224)
        with torch.no_grad():
            fast(x, test=True)
        for m in (fast, ref):
            torch.manual_seed(7)
            self._finish_task(m)                      # T = 3, same new adapter in both
        self.assertEqual(len(fast._argmax_cache), 0)
        with torch.no_grad():
            a, b = fast(x, test=True), ref(x, test=True)
        self.assertEqual(a["task_alpha"].shape, (3, 3))
        self.assertLess((a["logits"] - b["logits"]).abs().max().item(), 1e-4)
        self.assertEqual(next(iter(fast._argmax_cache))[0], 3)

    def test_other_paths_are_bit_identical(self):
        x = torch.randn(2, 3, 224, 224)
        # weighted_fusion (any T) and argmax at T = 1 never take the shortcut
        for routing, n_tasks in (("weighted_fusion", 3), ("argmax", 1)):
            fast, ref = self._pair(n_tasks, routing=routing)
            with torch.no_grad():
                a, b = fast(x, test=True), ref(x, test=True)
            self.assertTrue(torch.equal(a["logits"], b["logits"]), (routing, n_tasks))
            self.assertEqual(len(fast._argmax_cache), 0)

    def test_training_forward_and_gradients_unchanged(self):
        x, y = torch.randn(2, 3, 224, 224), torch.tensor([1, 2])
        grads, losses = {}, {}
        for flag in (True, False):
            model = self._model(2, flag)
            self._prep(model)
            model.train()
            torch.manual_seed(5)
            loss, out, _ = base.SVDFreeWiringTests._train_loss(None, model, x, y)
            loss.backward()
            losses[flag] = loss.item()
            grads[flag] = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            self.assertEqual(len(model._argmax_cache), 0)
        self.assertEqual(losses[True], losses[False])
        self.assertEqual(grads[True].keys(), grads[False].keys())
        for n in grads[True]:
            self.assertTrue(torch.equal(grads[True][n], grads[False][n]), n)

    def test_checkpoint_reload_rebuilds_cache(self):
        import os
        try:
            import _tmp
        except ImportError:
            from tests import _tmp
        fast, ref = self._pair(3)
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            before = fast(x, test=True)
        path = os.path.join(_tmp.tmpdir(self), "fast.pt")
        fast.save_full_checkpoint(path)
        fresh = self._vit(_tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                         inference_routing="argmax", **self.C3A))
        fresh.load_full_checkpoint(path)
        self.assertNotIn("_argmax_cache", " ".join(fresh.state_dict()))
        fresh.eval()
        with torch.no_grad():
            after = fresh(x, test=True)
        self.assertLess((before["logits"] - after["logits"]).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
