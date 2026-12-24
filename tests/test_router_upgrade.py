"""Upgraded SVD-free QGTM (centring, spectral fix, prototype affinity, learnable
temperature) and exemplar-free router alignment.  CPU-only."""
import os
import types
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

try:
    import test_stiefel_adapter as base
    import test_classifier_alignment as ca
except ImportError:  # run as ``python -m unittest tests.test_router_upgrade``
    from tests import test_stiefel_adapter as base
    from tests import test_classifier_alignment as ca

from backbone.svd_free_qgtm import ROUTER_FLAGS, SVDFreeQGTM
from models.quan_adapter import Learner

_tuning_config = base._tuning_config
D, K, L = 768, 8, 12
FULL = dict(router_center_features=True, router_fix_spectral=True,
            router_use_proto_affinity=True, router_learnable_temp=True)
NO_PROTO = {**FULL, "router_use_proto_affinity": False}


def _orthonormal(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(*shape, generator=g))[0]


def _factors(T, seed=0):
    U = _orthonormal(T, L, D, K, seed=seed)
    V = _orthonormal(T, L, D, K, seed=seed + 1)
    lam = torch.randn(T, L, K, generator=torch.Generator().manual_seed(seed + 2))
    return U, lam, V


def _class_means(T, n_c, seed=0, spread=1.0, offset=None):
    g = torch.Generator().manual_seed(seed)
    off = torch.randn(D, generator=g) * 5 if offset is None else offset
    centers = torch.randn(T, D, generator=g) * 2
    return [off + centers[t] + spread * torch.randn(n_c, D, generator=g) for t in range(T)]


class RouterModuleTests(unittest.TestCase):
    def test_flags_off_is_the_original_router(self):
        torch.manual_seed(0)
        new = SVDFreeQGTM(L, 3, 3, 1.0)
        self.assertEqual(sorted(n for n, _ in new.named_parameters()),
                         ["angle_proj.bias", "angle_proj.weight", "pqk_head.bias",
                          "pqk_head.weight", "theta"])
        self.assertEqual(sum(p.numel() for p in new.parameters()), 61)
        self.assertEqual(list(new.buffers()), [])
        # original formula: L1 |lam| weights, d/K rescale, softmax(scores / temperature)
        U, lam, _ = _factors(2)
        h = torch.randn(5, D)
        alpha, scores, _ = new(h, (U, lam))
        hn = h / h.norm(dim=-1, keepdim=True)
        w = lam.abs() / lam.abs().sum(-1, keepdim=True)
        g = (w.unsqueeze(0) * torch.einsum("bd,tldk->btlk", hn, U).square()).sum(-1) * (D / K)
        ang = torch.tanh(new.angle_proj(g)) * torch.pi
        ref = new.pqk_head(new._pqc_expz(ang.reshape(-1, 3))).reshape(5, 2)
        self.assertLess((scores - ref).abs().max().item(), 1e-6)
        self.assertLess((alpha - ref.softmax(-1)).abs().max().item(), 1e-6)

    def test_param_counts(self):
        for kw, n in ((NO_PROTO, 61 + 1), (FULL, (15 * 3 + 3) + 18 + 4 + 1)):
            r = SVDFreeQGTM(L, 3, 3, 1.0, D, **kw)
            self.assertEqual(sum(p.numel() for p in r.parameters()), n)
            self.assertLess(n, 100)
        r = SVDFreeQGTM(L, 3, 3, 1.0, D, **FULL)
        self.assertAlmostEqual(float(r.current_temperature()), 0.1, places=6)

    def test_sign_invariance_center_and_spectral_fix(self):
        T = 3
        U, lam, V = _factors(T)
        for kw in (dict(router_center_features=True, router_fix_spectral=True), FULL):
            with self.subTest(kw=sorted(k for k, v in kw.items() if v)):
                torch.manual_seed(1)
                r = SVDFreeQGTM(L, 3, 3, 1.0, D, **kw)
                r.set_reference_statistics(_class_means(T, 4))
                self.assertTrue(bool(r.ref_feature_mean_ready))
                h = torch.randn(6, D) + r.ref_feature_mean
                logits, scores = r.compute_logits(h, (U, lam, V))
                for trial in range(4):
                    g = torch.Generator().manual_seed(10 + trial)
                    su = torch.randint(0, 2, (T, L, 1, K), generator=g).float() * 2 - 1
                    sv = torch.randint(0, 2, (T, L, 1, K), generator=g).float() * 2 - 1
                    l2, s2 = r.compute_logits(h, (U * su, lam, V * sv))
                    self.assertLess((s2 - scores).abs().max().item(), 1e-5)
                    self.assertLess((l2 - logits).abs().max().item(), 1e-5)

    def test_spectral_fix_math(self):
        U, lam, V = _factors(2)
        h = torch.randn(4, D)
        hn = h / h.norm(dim=-1, keepdim=True)
        g = SVDFreeQGTM.spectral_energy_scores(hn, U, lam, V)
        w = lam.square() / lam.square().sum(-1, keepdim=True)
        gu = (w * torch.einsum("bd,tldk->btlk", hn, U).square()).sum(-1)
        gv = (w * torch.einsum("bd,tldk->btlk", hn, V).square()).sum(-1)
        self.assertLess((g - D * 0.5 * (gu + gv)).abs().max().item(), 1e-4)
        # a random unit direction scores ~1 on average with the d rescale
        hr = torch.randn(4000, D)
        hr = hr / hr.norm(dim=-1, keepdim=True)
        self.assertAlmostEqual(SVDFreeQGTM.spectral_energy_scores(hr, U, lam).mean().item(), 1.0,
                               delta=0.1)

    def test_proto_affinity_features(self):
        T, n_c = 3, 4
        r = SVDFreeQGTM(L, 3, 3, 1.0, D, **FULL)
        means = _class_means(T, n_c)
        r.set_reference_statistics(means)
        self.assertEqual(tuple(r.task_ref_prototypes.shape), (T * n_c, D))
        self.assertEqual(tuple(r.task_ref_centroids.shape), (T, D))
        mu = torch.cat(means).mean(0)
        self.assertLess((r.ref_feature_mean - mu).abs().max().item(), 1e-5)
        h = means[1][2:3]                                    # exactly a task-1 class mean
        hu = r._unit(r._center(h))
        f = r.proto_affinity(hu, T + 1)                       # + a task without prototypes
        self.assertEqual(tuple(f.shape), (1, T + 1, 3))
        self.assertAlmostEqual(f[0, 1, 0].item(), 1.0, places=5)          # max_cos
        self.assertEqual(int(f[0, :T, 0].argmax()), 1)
        self.assertTrue(torch.equal(f[0, T], torch.zeros(3)))             # no prototypes -> 0
        protos = r.task_ref_prototypes[r.task_ref_proto_task == 1]
        lse = 0.1 * (torch.logsumexp(hu @ protos.t() / 0.1, -1) - np.log(n_c))
        self.assertAlmostEqual(f[0, 1, 1].item(), lse.item(), places=5)
        # permutation invariance within a task
        perm = means[1][torch.randperm(n_c)]
        r2 = SVDFreeQGTM(L, 3, 3, 1.0, D, **FULL)
        r2.set_reference_statistics([means[0], perm, means[2]])
        self.assertLess((r2.proto_affinity(hu, T) - f[:, :T]).abs().max().item(), 1e-6)

    def test_learnable_temperature_clamp_and_grad(self):
        r = SVDFreeQGTM(L, 3, 3, 1.0, D, **NO_PROTO)
        U, lam, V = _factors(3)
        logits, scores = r.compute_logits(torch.randn(4, D), (U, lam, V))
        self.assertLess((logits - scores / 0.1).abs().max().item(), 1e-5)
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 0])).backward()
        self.assertGreater(r.log_temp.grad.abs().item(), 0)
        with torch.no_grad():
            r.log_temp.fill_(10.0)
        self.assertAlmostEqual(float(r.current_temperature()), 2.0, places=6)
        with torch.no_grad():
            r.log_temp.fill_(-10.0)
        self.assertAlmostEqual(float(r.current_temperature()), 0.02, places=6)

    def test_state_dict_resizes_prototypes(self):
        a = SVDFreeQGTM(L, 3, 3, 1.0, D, **FULL)
        a.set_reference_statistics(_class_means(3, 5))
        b = SVDFreeQGTM(L, 3, 3, 1.0, D, **FULL)
        b.load_state_dict(a.state_dict())
        for k, v in a.state_dict().items():
            self.assertTrue(torch.equal(v, b.state_dict()[k]), k)


class RouterWiringTests(unittest.TestCase):
    _vit = base.PipelineSmokeTests._vit
    _learner_stub = base.PipelineSmokeTests._learner_stub
    _finish_task = base.SVDFreeWiringTests._finish_task
    _prep = base.CleanRoutingAndCheckpointTests._prep
    _roundtrip = base.CleanRoutingAndCheckpointTests._roundtrip
    _train_loss = base.SVDFreeWiringTests._train_loss

    def _model(self, **extra):
        cfg = _tuning_config("stiefel_taylor", method_variant="paper_qkd", use_svd_free_qgtm=True,
                             use_lie_algebra_fusion=True, use_lie_fusion_eval=True,
                             stiefel_qr_reorth=True, quantum_layers=3, **FULL)
        cfg.update(extra)
        return self._vit(cfg)

    def test_router_flags_require_svd_free_qgtm(self):
        for flag in ROUTER_FLAGS:
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                self._vit(_tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                         **{flag: True}))

    def test_dead_parameter_and_optimizer_audit(self):
        from utils.toolkit import count_parameters_breakdown
        model = self._model()
        self._prep(model)
        stub = self._learner_stub("stiefel_taylor")
        opt = stub.get_optimizer(model)
        audit = count_parameters_breakdown(model, opt)
        self.assertEqual(audit["router_params"], 71)
        q = model.svd_free_qgtm
        names = {id(p): n for n, p in model.named_parameters()}
        sgd_ids = {id(p) for g in opt.optimizers[0].param_groups for p in g["params"]}
        adamw = opt.optimizers[1]
        self.assertIsInstance(adamw, torch.optim.AdamW)
        adamw_ids = {id(p) for g in adamw.param_groups for p in g["params"]}
        for n, p in q.named_parameters():
            self.assertIn(id(p), adamw_ids, n)
            self.assertNotIn(id(p), sgd_ids, n)
        # every router parameter is reached by the training loss (T_old = 2, Lie-fused teacher)
        self._finish_task(model)
        self._finish_task(model)
        q.set_reference_statistics(_class_means(2, 3, offset=torch.zeros(D)))
        self.assertEqual(model.factor_V.shape, (2, 12, D, K))
        model.train()
        x, y = torch.randn(2, 3, 224, 224), torch.tensor([1, 2])
        loss, out, _ = self._train_loss(model, x, y)
        from backbone.paper_qkd import TaskInteractionDistillation
        kd = TaskInteractionDistillation(detach_teacher=False)(
            out["student_logits"], out["teacher_logits"], out["teacher_alpha"])
        (loss + kd).backward()
        dead = [n for n, p in q.named_parameters()
                if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0]
        self.assertEqual(dead, [], f"dead router parameters: {dead} ({[names.get(id(p)) for p in q.parameters()]})")

    def test_checkpoint_roundtrip_new_router(self):
        model, fresh = self._roundtrip(adapter_type="stiefel_taylor", use_svd_free_qgtm=True,
                                       use_lie_algebra_fusion=True, use_lie_fusion_eval=True,
                                       stiefel_qr_reorth=True, **FULL)
        self.assertTrue(torch.equal(fresh.factor_V, model.factor_V))
        self.assertTrue(torch.equal(fresh.svd_free_qgtm.log_temp, model.svd_free_qgtm.log_temp))
        old_router = self._vit(_tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                              use_svd_free_qgtm=True, use_lie_algebra_fusion=True,
                                              use_lie_fusion_eval=True, stiefel_qr_reorth=True))
        path = os.path.join(base._tmp.tmpdir(self), "c.pt")
        model.save_full_checkpoint(path)
        with self.assertRaises(ValueError):
            old_router.load_full_checkpoint(path)


def _alignment_stub(router, factors, n_tasks, means_by_task, covs_by_task, epochs=10,
                    spc=16, lr=0.01):
    """Just enough of ``Learner`` to run the real ``_align_router``."""
    class _BB(nn.Module):
        def __init__(self):
            super().__init__()
            self.svd_free_qgtm = router
            self.adapter_list = [None] * n_tasks

        def _historical_pool(self, n):
            return tuple(f[:n] for f in factors)

    model = nn.Module()
    model.backbone = _BB()
    n_c = means_by_task[0].shape[0]
    stub = types.SimpleNamespace(
        _device=torch.device("cpu"), _cur_task=n_tasks - 1, init_cls=n_c, inc=n_c,
        router_align_epochs=epochs, router_align_lr=lr, router_align_samples_per_class=spc,
        router_align_batch_size=64,
        ref_cls_mean={t * n_c + i: means_by_task[t][i] for t in range(n_tasks) for i in range(n_c)},
        ref_cls_cov={t * n_c + i: covs_by_task[t][i] for t in range(n_tasks) for i in range(n_c)})
    for name in ("_align_router", "_sample_router_alignment_set", "get_cls_range"):
        setattr(stub, name, types.MethodType(getattr(Learner, name), stub))
    return stub, model


class RouterAlignmentTests(unittest.TestCase):
    def test_synthetic_four_task_gaussian_routing_above_95(self):
        torch.manual_seed(0)
        T, n_c = 4, 5
        means = _class_means(T, n_c, seed=3, spread=1.5)
        std = 0.6
        covs = [[torch.eye(D) * std ** 2 for _ in range(n_c)] for _ in range(T)]
        U, lam, V = _factors(T, seed=5)
        router = SVDFreeQGTM(L, 3, 3, 1.0, D, **FULL)
        router.set_reference_statistics(means)
        # held-out samples from the true class Gaussians
        xt = torch.cat([m + std * torch.randn(40, D) for tm in means for m in tm])
        yt = torch.arange(T).repeat_interleave(n_c * 40)
        with torch.no_grad():
            before = (router.compute_logits(xt, (U, lam, V))[0].argmax(-1) == yt).float().mean()
        frozen = nn.Linear(3, 3)                       # stands for the rest of the network
        stub, model = _alignment_stub(router, (U, lam, V), T, means, covs)
        model.other = frozen
        w0 = frozen.weight.detach().clone()
        stub._align_router(model)
        with torch.no_grad():
            after = (router.compute_logits(xt, (U, lam, V))[0].argmax(-1) == yt).float().mean()
        print(f"\n  synthetic 4-task routing: before {100 * before:.1f}% -> after {100 * after:.1f}% "
              f"(tau={float(router.current_temperature()):.3f})")
        self.assertGreater(after.item(), 0.95)
        self.assertTrue(torch.equal(frozen.weight, w0))
        self.assertTrue(frozen.weight.requires_grad)   # requires_grad flags restored

    def test_alignment_resets_tau_left_at_the_clamp_floor(self):
        import re
        torch.manual_seed(0)
        T, n_c = 4, 5
        means = _class_means(T, n_c, seed=3, spread=1.5)
        std = 0.6
        covs = [[torch.eye(D) * std ** 2 for _ in range(n_c)] for _ in range(T)]
        U, lam, V = _factors(T, seed=5)
        router = SVDFreeQGTM(L, 3, 3, 1.0, D, **FULL)
        router.set_reference_statistics(means)
        with torch.no_grad():                          # tau driven to the floor by earlier tasks
            router.log_temp.fill_(-10.0)
        self.assertAlmostEqual(float(router.current_temperature()), 0.02, places=6)
        seen = []
        orig = router.compute_logits

        def recording(*a, **kw):
            with torch.no_grad():
                seen.append(float(router.current_temperature()))
            return orig(*a, **kw)

        stub, model = _alignment_stub(router, (U, lam, V), T, means, covs)
        with mock.patch.object(router, "compute_logits", side_effect=recording), \
                self.assertLogs(level="INFO") as logs:
            stub._align_router(model)
        self.assertAlmostEqual(seen[0], 0.1, places=6)  # first alignment step runs at router_init_temp
        epochs = [tuple(map(float, m.groups())) for m in
                  (re.search(r"loss ([\d.]+) synth_acc ([\d.]+)", line) for line in logs.output) if m]
        self.assertEqual(len(epochs), 10)
        self.assertTrue(all(torch.isfinite(torch.tensor(e)).all() for e in epochs))
        self.assertGreater(epochs[-1][1], 95.0)         # synth_acc of the last epoch
        xt = torch.cat([m + std * torch.randn(40, D) for tm in means for m in tm])
        yt = torch.arange(T).repeat_interleave(n_c * 40)
        with torch.no_grad():
            held_out = (router.compute_logits(xt, (U, lam, V))[0].argmax(-1) == yt).float().mean()
        print(f"\n  tau reset 0.02 -> 0.1: epoch-1 loss {epochs[0][0]:.3f}, "
              f"last synth_acc {epochs[-1][1]:.1f}%, held-out {100 * held_out:.1f}%")
        self.assertGreater(held_out.item(), 0.95)

    def test_reset_temperature_is_a_no_op_for_a_fixed_tau(self):
        r = SVDFreeQGTM(L, 3, 3, 0.7, D, **NO_PROTO, router_init_temp=0.3)
        with torch.no_grad():
            r.log_temp.fill_(-10.0)
        r.reset_temperature()
        self.assertAlmostEqual(float(r.current_temperature()), 0.3, places=6)
        fixed = SVDFreeQGTM(L, 3, 3, 0.7, D)
        fixed.reset_temperature()
        self.assertEqual(fixed.current_temperature(), 0.7)
        self.assertFalse(hasattr(fixed, "log_temp"))

    def test_task_balanced_sampling(self):
        router = SVDFreeQGTM(L, 3, 3, 1.0, D, **FULL)
        means = _class_means(2, 4)
        covs = [[torch.eye(D) for _ in range(4)] for _ in range(2)]
        stub, _ = _alignment_stub(router, _factors(2), 2, means, covs, spc=8)
        from torch.distributions.multivariate_normal import MultivariateNormal
        stub._ref_dists = {c: MultivariateNormal(stub.ref_cls_mean[c], stub.ref_cls_cov[c])
                           for c in stub.ref_cls_mean}
        x, y = stub._sample_router_alignment_set(2)
        self.assertEqual(tuple(x.shape), (64, D))
        self.assertEqual(torch.bincount(y).tolist(), [32, 32])


class EndToEndThreeTaskTests(unittest.TestCase):
    """3 simulated tasks through the real post-task path of ``Learner``:
    QR Taylor + upgraded SVD-free QGTM + router alignment + classifier alignment + Lie fusion."""

    def test_three_tasks_and_checkpoint_roundtrip(self):
        n = ca.N_PER_TASK
        over = dict(nb_classes=3 * n, nb_tasks=3, stiefel_qr_reorth=True, router_alignment=True,
                    router_align_epochs=2, router_align_samples_per_class=4, crct_epochs=2,
                    use_adaptive_bit_loading=False, **FULL)
        learner = ca._build_learner("stiefel_taylor_full_fp32", **over)
        learner.data_manager = ca._StubDM(3 * n)
        net, bb = learner._network, learner._network.backbone
        self.assertTrue(bb.stiefel_qr_reorth and bb.use_lie_algebra_fusion and learner.router_alignment)
        calls = []
        orig_align, orig_ca = learner._align_router, learner.classifer_align
        learner._align_router = lambda m: (calls.append(("router", learner._cur_task)), orig_align(m))
        learner.classifer_align = lambda m: (calls.append(("ca", learner._cur_task)), orig_ca(m))
        with mock.patch.object(torch.cuda, "synchronize", lambda *a, **k: None):
            for t in range(3):
                ca._begin_task(learner)
                ca._finish_task(learner)
                learner._post_task_alignment()
                learner.after_task()
        self.assertEqual(calls, [("router", 1), ("ca", 1), ("router", 2), ("ca", 2)])
        self.assertEqual(sorted(learner.ref_cls_mean), list(range(3 * n)))
        # task 0: the router reference IS the CA feature (same adapter) -> shared tensors
        self.assertIs(learner.ref_cls_mean[0], learner.cls_mean[0])
        self.assertIsNot(learner.ref_cls_mean[n], learner.cls_mean[n])
        q = bb.svd_free_qgtm
        self.assertEqual(tuple(q.task_ref_prototypes.shape), (3 * n, 768))
        self.assertEqual(tuple(q.task_ref_centroids.shape), (3, 768))
        mu = torch.stack([learner.ref_cls_mean[c] for c in range(3 * n)]).mean(0)
        self.assertLess((q.ref_feature_mean - mu).abs().max().item(), 1e-4)
        for c in range(n, 3 * n):                 # h_ref of later tasks comes from adapter_list[0]
            with torch.no_grad():
                h = bb._features_from_embedded(bb._embed_input(learner.data_manager.x[c]),
                                               bb.adapter_list[0]).mean(0)
            self.assertLess((learner.ref_cls_mean[c] - h).abs().max().item(), 1e-4)
        x = learner.data_manager.x[:, 0][: 3 * n: 2]
        net.eval()
        with torch.no_grad():
            before = net(x, test=True)
        self.assertEqual(tuple(before["task_alpha"].shape), (x.shape[0], 3))
        self.assertTrue(torch.isfinite(before["logits"]).all())
        path = os.path.join(base._tmp.tmpdir(self), "e2e.pt")
        learner.save_full_checkpoint(path)
        fresh = ca._build_learner("stiefel_taylor_full_fp32", **over)
        fresh.load_full_checkpoint(path)
        self.assertEqual(sorted(fresh.ref_cls_mean), list(range(3 * n)))
        fresh._network.eval()
        with torch.no_grad():
            after = fresh._network(x, test=True)
        self.assertLess((before["logits"] - after["logits"]).abs().max().item(), 1e-5)
        self.assertLess((before["task_alpha"] - after["task_alpha"]).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
