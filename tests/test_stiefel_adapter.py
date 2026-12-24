"""CPU tests for the Stiefel-Taylor (Quantum-PEFT Q'_T) adapter and its wiring.

Run from Q-KD-TA/:  python -m unittest tests.test_stiefel_adapter -v
"""
import math
import types
import unittest

import torch
from easydict import EasyDict
from torch.utils._python_dispatch import TorchDispatchMode

from backbone.paper_qkd import TaskRepresentationBank
from backbone.stiefel_adapter import (
    StiefelSVDAdapter,
    StiefelTaylorMap,
    orthogonality_error,
)
from backbone.svd_free_qgtm import SVDFreeQGTM

try:
    import _tmp
except ImportError:
    from tests import _tmp


D = 768


def ortho_errs(adapter):
    return (
        orthogonality_error(adapter.U_map.get_stiefel_matrix()).item(),
        orthogonality_error(adapter.V_map.get_stiefel_matrix()).item(),
    )


class ShapeRecorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.shapes = []

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in (out if isinstance(out, (tuple, list)) else (out,)):
            if isinstance(t, torch.Tensor):
                self.shapes.append(tuple(t.shape))
        return out


class StiefelAdapterTests(unittest.TestCase):
    def test_1_shape_autograd_finite(self):
        torch.manual_seed(0)
        a = StiefelSVDAdapter(D, rank=8, intrinsic_rank=4, order=3)
        with torch.no_grad():
            a.lam.normal_(0, 0.1)  # non-trivial output
        x = torch.randn(4, 197, D, requires_grad=True)
        y = a(x, add_residual=False)
        self.assertEqual(y.shape, x.shape)
        y.square().mean().backward()
        for t in (y, x.grad, *[p.grad for p in a.parameters()]):
            self.assertTrue(torch.isfinite(t).all())
        # 2-D input and residual path
        self.assertEqual(a(torch.randn(3, D)).shape, (3, D))

    def test_2_zero_init_and_lambda_grad(self):
        torch.manual_seed(0)
        a = StiefelSVDAdapter(D)
        x = torch.randn(4, 197, D)
        self.assertTrue(torch.allclose(a(x, add_residual=False), torch.zeros_like(x)))
        a(x, add_residual=False).square().mean().backward()  # grad of 0-output is 0...
        a.zero_grad()
        (a(x, add_residual=False) - torch.randn_like(x)).square().mean().backward()
        self.assertGreater(a.lam.grad.abs().sum().item(), 0)

    def test_3_unitarity_error(self):
        """Init error is tight; drift after AdamW depends on the B_K lr multiplier."""
        print()
        for order in (3, 4):
            for mult in (1.0, 0.01):
                torch.manual_seed(0)
                a = StiefelSVDAdapter(D, rank=8, intrinsic_rank=4, order=order, init_scale=0.005)
                e0 = ortho_errs(a)
                bk = [p for n, p in a.named_parameters() if n.endswith("B_K")]
                opt = torch.optim.AdamW(
                    [{"params": [a.lam], "lr": 5e-3},
                     {"params": bk, "lr": 5e-3 * mult}], weight_decay=0.01)
                x = torch.randn(4, 197, D)
                tgt = torch.randn_like(x)
                for _ in range(5):
                    opt.zero_grad()
                    (a(x, add_residual=False) - tgt).square().mean().backward()
                    opt.step()
                e5 = ortho_errs(a)
                print(f"  order={order} B_lr_mult={mult:<5}: init U={e0[0]:.2e} V={e0[1]:.2e} | "
                      f"after 5 AdamW(5e-3) steps U={e5[0]:.2e} V={e5[1]:.2e}")
                self.assertLess(max(e0), 1e-4 if order == 3 else 1e-5)
                if mult == 0.01:
                    self.assertLess(max(e5), 1e-4 if order == 3 else 1e-5)

    def test_apply_skew_matches_dense(self):
        torch.manual_seed(1)
        m = StiefelTaylorMap(40, rank=6, intrinsic_rank=3, order=3, init_scale=0.1)
        B = torch.zeros(40, 40)
        B[:, :3] = m.get_strict_B()
        A = B - B.t()
        X = torch.randn(40, 5)
        self.assertTrue(torch.allclose(m._apply_skew(X), A @ X, atol=1e-6))
        Q = sum(torch.linalg.matrix_power(A, p) / float(torch.tensor(1.0).new_tensor(
            [1, 1, 2, 6][p])) for p in range(4))[:, :6]
        self.assertTrue(torch.allclose(m.get_stiefel_matrix(), Q, atol=1e-6))
        self.assertTrue(torch.equal(m.get_strict_B().triu(1)[:3], torch.zeros(3, 3)))

    def test_4_params_and_no_dxd_tensor(self):
        stiefel = StiefelSVDAdapter(D, rank=8, intrinsic_rank=4)
        n_s = sum(p.numel() for p in stiefel.parameters() if p.requires_grad)
        from backbone.vit_quan_adapter import Adapter
        cfg = EasyDict(d_model=D)
        bn = Adapter(cfg, bottleneck=64, init_option="lora", adapter_scalar="0.1",
                     adapter_layernorm_option="none")
        n_b = sum(p.numel() for p in bn.parameters())
        print(f"\n  params/block: bottleneck(r=64)={n_b:,} stiefel(K=8,K'=4)={n_s:,}  "
              f"-> x12 layers: {12*n_b:,} vs {12*n_s:,} ({n_b/n_s:.1f}x fewer)")
        self.assertEqual(n_s, 2 * D * 4 + 8)
        # no [768, 768] intermediate in forward+backward of the Taylor map
        m = StiefelTaylorMap(D, 8, 4, 4)
        with ShapeRecorder() as rec:
            m.get_stiefel_matrix().square().sum().backward()
        self.assertTrue(rec.shapes)
        self.assertNotIn((D, D), rec.shapes)
        self.assertLessEqual(max(math.prod(s) for s in rec.shapes), D * 8)

    def test_state_dict_roundtrip(self):
        a, b = StiefelSVDAdapter(D), StiefelSVDAdapter(D)
        with torch.no_grad():
            a.lam.normal_()
        b.load_state_dict(a.state_dict())
        x = torch.randn(2, 5, D)
        self.assertTrue(torch.allclose(a(x), b(x)))

    def test_nonlinearity_flag_and_interfaces(self):
        a = StiefelSVDAdapter(D, use_nonlinearity=True, init_scale=0.005)
        U, lam = a.get_stiefel_factors()
        BU, BV, lam2 = a.get_lie_params()
        self.assertEqual(U.shape, (D, 8))
        self.assertEqual(BU.shape, (D, 4))
        self.assertIs(lam, lam2)
        # Lie fusion: Q(mean B) is a valid Stiefel point
        b2 = StiefelSVDAdapter(D, init_scale=0.005)
        fused = 0.5 * BU + 0.5 * b2.U_map.get_strict_B()
        self.assertLess(orthogonality_error(a.U_map.get_stiefel_matrix(fused)).item(), 1e-3)

    def test_bank_with_stiefel_adapters(self):
        torch.manual_seed(0)
        ads = []
        for _ in range(3):
            a = StiefelSVDAdapter(D)
            with torch.no_grad():
                a.lam.normal_(0, 0.1)
            ads.append(a)
        bank = TaskRepresentationBank(D, svd_dim=12)
        rep = bank.encode_adapters(ads)
        self.assertEqual(rep.shape, (D,))
        self.assertTrue(torch.isfinite(rep).all())
        self.assertAlmostEqual(rep.norm().item(), 1.0, places=5)

    def test_svd_free_qgtm_sign_invariance(self):
        torch.manual_seed(0)
        T, L, K = 3, 12, 8
        U = torch.stack([torch.stack([StiefelSVDAdapter(D).get_stiefel_factors()[0]
                                      for _ in range(L)]) for _ in range(T)]).detach()
        lam = torch.rand(T, L, K)
        h = torch.randn(5, D)
        q = SVDFreeQGTM(n_layers_adapter=L, n_qubits=3, n_circuit_layers=2)
        a1, s1, ent = q(h, (U, lam))
        signs = torch.randint(0, 2, (T, L, 1, K)).float() * 2 - 1
        a2, s2, _ = q(h, (U * signs, lam))
        self.assertLess((s1 - s2).abs().max().item(), 1e-5)
        self.assertEqual(a1.shape, (5, T))
        self.assertTrue(torch.allclose(a1.sum(-1), torch.ones(5), atol=1e-5))
        self.assertTrue(torch.isfinite(ent))


def _tuning_config(adapter_type, method_variant="anchor_router", **extra):
    cfg = EasyDict(
        ffn_adapt=True, ffn_option="parallel", ffn_adapter_layernorm_option="none",
        ffn_adapter_init_option="lora", ffn_adapter_scalar="0.1", ffn_num=64,
        d_model=768, adapter_type=adapter_type, vpt_on=False, vpt_num=0,
        method_variant=method_variant, n_qubits=3, quantum_layers=2, max_tasks=3,
        anchors_per_task=1, ema_decay=0.999, svd_dim=12, qgtm_temperature=1.0,
        routing_controller="quantum", training_routing="historical_only",
        inference_routing="weighted_fusion", lambda_route=0.0,
        router_feature_source="first_adapter", _device="cpu",
        stiefel_rank=8, stiefel_intrinsic_rank=4, taylor_order=3,
        stiefel_init_scale=0.005, stiefel_use_nonlinearity=False,
    )
    cfg.update(extra)
    return cfg


class _PipelineHelpers:
    """Shared (non-test) helpers: random-weight ViT, Learner stub, one train run."""
    def _vit(self, cfg):
        from functools import partial
        from torch import nn
        from backbone.vit_quan_adapter import VisionTransformer
        torch.manual_seed(0)
        return VisionTransformer(
            patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
            qkv_bias=True, num_classes=10, norm_layer=partial(nn.LayerNorm, eps=1e-6),
            tuning_config=cfg)

    def _learner_stub(self, adapter_type):
        from models.quan_adapter import Learner
        args = {"optimizer": "sgd", "adapter_type": adapter_type,
                "stiefel_lr": 5e-3, "stiefel_wd": 0.01, "stiefel_B_lr_mult": 1.0, "scheduler": "cosine",
                "epochs": 2}
        stub = types.SimpleNamespace(args=args, init_lr=0.05, weight_decay=5e-4, min_lr=0.0)
        stub._get_stiefel_optimizer = types.MethodType(Learner._get_stiefel_optimizer, stub)
        stub.get_optimizer = types.MethodType(Learner.get_optimizer, stub)
        stub.get_scheduler = types.MethodType(Learner.get_scheduler, stub)
        return stub

    def _run(self, adapter_type):
        model = self._vit(_tuning_config(adapter_type))
        for n, p in model.named_parameters():
            p.requires_grad = ("adapter" in n) or ("head" in n)
        stub = self._learner_stub(adapter_type)
        opt = stub.get_optimizer(model)
        sched = stub.get_scheduler(opt)
        x = torch.randn(2, 3, 224, 224)
        y = torch.tensor([1, 2])
        model.train()
        for _ in range(2):
            opt.zero_grad()
            out = model(x)
            loss = torch.nn.functional.cross_entropy(out["logits"], y)
            loss.backward()
            opt.step()
        sched.step()
        self.assertTrue(torch.isfinite(loss))
        model.add_adapter_to_list()  # task switch must work
        return model, opt, loss.item()


class PipelineSmokeTests(_PipelineHelpers, unittest.TestCase):
    """Random-weight ViT-B/16 on CPU: optimizer groups + 1 train step + task switch."""

    def test_5_bottleneck_baseline_unchanged(self):
        model = self._vit(_tuning_config("bottleneck"))
        for n, p in model.named_parameters():
            p.requires_grad = ("adapter" in n) or ("head" in n)
        opt0 = self._learner_stub("bottleneck").get_optimizer(model)
        self.assertIsInstance(opt0, torch.optim.SGD)
        self.assertEqual([round(g["lr"], 6) for g in opt0.param_groups], [0.05, 0.005])
        model, opt, loss = self._run("bottleneck")
        print(f"\n  smoke bottleneck: loss={loss:.4f} opt=SGD")

    def test_5_stiefel_pipeline_and_optimizer_groups(self):
        # build optimizer on a fresh model to inspect groups
        model = self._vit(_tuning_config("stiefel_taylor"))
        for n, p in model.named_parameters():
            p.requires_grad = ("adapter" in n) or ("head" in n)
        opt = self._learner_stub("stiefel_taylor").get_optimizer(model)
        sgd, adamw = opt.optimizers
        self.assertIsInstance(sgd, torch.optim.SGD)
        self.assertIsInstance(adamw, torch.optim.AdamW)
        self.assertEqual(adamw.param_groups[0]["lr"], 5e-3)
        self.assertEqual(adamw.param_groups[0]["weight_decay"], 0.01)
        self.assertEqual(sgd.param_groups[0]["lr"], 0.05 * 0.1)  # head: baseline rule
        adamw_ids = {id(p) for g in adamw.param_groups for p in g["params"]}
        n_lie = sum(1 for n, p in model.named_parameters()
                    if "adapter" in n and (n.endswith("B_K") or n.endswith(".lam")))
        self.assertEqual(len(adamw_ids), n_lie)
        self.assertEqual(n_lie, 12 * 3)
        _, _, loss = self._run("stiefel_taylor")
        print(f"\n  smoke stiefel_taylor: loss={loss:.4f} opt=SGD(head)+AdamW(lr=5e-3)")

    def test_paper_qkd_with_stiefel_adapters(self):
        cfg = _tuning_config("stiefel_taylor", method_variant="paper_qkd")
        model = self._vit(cfg)
        for p in model.cur_adapter.parameters():
            with torch.no_grad():
                p.add_(0.01)  # make adapter non-trivial before freezing
        model.add_adapter_to_list()
        self.assertEqual(model.task_representation_bank.get().shape, (1, 768))
        self.assertTrue(torch.isfinite(model.task_representation_bank.get()).all())

    def test_svd_free_flag_requires_stiefel(self):
        with self.assertRaises(ValueError):
            self._vit(_tuning_config("bottleneck", method_variant="paper_qkd",
                                     use_svd_free_qgtm=True))
        with self.assertRaises(ValueError):
            self._vit(_tuning_config("stiefel_taylor", use_svd_free_qgtm=True))  # anchor_router


class SVDFreeWiringTests(_PipelineHelpers, unittest.TestCase):
    """Routing integration: train (TIKD) + eval with use_svd_free_qgtm=True."""

    def _model(self, **extra):
        cfg = _tuning_config("stiefel_taylor", method_variant="paper_qkd",
                             use_svd_free_qgtm=True, **extra)
        return self._vit(cfg)

    def _finish_task(self, model):
        for p in model.cur_adapter.parameters():  # non-trivial adapter before freezing
            with torch.no_grad():
                p.add_(torch.randn_like(p) * (0.5 if p.ndim == 1 else 0.005))
        model.add_adapter_to_list()

    def _train_loss(self, model, x, y):
        from backbone.paper_qkd import TaskInteractionDistillation, sparsity_regularization
        out = model(x)
        kd = TaskInteractionDistillation()(out["student_logits"], out["teacher_logits"],
                                           out["teacher_alpha"])
        sp = sparsity_regularization(out["task_alpha"], "entropy")
        ce = torch.nn.functional.cross_entropy(out["logits"], y)
        return ce + kd + 0.05 * sp, out, sp

    def test_gradient_flow_to_router(self):
        x, y = torch.randn(2, 3, 224, 224), torch.tensor([1, 2])
        for routing, n_old in (("historical_only", 2), ("include_current_fused", 1)):
            model = self._model(training_routing=routing)
            for _ in range(n_old):
                self._finish_task(model)
            model.train()
            loss, out, sp = self._train_loss(model, x, y)
            T = n_old + (1 if routing == "include_current_fused" else 0)
            self.assertEqual(tuple(out["task_alpha"].shape), (2, T))
            self.assertTrue(torch.allclose(out["task_alpha"].sum(-1), torch.ones(2), atol=1e-5))
            self.assertTrue(torch.isfinite(sp))
            loss.backward()
            q = model.svd_free_qgtm
            for name, prm in (("theta", q.theta), ("angle_proj.weight", q.angle_proj.weight),
                              ("pqk_head.weight", q.pqk_head.weight)):
                self.assertIsNotNone(prm.grad, name)
                self.assertGreater(prm.grad.abs().sum().item(), 0, f"{routing}:{name}")

    def test_single_old_task_historical_alpha_is_one(self):
        # documented QKD property: softmax over one task is the constant 1
        model = self._model()
        self._finish_task(model)
        model.train()
        out = model(torch.randn(2, 3, 224, 224))
        self.assertTrue(torch.allclose(out["task_alpha"], torch.ones(2, 1)))

    def test_cache_and_no_taylor_in_router(self):
        model = self._model()
        self._finish_task(model)
        self._finish_task(model)
        self.assertEqual(model.factor_U.shape, (2, 12, 768, 8))
        self.assertEqual(model.factor_lam.shape, (2, 12, 8))
        self.assertFalse(model.factor_U.requires_grad)
        calls = []
        orig = StiefelTaylorMap.get_stiefel_matrix
        StiefelTaylorMap.get_stiefel_matrix = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
        try:
            pool = model._historical_pool(2)
            model.svd_free_qgtm(torch.randn(3, 768), pool)
        finally:
            StiefelTaylorMap.get_stiefel_matrix = orig
        self.assertEqual(len(calls), 0)
        # cache equals a fresh evaluation of the frozen adapter
        u, lam = model.adapter_list[1][0].get_stiefel_factors()
        self.assertTrue(torch.allclose(model.factor_U[1, 0], u, atol=1e-6))

    def test_eval_routing_after_each_task(self):
        x = torch.randn(2, 3, 224, 224)
        for mode in ("weighted_fusion", "argmax"):
            model = self._model(inference_routing=mode)
            for n_tasks in (1, 2):
                self._finish_task(model)
                model.eval()
                with torch.no_grad():
                    out = model(x, test=True)
                self.assertEqual(tuple(out["task_alpha"].shape), (2, n_tasks))
                self.assertTrue(torch.isfinite(out["logits"]).all())
                self.assertTrue(torch.isfinite(out["task_alpha"]).all())

    def test_state_dict_roundtrip_of_pool(self):
        model = self._model()
        self._finish_task(model)
        self._finish_task(model)
        fresh = self._model()
        # (adapter_list / representation bank growth is baseline behaviour and is
        # not restored by load_state_dict; only the SVD-free state is checked)
        sd = {k: v for k, v in model.state_dict().items()
              if k.startswith(("svd_free_qgtm.", "factor_"))}
        self.assertIn("factor_U", sd)
        fresh.load_state_dict(sd, strict=False)
        self.assertTrue(torch.equal(fresh.factor_U, model.factor_U))
        self.assertTrue(torch.equal(fresh.svd_free_qgtm.theta, model.svd_free_qgtm.theta))

    def test_end_to_end_two_tasks_with_optimizer_groups(self):
        model = self._model(training_routing="include_current_fused")
        for n, p in model.named_parameters():
            p.requires_grad = ("adapter" in n) or ("head" in n) or ("qgtm" in n)
        stub = self._learner_stub("stiefel_taylor")
        x, y = torch.randn(2, 3, 224, 224), torch.tensor([1, 2])
        for task in range(2):
            opt = stub.get_optimizer(model)
            if task == 0:
                sgd, adamw = opt.optimizers
                ids = {id(p) for g in adamw.param_groups for p in g["params"]}
                self.assertTrue(all(id(p) in ids for p in model.svd_free_qgtm.parameters()))
                self.assertFalse(any(id(p) in {id(q) for g in sgd.param_groups
                                               for q in g["params"]}
                                     for p in model.svd_free_qgtm.parameters()))
            model.train()
            for _ in range(2):
                opt.zero_grad()
                if task == 0:
                    out = model(x)
                    loss = torch.nn.functional.cross_entropy(out["logits"], y)
                else:
                    loss, _, _ = self._train_loss(model, x, y)
                loss.backward()
                opt.step()
                self.assertTrue(torch.isfinite(loss))
            model.add_adapter_to_list()
            model.eval()
            with torch.no_grad():
                out = model(x, test=True)
            self.assertEqual(out["task_alpha"].shape[1], task + 1)
            self.assertTrue(torch.isfinite(out["logits"]).all())


class CleanRoutingAndCheckpointTests(unittest.TestCase):
    _vit = PipelineSmokeTests._vit
    _learner_stub = PipelineSmokeTests._learner_stub
    _model = SVDFreeWiringTests._model
    _finish_task = SVDFreeWiringTests._finish_task
    _train_loss = SVDFreeWiringTests._train_loss

    def _prep(self, model):
        for n, p in model.named_parameters():
            p.requires_grad = ("adapter" in n) or ("head" in n) or ("qgtm" in n)

    def test_1_dead_parameter_and_optimizer_audit(self):
        from utils.toolkit import count_parameters_breakdown
        rows = {}
        for label, adapter_type, svd_free in (("bottleneck + qgtm", "bottleneck", False),
                                              ("stiefel_taylor + svd_free_qgtm", "stiefel_taylor", True)):
            model = self._vit(_tuning_config(adapter_type, method_variant="paper_qkd",
                                             use_svd_free_qgtm=svd_free))
            self._prep(model)
            if svd_free:
                self.assertIsNone(model.qgtm)
                self.assertIsNotNone(model.svd_free_qgtm)
                self.assertFalse(any(n.startswith("qgtm.") for n, _ in model.named_parameters()))
            else:
                self.assertIsNone(model.svd_free_qgtm)
                self.assertIsNotNone(model.qgtm)
            opt = self._learner_stub(adapter_type).get_optimizer(model)
            names = {id(p): n for n, p in model.named_parameters()}
            in_opt = [names[id(p)] for g in opt.param_groups for p in g["params"]]
            if svd_free:
                self.assertFalse(any(n.startswith("qgtm.") for n in in_opt))
                self.assertTrue(any(n.startswith("svd_free_qgtm.") for n in in_opt))
            else:
                self.assertFalse(any(n.startswith("svd_free_qgtm.") for n in in_opt))
            self.assertEqual(len(in_opt), len(set(in_opt)))
            # every optimizer param is trainable (no dead frozen weights)
            self.assertTrue(all(p.requires_grad for g in opt.param_groups for p in g["params"]))
            rows[label] = count_parameters_breakdown(model, opt)
        keys = list(next(iter(rows.values())))
        print("\n  %-34s" % "parameter audit (1 task)" + "".join("%32s" % k for k in rows))
        for k in keys:
            print("  %-34s" % k + "".join("%32s" % (f"{r[k]:,}" if isinstance(r[k], int) else
                                                  f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]))
                                    for r in rows.values()))
        sf = rows["stiefel_taylor + svd_free_qgtm"]
        self.assertEqual(sf["router_params"], (12 * 3 + 3) + 2 * 3 * 2 + (3 + 1))  # angle_proj+theta+pqk_head
        self.assertEqual(sf["adapter_params_per_task"], 12 * (2 * 768 * 4 + 8))
        self.assertEqual(sf["adapter_params_per_task_effective"],
                         12 * (2 * (768 * 4 - 10) + 8))
        self.assertEqual(sf["total_trainable_params"],
                         sf["adapter_params_per_task"] + sf["router_params"] + sf["classifier_params"])

    def test_2_fair_routing_three_tasks_historical_only(self):
        model = self._model(training_routing="historical_only")
        self._prep(model)
        stub = self._learner_stub("stiefel_taylor")
        x, y = torch.randn(2, 3, 224, 224), torch.tensor([1, 2])
        self.assertEqual(model.training_routing, "historical_only")
        for task in range(3):
            opt = stub.get_optimizer(model)
            model.train()
            opt.zero_grad()
            if task == 0:
                loss = torch.nn.functional.cross_entropy(model(x)["logits"], y)
            else:
                loss, out, sp = self._train_loss(model, x, y)
                self.assertEqual(tuple(out["task_alpha"].shape), (2, task))  # T_old only
                self.assertTrue(torch.isfinite(loss) and torch.isfinite(sp))
            loss.backward()
            if task == 2:  # T_old = 2 -> router receives gradient
                q = model.svd_free_qgtm
                for name, prm in (("theta", q.theta), ("angle_proj.weight", q.angle_proj.weight),
                                  ("pqk_head.weight", q.pqk_head.weight)):
                    self.assertIsNotNone(prm.grad, name)
                    self.assertGreater(prm.grad.abs().sum().item(), 0, name)
            opt.step()
            self._finish_task(model)

    def _roundtrip(self, **cfg_kw):
        cfg = _tuning_config(method_variant="paper_qkd", **cfg_kw)
        model = self._vit(cfg)
        self._prep(model)
        stub = self._learner_stub(cfg["adapter_type"])
        x, y = torch.randn(3, 3, 224, 224), torch.tensor([1, 2, 3])
        for task in range(2):
            opt = stub.get_optimizer(model)
            model.train()
            opt.zero_grad()
            if task == 0:
                loss = torch.nn.functional.cross_entropy(model(x)["logits"], y)
            else:
                loss, _, _ = self._train_loss(model, x, y)
            loss.backward()
            opt.step()
            self._finish_task(model)
        model.eval()
        with torch.no_grad():
            before = model(x, test=True)
        import os, tempfile
        path = os.path.join(_tmp.tmpdir(self), "full.pt")
        model.save_full_checkpoint(path, extra={"known_classes": 7})
        fresh = self._vit(cfg)
        with torch.no_grad():  # prove the load overwrites everything
            for p in fresh.parameters():
                p.add_(0.01 * torch.randn_like(p))
        extra = fresh.load_full_checkpoint(path)
        self.assertEqual(extra["known_classes"], 7)
        self.assertEqual(len(fresh.adapter_list), 2)
        fresh.eval()
        with torch.no_grad():
            after = fresh(x, test=True)
        self.assertTrue(torch.allclose(before["logits"], after["logits"], atol=1e-5))
        self.assertTrue(torch.allclose(before["task_alpha"], after["task_alpha"], atol=1e-5))
        self.assertEqual(after["task_alpha"].shape, (3, 2))
        return model, fresh

    def test_3_checkpoint_roundtrip_svd_free(self):
        model, fresh = self._roundtrip(adapter_type="stiefel_taylor", use_svd_free_qgtm=True)
        self.assertEqual(fresh.factor_U.shape, (2, 12, 768, 8))
        self.assertTrue(torch.equal(fresh.factor_U, model.factor_U))

    def test_3_checkpoint_roundtrip_baseline_bottleneck(self):
        self._roundtrip(adapter_type="bottleneck", use_svd_free_qgtm=False)

    def test_3_checkpoint_mismatch_is_rejected(self):
        import os, tempfile
        model = self._vit(_tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                         use_svd_free_qgtm=True))
        path = os.path.join(_tmp.tmpdir(self), "c.pt")
        model.save_full_checkpoint(path)
        other = self._vit(_tuning_config("bottleneck", method_variant="paper_qkd"))
        with self.assertRaises(ValueError):
            other.load_full_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
