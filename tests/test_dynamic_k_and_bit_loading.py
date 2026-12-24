"""Step 4 tests: dynamic intrinsic rank K'_t and adaptive 1-2 bit Lie loading."""
import math
import os
import tempfile
import unittest

import torch

try:
    import test_stiefel_adapter as base
except ImportError:
    from tests import test_stiefel_adapter as base

from backbone.paper_qkd import TaskInteractionDistillation
from backbone.lie_quantizer import (AdaptiveLieQuantizer, PackedLieTensor, from_groups,
                                    pack_lie_tensor, to_groups, unpack_lie_tensor)
from backbone.stiefel_adapter import (CompressedStiefelAdapter, StiefelSVDAdapter,
                                      orthogonality_error)

try:
    import _tmp
except ImportError:
    from tests import _tmp


D = 768


def _ranged_groups(deltas, g=128):
    rows = [torch.linspace(0, d, g) for d in deltas]
    return torch.stack(rows)


class BitLoadingMathTests(unittest.TestCase):
    def test_1_formula_and_uniform_equivalence(self):
        groups = _ranged_groups([0.01, 0.2, 0.8])
        uni = AdaptiveLieQuantizer(bits=2, kappa=0.0).allocate_bits([groups])[0]
        self.assertTrue(torch.equal(uni, torch.full((3,), 2)))
        ada = AdaptiveLieQuantizer(bits=2, kappa=1.0, max_bits=4).allocate_bits([groups])[0]
        print("\n  kappa=1, Delta=[0.01,0.2,0.8], q=2 ->", ada.tolist())
        self.assertEqual(ada[0].item(), 0)               # tiny range -> pruned
        self.assertGreater(ada[2].item(), 2)             # large range -> more than q bits
        self.assertGreaterEqual(ada[1].item(), 1)
        # constant groups (Delta = 0) never produce NaN/Inf
        flat = torch.cat((_ranged_groups([0.0, 0.0, 0.5]), torch.full((1, 128), 0.3)))
        for kappa in (0.0, 1.0, 2.0):
            q = AdaptiveLieQuantizer(bits=2, kappa=kappa)
            bits = q.allocate_bits([flat])[0]
            deq, z, beta, mu = q.quantize_groups(flat, torch.clamp(bits, min=1))
            for t in (deq, beta, mu):
                self.assertTrue(torch.isfinite(t).all())
            self.assertLess((deq[0] - 0.0).abs().max().item(), 1e-3)

    def test_2_packing_exact_roundtrip(self):
        torch.manual_seed(0)
        for d, k in ((768, 4), (768, 8), (100, 3), (37, 1), (130, 2)):
            for mode in ("zero", "mu"):
                B = torch.randn(d, k) * 0.02 * PackedLieTensor.tril_mask((d, k))
                q = AdaptiveLieQuantizer(bits=2, group_size=128, zero_bit_mode=mode)
                n_groups = to_groups(B, 128)[0].shape[0]
                bits = (torch.arange(n_groups) % 5).long()    # mix of 0..4 bits
                packed, deq = pack_lie_tensor(B, bits, 128, mode, q)
                out = unpack_lie_tensor(packed)
                self.assertLess((out - deq).abs().max().item(), 1e-6, (d, k, mode))
                self.assertTrue(torch.equal(out, out * PackedLieTensor.tril_mask((d, k))))
                self.assertEqual(packed.packed_bytes.dtype, torch.uint8)
        # exact payload sizes: 8 x 1-bit per byte, 4 x 2-bit per byte, 0-bit -> 0 bytes
        B = torch.randn(128, 1) * 0.1 * 0 + torch.linspace(-1, 1, 128).unsqueeze(1)
        q = AdaptiveLieQuantizer()
        for b, nbytes in ((0, 0), (1, 16), (2, 32), (4, 64)):
            p, _ = pack_lie_tensor(B, torch.tensor([b]), 128, "zero", q)
            self.assertEqual(p.packed_bytes.numel(), nbytes)

    def test_3_ste_gradient_and_orthogonality_under_qat(self):
        print()
        for order in (3, 4):
            for bits in (1, 2):
                torch.manual_seed(0)
                a = StiefelSVDAdapter(D, rank=8, intrinsic_rank=4, order=order, init_scale=0.005)
                with torch.no_grad():
                    a.lam.normal_(0, 0.5)
                qz = AdaptiveLieQuantizer(bits=bits, kappa=1.0)
                bk = [p for n, p in a.named_parameters() if n.endswith("B_K")]
                opt = torch.optim.AdamW([{"params": [a.lam], "lr": 5e-3},
                                         {"params": bk, "lr": 5e-5}], weight_decay=0.01)
                x, tgt = torch.randn(4, 17, D), torch.randn(4, 17, D)
                for _ in range(3):
                    maps = (a.U_map, a.V_map)
                    gl = [to_groups(m.B_K * m.tril_mask, 128)[0] for m in maps]
                    for m, b in zip(maps, qz.allocate_bits(gl)):
                        m.set_qat(qz, b)
                    opt.zero_grad()
                    (a(x, add_residual=False) - tgt).square().mean().backward()
                    for p in bk:
                        self.assertIsNotNone(p.grad)
                        self.assertGreater(p.grad.abs().sum().item(), 0)
                    opt.step()
                eu = orthogonality_error(a.U_map.get_stiefel_matrix()).item()
                ev = orthogonality_error(a.V_map.get_stiefel_matrix()).item()
                print(f"  QAT {bits}-bit order={order}: ||UtU-I||={eu:.2e} ||VtV-I||={ev:.2e}")
                # 1-bit snaps entries to the group min/max (~3x the typical |B|), which
                # inflates ||A||; order 3 then misses 1e-3 (see report), order 4 does not.
                self.assertLess(max(eu, ev), 1e-2 if (bits, order) == (1, 3) else 1e-3)

    def test_compressed_adapter_matches_dequantized_reference(self):
        torch.manual_seed(0)
        a = StiefelSVDAdapter(D, rank=8, intrinsic_rank=4, order=3, init_scale=0.005)
        with torch.no_grad():
            a.lam.normal_(0, 0.5)
        q = AdaptiveLieQuantizer(bits=2)
        bu, bv = a.U_map.get_strict_B().detach(), a.V_map.get_strict_B().detach()
        bits = q.allocate_bits([to_groups(bu, 128)[0], to_groups(bv, 128)[0]])
        pu, du = pack_lie_tensor(bu, bits[0], 128, "zero", q)
        pv, dv = pack_lie_tensor(bv, bits[1], 128, "zero", q)
        for cache in (True, False):
            c = CompressedStiefelAdapter.from_packed(a, pu, pv, 128, "zero", cache_unpacked=cache)
            ref = StiefelSVDAdapter(D, rank=8, intrinsic_rank=4, order=3)
            with torch.no_grad():
                ref.U_map.B_K.copy_(du)
                ref.V_map.B_K.copy_(dv)
                ref.lam.copy_(a.lam)
            x = torch.randn(2, 5, D)
            self.assertLess((c(x, add_residual=False) - ref(x, add_residual=False)).abs().max().item(), 1e-5)


class DynamicKTests(unittest.TestCase):
    _vit = base.PipelineSmokeTests._vit
    _learner_stub = base.PipelineSmokeTests._learner_stub

    def _model(self, **extra):
        cfg = base._tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                  use_svd_free_qgtm=True, use_dynamic_k=True,
                                  use_lie_algebra_fusion=True, use_lie_fusion_eval=True, **extra)
        return self._vit(cfg)

    @staticmethod
    def _freeze_task(model):
        with torch.no_grad():
            for ad in model.cur_adapter:
                ad.lam.copy_(torch.tensor([1., 0, 0, 0, 0, 0, 0, 0]))   # dominant direction u_1
        model.add_adapter_to_list()

    @staticmethod
    def _crafted(model, h_vec):
        model._features_from_embedded = lambda emb, ad: h_vec.expand(emb.shape[0], -1)

    def test_4_dynamic_k_selection_and_task2_safety(self):
        model = self._model()
        loader = [(0, torch.randn(2, 3, 224, 224), None) for _ in range(5)]
        sim0, k0 = model.allocate_intrinsic_rank(loader)               # task 1: no history
        self.assertIsNone(sim0)
        self.assertEqual(k0, 4)
        self.assertEqual(model.cur_adapter[0].U_map.intrinsic_rank, 4)
        self._freeze_task(model)                                       # T_old = 1
        real_feats = model._features_from_embedded
        e = torch.zeros(1, D)
        cases = {"similar": (1.0, 0.0, 1), "mid": (0.5 ** 0.5, 0.5 ** 0.5, 2),
                 "weak": (0.3 ** 0.5, 0.7 ** 0.5, 4), "orthogonal": (0.0, 1.0, 8)}
        print()
        for name, (c, s, want) in cases.items():
            h = torch.zeros(1, D)
            h[0, 0], h[0, 100] = c, s                                   # u_1 ~ e_1 (adapter near E_K)
            self._crafted(model, h)
            sim, k = model.estimate_task_novelty_and_select_k(loader)
            print(f"  T_old=1 {name:10s} spectral_energy={sim:.3f} -> K'={k}")
            self.assertEqual(k, want, name)
            # alpha-based metrics must fall back at T_old == 1 (alpha == 1 trap)
            for metric in ("alpha_max", "normalized_entropy"):
                model.config['dynamic_k_metric'] = metric
                self.assertEqual(model.estimate_task_novelty_and_select_k(loader)[1], want)
            model.config['dynamic_k_metric'] = 'spectral_energy'
        model._features_from_embedded = real_feats
        # 3-task schedule: K' = [4, 1 (similar), 8 (orthogonal)]; pools zero-pad exactly
        self._crafted(model, torch.tensor([[1.0] + [0.0] * (D - 1)]))
        model.allocate_intrinsic_rank(loader)                           # task 2 -> similar -> 1
        self.assertEqual(model.cur_adapter[0].U_map.intrinsic_rank, 1)
        self._freeze_task(model)
        h = torch.zeros(1, D); h[0, 300] = 1.0
        self._crafted(model, h)
        model.allocate_intrinsic_rank(loader)                           # task 3 -> orthogonal -> 8
        self._freeze_task(model)
        self.assertEqual(model.task_intrinsic_ranks, [4, 1, 8])
        self.assertEqual(model.lie_pool.BU.shape, (3, 12, D, 8))
        # alpha-based metrics are usable once T_old >= 2
        model.config['dynamic_k_metric'] = 'alpha_max'
        sim, k = model.estimate_task_novelty_and_select_k(loader)
        self.assertTrue(0.0 < sim <= 1.0 and k in (1, 2, 4, 8))
        model.config['dynamic_k_metric'] = 'normalized_entropy'
        sim, k = model.estimate_task_novelty_and_select_k(loader)
        self.assertTrue(0.0 <= sim <= 1.0)


class SelfCalibrationTests(unittest.TestCase):
    """d=768, K=8 uniform spectrum: raw g collapses to ~1/8 < 0.20 even in-subspace."""
    _vit = base.PipelineSmokeTests._vit

    def _model(self, **extra):
        return self._vit(base._tuning_config(
            "stiefel_taylor", method_variant="paper_qkd", use_svd_free_qgtm=True,
            use_dynamic_k=True, use_lie_algebra_fusion=True, use_lie_fusion_eval=True, **extra))

    @staticmethod
    def _craft(model, h):
        model._features_from_embedded = lambda emb, ad: h.expand(emb.shape[0], -1)

    @staticmethod
    def _freeze_uniform(model):
        with torch.no_grad():
            for ad in model.cur_adapter:
                ad.lam.fill_(1.0)                      # lam~ = 1/8 on every axis
        model.add_adapter_to_list()

    @staticmethod
    def _h(cos2, other=100):
        h = torch.zeros(1, D)
        h[0, :8] = math.sqrt(cos2 / 8)
        h[0, other] = math.sqrt(1 - cos2)
        return h

    def _setup(self):
        model = self._model()
        loader = [(0, torch.randn(2, 3, 224, 224), None)]
        model.allocate_intrinsic_rank(loader)
        self._freeze_uniform(model)
        self._craft(model, self._h(1.0))
        g_self = model.record_task_self_energy(loader)
        return model, loader, g_self

    def test_self_calibration_fixes_collapsed_raw_energy(self):
        model, loader, g_self = self._setup()
        print(f"\n  g_self(task 1) = {g_self:.4f}  (uniform spectrum, expected 1/8)")
        self.assertAlmostEqual(g_self, 0.125, delta=2e-3)
        self.assertEqual(model.task_self_energies, [g_self])
        cases = {"same": (1.0, 1, 8), "mid": (0.5, 2, 8), "mid2": (0.3, 4, 8), "orthogonal": (0.0, 8, 8)}
        for calibrate in (False, True):
            model.dynamic_k_self_calibrate = calibrate
            for name, (cos2, k_on, k_off) in cases.items():
                self._craft(model, self._h(cos2, other=100 if cos2 > 0 else 300))
                sim, k = model.estimate_task_novelty_and_select_k(loader)
                info = model.last_probe_info
                print(f"  calibrate={calibrate!s:5} {name:10s} raw_g_max={info['raw_g_max']:.4f} "
                      f"g_self={info['matched_g_self']} sim={sim:.3f} -> K'={k}")
                self.assertEqual(k, k_on if calibrate else k_off, (calibrate, name))
                self.assertEqual(info['selected_k'], k)
                self.assertLess(info['raw_g_max'], 0.2)            # the raw value never clears 0.20
                if calibrate:
                    self.assertAlmostEqual(sim, cos2, delta=0.02)
                else:
                    self.assertIsNone(info['matched_g_self'])

    def test_checkpoint_roundtrip_with_self_energies(self):
        import os, tempfile
        model, loader, g_self = self._setup()
        h = self._h(0.5)
        self._craft(model, h)
        model.allocate_intrinsic_rank(loader)
        self._freeze_uniform(model)
        self._craft(model, self._h(1.0))
        model.record_task_self_energy(loader)
        self.assertEqual(len(model.task_self_energies), 2)
        self._craft(model, self._h(0.5))
        before = model.estimate_task_novelty_and_select_k(loader)
        path = os.path.join(_tmp.tmpdir(self), "c.pt")
        model.save_full_checkpoint(path)
        fresh = self._model()
        fresh.load_full_checkpoint(path)
        self.assertEqual(fresh.task_self_energies, model.task_self_energies)
        self.assertTrue(fresh.dynamic_k_self_calibrate)
        self._craft(fresh, self._h(0.5))
        self.assertEqual(fresh.estimate_task_novelty_and_select_k(loader), before)
        # checkpoints written before this field existed still load
        ck = torch.load(path, weights_only=False)
        for key in ("task_self_energies", "dynamic_k_self_calibrate"):
            ck["meta"].pop(key)
        old_path = os.path.join(_tmp.tmpdir(self), "old.pt")
        torch.save(ck, old_path)
        legacy = self._model()
        legacy.load_full_checkpoint(old_path)
        self.assertEqual(legacy.task_self_energies, [])


class FullPipelineStep4Tests(unittest.TestCase):
    _vit = base.PipelineSmokeTests._vit
    _learner_stub = base.PipelineSmokeTests._learner_stub
    _train_loss = base.SVDFreeWiringTests._train_loss
    K_SEQ = [2, 1, 4]

    def _build(self, bits=None, **kw):
        extra = dict(use_dynamic_k=True, use_lie_algebra_fusion=True, use_lie_fusion_eval=True,
                     use_svd_free_qgtm=True)
        if bits is not None:
            extra.update(use_adaptive_bit_loading=True, quant_bits=bits, quant_kappa=1.0,
                         quant_mode="qat")
        extra.update(kw)
        return self._vit(base._tuning_config("stiefel_taylor", method_variant="paper_qkd", **extra))

    def _train_three_tasks(self, model):
        for n, p in model.named_parameters():
            p.requires_grad = ("adapter" in n) or ("head" in n) or ("qgtm" in n)
        stub = self._learner_stub("stiefel_taylor")
        seq = list(self.K_SEQ)
        model.estimate_task_novelty_and_select_k = lambda loader, n_batches=None: (0.5, seq.pop(0))
        torch.manual_seed(5)
        x, y = torch.randn(2, 3, 224, 224), torch.tensor([1, 2])
        for task in range(3):
            model.allocate_intrinsic_rank([(0, x, y)])
            opt = stub.get_optimizer(model)
            model.train()
            opt.zero_grad()
            if task == 0:
                loss = torch.nn.functional.cross_entropy(model(x)["logits"], y)
            else:
                out = model(x)
                kd = TaskInteractionDistillation(detach_teacher=False)(
                    out["student_logits"], out["teacher_logits"], out["teacher_alpha"])
                loss = torch.nn.functional.cross_entropy(out["logits"], y) + kd
            loss.backward()
            if model.qat_active:
                self.assertIsNotNone(model.cur_adapter[0].U_map._qat)
            opt.step()
            with torch.no_grad():        # make every frozen task contribute
                for ad in model.cur_adapter:
                    ad.lam.add_(0.3 * torch.randn(8))
            model.add_adapter_to_list()
        return x, y

    def test_5_6_storage_and_checkpoint(self):
        from utils.toolkit import count_parameters_breakdown
        rows, models = {}, {}
        for label, bits in (("fp32", None), ("2-bit", 2), ("1-bit", 1)):
            m = self._build(bits)
            x, _ = self._train_three_tasks(m)
            self.assertEqual(m.task_intrinsic_ranks, self.K_SEQ)
            if bits:
                self.assertTrue(all(isinstance(a[0], CompressedStiefelAdapter) for a in m.adapter_list))
            bd = count_parameters_breakdown(m)
            path = os.path.join(_tmp.tmpdir(self), f"{label}.pt")
            m.save_full_checkpoint(path, include_backbone=False)
            bd["ckpt_kb"] = os.path.getsize(path) / 1024.0
            rows[label], models[label] = bd, (m, x, path)
        print("\n  Step-4 storage (3 tasks, K'_t=%s)" % self.K_SEQ)
        print("  %-8s %14s %14s %8s %10s %9s %12s" % (
            "mode", "hist FP32 KB", "hist actual KB", "ratio", "avg bits", "pruned", "ckpt KB"))
        for k, r in rows.items():
            print("  %-8s %14.1f %14.1f %7.1fx %10.2f %8.1f%% %12.1f" % (
                k, r["adapter_storage_fp32_kb"], r["adapter_storage_actual_kb"],
                r["compression_ratio"], r["avg_effective_bits_per_param"],
                100 * r["pruned_group_ratio"], r["ckpt_kb"]))
        self.assertGreater(rows["2-bit"]["compression_ratio"], 8)
        self.assertGreater(rows["1-bit"]["compression_ratio"], 12)
        self.assertLess(rows["2-bit"]["ckpt_kb"], rows["fp32"]["ckpt_kb"])
        self.assertLess(rows["1-bit"]["ckpt_kb"], rows["2-bit"]["ckpt_kb"])
        self.assertEqual(rows["2-bit"]["task_intrinsic_ranks"], self.K_SEQ)
        # SVD-free factor cache / Lie pool mirror the *dequantized* adapters
        m = models["2-bit"][0]
        u, _ = m.adapter_list[1][3].get_stiefel_factors()
        self.assertTrue(torch.allclose(m.factor_U[1, 3], u, atol=1e-6))
        self.assertEqual(m.lie_pool.BU.shape, (3, 12, D, 4))

        # ---- 6. full checkpoint round trip (with and without backbone), mixed K'_t + packed
        for label in ("2-bit", "1-bit", "fp32"):
            model, x, _ = models[label]
            bits = {"fp32": None, "2-bit": 2, "1-bit": 1}[label]
            model.eval()
            with torch.no_grad():
                before = model(x, test=True)
            for include_backbone in (True, False):
                path = os.path.join(_tmp.tmpdir(self), "c.pt")
                model.save_full_checkpoint(path, include_backbone=include_backbone)
                fresh = self._build(bits)
                if include_backbone:
                    with torch.no_grad():
                        for p in fresh.parameters():
                            p.add_(0.01 * torch.randn_like(p))
                fresh.load_full_checkpoint(path)
                self.assertEqual(fresh.task_intrinsic_ranks, self.K_SEQ)
                fresh.eval()
                with torch.no_grad():
                    after = fresh(x, test=True)
                self.assertTrue(torch.allclose(before["logits"], after["logits"], atol=1e-5),
                                (label, include_backbone))
                self.assertTrue(torch.allclose(before["task_alpha"], after["task_alpha"], atol=1e-5))
                self.assertEqual(after["task_alpha"].shape, (2, 3))
        print("  checkpoint round-trip OK (fp32 / 2-bit / 1-bit, with & without backbone)")

    def test_flags_off_is_baseline(self):
        m = self._vit(base._tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                          use_svd_free_qgtm=True))
        self.assertFalse(m.use_dynamic_k or m.use_bit_loading or m.qat_active)
        with self.assertRaises(ValueError):
            self._vit(base._tuning_config("bottleneck", method_variant="paper_qkd",
                                          use_adaptive_bit_loading=True))
        with self.assertRaises(ValueError):
            self._vit(base._tuning_config("stiefel_taylor", method_variant="paper_qkd",
                                          use_dynamic_k=True))     # needs svd-free QGTM


if __name__ == "__main__":
    unittest.main()
