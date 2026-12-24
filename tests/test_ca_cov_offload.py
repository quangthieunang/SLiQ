"""CA covariances in CPU RAM (``ca_cov_offload``, default on) + where ``save_full_checkpoint``
puts the CA statistics (``save_ca_stats``: inline [default, as before] / separate / none).

Offloading must not change a single number: same class statistics, same Gaussian draws,
same classifier head and router after alignment."""
import os
import unittest
from unittest import mock

import torch

try:
    import test_classifier_alignment as ca
    import test_router_upgrade as ru
    import _tmp
except ImportError:  # python -m unittest tests.test_ca_cov_offload
    from tests import test_classifier_alignment as ca
    from tests import test_router_upgrade as ru
    from tests import _tmp

from models.quan_adapter import OffloadedGaussian, ca_stats_mode, ca_stats_path

N = ca.N_PER_TASK
D = 768
# C3a-like: QR Taylor + upgraded SVD-free router + router alignment + CA + Lie fusion
OVER = dict(nb_classes=2 * N, nb_tasks=2, stiefel_qr_reorth=True, router_alignment=True,
            router_align_epochs=2, router_align_samples_per_class=4, crct_epochs=2,
            use_adaptive_bit_loading=False, **ru.FULL)


def _two_tasks(device=None, **over):
    kw = {**OVER, **over}
    if device is not None:
        kw["device"] = [torch.device(device)]
    learner = ca._build_learner("stiefel_taylor_full_fp32", **kw)
    learner.data_manager = ca._StubDM(2 * N)
    learner._network.to(learner._device)
    torch.manual_seed(123)
    if learner._device.type == "cuda":
        torch.cuda.manual_seed_all(123)
    with mock.patch.object(torch.cuda, "synchronize", lambda *a, **k: None):
        for _ in range(2):
            ca._begin_task(learner)
            ca._finish_task(learner)
            learner._post_task_alignment()
            learner.after_task()
    return learner


def _logits(learner, x):
    learner._network.eval()
    with torch.no_grad():
        return learner._network(x.to(learner._device), test=True)


class OffloadedStatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.on = _two_tasks()                          # default: ca_cov_offload=True
        cls.off = _two_tasks(ca_cov_offload=False)

    def test_defaults(self):
        self.assertTrue(self.on.ca_cov_offload)
        self.assertEqual(self.on.save_ca_stats, "inline")
        self.assertFalse(self.off.ca_cov_offload)

    def test_covariances_on_cpu_and_identical(self):
        for d in (self.on.cls_cov, self.on.ref_cls_cov):
            self.assertEqual(sorted(d), list(range(2 * N)))
            self.assertTrue(all(v.device.type == "cpu" and v.shape == (D, D) for v in d.values()))
        for name in ("cls_mean", "cls_cov", "ref_cls_mean", "ref_cls_cov"):
            a, b = getattr(self.on, name), getattr(self.off, name)
            for c in a:
                self.assertTrue(torch.equal(a[c].cpu(), b[c].cpu()), (name, c))
        # task 0: router reference == CA statistics, still one shared tensor
        self.assertIs(self.on.ref_cls_cov[0], self.on.cls_cov[0])

    def test_alignment_results_are_bit_identical(self):
        on, off = self.on._network.backbone, self.off._network.backbone
        self.assertTrue(torch.equal(on.head.weight, off.head.weight))
        self.assertTrue(torch.equal(on.head.bias, off.head.bias))
        for (n, p), (_, q) in zip(on.svd_free_qgtm.named_parameters(),
                                  off.svd_free_qgtm.named_parameters()):
            self.assertTrue(torch.equal(p, q), n)

    def test_offloaded_gaussian_draws_equal_multivariate_normal(self):
        from torch.distributions.multivariate_normal import MultivariateNormal
        torch.manual_seed(0)
        A = torch.randn(D, D + 40)
        cov, mean = A @ A.T / (D + 40) + 1e-3 * torch.eye(D), torch.randn(D)
        g = OffloadedGaussian(mean, cov)
        self.assertEqual(g.scale_tril.device.type, "cpu")
        torch.manual_seed(9)
        a = MultivariateNormal(mean, cov).sample((17,))
        torch.manual_seed(9)
        b = g.sample((17,))
        self.assertTrue(torch.equal(a, b))

    def _save(self, mode, name):
        path = os.path.join(_tmp.tmpdir(self), name)
        self.on.save_full_checkpoint(path, include_backbone=False, save_ca_stats=mode)
        return path

    def _fresh(self):
        fresh = ca._build_learner("stiefel_taylor_full_fp32", **OVER)
        return fresh

    def test_checkpoint_modes_roundtrip(self):
        x = self.on.data_manager.x[:, 0][::2]
        ref = _logits(self.on, x)
        sizes, loaded = {}, {}
        for mode in ("inline", "separate", "none"):
            path = self._save(mode, "final_seed7.pt")
            side = ca_stats_path(path)
            self.assertEqual(os.path.basename(side), "ca_stats_seed7.pt")
            self.assertEqual(os.path.isfile(side), mode == "separate")
            sizes[mode] = os.path.getsize(path) + (os.path.getsize(side) if mode == "separate" else 0)
            sizes[mode + "_main"] = os.path.getsize(path)
            fresh = self._fresh()
            fresh.load_full_checkpoint(path)
            out = _logits(fresh, x)
            self.assertLess((out["logits"] - ref["logits"]).abs().max().item(), 1e-5, mode)
            self.assertLess((out["task_alpha"] - ref["task_alpha"]).abs().max().item(), 1e-5, mode)
            self.assertEqual(fresh._known_classes, 2 * N)
            loaded[mode] = fresh
        for mode in ("inline", "separate"):
            f = loaded[mode]
            for name in ("cls_mean", "cls_cov", "ref_cls_mean", "ref_cls_cov"):
                a, b = getattr(f, name), getattr(self.on, name)
                self.assertEqual(sorted(a), sorted(b), (mode, name))
                self.assertTrue(all(torch.equal(a[c].cpu(), b[c].cpu()) for c in a), (mode, name))
            self.assertTrue(all(v.device.type == "cpu" for v in f.cls_cov.values()))
            self.assertIs(f.ref_cls_cov[0], f.cls_cov[0])   # sharing survives the round trip
        self.assertEqual(loaded["none"].cls_cov, {})
        self.assertEqual(loaded["none"].ref_cls_mean, {})
        # deploy file: no covariance inside
        self.assertLess(sizes["separate_main"] * 4, sizes["inline_main"])
        self.assertLess(sizes["none_main"] * 4, sizes["inline_main"])
        print(f"\n  checkpoint bytes: inline {sizes['inline_main']:,} | separate main "
              f"{sizes['separate_main']:,} + side {sizes['separate'] - sizes['separate_main']:,}"
              f" | none {sizes['none_main']:,}")

    def test_config_key_and_missing_side_file(self):
        path = os.path.join(_tmp.tmpdir(self), "final_seed3.pt")
        with mock.patch.object(self.on, "save_ca_stats", "separate"):
            self.on.save_full_checkpoint(path, include_backbone=False)   # mode from the config
        self.assertTrue(os.path.isfile(ca_stats_path(path)))
        os.remove(ca_stats_path(path))
        fresh = self._fresh()
        with self.assertLogs(level="WARNING"):
            fresh.load_full_checkpoint(path)
        self.assertEqual(fresh.cls_cov, {})
        x = self.on.data_manager.x[:, 0][:3]
        self.assertLess((_logits(fresh, x)["logits"] - _logits(self.on, x)["logits"]).abs().max().item(),
                        1e-5)
        # load_ca_stats=False skips the side file on purpose
        path2 = self._save("separate", "final_seed4.pt")
        fresh2 = self._fresh()
        fresh2.load_full_checkpoint(path2, load_ca_stats=False)
        self.assertEqual(fresh2.cls_mean, {})

    def test_legacy_inline_checkpoint_with_offload_off(self):
        """A checkpoint written before the flag (inline, GPU-resident covariances in the
        original code) loads into either setting."""
        path = self._save("inline", "legacy.pt")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.assertIn("cls_cov", ckpt["extra"])
        self.assertNotIn("ca_stats", ckpt["extra"])
        fresh = ca._build_learner("stiefel_taylor_full_fp32", ca_cov_offload=False, **OVER)
        fresh.load_full_checkpoint(path)
        self.assertEqual(sorted(fresh.cls_cov), list(range(2 * N)))


class ModeParsingTests(unittest.TestCase):
    def test_values(self):
        for v, want in ((None, "inline"), (True, "inline"), (False, "none"), ("inline", "inline"),
                        ("Separate", "separate"), ("none", "none")):
            self.assertEqual(ca_stats_mode(v), want)
        with self.assertRaises(ValueError):
            ca_stats_mode("deploy")
        self.assertEqual(ca_stats_path(os.path.join("a", "e2e.pt")), os.path.join("a", "ca_stats_e2e.pt"))


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class CudaOffloadTests(unittest.TestCase):
    def test_gpu_holds_no_covariance_between_tasks(self):
        import gc
        _two_tasks("cuda:0")             # warm-up: cuBLAS / cuSOLVER workspaces stay allocated
        res = {}
        for flag in (True, False):
            gc.collect()
            torch.cuda.empty_cache()
            start = torch.cuda.memory_allocated()
            learner = _two_tasks("cuda:0", ca_cov_offload=flag)
            torch.cuda.synchronize()
            held = torch.cuda.memory_allocated() - start       # what stays on the GPU after task 1
            on_gpu = sum(v.numel() * v.element_size() for d in (learner.cls_cov, learner.ref_cls_cov)
                         for v in d.values() if v.is_cuda)
            n_cov = len({id(v) for d in (learner.cls_cov, learner.ref_cls_cov) for v in d.values()})
            if flag:
                self.assertEqual(on_gpu, 0)
                self.assertTrue(all(m.is_cuda for m in learner.cls_mean.values()))
            else:
                self.assertGreaterEqual(on_gpu, n_cov * D * D * 4)
            res[flag] = (learner._network.backbone.head.weight.detach().cpu(), held, n_cov)
            del learner
        # draws are made on the GPU in both settings: identical results
        self.assertTrue(torch.equal(res[True][0], res[False][0]))
        saved = res[False][1] - res[True][1]
        print(f"\n  GPU memory held after 2 tasks: offload {res[True][1] / 2**20:.1f} MiB, "
              f"no offload {res[False][1] / 2**20:.1f} MiB ({res[False][2]} [d,d] covariances)")
        self.assertGreaterEqual(saved, 0.9 * res[False][2] * D * D * 4)


if __name__ == "__main__":
    unittest.main()
