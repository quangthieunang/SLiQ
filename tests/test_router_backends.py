"""Quantum-vs-classical router ablation (axis 3): ``router_backend`` in {quantum, linear,
mlp, attention, proto_cosine} x ``router_use_spectral``, its wiring (optimizer,
RouterAlign, checkpoint metadata, eval/benchmark scripts) and the six ImageNet-R
ablation configs.  CPU-only (the AMP sub-test runs only when CUDA is visible).

Run from Q-KD-TA/:  python -m unittest tests.test_router_backends -v
"""
import glob
import importlib.util
import json
import os
import re
import unittest
from unittest import mock

import torch
from torch import nn

try:
    import test_stiefel_adapter as base
    import test_router_upgrade as ru
    import test_kaggle_inr_configs as kinr
    import _tmp
except ImportError:  # python -m unittest tests.test_router_backends
    from tests import test_stiefel_adapter as base
    from tests import test_router_upgrade as ru
    from tests import test_kaggle_inr_configs as kinr
    from tests import _tmp

from backbone.paper_qkd import DifferentiableQuantumCircuit
from backbone.svd_free_qgtm import (ROUTER_BACKEND_DEFAULTS, ROUTER_BACKENDS, SVDFreeQGTM,
                                    normalize_backend_config)

D, K, L = ru.D, ru.K, ru.L
REPO = kinr.REPO
C3A = dict(ru.FULL)          # centre + spectral fix + prototype affinity + learnable tau
C3A_CFG = "stiefel_c3a_fp32_argmax_kaggle"
# variant -> (router kwargs on top of C3A, router params at L=12, 3 qubits, 3 circuit layers)
VARIANTS = {
    "c3a": ({}, (15 * 3 + 3) + 3 * 3 * 2 + (3 + 1) + 1),                                    # 71
    "proto_cosine": (dict(router_backend="proto_cosine", router_use_spectral=False,
                          router_learnable_temp=False), 0),
    "quantum_proto_only": (dict(router_use_spectral=False), (3 * 3 + 3) + 18 + 4 + 1),     # 35
    "quantum_spectral_only": (dict(router_use_proto_affinity=False), (12 * 3 + 3) + 18 + 4 + 1),  # 62
    "linear": (dict(router_backend="linear"), (15 + 1) + 1),                                # 17
    "mlp": (dict(router_backend="mlp", router_mlp_hidden=4), (15 * 4 + 4) + (4 + 1) + 1),  # 70
    "attention": (dict(router_backend="attention", router_attn_dim=8),
                  3 * 15 * 8 + (8 + 1) + 1),                                               # 370
}
ABLATIONS = [v for v in VARIANTS if v != "c3a"]
LEARNABLE = ("c3a", "linear", "mlp", "attention")
QUANTUM_ONLY_ATTRS = ("angle_proj", "theta", "pqk_head", "_sim")
SHIFT_INVARIANT = {"pqk_head.bias", "score_head.bias", "score_head.2.bias", "attn_out.bias"}
# router of the golden check below, computed with the module BEFORE the backend options existed
GOLDEN_ATOL = 1e-4
GOLDEN_LOGITS = [
    [-2.6253886222839355, -2.424090623855591, -4.105500221252441, -2.0500338077545166],
    [-1.6063421964645386, -1.5241634845733643, -3.365530252456665, -2.2333781719207764],
    [-2.766362190246582, -2.0158462524414062, -2.8456013202667236, -1.4613087177276611]]
GOLDEN_ALPHA = [
    [0.2364981770515442, 0.2892347276210785, 0.05382988974452019, 0.4204372763633728],
    [0.35816529393196106, 0.38884207606315613, 0.06167055293917656, 0.19132213294506073],
    [0.12936948239803314, 0.2740165591239929, 0.11951398849487305, 0.4770999550819397]]
GOLDEN_RNG_AFTER = [0.776785671710968, 0.8446514010429382, 0.7195450067520142,
                    0.7101421356201172, 0.4130289554595947]


def _kw(name):
    return {**C3A, **VARIANTS[name][0]}


def _router(name, temperature=1.0):
    return SVDFreeQGTM(L, 3, 3, temperature, D, **_kw(name))


def _n_params(module):
    return sum(p.numel() for p in module.parameters())


def _golden_inputs(T=4):
    g = torch.Generator().manual_seed(7)
    U = torch.linalg.qr(torch.randn(T, L, D, K, generator=g))[0]
    V = torch.linalg.qr(torch.randn(T, L, D, K, generator=g))[0]
    lam = torch.randn(T, L, K, generator=g)
    means = [torch.randn(5, D, generator=g) + 3 * torch.randn(D, generator=g) for _ in range(T)]
    h = torch.randn(9, D, generator=g)
    return (U, lam, V), means, h


def _synthetic(T, n_c=5, seed=3, spread=1.5, std=0.6, n_test=40):
    means = ru._class_means(T, n_c, seed=seed, spread=spread)
    covs = [[torch.eye(D) * std ** 2 for _ in range(n_c)] for _ in range(T)]
    g = torch.Generator().manual_seed(seed + 100)
    xt = torch.cat([m + std * torch.randn(n_test, D, generator=g) for tm in means for m in tm])
    yt = torch.arange(T).repeat_interleave(n_c * n_test)
    return means, covs, xt, yt


def _eval_router(router, xt, yt, factors):
    with torch.no_grad():
        logits, _ = router.compute_logits(xt, factors)
    return (float(nn.functional.cross_entropy(logits, yt)),
            float((logits.argmax(-1) == yt).float().mean()))


# --------------------------------------------------------------------------- 1. regression
class DefaultRouterRegressionTests(unittest.TestCase):
    def test_c3a_router_is_bit_for_bit_the_original(self):
        torch.manual_seed(1234)
        r = SVDFreeQGTM(L, 3, 3, 1.0, D, **C3A)
        rng_after = torch.rand(5)
        self.assertEqual([n for n, _ in r.named_parameters()],
                         ["theta", "log_temp", "angle_proj.weight", "angle_proj.bias",
                          "pqk_head.weight", "pqk_head.bias"])
        self.assertEqual(_n_params(r), 71)
        self.assertEqual(r.backend_config, ROUTER_BACKEND_DEFAULTS)
        # the original __init__, draw by draw
        torch.manual_seed(1234)
        ap = nn.Linear(15, 3)
        theta = torch.randn(3, 3, 2) * 0.1
        ph = nn.Linear(3, 1)
        nn.init.normal_(ap.weight, std=1.0 / 15 ** 0.5)
        nn.init.zeros_(ap.bias)
        nn.init.constant_(ph.weight, 1.0 / 3)
        nn.init.zeros_(ph.bias)
        DifferentiableQuantumCircuit(3, 1)
        ref_after = torch.rand(5)
        for got, want in ((r.angle_proj.weight, ap.weight), (r.angle_proj.bias, ap.bias),
                          (r.theta, theta), (r.pqk_head.weight, ph.weight), (r.pqk_head.bias, ph.bias)):
            self.assertTrue(torch.equal(got, want))
        self.assertTrue(torch.equal(rng_after, ref_after))          # everything built later is unchanged
        self.assertTrue(torch.allclose(rng_after, torch.tensor(GOLDEN_RNG_AFTER), atol=0, rtol=0))
        factors, means, h = _golden_inputs()
        r.set_reference_statistics(means)
        logits, scores = r.compute_logits(h, factors)
        alpha, scores2, sp = r(h, factors)
        # golden values come from another CPU/BLAS: 1-ulp input jitter moves the logits by ~5e-6,
        # a 0.1% change of angle_proj moves them by ~7e-3
        self.assertLess((logits[:3] - torch.tensor(GOLDEN_LOGITS)).abs().max().item(), GOLDEN_ATOL)
        self.assertLess((alpha[:3] - torch.tensor(GOLDEN_ALPHA)).abs().max().item(), GOLDEN_ATOL)
        self.assertTrue(torch.equal(scores, scores2))
        self.assertTrue(torch.equal(alpha, torch.softmax(logits, -1)))
        self.assertTrue(torch.isfinite(sp))

    def test_backend_config_defaults(self):
        self.assertEqual(normalize_backend_config({}), ROUTER_BACKEND_DEFAULTS)
        self.assertEqual(normalize_backend_config(None), ROUTER_BACKEND_DEFAULTS)
        self.assertEqual(ROUTER_BACKEND_DEFAULTS, {"router_backend": "quantum", "router_use_spectral": True,
                                                   "router_mlp_hidden": 4, "router_attn_dim": 8})
        self.assertEqual(ROUTER_BACKENDS, ("quantum", "linear", "mlp", "attention", "proto_cosine"))

    def test_invalid_configurations_raise(self):
        bad = (dict(router_backend="transformer"),
               dict(router_use_spectral=False, router_use_proto_affinity=False),
               dict(router_backend="linear", router_use_spectral=False, router_use_proto_affinity=False),
               dict(router_backend="proto_cosine", router_use_proto_affinity=False, router_learnable_temp=False),
               dict(router_backend="proto_cosine", router_learnable_temp=True),
               dict(router_backend="mlp", router_mlp_hidden=0),
               dict(router_backend="attention", router_attn_dim=0))
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                SVDFreeQGTM(L, 3, 3, 1.0, D, **{**C3A, **kw})

    def test_non_default_routers_leave_the_rng_where_c3a_does(self):
        def after(kw):
            torch.manual_seed(99)
            SVDFreeQGTM(L, 3, 3, 1.0, D, **kw)
            return torch.rand(8)
        ref = after(C3A)
        for name in ("proto_cosine", "quantum_proto_only", "linear", "mlp", "attention"):
            with self.subTest(name=name):
                self.assertTrue(torch.equal(after(_kw(name)), ref))
        # quantum + spectral scores is the original path: its own (unchanged) draws
        no_proto = {**C3A, "router_use_proto_affinity": False}
        self.assertTrue(torch.equal(after(_kw("quantum_spectral_only")), after(no_proto)))

    def test_vit_router_config_and_rejection_without_svd_free(self):
        for kw in (dict(router_backend="mlp"), dict(router_use_spectral=False)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                base.PipelineSmokeTests._vit(None, base._tuning_config(
                    "stiefel_taylor", method_variant="paper_qkd", **kw))


# --------------------------------------------------------------------------- 2. param counts
class ParameterCountTests(unittest.TestCase):
    _vit = base.PipelineSmokeTests._vit
    _learner_stub = base.PipelineSmokeTests._learner_stub
    _prep = base.CleanRoutingAndCheckpointTests._prep

    def test_module_parameter_counts(self):
        for name, (_, n) in VARIANTS.items():
            with self.subTest(name=name):
                r = _router(name)
                self.assertEqual(_n_params(r), n)
                self.assertEqual(r.n_trainable, n)
                if r.router_backend != "quantum":
                    for attr in QUANTUM_ONLY_ATTRS:
                        self.assertFalse(hasattr(r, attr), f"{name}: unexpected {attr}")
        self.assertEqual([VARIANTS[v][1] for v in ("proto_cosine", "linear", "mlp", "c3a", "attention")],
                         [0, 17, 70, 71, 370])

    def test_breakdown_and_optimizer_groups_in_the_vit(self):
        from utils.toolkit import count_parameters_breakdown
        rows = {}
        for name in VARIANTS:
            with self.subTest(name=name):
                cfg = base._tuning_config("stiefel_taylor", method_variant="paper_qkd", use_svd_free_qgtm=True,
                                          use_lie_algebra_fusion=True, use_lie_fusion_eval=True,
                                          stiefel_qr_reorth=True, quantum_layers=3, **_kw(name))
                model = self._vit(cfg)
                self._prep(model)
                opt = self._learner_stub("stiefel_taylor").get_optimizer(model)
                audit = count_parameters_breakdown(model, opt)
                rows[name] = audit["router_params"]
                self.assertEqual(audit["router_params"], VARIANTS[name][1])
                self.assertEqual(audit["total_trainable_params"], audit["adapter_params_per_task"]
                                 + audit["router_params"] + audit["classifier_params"])
                sgd_ids = {id(p) for g in opt.optimizers[0].param_groups for p in g["params"]}
                adamw_ids = {id(p) for g in opt.optimizers[1].param_groups for p in g["params"]}
                self.assertTrue(all(g["params"] for g in opt.optimizers[1].param_groups))
                for p in model.svd_free_qgtm.parameters():
                    self.assertIn(id(p), adamw_ids)
                    self.assertNotIn(id(p), sgd_ids)
                # a separate router group (qgtm_lr) is created only for a router with parameters
                stub = self._learner_stub("stiefel_taylor")
                stub.args["qgtm_lr"] = 1e-3
                groups = stub.get_optimizer(model).optimizers[1].param_groups
                self.assertEqual(sum(g["lr"] == 1e-3 for g in groups), int(VARIANTS[name][1] > 0))
                self.assertTrue(all(g["params"] for g in groups))
        print("\n  router_params (count_parameters_breakdown): "
              + ", ".join(f"{k}={v}" for k, v in rows.items()))


# --------------------------------------------------------------------------- 3. RouterAlign
class RouterAlignBackendTests(unittest.TestCase):
    RESULTS = {}

    def _align(self, name, T=4):
        torch.manual_seed(0)
        means, covs, xt, yt = _synthetic(T)
        factors = ru._factors(T, seed=5)
        router = _router(name)
        router.set_reference_statistics(means)
        before = _eval_router(router, xt, yt, factors)
        frozen = nn.Linear(3, 3)
        stub, model = ru._alignment_stub(router, factors, T, means, covs)
        model.other = frozen
        w0 = frozen.weight.detach().clone()
        with self.assertLogs(level="INFO") as logs:
            stub._align_router(model)
        after = _eval_router(router, xt, yt, factors)
        self.assertTrue(torch.equal(frozen.weight, w0))
        self.assertTrue(frozen.weight.requires_grad)
        return before, after, logs.output

    def test_learnable_backends_fit_synthetic_four_tasks(self):
        for name in LEARNABLE:
            with self.subTest(name=name):
                (ce0, acc0), (ce1, acc1), out = self._align(name)
                epochs = [tuple(map(float, m.groups())) for m in
                          (re.search(r"loss ([\d.]+) synth_acc ([\d.]+)", line) for line in out) if m]
                self.assertEqual(len(epochs), 10)
                self.assertTrue(all(torch.isfinite(torch.tensor(e)).all() for e in epochs))
                self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in (ce0, ce1)))
                self.assertLess(ce1, 0.5 * ce0, f"{name}: held-out CE {ce0:.3f} -> {ce1:.3f}")
                self.assertGreater(acc1, 0.90, name)
                self.RESULTS[name] = (ce0, ce1, acc0, acc1)
                print(f"\n  RouterAlign {name:12s} held-out CE {ce0:.3f} -> {ce1:.3f}, "
                      f"routing {100 * acc0:.1f}% -> {100 * acc1:.1f}%")

    def test_proto_cosine_is_skipped_and_routes(self):
        (ce0, acc0), (ce1, acc1), out = self._align("proto_cosine")
        self.assertTrue(any("RouterAlign skipped: router has 0 trainable parameters" in line for line in out))
        self.assertFalse(any("synth_acc" in line for line in out))
        self.assertEqual((ce0, acc0), (ce1, acc1))            # nothing was fitted
        self.assertGreater(acc1, 0.90)
        print(f"\n  RouterAlign proto_cosine  skipped (0 params), routing {100 * acc1:.1f}%")

    def test_proto_cosine_score_is_max_cosine_over_fixed_tau(self):
        means, _, xt, _ = _synthetic(3)
        r = _router("proto_cosine")
        r.set_reference_statistics(means)
        factors = ru._factors(3)
        logits, scores = r.compute_logits(xt[:7], factors)
        h = r._unit(r._center(xt[:7]))
        self.assertTrue(torch.equal(scores, r.proto_affinity(h, 3)[..., 0]))
        self.assertTrue(torch.allclose(logits, scores / 0.1))
        self.assertEqual(r.current_temperature(), 0.1)
        r.reset_temperature()                                  # no-op, no parameter
        self.assertEqual(r.current_temperature(), 0.1)

    def test_spectral_projection_is_skipped(self):
        for name in ("proto_cosine", "quantum_proto_only"):
            with self.subTest(name=name):
                r = _router(name)
                r.set_reference_statistics(ru._class_means(2, 3))
                with mock.patch.object(SVDFreeQGTM, "spectral_energy_scores", side_effect=AssertionError), \
                        mock.patch.object(SVDFreeQGTM, "spectral_scores", side_effect=AssertionError):
                    alpha, _, _ = r(torch.randn(4, D), ru._factors(2))
                self.assertEqual(tuple(alpha.shape), (4, 2))


# --------------------------------------------------------------------------- 4. edge cases T
class TaskCountEdgeTests(unittest.TestCase):
    def _check(self, name, T, device="cpu", amp=False, known=None):
        torch.manual_seed(0)
        r = _router(name).to(device)
        r.set_reference_statistics(ru._class_means(T if known is None else known, 3))
        factors = tuple(f.to(device) for f in ru._factors(T))
        h = torch.randn(5, D, device=device)
        ctx = torch.autocast("cuda", dtype=torch.float16) if amp else torch.autocast("cpu", enabled=False)
        with ctx:
            alpha, scores, sp = r(h.half() if amp else h, factors)
        self.assertEqual(tuple(alpha.shape), (5, T))
        self.assertEqual(alpha.dtype, torch.float32)
        self.assertTrue(torch.isfinite(alpha).all() and torch.isfinite(scores).all() and torch.isfinite(sp))
        self.assertTrue(torch.allclose(alpha.sum(-1), torch.ones(5, device=device), atol=1e-5))
        if T == 1:
            self.assertTrue(torch.allclose(alpha, torch.ones_like(alpha)))
        if r.n_trainable:
            logits, _ = r.compute_logits(h, factors)
            nn.functional.cross_entropy(logits, torch.arange(5, device=device) % T).backward()
            for n, p in r.named_parameters():
                self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all(), (name, T, n))
                # the output bias adds the same constant to every task score: softmax is
                # invariant to it, so its gradient is exactly 0 (up to round-off) in every backend
                if T > 1 and n not in SHIFT_INVARIANT:
                    self.assertGreater(p.grad.abs().sum().item(), 0, (name, T, n))

    def test_one_two_and_ten_tasks(self):
        for name in VARIANTS:
            for T in (1, 2, 10):
                with self.subTest(name=name, T=T):
                    self._check(name, T)

    def test_task_without_prototypes(self):          # include_current_fused: the training task
        for name in VARIANTS:
            with self.subTest(name=name):
                self._check(name, 3, known=2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not visible")
    def test_amp_on_cuda(self):
        for name in VARIANTS:
            for T in (1, 2, 10):
                with self.subTest(name=name, T=T):
                    self._check(name, T, device="cuda", amp=True)


# --------------------------------------------------------------------------- 5. checkpoints
class CheckpointBackendTests(unittest.TestCase):
    _vit = base.PipelineSmokeTests._vit
    _finish_task = base.SVDFreeWiringTests._finish_task
    _prep = base.CleanRoutingAndCheckpointTests._prep

    def _cfg(self, name):
        return base._tuning_config("stiefel_taylor", method_variant="paper_qkd", use_svd_free_qgtm=True,
                                   use_lie_algebra_fusion=True, use_lie_fusion_eval=True,
                                   stiefel_qr_reorth=True, quantum_layers=3, inference_routing="argmax",
                                   **_kw(name))

    def _trained(self, name):
        model = self._vit(self._cfg(name))
        self._prep(model)
        self._finish_task(model)
        self._finish_task(model)
        with torch.no_grad():
            for p in model.svd_free_qgtm.parameters():       # not the init values
                p.add_(0.05 * torch.randn_like(p))
        model.svd_free_qgtm.set_reference_statistics(ru._class_means(2, 3))
        model.eval()
        return model

    def test_roundtrip_per_backend(self):
        x = torch.randn(2, 3, 224, 224)
        for name in ("mlp", "attention", "proto_cosine", "quantum_proto_only", "linear"):
            with self.subTest(name=name):
                model = self._trained(name)
                with torch.no_grad():
                    before = model(x, test=True)
                path = os.path.join(_tmp.tmpdir(self), "r.pt")
                model.save_full_checkpoint(path, include_backbone=False)
                meta = torch.load(path, map_location="cpu", weights_only=False)["meta"]
                self.assertEqual({k: meta["router_config"][k] for k in ROUTER_BACKEND_DEFAULTS},
                                 model.svd_free_qgtm.backend_config)
                fresh = self._vit(self._cfg(name))
                fresh.load_full_checkpoint(path)                    # strict on every dynamic key
                fresh.eval()
                with torch.no_grad():
                    after = fresh(x, test=True)
                self.assertLess((before["logits"] - after["logits"]).abs().max().item(), 1e-5)
                self.assertLess((before["task_alpha"] - after["task_alpha"]).abs().max().item(), 1e-5)
                other = "c3a" if name != "c3a" else "mlp"
                with self.assertRaises(ValueError):                 # backend mismatch is refused
                    self._vit(self._cfg(other)).load_full_checkpoint(path)

    def test_checkpoint_without_backend_keys_loads_as_quantum(self):
        x = torch.randn(2, 3, 224, 224)
        model = self._trained("c3a")
        with torch.no_grad():
            before = model(x, test=True)
        path = os.path.join(_tmp.tmpdir(self), "old.pt")
        model.save_full_checkpoint(path, include_backbone=False)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        for k in ROUTER_BACKEND_DEFAULTS:                            # metadata written before this change
            ckpt["meta"]["router_config"].pop(k)
        torch.save(ckpt, path)
        fresh = self._vit(self._cfg("c3a"))
        fresh.load_full_checkpoint(path)
        fresh.eval()
        with torch.no_grad():
            after = fresh(x, test=True)
        self.assertEqual(fresh.svd_free_qgtm.router_backend, "quantum")
        self.assertLess((before["logits"] - after["logits"]).abs().max().item(), 1e-5)
        self.assertLess((before["task_alpha"] - after["task_alpha"]).abs().max().item(), 1e-5)
        for name in ("mlp", "quantum_proto_only"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self._vit(self._cfg(name)).load_full_checkpoint(path)


# --------------------------------------------------------------------------- 6. JSON configs
def _ablation(name):
    return f"ablation_router_{name}"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"_script_{name}",
                                                  os.path.join(REPO, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _learner(cfg_name, **over):
    from models.quan_adapter import Learner
    args = kinr._inr(cfg_name)
    args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": 0,
                 "device": [torch.device("cpu")], "config": cfg_name})
    args.update(over)
    torch.manual_seed(0)
    return Learner(args)


class AblationConfigTests(unittest.TestCase):
    EXPECTED = {
        "proto_cosine": dict(router_backend="proto_cosine", router_use_spectral=False,
                             router_use_proto_affinity=True, router_learnable_temp=False),
        "quantum_proto_only": dict(router_backend="quantum", router_use_spectral=False,
                                   router_use_proto_affinity=True),
        "quantum_spectral_only": dict(router_backend="quantum", router_use_spectral=True,
                                      router_use_proto_affinity=False),
        "linear": dict(router_backend="linear", router_use_spectral=True, router_use_proto_affinity=True),
        "mlp": dict(router_backend="mlp", router_mlp_hidden=4, router_use_spectral=True,
                    router_use_proto_affinity=True),
        "attention": dict(router_backend="attention", router_attn_dim=8, router_use_spectral=True,
                          router_use_proto_affinity=True),
    }

    def test_six_configs_differ_from_c3a_only_in_router_flags(self):
        c3a = kinr._inr(C3A_CFG)
        self.assertEqual(sorted(os.path.basename(p) for p in
                                glob.glob(os.path.join(REPO, "exps", "inr", "ablation_router_*.json"))),
                         sorted(_ablation(n) + ".json" for n in self.EXPECTED))
        prefixes = [json.loads(kinr._read(p))["prefix"]
                    for p in glob.glob(os.path.join(REPO, "exps", "*", "*.json"))]
        for name, flags in self.EXPECTED.items():
            with self.subTest(name=name):
                cfg = kinr._inr(_ablation(name))
                changed = {k for k in set(cfg) | set(c3a) if cfg.get(k, "<absent>") != c3a.get(k, "<absent>")}
                self.assertEqual(changed - {"prefix", "_note"}, {k for k, v in flags.items() if c3a.get(k) != v})
                for k, v in flags.items():
                    self.assertEqual(cfg[k], v, k)
                self.assertEqual((cfg["inference_routing"], cfg["save_ca_stats"]), ("argmax", "separate"))
                self.assertEqual(prefixes.count(cfg["prefix"]), 1)
                self.assertTrue(cfg["prefix"].startswith("inr_ablation_router_"))
        self.assertNotIn("router_backend", c3a)                      # main configs untouched

    def test_new_keys_are_read_by_get_backbone(self):
        with open(os.path.join(REPO, "utils", "inc_net.py"), encoding="utf-8") as f:
            src = f.read()
        for key in ROUTER_BACKEND_DEFAULTS:
            self.assertRegex(src, r'args\.get\("%s"' % key)

    def test_each_config_builds_trains_evaluates_and_reloads(self):
        from backbone import vit_quan_adapter as vq
        from utils.inc_net import get_backbone
        from utils.toolkit import count_parameters_breakdown
        ev, bench = _load_script("eval_checkpoint"), _load_script("benchmark_checkpoints")
        x, y = torch.randn(2, 3, 224, 224), torch.tensor([1, 25])
        table = {}
        cuda_stubs = [mock.patch.object(torch.cuda, f, lambda *a, **k: 0)
                      for f in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "empty_cache")]
        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", kinr._fake_vit):
            for name in self.EXPECTED:
                with self.subTest(name=name):
                    learner = _learner(_ablation(name))
                    bb = learner._network.backbone
                    q = bb.svd_free_qgtm
                    self.assertEqual({k: q.backend_config[k] for k in q.backend_config},
                                     {**ROUTER_BACKEND_DEFAULTS,
                                      **{k: v for k, v in self.EXPECTED[name].items()
                                         if k in ROUTER_BACKEND_DEFAULTS}})
                    self.assertEqual(q.router_use_proto_affinity, self.EXPECTED[name]["router_use_proto_affinity"])
                    opt = learner.get_optimizer(bb)
                    table[name] = count_parameters_breakdown(bb, opt)["router_params"]
                    self.assertEqual(table[name], VARIANTS[name][1])
                    # two frozen tasks + router references, then one train step and one eval pass
                    for _ in range(2):
                        base.SVDFreeWiringTests._finish_task(None, bb)
                    q.set_reference_statistics(ru._class_means(2, 3))
                    bb.train()
                    out = bb(x)
                    self.assertEqual(tuple(out["task_alpha"].shape), (2, 2))
                    loss = nn.functional.cross_entropy(out["logits"], y) + 0.05 * out.get(
                        "sparsity_loss", torch.zeros(()))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    self.assertTrue(torch.isfinite(loss))
                    bb.eval()
                    with torch.no_grad():
                        ref = bb(x, test=True)
                    self.assertTrue(torch.isfinite(ref["logits"]).all())
                    run = _tmp.tmpdir(self)
                    ckpt = os.path.join(run, "final_seed1993.pt")
                    bb.save_full_checkpoint(ckpt, include_backbone=False)
                    cfg_path = os.path.join(REPO, "exps", "inr", _ablation(name) + ".json")
                    with open(os.path.join(run, "metrics_seed1993.json"), "w") as f:
                        json.dump({"config": cfg_path, "seed": 1993}, f)
                    # eval_checkpoint.py: config of the checkout (here: C3a) + checkpoint metadata
                    meta = torch.load(ckpt, map_location="cpu", weights_only=False)["meta"]
                    args = kinr._inr(C3A_CFG)
                    from_meta = {k: meta[k] for k in ev.META_KEYS if k in meta}
                    from_meta.update(meta.get("adapter_config") or {})
                    from_meta.update(meta.get("router_config") or {})
                    args.update(from_meta)
                    args.update({"exp": "t", "nb_classes": 200, "nb_tasks": 10, "seed": 0,
                                 "device": [torch.device("cpu")], "config": C3A_CFG})
                    from models.quan_adapter import Learner
                    torch.manual_seed(0)
                    fresh = Learner(args)._network.backbone
                    fresh.load_full_checkpoint(ckpt)
                    fresh.eval()
                    with torch.no_grad():
                        got = fresh(x, test=True)
                    self.assertEqual(fresh.svd_free_qgtm.backend_config, q.backend_config)
                    self.assertLess((got["logits"] - ref["logits"]).abs().max().item(), 1e-5)
                    # benchmark_checkpoints.py: rebuild from the run's config, load, time
                    for p in cuda_stubs:
                        p.start()
                    try:
                        row = bench.bench_run(run, "cpu", 1, 0, 1, False)
                    finally:
                        for p in cuda_stubs:
                            p.stop()
                    self.assertEqual(row["tasks"], 2)
                    self.assertEqual(row["routing"], "argmax")
        print("\n  JSON ablations, router_params: " + ", ".join(f"{k}={v}" for k, v in table.items()))

    def test_learner_skips_router_align(self):
        from backbone import vit_quan_adapter as vq
        with mock.patch.object(vq, "vit_base_patch16_224_in21k_quan_adapter", kinr._fake_vit):
            learner = _learner(_ablation("proto_cosine"))
        with self.assertLogs(level="INFO") as logs:
            learner._align_router(learner._network)
        self.assertTrue(any("RouterAlign skipped: router has 0 trainable parameters" in line
                            for line in logs.output))
        self.assertTrue(learner.need_ref_stats and learner.router_alignment)


if __name__ == "__main__":
    unittest.main()
