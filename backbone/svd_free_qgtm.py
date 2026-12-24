"""SVD-free QGTM: sign-invariant spectral-Stiefel projection + local Pauli-Z PQK.

For task ``i`` and layer ``l`` with Stiefel factor ``U`` and spectrum ``lam``:
    g_i^(l)(h) = sum_k lam~_k <u_k, h~>^2          (invariant to u_k -> -u_k)
The ``L`` per-layer scores are mapped to ``n_qubits`` angles (``angle_proj``),
RY-encoded, evolved by a small PQC (``theta``) and read out with local Pauli-Z
expectations (projected-quantum-kernel style, no global fidelity) that a linear
``pqk_head`` turns into a routing score.  Pure PyTorch, batched on GPU.

``factors`` is a tuple ``(U [T, L, d, K], lam [T, L, K])`` -- or, with
``router_fix_spectral``, ``(U, lam, V [T, L, d, K])`` -- of frozen, cached task
factors; no Taylor series is evaluated here.

Optional upgrades (all default ``False``; with every flag off the module, its
parameters, its RNG consumption and its outputs are exactly the original ones):

* ``router_center_features``: ``h~ = (h - mu_ref) / (||h - mu_ref|| + eps)`` with
  ``mu_ref`` the mean of all learned class means in the reference feature space
  (buffer ``ref_feature_mean``, used once ``ref_feature_mean_ready`` is set).
* ``router_fix_spectral``: energy weights ``lam_k^2 / sum_j lam_j^2``, rescale ``d``
  (a random unit direction scores ~1), and the average of the output-side ``U``
  and input-side ``V`` projections ``(g_V + g_U) / 2``.
* ``router_use_proto_affinity``: three permutation-invariant affinities of ``h~``
  to the task's class prototypes (``max``, temperature-``tau_p`` log-mean-exp, and
  task centroid cosine) are appended to the ``L`` spectral scores -> the same
  ``angle_proj -> PQC -> pqk_head`` (``L + 3`` inputs).
* ``router_learnable_temp``: ``tau = exp(log_temp)`` clamped to ``[0.02, 2]`` divides
  the scores before the softmax (``compute_logits`` exposes the logits for CE).

Quantum-vs-classical ablation (defaults ``router_backend="quantum"``,
``router_use_spectral=True`` keep the module above bit-for-bit).  Every backend maps
the same per-task features ``f_i = [g_i (L spectral scores, if router_use_spectral),
proto_i (3 affinities, if router_use_proto_affinity)]`` to one score ``s_i``:

* ``quantum``:      ``s_i = pqk_head(<Z>(PQC(pi * tanh(angle_proj f_i))))``
* ``linear``:       ``s_i = w^T f_i + b``
* ``mlp``:          ``s_i = w_2^T GELU(W_1 f_i + b_1) + b_2``  (``router_mlp_hidden`` units)
* ``attention``:    ``Q, K, V = f W_Q, f W_K, f W_V`` over the ``T`` task tokens,
                    ``z = softmax(Q K^T / sqrt(d_a)) V + V`` (residual), ``s_i = w^T z_i + b``
                    (``router_attn_dim`` = ``d_a``)
* ``proto_cosine``: ``s_i = max_cos_i`` (the first prototype affinity), no trainable
                    parameter; ``tau = router_init_temp`` (fixed).

``router_use_spectral=False`` skips the ``(U, lam[, V])`` projection entirely (the
factors only give ``T``).  A non-default router leaves the global CPU RNG exactly where
the default quantum router with the same ``router_use_proto_affinity`` would (its own
init draws from the same stream, which is then rewound and replayed), so everything
built after it -- adapters, head, data order -- is identical across the ablation.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from backbone.amp_utils import fp32_region
from backbone.paper_qkd import DifferentiableQuantumCircuit, sparsity_regularization

N_PROTO_FEATURES = 3
TEMP_MIN, TEMP_MAX = 0.02, 2.0
ROUTER_FLAGS = ("router_center_features", "router_fix_spectral",
                "router_use_proto_affinity", "router_learnable_temp")
ROUTER_BACKENDS = ("quantum", "linear", "mlp", "attention", "proto_cosine")
# backend options; a checkpoint written before they existed used these values
ROUTER_BACKEND_DEFAULTS = {"router_backend": "quantum", "router_use_spectral": True,
                           "router_mlp_hidden": 4, "router_attn_dim": 8}
ROUTER_DEFAULTS = {**{k: False for k in ROUTER_FLAGS}, "router_init_temp": 0.1,
                   **ROUTER_BACKEND_DEFAULTS}


def normalize_backend_config(cfg) -> dict:
    """The four backend options of ``cfg`` (a dict / EasyDict / checkpoint
    ``router_config``), missing keys -> ``ROUTER_BACKEND_DEFAULTS``, typed."""
    get = cfg.get if cfg is not None else (lambda k, d=None: d)
    return {"router_backend": str(get("router_backend", "quantum")),
            "router_use_spectral": bool(get("router_use_spectral", True)),
            "router_mlp_hidden": int(get("router_mlp_hidden", 4)),
            "router_attn_dim": int(get("router_attn_dim", 8))}


class SVDFreeQGTM(nn.Module):
    _DYNAMIC_BUFFERS = ("task_ref_prototypes", "task_ref_proto_task", "task_ref_centroids")

    def __init__(
        self,
        n_layers_adapter: int = 12,
        n_qubits: int = 3,
        n_circuit_layers: int = 2,
        temperature: float = 1.0,
        feature_dim: int = 768,
        router_center_features: bool = False,
        router_fix_spectral: bool = False,
        router_use_proto_affinity: bool = False,
        router_learnable_temp: bool = False,
        router_init_temp: float = 0.1,
        proto_temperature: float = 0.1,
        router_backend: str = "quantum",
        router_use_spectral: bool = True,
        router_mlp_hidden: int = 4,
        router_attn_dim: int = 8,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not (TEMP_MIN <= router_init_temp <= TEMP_MAX):
            raise ValueError(f"router_init_temp must lie in [{TEMP_MIN}, {TEMP_MAX}]")
        if router_backend not in ROUTER_BACKENDS:
            raise ValueError(f"unknown router_backend {router_backend!r} (expected one of {ROUTER_BACKENDS})")
        if not router_use_spectral and not router_use_proto_affinity:
            raise ValueError("router_use_spectral=False requires router_use_proto_affinity=True "
                             "(the router would have no input feature)")
        if router_backend == "proto_cosine":
            if not router_use_proto_affinity:
                raise ValueError("router_backend='proto_cosine' requires router_use_proto_affinity=True")
            if router_learnable_temp:
                raise ValueError("router_backend='proto_cosine' has no trainable parameter: "
                                 "set router_learnable_temp=False (tau = router_init_temp)")
        if int(router_mlp_hidden) < 1 or int(router_attn_dim) < 1:
            raise ValueError("router_mlp_hidden and router_attn_dim must be positive")
        self.n_qubits = n_qubits
        self.n_circuit_layers = n_circuit_layers
        self.temperature = temperature
        self.feature_dim = int(feature_dim)
        self.router_center_features = bool(router_center_features)
        self.router_fix_spectral = bool(router_fix_spectral)
        self.router_use_proto_affinity = bool(router_use_proto_affinity)
        self.router_learnable_temp = bool(router_learnable_temp)
        self.router_init_temp = float(router_init_temp)
        self.proto_temperature = float(proto_temperature)
        self.router_backend = router_backend
        self.router_use_spectral = bool(router_use_spectral)
        self.router_mlp_hidden = int(router_mlp_hidden)
        self.router_attn_dim = int(router_attn_dim)
        n_proto = N_PROTO_FEATURES if self.router_use_proto_affinity else 0
        n_in = (n_layers_adapter if self.router_use_spectral else 0) + n_proto
        self.n_inputs = n_in
        is_default = router_backend == "quantum" and self.router_use_spectral
        rng0 = None if is_default else torch.get_rng_state()
        if router_backend == "quantum":
            # creation order == the original module (same RNG draws for the same seed)
            self.angle_proj, self.theta, self.pqk_head = self._quantum_core(
                n_in, n_qubits, n_circuit_layers)
        elif router_backend == "linear":
            self.score_head = nn.Linear(n_in, 1)
        elif router_backend == "mlp":
            self.score_head = nn.Sequential(nn.Linear(n_in, self.router_mlp_hidden), nn.GELU(),
                                            nn.Linear(self.router_mlp_hidden, 1))
        elif router_backend == "attention":
            d_a = self.router_attn_dim
            self.attn_q = nn.Linear(n_in, d_a, bias=False)
            self.attn_k = nn.Linear(n_in, d_a, bias=False)
            self.attn_v = nn.Linear(n_in, d_a, bias=False)
            self.attn_out = nn.Linear(d_a, 1)
        if self.router_learnable_temp:
            self.log_temp = nn.Parameter(torch.tensor(math.log(router_init_temp)))
        if self.router_center_features:
            self.register_buffer("ref_feature_mean", torch.zeros(self.feature_dim))
            self.register_buffer("ref_feature_mean_ready", torch.zeros((), dtype=torch.bool))
        if self.router_use_proto_affinity:
            self.register_buffer("task_ref_prototypes", torch.empty(0, self.feature_dim))
            self.register_buffer("task_ref_proto_task", torch.empty(0, dtype=torch.long))
            self.register_buffer("task_ref_centroids", torch.empty(0, self.feature_dim))
        # stateless gate-application helper; kept out of the module tree so its
        # unused ry/rz parameters are not registered (no dead parameters)
        if router_backend == "quantum":
            object.__setattr__(self, "_sim", DifferentiableQuantumCircuit(n_qubits, 1))
        if rng0 is not None:
            # rewind, then advance the RNG exactly as the default quantum router would
            torch.set_rng_state(rng0)
            self._quantum_core(n_layers_adapter + n_proto, n_qubits, n_circuit_layers)
            DifferentiableQuantumCircuit(n_qubits, 1)

    @staticmethod
    def _quantum_core(n_in: int, n_qubits: int, n_circuit_layers: int):
        """``(angle_proj, theta, pqk_head)`` drawn in the original order."""
        angle_proj = nn.Linear(n_in, n_qubits)
        theta = nn.Parameter(torch.randn(n_circuit_layers, n_qubits, 2) * 0.1)
        pqk_head = nn.Linear(n_qubits, 1)
        nn.init.normal_(angle_proj.weight, std=1.0 / n_in ** 0.5)
        nn.init.zeros_(angle_proj.bias)
        nn.init.constant_(pqk_head.weight, 1.0 / n_qubits)
        nn.init.zeros_(pqk_head.bias)
        return angle_proj, theta, pqk_head

    @property
    def backend_config(self) -> dict:
        return {"router_backend": self.router_backend, "router_use_spectral": self.router_use_spectral,
                "router_mlp_hidden": self.router_mlp_hidden, "router_attn_dim": self.router_attn_dim}

    @property
    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _ref_device(self) -> torch.device:
        for t in self.parameters():
            return t.device
        for t in self.buffers():
            return t.device
        return torch.device("cpu")

    # ------------------------------------------------------------------
    # reference statistics (set by the learner after every task)
    # ------------------------------------------------------------------
    @property
    def uses_reference_stats(self) -> bool:
        return self.router_center_features or self.router_use_proto_affinity

    @property
    def n_proto_tasks(self) -> int:
        return self.task_ref_centroids.shape[0] if self.router_use_proto_affinity else 0

    @torch.no_grad()
    def set_reference_statistics(self, class_means_by_task) -> None:
        """``class_means_by_task``: list over learned tasks of raw reference-space
        class means ``[n_c, d]``.  Recomputes the centring mean and every task's
        normalised prototypes / centroid (all tasks: the global mean moves)."""
        if not class_means_by_task:
            return
        dev = self._ref_device()
        means =[m.detach().to(device=dev, dtype=torch.float32) for m in class_means_by_task]
        if self.router_center_features:
            mu = torch.cat(means, 0).mean(0)
            self.ref_feature_mean = mu.to(self.ref_feature_mean)
            self.ref_feature_mean_ready = torch.ones((), dtype=torch.bool, device=dev)
        if self.router_use_proto_affinity:
            protos, owner, cents = [], [], []
            for t, m in enumerate(means):
                mc = self._center(m)
                protos.append(self._unit(mc))
                owner.append(torch.full((m.shape[0],), t, dtype=torch.long, device=dev))
                cents.append(self._unit(mc.mean(0, keepdim=True)))
            self.task_ref_prototypes = torch.cat(protos, 0)
            self.task_ref_proto_task = torch.cat(owner, 0)
            self.task_ref_centroids = torch.cat(cents, 0)

    def _center(self, h: torch.Tensor) -> torch.Tensor:
        if self.router_center_features and bool(self.ref_feature_mean_ready):
            return h - self.ref_feature_mean.to(h)
        return h

    @staticmethod
    def _unit(h: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return h / (h.norm(dim=-1, keepdim=True) + eps)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # prototypes grow with the number of learned classes: size them to the checkpoint
        for name in self._DYNAMIC_BUFFERS:
            key = prefix + name
            if key in state_dict and name in self._buffers:
                old = self._buffers[name]
                self._buffers[name] = torch.empty_like(state_dict[key], device=old.device,
                                                       dtype=old.dtype)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    # ------------------------------------------------------------------
    # features
    # ------------------------------------------------------------------
    @staticmethod
    def spectral_scores(h: torch.Tensor, U: torch.Tensor, lam: torch.Tensor,
                        rescale: bool = True) -> torch.Tensor:
        """Original score. h:[B,d], U:[T,L,d,K], lam:[T,L,K] -> g:[B,T,L]
        (L1-normalised |lam| weights; the historical ``d / K`` rescale is kept)."""
        h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        lam_t = lam.abs() / lam.abs().sum(-1, keepdim=True).clamp_min(1e-8)
        proj = torch.einsum("bd,tldk->btlk", h, U)
        g = (lam_t.unsqueeze(0) * proj.square()).sum(-1)
        return g * (U.shape[-2] / U.shape[-1]) if rescale else g

    @staticmethod
    def spectral_energy_scores(h_unit: torch.Tensor, U: torch.Tensor, lam: torch.Tensor,
                               V: torch.Tensor | None = None, eps: float = 1e-8) -> torch.Tensor:
        """Fixed score on a unit ``h``: energy weights ``lam^2 / sum lam^2``, rescale ``d``,
        mean of the ``U`` and (if given) ``V`` projections -> ``[B,T,L]``."""
        w = lam.square()
        w = w / (w.sum(-1, keepdim=True) + eps)
        d = U.shape[-2]
        g = (w.unsqueeze(0) * torch.einsum("bd,tldk->btlk", h_unit, U).square()).sum(-1)
        if V is not None:
            gv = (w.unsqueeze(0) * torch.einsum("bd,tldk->btlk", h_unit, V).square()).sum(-1)
            g = 0.5 * (g + gv)
        return g * d

    def proto_affinity(self, h_unit: torch.Tensor, n_tasks: int) -> torch.Tensor:
        """``[B, T, 3]``: (max_cos, lse_cos, centroid_cos); zeros for a task without
        prototypes (e.g. the task being trained under ``include_current_fused``)."""
        B = h_unit.shape[0]
        out = h_unit.new_zeros(B, n_tasks, N_PROTO_FEATURES)
        t_known = min(n_tasks, self.n_proto_tasks)
        if t_known == 0:
            return out
        P = self.task_ref_prototypes.to(h_unit)
        owner = self.task_ref_proto_task
        cos = h_unit @ P.t()                                               # [B, N]
        mask = owner.unsqueeze(0) == torch.arange(t_known, device=owner.device).unsqueeze(1)
        neg = torch.finfo(cos.dtype).min
        masked = cos.unsqueeze(1).masked_fill(~mask.unsqueeze(0), neg)     # [B, T, N]
        max_cos = masked.max(-1).values
        tau = self.proto_temperature
        count = mask.sum(-1).clamp_min(1).to(cos.dtype)                    # [T]
        lse = tau * (torch.logsumexp(masked / tau, dim=-1) - count.log())
        cent = h_unit @ self.task_ref_centroids[:t_known].to(h_unit).t()   # [B, T]
        feats = torch.stack((max_cos, lse, cent), dim=-1)
        out = torch.cat((feats, out[:, t_known:]), dim=1) if t_known < n_tasks else feats
        return out

    def router_features(self, sample_features: torch.Tensor, factors) -> torch.Tensor:
        """``[B, T, L(+3)]`` per-task router inputs (``[B, T, 3]`` without the spectral part)."""
        U, lam = factors[0], factors[1]
        hc = self._center(sample_features)
        h = self._unit(hc)
        if not self.router_use_spectral:
            # prototype affinities only: the factors just give the number of tasks
            return self.proto_affinity(h, U.shape[0])
        V = factors[2] if (self.router_fix_spectral and len(factors) > 2) else None
        if self.router_fix_spectral:
            g = self.spectral_energy_scores(h, U, lam, V)
        else:
            g = self.spectral_scores(hc, U, lam)   # normalises internally (original path)
        if self.router_use_proto_affinity:
            g = torch.cat((g, self.proto_affinity(h, U.shape[0])), dim=-1)
        return g

    # ------------------------------------------------------------------
    # circuit + read-out
    # ------------------------------------------------------------------
    def _pqc_expz(self, angles: torch.Tensor) -> torch.Tensor:
        sim, theta = self._sim, self.theta
        state = sim.angle_encode(angles)
        for layer in range(self.n_circuit_layers):
            for q in range(self.n_qubits):
                ty, tz = theta[layer, q, 0], theta[layer, q, 1]
                ry = torch.stack((torch.stack((torch.cos(ty / 2), -torch.sin(ty / 2))),
                                  torch.stack((torch.sin(ty / 2), torch.cos(ty / 2))))
                                 ).to(torch.complex64)
                state = sim._apply_single_qubit_gate(state, ry, q)
                zero = torch.zeros_like(tz, dtype=torch.complex64)
                rz = torch.stack((torch.stack((torch.exp(-0.5j * tz), zero)),
                                  torch.stack((zero, torch.exp(0.5j * tz)))))
                state = sim._apply_single_qubit_gate(state, rz, q)
            for q in range(self.n_qubits - 1):
                state = sim._apply_cnot(state, q, q + 1)
        probs = state.abs().square().real
        idx = torch.arange(probs.shape[-1], device=probs.device)
        z = torch.stack([1.0 - 2.0 * ((idx >> (self.n_qubits - 1 - q)) & 1).to(probs.dtype)
                         for q in range(self.n_qubits)], dim=0)  # [Q, 2^Q]
        return probs @ z.t()  # local <Z_q>, [N, Q]

    @torch.no_grad()
    def reset_temperature(self) -> None:
        """Put a learnable tau back to ``router_init_temp`` (no-op for a fixed tau)."""
        if self.router_learnable_temp:
            self.log_temp.data.fill_(math.log(self.router_init_temp))

    def current_temperature(self) -> torch.Tensor | float:
        if self.router_learnable_temp:
            return self.log_temp.exp().clamp(TEMP_MIN, TEMP_MAX)
        if self.router_backend == "proto_cosine":
            return self.router_init_temp          # cosine in [-1, 1]: fixed sharpening
        return self.temperature

    def _attention_scores(self, g: torch.Tensor) -> torch.Tensor:
        """Scaled dot-product attention across the ``T`` task tokens ``[B, T, F] -> [B, T]``
        (``T = 1``: the softmax is 1, ``z = 2 V``)."""
        q, k, v = self.attn_q(g), self.attn_k(g), self.attn_v(g)        # [B, T, d_a]
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)
        return self.attn_out(att @ v + v).squeeze(-1)

    @fp32_region
    def compute_logits(self, sample_features: torch.Tensor, factors):
        """``(logits [B,T], scores [B,T])`` with ``logits = scores / tau``."""
        dev, dt = sample_features.device, sample_features.dtype
        if factors[0].shape[0] == 0:
            raise ValueError("SVDFreeQGTM requires at least one task factor")
        if self.router_use_spectral:
            factors = tuple(f.to(device=dev, dtype=dt) for f in factors)
        g = self.router_features(sample_features, factors)            # [B,T,F]
        B, T, _ = g.shape
        backend = self.router_backend
        if backend == "quantum":
            angles = torch.tanh(self.angle_proj(g)) * torch.pi         # [B,T,Q]
            expz = self._pqc_expz(angles.reshape(B * T, self.n_qubits))
            scores = self.pqk_head(expz.to(dt)).reshape(B, T)
        elif backend in ("linear", "mlp"):
            scores = self.score_head(g).squeeze(-1)
        elif backend == "attention":
            scores = self._attention_scores(g)
        else:                                                          # proto_cosine
            scores = g[..., -N_PROTO_FEATURES]                         # max_cos per task
        return scores / self.current_temperature(), scores

    @fp32_region
    def forward(self, sample_features: torch.Tensor, factors):
        """Returns ``(alpha [B,T], scores [B,T], sparsity_loss scalar)``."""
        logits, scores = self.compute_logits(sample_features, factors)
        alpha = torch.softmax(logits, dim=-1)
        return alpha, scores, self.entropy_sparsity(alpha)

    @staticmethod
    def entropy_sparsity(alpha: torch.Tensor) -> torch.Tensor:
        return sparsity_regularization(alpha, "entropy")
