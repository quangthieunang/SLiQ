"""Quantum-PEFT style Stiefel-SVD adapter (Taylor map ``Q'_T``), pure PyTorch.

``Delta W = U diag(lambda) V^T`` with ``U in V_K(d_out)``, ``V in V_K(d_in)``.
``U``/``V`` are the first ``K`` columns of ``exp(A)`` truncated at Taylor order
``P``, where ``A = B - B^T`` is skew-symmetric and ``B`` is strictly lower
triangular with only ``K' <= K`` non-zero columns.  ``A`` is never materialized:
``A @ X`` is evaluated in ``O(d K' cols)`` via two thin matmuls.

``stiefel_qr_reorth=True`` (default ``False``) re-orthonormalises the truncated
Taylor output with a thin QR ``[.., d, K] -> Q`` whose column signs are pinned
to ``diag(R) > 0``; at ``B = 0`` this returns ``E_K`` exactly, so the step-0
zero-update behaviour is unchanged while ``||Q^T Q - I||`` drops to fp32 noise
for any ``||B||``.  No ``[d, d]`` tensor is formed.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from backbone.amp_utils import fp32_region
from backbone.lie_quantizer import PackedLieTensor


@fp32_region
def _qr_reorth(Q_raw: torch.Tensor) -> torch.Tensor:
    """Thin QR of ``[d, K]`` or ``[Bn, d, K]`` with column signs fixed by ``diag(R)``.

    ``sign(diag(R))`` is applied to the columns of ``Q`` so ``Q R`` keeps a positive
    diagonal: deterministic, continuous at ``Q_raw = E_K`` (returns ``E_K``) and
    invariant to the LAPACK/cuSOLVER sign convention.
    """
    Q, R = torch.linalg.qr(Q_raw, mode="reduced")
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    sign = torch.where(diag < 0, -torch.ones_like(diag), torch.ones_like(diag))
    return Q * sign.unsqueeze(-2)


class StiefelTaylorMap(nn.Module):
    def __init__(
        self,
        dim: int,
        rank: int = 8,
        intrinsic_rank: int = 4,
        order: int = 3,
        init_scale: float = 0.02,
        stiefel_qr_reorth: bool = False,
    ) -> None:
        super().__init__()
        if not (0 < intrinsic_rank <= rank <= dim):
            raise ValueError("require 0 < intrinsic_rank <= rank <= dim")
        if order < 1:
            raise ValueError("order must be >= 1")
        self.dim, self.rank = int(dim), int(rank)
        self.intrinsic_rank, self.order = int(intrinsic_rank), int(order)
        self.stiefel_qr_reorth = bool(stiefel_qr_reorth)
        self.B_K = nn.Parameter(torch.randn(dim, intrinsic_rank) * init_scale)
        # strictly-lower-triangular mask on the [d, K'] block (diagonal=-1)
        self.register_buffer(
            "tril_mask",
            torch.tril(torch.ones(dim, intrinsic_rank), diagonal=-1),
            persistent=False,
        )
        # E_K = I[:, :K]  (thin, [d, K])
        self.register_buffer("E_K", torch.eye(dim, rank), persistent=False)

    def set_qat(self, quantizer, bits) -> None:
        """Enable fake-quant (STE) of ``B_strict`` with task-wide group bits."""
        self._qat = (quantizer, bits)

    def clear_qat(self) -> None:
        self._qat = None

    def get_strict_B(self) -> torch.Tensor:
        """``B_strict`` in ``[d, K']`` (the Lie-algebra coordinates)."""
        B = self.B_K * self.tril_mask
        qat = getattr(self, "_qat", None)
        if qat is not None:
            B = qat[0].fake_quant_ste(B, qat[1]) * self.tril_mask
        return B

    def _apply_skew(self, X: torch.Tensor, B: torch.Tensor | None = None) -> torch.Tensor:
        """Compute ``(B - B^T) X`` without forming any ``[d, d]`` matrix.

        With ``B_full = [B_strict, 0]``: ``B_full X = B_strict @ X[:K']`` and
        ``B_full^T X`` is non-zero only in its first ``K'`` rows.
        """
        B = self.get_strict_B() if B is None else B
        k = B.shape[1]
        term1 = B @ X[:k, :]                     # [d, cols]
        term2_top = B.t() @ X                    # [K', cols]
        top = term1[:k, :] - term2_top
        return torch.cat((top, term1[k:, :]), dim=0)  # out-of-place (autograd safe)

    @fp32_region
    def get_stiefel_matrix(self, B: torch.Tensor | None = None) -> torch.Tensor:
        """``Q = sum_{p<=P} A^p E_K / p!`` in ``[d, K]``.  ``B`` overrides the
        stored coordinates (used for Lie-algebra fusion)."""
        B = self.get_strict_B() if B is None else B
        term = self.E_K
        out = term
        for p in range(1, self.order + 1):
            term = self._apply_skew(term, B) / p
            out = out + term
        return _qr_reorth(out) if self.stiefel_qr_reorth else out

    def extra_repr(self) -> str:
        s = (f"dim={self.dim}, rank={self.rank}, "
             f"intrinsic_rank={self.intrinsic_rank}, order={self.order}")
        return s + (", qr_reorth=True" if self.stiefel_qr_reorth else "")


class StiefelSVDAdapter(nn.Module):
    """Drop-in replacement for the bottleneck ``Adapter`` (same forward API)."""

    def __init__(
        self,
        d_in: int = 768,
        d_out: int | None = None,
        rank: int = 8,
        intrinsic_rank: int = 4,
        order: int = 3,
        init_scale: float = 0.02,
        use_nonlinearity: bool = False,
        nonlinearity: str = "gelu",
        scale: float = 1.0,
        stiefel_qr_reorth: bool = False,
    ) -> None:
        super().__init__()
        d_out = d_in if d_out is None else d_out
        self.d_in, self.d_out, self.rank = int(d_in), int(d_out), int(rank)
        self.stiefel_qr_reorth = bool(stiefel_qr_reorth)
        self.U_map = StiefelTaylorMap(d_out, rank, intrinsic_rank, order, init_scale,
                                      stiefel_qr_reorth)
        self.V_map = StiefelTaylorMap(d_in, rank, intrinsic_rank, order, init_scale,
                                      stiefel_qr_reorth)
        self.lam = nn.Parameter(torch.zeros(rank))
        self.use_nonlinearity = bool(use_nonlinearity)
        if nonlinearity not in {"gelu", "relu"}:
            raise ValueError("nonlinearity must be 'gelu' or 'relu'")
        self.act = nn.GELU() if nonlinearity == "gelu" else nn.ReLU()
        self.scale = float(scale)

    @fp32_region
    def forward(self, x, add_residual: bool = True, residual=None):
        residual = x if residual is None else residual
        V = self.V_map.get_stiefel_matrix()
        U = self.U_map.get_stiefel_matrix()
        h = torch.matmul(x, V)
        if self.use_nonlinearity:
            h = self.act(h)
        h = h * self.lam
        out = torch.matmul(h, U.t()) * self.scale
        return out + residual if add_residual else out

    def get_stiefel_factors(self):
        """``(U, lam)`` for SVD-free QGTM / task-representation banks."""
        return self.U_map.get_stiefel_matrix(), self.lam

    def get_stiefel_factors_uv(self):
        """``(U, lam, V)``: also the input-side factor (spectral-fixed router)."""
        return self.U_map.get_stiefel_matrix(), self.lam, self.V_map.get_stiefel_matrix()

    def get_lie_params(self):
        """``(B_U, B_V, lam)`` for Lie-algebra TIKD fusion."""
        return self.U_map.get_strict_B(), self.V_map.get_strict_B(), self.lam

    def extra_repr(self) -> str:
        return f"d_in={self.d_in}, d_out={self.d_out}, rank={self.rank}"


def stiefel_param_filter(name: str) -> bool:
    """True for parameters that belong to the Stiefel group (Lie coords, lam)."""
    return name.endswith("B_K") or name.endswith(".lam")


def orthogonality_error(Q: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(Q.shape[1], device=Q.device, dtype=Q.dtype)
    return torch.linalg.norm(Q.t() @ Q - eye)


# ----------------------------------------------------------------------
# Lie-algebra fusion (per-sample mixing of historical adapters, O(1) ViT pass)
# ----------------------------------------------------------------------
def _apply_skew_batched(B_strict: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """``(B_b - B_b^T) X_b`` for ``B_strict [Bn, d, Km]``, ``X [Bn, d, K]``
    without ever forming a ``[Bn, d, d]`` tensor."""
    km = B_strict.shape[2]
    term1 = torch.bmm(B_strict, X[:, :km, :])                 # [Bn, d, K]
    term2_top = torch.bmm(B_strict.transpose(1, 2), X)        # [Bn, Km, K]
    top = term1[:, :km, :] - term2_top
    return torch.cat((top, term1[:, km:, :]), dim=1)          # out-of-place


@fp32_region
def batched_taylor_stiefel(B_strict: torch.Tensor, rank: int, order: int,
                           stiefel_qr_reorth: bool = False) -> torch.Tensor:
    """Per-sample ``Q_b = sum_{p<=P} A_b^p E_K / p!`` -> ``[Bn, d, K]``
    (thin-QR re-orthonormalised when ``stiefel_qr_reorth``)."""
    bn, d, _ = B_strict.shape
    E = torch.eye(d, rank, device=B_strict.device, dtype=B_strict.dtype)
    term = E.unsqueeze(0).expand(bn, -1, -1)
    out = term
    for p in range(1, order + 1):
        term = _apply_skew_batched(B_strict, term) / float(p)
        out = out + term
    return _qr_reorth(out) if stiefel_qr_reorth else out


def taylor_stiefel(B_strict: torch.Tensor, rank: int, order: int,
                   stiefel_qr_reorth: bool = False) -> torch.Tensor:
    """Single ``B_strict [d, K']`` -> ``Q [d, K]`` (same maths as the batched map)."""
    return batched_taylor_stiefel(B_strict.unsqueeze(0), rank, order, stiefel_qr_reorth)[0]


@fp32_region
def forward_fused_stiefel(
    x: torch.Tensor,
    B_U_fused: torch.Tensor,
    B_V_fused: torch.Tensor,
    lam_fused: torch.Tensor,
    rank: int,
    order: int,
    use_nonlinearity: bool = False,
    activation: nn.Module | None = None,
    scale: float = 1.0,
    stiefel_qr_reorth: bool = False,
) -> torch.Tensor:
    """``x [Bn, N, d]`` -> ``[Bn, N, d]`` with per-sample fused Lie parameters."""
    V = batched_taylor_stiefel(B_V_fused, rank, order, stiefel_qr_reorth)
    U = batched_taylor_stiefel(B_U_fused, rank, order, stiefel_qr_reorth)
    h = torch.bmm(x, V)
    if use_nonlinearity:
        h = (activation if activation is not None else nn.GELU())(h)
    h = h * lam_fused.unsqueeze(1)
    return torch.bmm(h, U.transpose(1, 2)) * scale


def _pad_cols(B: torch.Tensor, k: int) -> torch.Tensor:
    """Right-pad ``[..., d, k0]`` with zero columns to ``k`` (exact in so(d))."""
    if B.shape[-1] == k:
        return B
    pad = B.new_zeros(*B.shape[:-1], k - B.shape[-1])
    return torch.cat((B, pad), dim=-1)


class LieFusionPool(nn.Module):
    """Frozen Lie parameters of every learned task, all layers, zero-padded to
    ``K_max = max_i K'_i``:  ``BU, BV [T, L, d, K_max]``, ``lam [T, L, K]``."""

    def __init__(self, n_layers: int, dim: int, rank: int, persistent: bool = True,
                 stiefel_qr_reorth: bool = False):
        super().__init__()
        self.n_layers, self.dim, self.rank = n_layers, dim, rank
        # fused coordinates are mapped with the same (Taylor [+ QR]) map as the adapters
        self.stiefel_qr_reorth = bool(stiefel_qr_reorth)
        self.register_buffer("BU", torch.empty(0, n_layers, dim, 0), persistent=persistent)
        self.register_buffer("BV", torch.empty(0, n_layers, dim, 0), persistent=persistent)
        self.register_buffer("lam", torch.empty(0, n_layers, rank), persistent=persistent)

    def reset(self) -> None:
        self.BU = self.BU[:0, :, :, :0]
        self.BV = self.BV[:0, :, :, :0]
        self.lam = self.lam[:0]

    def __len__(self) -> int:
        return self.BU.shape[0]

    @torch.no_grad()
    def append(self, adapters) -> None:
        params = [a.get_lie_params() for a in adapters]
        kmax = max(self.BU.shape[-1], *(p[0].shape[-1] for p in params))
        bu = torch.stack([_pad_cols(p[0].detach(), kmax) for p in params])
        bv = torch.stack([_pad_cols(p[1].detach(), kmax) for p in params])
        lam = torch.stack([p[2].detach() for p in params])
        ref = self.BU
        self.BU = torch.cat((_pad_cols(self.BU, kmax), bu.to(ref).unsqueeze(0)), 0)
        self.BV = torch.cat((_pad_cols(self.BV, kmax), bv.to(ref).unsqueeze(0)), 0)
        self.lam = torch.cat((self.lam, lam.to(self.lam).unsqueeze(0)), 0)

    def fuse_layer(self, alpha: torch.Tensor, layer: int):
        """Linear mixing in the Lie algebra: ``alpha [Bn, T]`` -> fused params."""
        t = alpha.shape[1]
        alpha = alpha.to(self.BU.dtype)
        return (torch.einsum("bt,tdk->bdk", alpha, self.BU[:t, layer]),
                torch.einsum("bt,tdk->bdk", alpha, self.BV[:t, layer]),
                torch.einsum("bt,tk->bk", alpha, self.lam[:t, layer]))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in ("BU", "BV", "lam"):
            key = prefix + name
            if key in state_dict:
                old = self._buffers[name]
                self._buffers[name] = torch.empty_like(
                    state_dict[key], device=old.device, dtype=old.dtype)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class FusedStiefelLayer:
    """Callable with the ``Adapter`` forward signature for one ViT layer."""

    def __init__(self, pool, layer, alpha, order, use_nonlinearity=False,
                 activation=None, scale=1.0, stiefel_qr_reorth=None):
        self.pool, self.layer, self.alpha = pool, layer, alpha
        self.order, self.use_nonlinearity = order, use_nonlinearity
        self.activation, self.scale = activation, scale
        # None -> follow the pool (which follows the adapters it was filled from)
        self.stiefel_qr_reorth = bool(getattr(pool, "stiefel_qr_reorth", False)
                                      if stiefel_qr_reorth is None else stiefel_qr_reorth)

    @fp32_region
    def __call__(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        bu, bv, lam = self.pool.fuse_layer(self.alpha, self.layer)
        out = forward_fused_stiefel(x, bu, bv, lam, self.pool.rank, self.order,
                                    self.use_nonlinearity, self.activation, self.scale,
                                    self.stiefel_qr_reorth)
        return out + residual if add_residual else out


class SelectedStiefelLayer:
    """Callable with the ``Adapter`` forward signature applying, per sample, the
    cached factors of ONE frozen task.  ``U, V [T, d, K]`` and ``lam [T, K]`` hold
    every task; ``idx [Bn]`` picks sample ``b``'s task (``idx=None``: the factors
    are already per sample, ``[Bn, d, K]`` / ``[Bn, K]``).  The gather happens at
    call time, so only one layer's ``[Bn, d, K]`` pair is alive at once.  No Taylor
    map / QR; the largest tensor formed is ``[Bn, N, d]``."""

    def __init__(self, U, V, lam, idx=None, use_nonlinearity=False, activation=None, scale=1.0):
        self.U, self.V, self.lam, self.idx = U, V, lam, idx
        self.use_nonlinearity = bool(use_nonlinearity)
        self.activation = activation if activation is not None else nn.GELU()
        self.scale = float(scale)

    @fp32_region
    def __call__(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        squeeze = x.dim() == 2                       # [Bn, d] probes
        xs = x.unsqueeze(1) if squeeze else x
        if self.idx is None:
            U, V, lam = self.U, self.V, self.lam
        else:
            U, V, lam = self.U[self.idx], self.V[self.idx], self.lam[self.idx]
        h = torch.bmm(xs, V)                         # [Bn, N, K]
        if self.use_nonlinearity:
            h = self.activation(h)
        out = torch.bmm(h * lam.unsqueeze(1), U.transpose(1, 2)) * self.scale
        out = out.squeeze(1) if squeeze else out
        return out + residual if add_residual else out


class CompressedStiefelAdapter(nn.Module):
    """Frozen history adapter whose ``B_U, B_V`` live as packed uint8 tensors.

    Same forward / ``get_stiefel_factors`` / ``get_lie_params`` interface as
    ``StiefelSVDAdapter``; holds no trainable parameters.
    """

    def __init__(self, d_in, rank, intrinsic_rank, order=3, group_size=128,
                 zero_bit_mode="zero", use_nonlinearity=False, scale=1.0,
                 cache_unpacked=True, stiefel_qr_reorth=False):
        super().__init__()
        self.d_in, self.rank, self.intrinsic_rank = d_in, rank, intrinsic_rank
        self.order, self.scale = order, float(scale)
        self.stiefel_qr_reorth = bool(stiefel_qr_reorth)
        self.use_nonlinearity = bool(use_nonlinearity)
        self.cache_unpacked = bool(cache_unpacked)
        self.act = nn.GELU()
        self.packed_U = PackedLieTensor((d_in, intrinsic_rank), group_size, zero_bit_mode)
        self.packed_V = PackedLieTensor((d_in, intrinsic_rank), group_size, zero_bit_mode)
        self.register_buffer("lam", torch.zeros(rank))
        self._cache = None

    @classmethod
    def from_packed(cls, adapter, packed_U, packed_V, group_size, zero_bit_mode, cache_unpacked=True):
        out = cls(adapter.d_in, adapter.rank, adapter.U_map.intrinsic_rank, adapter.U_map.order,
                  group_size, zero_bit_mode, adapter.use_nonlinearity, adapter.scale, cache_unpacked,
                  getattr(adapter, "stiefel_qr_reorth", False))
        out.packed_U, out.packed_V = packed_U, packed_V
        out.lam = adapter.lam.detach().clone()
        out.refresh_cache()
        return out

    def refresh_cache(self) -> None:
        self._cache = ((self.packed_U.unpack(), self.packed_V.unpack())
                       if self.cache_unpacked else None)

    def get_lie_params(self):
        bu, bv = self._cache if self._cache is not None else (
            self.packed_U.unpack(), self.packed_V.unpack())
        return bu, bv, self.lam

    def get_stiefel_factors(self):
        bu, _, lam = self.get_lie_params()
        return taylor_stiefel(bu, self.rank, self.order, self.stiefel_qr_reorth), lam

    def get_stiefel_factors_uv(self):
        bu, bv, lam = self.get_lie_params()
        qr = self.stiefel_qr_reorth
        return (taylor_stiefel(bu, self.rank, self.order, qr), lam,
                taylor_stiefel(bv, self.rank, self.order, qr))

    @fp32_region
    def forward(self, x, add_residual: bool = True, residual=None):
        residual = x if residual is None else residual
        bu, bv, lam = self.get_lie_params()
        V = taylor_stiefel(bv, self.rank, self.order, self.stiefel_qr_reorth)
        U = taylor_stiefel(bu, self.rank, self.order, self.stiefel_qr_reorth)
        h = torch.matmul(x, V)
        if self.use_nonlinearity:
            h = self.act(h)
        out = torch.matmul(h * lam, U.t()) * self.scale
        return out + residual if add_residual else out

    def storage_bytes(self) -> int:
        return (self.packed_U.storage_bytes() + self.packed_V.storage_bytes()
                + self.lam.numel() * self.lam.element_size())

    def fp32_equivalent_bytes(self) -> int:
        return (self.packed_U.numel + self.packed_V.numel + self.lam.numel()) * 4
