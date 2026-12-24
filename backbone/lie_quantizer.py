"""Adaptive Bit Loading (1-2 bit) for Lie-algebra parameters + real uint8 packing.

Only ``B_K`` (strict-lower Lie coordinates) is quantized; ``lam`` stays float.

Bit allocation over the G groups of a task (Quantum-PEFT, sign-corrected):
    q_i = clamp(round(q + log2((Delta_i^k + eps) / (mean_j Delta_j^k + eps))), 0, q_max)
so ``kappa = 0`` gives exactly ``q_i = q`` (uniform bit loading) and ``q_i = 0``
prunes the group (value 0, or the group minimum in ``zero_bit_mode="mu"``).
Group dequantization: ``theta_q = z * beta + mu`` with fp16-rounded beta/mu, so
the packed tensor round-trips bit-exactly.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from backbone.amp_utils import fp32_region


def to_groups(B: torch.Tensor, group_size: int):
    """Flatten + zero-pad to ``[G, group_size]``; returns ``(groups, numel)``."""
    flat = B.reshape(-1)
    n = flat.numel()
    pad = (-n) % group_size
    if pad:
        flat = torch.cat((flat, flat.new_zeros(pad)))
    return flat.reshape(-1, group_size), n


def from_groups(groups: torch.Tensor, numel: int, shape) -> torch.Tensor:
    return groups.reshape(-1)[:numel].reshape(shape)


class AdaptiveLieQuantizer:
    def __init__(self, bits: int = 2, kappa: float = 1.0, group_size: int = 128,
                 max_bits: int = 4, zero_bit_mode: str = "zero", eps: float = 1e-8):
        if bits not in (1, 2, 4, 8):
            raise ValueError("quant_bits must be one of 1, 2, 4, 8")
        if zero_bit_mode not in ("zero", "mu"):
            raise ValueError("zero_bit_mode must be 'zero' or 'mu'")
        if kappa < 0 or max_bits < 1 or max_bits > 8:
            raise ValueError("invalid kappa / max_bits")
        self.bits, self.kappa, self.group_size = int(bits), float(kappa), int(group_size)
        self.max_bits, self.zero_bit_mode, self.eps = int(max_bits), zero_bit_mode, eps

    @torch.no_grad()
    def allocate_bits(self, groups_list):
        """Task-wide water-filling over every group of every tensor in the list."""
        deltas = [g.max(1).values - g.min(1).values for g in groups_list]
        delta = torch.cat(deltas).float()
        dk = delta.pow(self.kappa)                       # 0**0 == 1 -> uniform at kappa=0
        mean = dk.mean() + self.eps
        q = torch.clamp(torch.round(self.bits + torch.log2((dk + self.eps) / mean)),
                        0, self.max_bits).long()
        return list(q.split([d.numel() for d in deltas]))

    @torch.no_grad()
    def quantize_groups(self, groups: torch.Tensor, bits: torch.Tensor):
        """-> ``(deq [G,g], z [G,g] long, beta16 [G], mu16 [G])`` (fp16-exact)."""
        groups = groups.float()
        mu = groups.min(1).values
        delta = groups.max(1).values - mu
        mu16 = mu.half().float()
        levels = (2.0 ** bits.float() - 1.0)
        beta = torch.where(delta < 1e-12, torch.ones_like(delta), delta / levels.clamp_min(1.0))
        beta16 = beta.half().float().clamp_min(6e-8)
        z = torch.round((groups - mu16[:, None]) / beta16[:, None])
        z = torch.minimum(z.clamp_min(0), levels[:, None]).long()
        deq = z.float() * beta16[:, None] + mu16[:, None]
        pruned = (bits == 0)[:, None]
        z = torch.where(pruned, torch.zeros_like(z), z)
        fill = torch.zeros_like(deq) if self.zero_bit_mode == "zero" else mu16[:, None].expand_as(deq)
        deq = torch.where(pruned, fill, deq)
        return deq, z, beta16, mu16

    @fp32_region
    def fake_quant_ste(self, B_strict: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
        """``theta_q + (theta - theta.detach())``  (caller re-applies tril_mask)."""
        groups, n = to_groups(B_strict.detach(), self.group_size)
        deq, *_ = self.quantize_groups(groups, bits)
        Bq = from_groups(deq, n, B_strict.shape)
        return Bq + (B_strict - B_strict.detach())

    @staticmethod
    def stats(bits_list) -> dict:
        bits = torch.cat([b.reshape(-1) for b in bits_list])
        hist = {int(k): int((bits == k).sum()) for k in range(0, 9) if (bits == k).any()}
        return {"avg_bits": float(bits.float().mean()),
                "pruned_group_ratio": float((bits == 0).float().mean()),
                "bit_histogram": hist}


# ----------------------------------------------------------------------
# bit packing
# ----------------------------------------------------------------------
def _pack_bits(z: torch.Tensor, b: int) -> torch.Tensor:
    """z: integer values (any shape) < 2**b  ->  flat uint8 (LSB-first)."""
    shifts = torch.arange(b, device=z.device)
    bits = ((z.reshape(-1, 1) >> shifts) & 1).reshape(-1)
    bits = torch.cat((bits, bits.new_zeros((-bits.numel()) % 8)))
    weights = (1 << torch.arange(8, device=z.device)).to(bits.dtype)
    return (bits.reshape(-1, 8) * weights).sum(1).to(torch.uint8)


def _unpack_bits(data: torch.Tensor, n_values: int, b: int) -> torch.Tensor:
    bits = ((data.long().unsqueeze(1) >> torch.arange(8, device=data.device)) & 1).reshape(-1)
    bits = bits[: n_values * b].reshape(n_values, b)
    return (bits << torch.arange(b, device=data.device)).sum(1)


class PackedLieTensor(nn.Module):
    """uint8 payload + fp16 scales/zero-points + uint8 per-group bit widths."""

    def __init__(self, shape, group_size=128, zero_bit_mode="zero"):
        super().__init__()
        self.shape, self.group_size, self.zero_bit_mode = tuple(shape), int(group_size), zero_bit_mode
        self.numel = int(math.prod(self.shape))
        self.n_groups = -(-self.numel // self.group_size)
        self.register_buffer("packed_bytes", torch.empty(0, dtype=torch.uint8))
        self.register_buffer("group_bits", torch.zeros(self.n_groups, dtype=torch.uint8))
        self.register_buffer("scales", torch.empty(0, dtype=torch.float16))
        self.register_buffer("zero_points", torch.empty(0, dtype=torch.float16))

    @staticmethod
    def tril_mask(shape, device=None):
        return torch.tril(torch.ones(shape, device=device), diagonal=-1)

    @torch.no_grad()
    def pack(self, groups, bits, z, beta16, mu16):
        nz = bits > 0
        chunks = []
        for b in range(1, int(bits.max().item()) + 1 if bits.numel() else 1):
            sel = bits == b
            if sel.any():
                chunks.append(_pack_bits(z[sel], b))
        self.packed_bytes = (torch.cat(chunks) if chunks
                             else torch.empty(0, dtype=torch.uint8, device=groups.device))
        self.group_bits = bits.to(torch.uint8)
        self.scales = beta16[nz].half()
        self.zero_points = (mu16[nz] if self.zero_bit_mode == "zero" else mu16).half()
        return self

    @torch.no_grad()
    def unpack(self) -> torch.Tensor:
        bits = self.group_bits.long()
        g = self.group_size
        z = torch.zeros(self.n_groups, g, dtype=torch.long, device=bits.device)
        offset = 0
        for b in range(1, int(bits.max().item()) + 1 if bits.numel() else 1):
            sel = bits == b
            cnt = int(sel.sum())
            if cnt:
                nbytes = -(-cnt * g * b // 8)
                z[sel] = _unpack_bits(self.packed_bytes[offset:offset + nbytes], cnt * g, b).reshape(cnt, g)
                offset += nbytes
        nz = bits > 0
        beta = torch.zeros(self.n_groups, device=bits.device)
        mu = torch.zeros(self.n_groups, device=bits.device)
        beta[nz] = self.scales.float()
        if self.zero_bit_mode == "zero":
            mu[nz] = self.zero_points.float()
        else:
            mu = self.zero_points.float()
        deq = z.float() * beta[:, None] + mu[:, None]
        pruned = (~nz)[:, None]
        fill = torch.zeros_like(deq) if self.zero_bit_mode == "zero" else mu[:, None].expand_as(deq)
        deq = torch.where(pruned, fill, deq)
        out = from_groups(deq, self.numel, self.shape)
        return out * self.tril_mask(self.shape, out.device)

    def storage_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in
                   (self.packed_bytes, self.group_bits, self.scales, self.zero_points))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in ("packed_bytes", "scales", "zero_points", "group_bits"):
            key = prefix + name
            if key in state_dict:
                old = self._buffers[name]
                self._buffers[name] = torch.empty_like(state_dict[key], device=old.device)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def pack_lie_tensor(B_strict, group_bits, group_size=128, zero_bit_mode="zero",
                    quantizer: AdaptiveLieQuantizer | None = None):
    """Quantize ``B_strict`` with per-group ``group_bits`` and pack it.

    Returns ``(PackedLieTensor, dequantized_before_pack)`` (the latter already
    multiplied by the strict-lower mask).
    """
    q = quantizer or AdaptiveLieQuantizer(group_size=group_size, zero_bit_mode=zero_bit_mode)
    groups, n = to_groups(B_strict.detach().float(), group_size)
    bits = group_bits.long().to(groups.device)
    deq, z, beta16, mu16 = q.quantize_groups(groups, bits)
    packed = PackedLieTensor(B_strict.shape, group_size, zero_bit_mode).to(groups.device)
    packed.pack(groups, bits, z, beta16, mu16)
    mask = PackedLieTensor.tril_mask(B_strict.shape, groups.device)
    return packed, from_groups(deq, n, B_strict.shape) * mask


def unpack_lie_tensor(packed: PackedLieTensor) -> torch.Tensor:
    return packed.unpack()
