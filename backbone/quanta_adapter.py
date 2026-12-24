"""QuanTA-style tensor adapter for transformer hidden states.

The adapter follows the zero-update initialization from QuanTA: a trainable
tensor operator ``T`` and a frozen reference operator ``S`` start from exactly
the same local gates.  The adapter branch returns ``T(x) - S(x)``, which is zero
at initialization while gradients still reach every trainable gate.
"""

from __future__ import annotations

import math
from functools import reduce
from operator import mul
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _product(values: Iterable[int]) -> int:
    return reduce(mul, values, 1)


class TwoAxisTensorGate(nn.Module):
    """A trainable matrix acting on two modes of a tensorized hidden vector."""

    def __init__(
        self,
        tensor_dims: Sequence[int],
        axes: Sequence[int],
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.tensor_dims = tuple(int(dim) for dim in tensor_dims)
        self.axes = tuple(int(axis) for axis in axes)
        if len(self.axes) != 2 or self.axes[0] == self.axes[1]:
            raise ValueError("axes must contain two distinct mode indices")
        if any(axis < 0 or axis >= len(self.tensor_dims) for axis in self.axes):
            raise ValueError(
                f"invalid axes={self.axes} for tensor_dims={self.tensor_dims}"
            )

        pair_dim = self.tensor_dims[self.axes[0]] * self.tensor_dims[self.axes[1]]
        initial = torch.eye(pair_dim)
        if init_std > 0:
            initial = initial + torch.randn_like(initial) * init_std / math.sqrt(
                pair_dim
            )
        self.weight = nn.Parameter(initial.clone())
        self.register_buffer("reference_weight", initial.clone(), persistent=True)

    @property
    def pair_dim(self) -> int:
        return self.weight.shape[0]

    def apply(self, x: torch.Tensor, *, reference: bool = False) -> torch.Tensor:
        """Apply the gate while treating all non-selected modes as batch axes."""

        num_modes = len(self.tensor_dims)
        if tuple(x.shape[-num_modes:]) != self.tensor_dims:
            raise ValueError(
                f"expected trailing dimensions {self.tensor_dims}, "
                f"got {tuple(x.shape[-num_modes:])}"
            )

        first = x.ndim - num_modes + self.axes[0]
        second = x.ndim - num_modes + self.axes[1]
        untouched = [index for index in range(x.ndim) if index not in (first, second)]
        permutation = untouched + [first, second]
        inverse = [0] * x.ndim
        for new_index, old_index in enumerate(permutation):
            inverse[old_index] = new_index

        permuted = x.permute(permutation)
        leading_shape = permuted.shape[:-2]
        flattened = permuted.reshape(*leading_shape, self.pair_dim)
        weight = self.reference_weight if reference else self.weight
        transformed = F.linear(flattened, weight)
        transformed = transformed.reshape(
            *leading_shape,
            self.tensor_dims[self.axes[0]],
            self.tensor_dims[self.axes[1]],
        )
        return transformed.permute(inverse)


class QuanTAAdapter(nn.Module):
    """A residual-compatible QuanTA operator over the hidden dimension.

    The forward signature intentionally matches the released bottleneck
    ``Adapter`` so it can be selected through configuration without changing a
    transformer block.
    """

    def __init__(
        self,
        hidden_dim: int,
        tensor_dims: Sequence[int] = (8, 8, 12),
        gate_pairs: Sequence[Sequence[int]] = ((0, 1), (1, 2), (0, 2)),
        dropout: float = 0.0,
        scale: float | str = 1.0,
        layernorm_option: str = "none",
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.tensor_dims = tuple(int(dim) for dim in tensor_dims)
        self.gate_pairs = tuple(tuple(int(axis) for axis in pair) for pair in gate_pairs)
        if not self.tensor_dims or any(dim <= 0 for dim in self.tensor_dims):
            raise ValueError("tensor_dims must contain positive integers")
        if _product(self.tensor_dims) != self.hidden_dim:
            raise ValueError(
                f"product(tensor_dims) must equal hidden_dim: "
                f"{self.tensor_dims} != {self.hidden_dim}"
            )
        if not self.gate_pairs:
            raise ValueError("gate_pairs cannot be empty")
        if layernorm_option not in {"none", "in", "out"}:
            raise ValueError(f"unknown layernorm_option: {layernorm_option}")

        self.layernorm_option = layernorm_option
        self.layer_norm = (
            nn.LayerNorm(self.hidden_dim)
            if layernorm_option in {"in", "out"}
            else None
        )
        self.gates = nn.ModuleList(
            [
                TwoAxisTensorGate(self.tensor_dims, pair, init_std=init_std)
                for pair in self.gate_pairs
            ]
        )
        self.dropout = float(dropout)
        if scale == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(scale)

    def apply_operator(self, x: torch.Tensor, *, reference: bool = False) -> torch.Tensor:
        original_shape = x.shape
        if original_shape[-1] != self.hidden_dim:
            raise ValueError(
                f"expected last dimension {self.hidden_dim}, got {original_shape[-1]}"
            )
        output = x.reshape(*original_shape[:-1], *self.tensor_dims)
        for gate in self.gates:
            output = gate.apply(output, reference=reference)
        return output.reshape(original_shape)

    def adapter_update(self, x: torch.Tensor) -> torch.Tensor:
        trainable = self.apply_operator(x, reference=False)
        reference = self.apply_operator(x, reference=True)
        return trainable - reference

    def forward(
        self,
        x: torch.Tensor,
        add_residual: bool = True,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = x if residual is None else residual
        operator_input = self.layer_norm(x) if self.layernorm_option == "in" else x
        update = self.adapter_update(operator_input)
        update = F.dropout(update, p=self.dropout, training=self.training)
        update = update * self.scale
        if self.layernorm_option == "out":
            update = self.layer_norm(update)
        return update + residual if add_residual else update

    @torch.no_grad()
    def task_signature(self, feature_dim: int | None = None) -> torch.Tensor:
        """Return a functional signature from fixed-probe operator responses.

        Fixed cosine probes make the representation depend on what the learned
        operator does, rather than on an arbitrary flattening of its parameters.
        """

        feature_dim = self.hidden_dim if feature_dim is None else int(feature_dim)
        if feature_dim != self.hidden_dim:
            raise ValueError(
                "functional task signatures currently require "
                f"feature_dim={self.hidden_dim}, got {feature_dim}"
            )
        dtype = self.gates[0].weight.dtype
        device = self.gates[0].weight.device
        positions = torch.arange(self.hidden_dim, dtype=dtype, device=device) + 0.5
        frequencies = torch.arange(1, 5, dtype=dtype, device=device).unsqueeze(1)
        probes = torch.cos(
            math.pi * frequencies * positions.unsqueeze(0) / self.hidden_dim
        )
        probes = F.normalize(probes, dim=-1)
        responses = self.adapter_update(probes)
        probe_weights = torch.tensor(
            [1.0, -1.0, 2.0, -2.0], dtype=dtype, device=device
        )
        signature = (responses * probe_weights.unsqueeze(1)).sum(dim=0)
        return signature / signature.norm().clamp_min(1e-8)

    @torch.no_grad()
    def materialize_operator(self, *, reference: bool = False) -> torch.Tensor:
        """Materialize the small full operator for diagnostics and unit tests."""

        basis = torch.eye(
            self.hidden_dim,
            device=self.gates[0].weight.device,
            dtype=self.gates[0].weight.dtype,
        )
        # Rows are transformed basis vectors; transpose to conventional columns.
        return self.apply_operator(basis, reference=reference).transpose(0, 1)

    def extra_repr(self) -> str:
        return (
            f"hidden_dim={self.hidden_dim}, tensor_dims={self.tensor_dims}, "
            f"gate_pairs={self.gate_pairs}"
        )
