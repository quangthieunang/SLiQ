"""Paper-faithful building blocks for Quantum-Gated Task-interaction KD.

These components intentionally live beside the released anchor-based router.
They can be tested in isolation before the training loop switches to them.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


class TaskRepresentationBank(nn.Module):
    """Caches one SVD-derived representation per frozen task adapter.

    For every transformer block, ``up_proj.weight`` and the transpose of
    ``down_proj.weight`` both have shape ``[d_model, bottleneck]``.  Concatenating
    them along the column dimension gives the paper's task parameter matrix
    ``S_i in R^{d x k}``.  Its leading singular directions are weighted by their
    singular values and aggregated into one normalized task vector.
    """

    def __init__(self, feature_dim: int, svd_dim: int = 12):
        super().__init__()
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if svd_dim <= 0:
            raise ValueError("svd_dim must be positive")
        self.feature_dim = feature_dim
        self.svd_dim = svd_dim
        self.register_buffer(
            "representations", torch.empty(0, feature_dim), persistent=True
        )

    @staticmethod
    def adapter_parameter_matrix(adapters: Iterable[nn.Module]) -> torch.Tensor:
        columns = []
        for adapter in adapters:
            if hasattr(adapter, "get_stiefel_factors"):
                # Stiefel-SVD adapter: S_i columns are U diag(lambda) per layer.
                with torch.no_grad():
                    u, lam = adapter.get_stiefel_factors()
                columns.append((u * lam.unsqueeze(0)).detach())
                continue
            if not hasattr(adapter, "down_proj") or not hasattr(adapter, "up_proj"):
                raise TypeError("each adapter must expose down_proj and up_proj")
            down = adapter.down_proj.weight.detach().transpose(0, 1)
            up = adapter.up_proj.weight.detach()
            if down.shape != up.shape:
                raise ValueError(
                    "down_proj.T and up_proj must have the same shape, got "
                    f"{tuple(down.shape)} and {tuple(up.shape)}"
                )
            columns.extend((down, up))
        if not columns:
            raise ValueError("cannot build a task representation from no adapters")
        return torch.cat(columns, dim=1).float()

    def encode_adapters(self, adapters: Iterable[nn.Module]) -> torch.Tensor:
        adapters = list(adapters)
        if adapters and all(hasattr(adapter, "task_signature") for adapter in adapters):
            signatures = torch.stack(
                [adapter.task_signature(self.feature_dim) for adapter in adapters]
            ).float()
            return _normalize(signatures.mean(dim=0, keepdim=True)).squeeze(0)
        matrix = self.adapter_parameter_matrix(adapters)
        if matrix.shape[0] != self.feature_dim:
            raise ValueError(
                f"expected adapter feature dimension {self.feature_dim}, "
                f"got {matrix.shape[0]}"
            )
        u, singular_values, _ = torch.linalg.svd(matrix, full_matrices=False)
        rank = min(self.svd_dim, u.shape[1], singular_values.numel())
        weighted_basis = u[:, :rank] * singular_values[:rank].unsqueeze(0)
        representation = weighted_basis.sum(dim=1)
        return _normalize(representation.unsqueeze(0)).squeeze(0)

    @torch.no_grad()
    def append(self, adapters: Iterable[nn.Module]) -> torch.Tensor:
        representation = self.encode_adapters(adapters).to(
            device=self.representations.device, dtype=self.representations.dtype
        )
        self.representations = torch.cat(
            (self.representations, representation.unsqueeze(0)), dim=0
        )
        return representation

    def get(self, num_tasks: int | None = None) -> torch.Tensor:
        if num_tasks is None:
            return self.representations
        if num_tasks < 0 or num_tasks > len(self):
            raise ValueError(f"invalid num_tasks={num_tasks} for bank of size {len(self)}")
        return self.representations[:num_tasks]

    def __len__(self) -> int:
        return self.representations.shape[0]


class DifferentiableQuantumCircuit(nn.Module):
    """Small state-vector simulator using RY/RZ rotations and a CNOT chain."""

    def __init__(self, n_qubits: int, n_layers: int):
        super().__init__()
        if n_qubits <= 0 or n_layers <= 0:
            raise ValueError("n_qubits and n_layers must be positive")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.ry = nn.Parameter(torch.zeros(n_layers, n_qubits))
        self.rz = nn.Parameter(torch.zeros(n_layers, n_qubits))
        nn.init.normal_(self.ry, std=0.1)
        nn.init.normal_(self.rz, std=0.1)

    @staticmethod
    def angle_encode(angles: torch.Tensor) -> torch.Tensor:
        """Applies the paper's tensor-product RY angle encoding to |0...0>."""
        state = torch.ones(
            angles.shape[0], 1, device=angles.device, dtype=torch.complex64
        )
        for qubit in range(angles.shape[1]):
            qubit_state = torch.stack(
                (torch.cos(angles[:, qubit] / 2), torch.sin(angles[:, qubit] / 2)),
                dim=-1,
            ).to(torch.complex64)
            state = torch.einsum("bi,bj->bij", state, qubit_state).reshape(
                angles.shape[0], -1
            )
        return state

    def _apply_single_qubit_gate(
        self, state: torch.Tensor, gate: torch.Tensor, qubit: int
    ) -> torch.Tensor:
        batch = state.shape[0]
        shaped = state.reshape(batch, *([2] * self.n_qubits))
        axis = qubit + 1
        shaped = shaped.movedim(axis, -1)
        shaped = torch.matmul(shaped, gate.transpose(0, 1))
        return shaped.movedim(-1, axis).reshape(batch, -1)

    def _apply_cnot(self, state: torch.Tensor, control: int, target: int) -> torch.Tensor:
        indices = torch.arange(state.shape[-1], device=state.device)
        control_mask = 1 << (self.n_qubits - 1 - control)
        target_mask = 1 << (self.n_qubits - 1 - target)
        permutation = torch.where(
            (indices & control_mask) != 0, indices ^ target_mask, indices
        )
        return state[:, permutation]

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        if angles.ndim != 2 or angles.shape[1] != self.n_qubits:
            raise ValueError(
                f"expected angles [batch, {self.n_qubits}], got {tuple(angles.shape)}"
            )
        state = self.angle_encode(angles)
        for layer in range(self.n_layers):
            for qubit in range(self.n_qubits):
                theta_y = self.ry[layer, qubit]
                ry = torch.stack(
                    (
                        torch.stack((torch.cos(theta_y / 2), -torch.sin(theta_y / 2))),
                        torch.stack((torch.sin(theta_y / 2), torch.cos(theta_y / 2))),
                    )
                ).to(torch.complex64)
                state = self._apply_single_qubit_gate(state, ry, qubit)

                theta_z = self.rz[layer, qubit]
                zero = torch.zeros_like(theta_z, dtype=torch.complex64)
                rz = torch.stack(
                    (
                        torch.stack((torch.exp(-0.5j * theta_z), zero)),
                        torch.stack((zero, torch.exp(0.5j * theta_z))),
                    )
                )
                state = self._apply_single_qubit_gate(state, rz, qubit)
            for qubit in range(self.n_qubits - 1):
                state = self._apply_cnot(state, qubit, qubit + 1)
        return _normalize(state)


class QuantumGatedTaskModulation(nn.Module):
    """Produces sample-to-task relevance coefficients from quantum fidelity."""

    def __init__(
        self,
        feature_dim: int,
        n_qubits: int = 3,
        n_layers: int = 3,
        temperature: float = 1.0,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.feature_dim = feature_dim
        self.n_qubits = n_qubits
        self.temperature = temperature
        self.sample_projection = nn.Linear(feature_dim, n_qubits)
        self.task_projection = nn.Linear(feature_dim, n_qubits)
        self.circuit = DifferentiableQuantumCircuit(n_qubits, n_layers)

    def forward(
        self, sample_features: torch.Tensor, task_representations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sample_features.ndim != 2 or sample_features.shape[1] != self.feature_dim:
            raise ValueError("sample_features has an invalid shape")
        if task_representations.ndim != 2 or task_representations.shape[1] != self.feature_dim:
            raise ValueError("task_representations has an invalid shape")
        if task_representations.shape[0] == 0:
            raise ValueError("QGTM requires at least one task representation")

        sample_angles = torch.tanh(self.sample_projection(sample_features)) * torch.pi
        task_angles = torch.tanh(self.task_projection(task_representations)) * torch.pi
        # The variational circuit evolves the sample state.  Applying the same
        # unitary to both sides would leave fidelity invariant and make all
        # circuit gradients zero: <Upsi|Uphi> == <psi|phi>.
        sample_states = self.circuit(sample_angles)
        task_states = _normalize(self.circuit.angle_encode(task_angles))
        overlaps = torch.matmul(sample_states.conj(), task_states.transpose(0, 1))
        scores = overlaps.abs().square().real
        alpha = torch.softmax(scores / self.temperature, dim=-1)
        return scores, alpha


class TaskInteractionDistillation(nn.Module):
    """Correlation-weighted KL distillation from frozen old adapters."""

    def __init__(self, temperature: float = 1.0, detach_teacher: bool = True):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        # False only for Lie-algebra fusion, where the fused teacher is a
        # differentiable function of the router weights alpha.
        self.detach_teacher = detach_teacher

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor | Sequence[torch.Tensor],
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(teacher_logits, (list, tuple)):
            teacher_logits = torch.stack(tuple(teacher_logits), dim=1)
        if teacher_logits.ndim != 3:
            raise ValueError("teacher_logits must have shape [batch, tasks, classes]")
        if alpha.shape != teacher_logits.shape[:2]:
            raise ValueError("alpha must match teacher batch and task dimensions")
        if student_logits.shape[0] != teacher_logits.shape[0]:
            raise ValueError("student and teacher batch dimensions must match")
        if student_logits.shape[-1] != teacher_logits.shape[-1]:
            raise ValueError("student and teacher class dimensions must match")

        temperature = self.temperature
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        if self.detach_teacher:
            teacher_logits = teacher_logits.detach()
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-8))
        per_teacher_kl = torch.sum(
            teacher_probs * (teacher_log_probs - student_log_probs.unsqueeze(1)),
            dim=-1,
        )
        return (alpha * per_teacher_kl).sum(dim=-1).mean() * temperature**2


def sparsity_regularization(alpha: torch.Tensor, mode: str = "paper_exact") -> torch.Tensor:
    """Returns the paper loss or a non-constant entropy alternative.

    ``paper_exact`` intentionally implements ||alpha||_1 even though alpha is a
    softmax distribution and the value is therefore constant.  Keeping the
    alternative explicit avoids silently changing the published objective.
    """

    if mode == "paper_exact":
        return alpha.abs().sum(dim=-1).mean()
    if mode == "entropy":
        return -(alpha * torch.log(alpha.clamp_min(1e-8))).sum(dim=-1).mean()
    raise ValueError(f"unknown sparsity mode: {mode}")


def weighted_adapter_fusion(
    adapter_features: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    """Fuses ``[batch, tasks, dim]`` adapter features using ``[batch, tasks]``."""

    if adapter_features.ndim != 3:
        raise ValueError("adapter_features must have shape [batch, tasks, dim]")
    if alpha.shape != adapter_features.shape[:2]:
        raise ValueError("alpha must match adapter batch and task dimensions")
    return torch.sum(adapter_features * alpha.unsqueeze(-1), dim=1)
