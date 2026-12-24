import unittest

import torch
from torch import nn

from backbone.paper_qkd import (
    QuantumGatedTaskModulation,
    TaskInteractionDistillation,
    TaskRepresentationBank,
    sparsity_regularization,
    weighted_adapter_fusion,
)
from backbone.vit_quan_adapter import ParameterizedQuantumGate


class TinyAdapter(nn.Module):
    def __init__(self, feature_dim=8, bottleneck=2):
        super().__init__()
        self.down_proj = nn.Linear(feature_dim, bottleneck)
        self.up_proj = nn.Linear(bottleneck, feature_dim)


class PaperQKDTests(unittest.TestCase):
    def test_legacy_quantum_gate_keeps_theta_gradient(self):
        gate = ParameterizedQuantumGate(2, 0, "RY")
        state = torch.randn(3, 4, dtype=torch.complex64, requires_grad=True)
        gate(state).abs().square().sum().backward()
        self.assertIsNotNone(gate.theta.grad)
        self.assertTrue(torch.isfinite(gate.theta.grad).all())

    def test_svd_task_bank_returns_normalized_representation(self):
        bank = TaskRepresentationBank(feature_dim=8, svd_dim=3)
        representation = bank.append(nn.ModuleList([TinyAdapter(), TinyAdapter()]))
        self.assertEqual(tuple(representation.shape), (8,))
        self.assertEqual(len(bank), 1)
        self.assertTrue(torch.allclose(representation.norm(), torch.tensor(1.0), atol=1e-5))

    def test_qgtm_outputs_probabilities_and_gate_gradients(self):
        qgtm = QuantumGatedTaskModulation(8, n_qubits=3, n_layers=2)
        samples = torch.randn(4, 8)
        tasks = torch.randn(3, 8)
        scores, alpha = qgtm(samples, tasks)
        self.assertEqual(tuple(scores.shape), (4, 3))
        self.assertTrue(torch.allclose(alpha.sum(dim=1), torch.ones(4), atol=1e-6))
        (scores.mean() + alpha.square().mean()).backward()
        self.assertIsNotNone(qgtm.circuit.ry.grad)
        self.assertGreater(qgtm.circuit.ry.grad.abs().sum().item(), 0.0)

    def test_weighted_kd_is_zero_for_identical_logits(self):
        logits = torch.randn(5, 7)
        teachers = torch.stack((logits, logits), dim=1)
        alpha = torch.full((5, 2), 0.5)
        loss = TaskInteractionDistillation()(logits, teachers, alpha)
        self.assertLess(abs(loss.item()), 1e-6)

    def test_fusion_and_sparsity_modes(self):
        features = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        alpha = torch.tensor([[0.25, 0.75]])
        fused = weighted_adapter_fusion(features, alpha)
        self.assertTrue(torch.allclose(fused, torch.tensor([[2.5, 3.5]])))
        self.assertTrue(
            torch.allclose(sparsity_regularization(alpha, "paper_exact"), torch.tensor(1.0))
        )
        self.assertGreater(sparsity_regularization(alpha, "entropy").item(), 0.0)


if __name__ == "__main__":
    unittest.main()
