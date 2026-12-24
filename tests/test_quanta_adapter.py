import io
import unittest

import torch

from backbone.paper_qkd import TaskRepresentationBank
from backbone.quanta_adapter import QuanTAAdapter


class QuanTAAdapterTests(unittest.TestCase):
    def make_adapter(self):
        torch.manual_seed(7)
        return QuanTAAdapter(
            hidden_dim=24,
            tensor_dims=(2, 3, 4),
            gate_pairs=((0, 1), (1, 2), (0, 2)),
            dropout=0.0,
            scale=0.1,
            init_std=0.02,
        )

    def test_zero_update_initialization_and_shape(self):
        adapter = self.make_adapter()
        inputs = torch.randn(2, 5, 24)
        update = adapter(inputs, add_residual=False)
        output = adapter(inputs)
        self.assertEqual(tuple(update.shape), tuple(inputs.shape))
        # Independent tensor contractions can differ by a few floating-point
        # ulps even when trainable and reference gates contain identical bits.
        self.assertLess(update.abs().max().item(), 1e-6)
        self.assertTrue(torch.allclose(output, inputs, atol=1e-6, rtol=0.0))

    def test_every_gate_receives_finite_nonzero_gradient(self):
        adapter = self.make_adapter()
        inputs = torch.randn(3, 4, 24)
        target = torch.randn_like(inputs)
        loss = (adapter(inputs, add_residual=False) - target).square().mean()
        loss.backward()
        for gate in adapter.gates:
            self.assertIsNotNone(gate.weight.grad)
            self.assertTrue(torch.isfinite(gate.weight.grad).all())
            self.assertGreater(gate.weight.grad.abs().sum().item(), 0.0)

    def test_parameter_count_matches_local_gate_sizes(self):
        adapter = self.make_adapter()
        trainable = sum(
            parameter.numel() for parameter in adapter.parameters() if parameter.requires_grad
        )
        expected = (2 * 3) ** 2 + (3 * 4) ** 2 + (2 * 4) ** 2
        self.assertEqual(trainable, expected)

    def test_materialized_operator_is_full_rank(self):
        adapter = self.make_adapter()
        operator = adapter.materialize_operator()
        self.assertEqual(tuple(operator.shape), (24, 24))
        self.assertEqual(torch.linalg.matrix_rank(operator).item(), 24)

    def test_task_bank_accepts_quanta_adapters(self):
        adapters = [self.make_adapter(), self.make_adapter()]
        with torch.no_grad():
            adapters[0].gates[0].weight.add_(0.01)
            adapters[1].gates[1].weight.sub_(0.01)
        bank = TaskRepresentationBank(feature_dim=24, svd_dim=3)
        representation = bank.append(adapters)
        self.assertEqual(tuple(representation.shape), (24,))
        self.assertTrue(torch.isfinite(representation).all())
        self.assertAlmostEqual(representation.norm().item(), 1.0, places=5)

    def test_state_dict_round_trip_preserves_output(self):
        adapter = self.make_adapter()
        with torch.no_grad():
            adapter.gates[0].weight.add_(0.01)
        inputs = torch.randn(2, 24)
        expected = adapter(inputs)
        buffer = io.BytesIO()
        torch.save(adapter.state_dict(), buffer)
        buffer.seek(0)
        restored = self.make_adapter()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        self.assertTrue(torch.equal(restored(inputs), expected))

    def test_invalid_tensorization_is_rejected(self):
        with self.assertRaises(ValueError):
            QuanTAAdapter(hidden_dim=24, tensor_dims=(2, 2, 5))


if __name__ == "__main__":
    unittest.main()
