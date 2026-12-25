"""Synthetic tensor checks for the public forecaster API."""
import unittest

import torch

from aircast.transformer_model import TransformerForecaster


class TransformerModelTests(unittest.TestCase):
    def test_forward_backward_and_size(self):
        torch.manual_seed(7)
        model = TransformerForecaster(n_features=32, sequence_length=48)
        x = torch.randn(8, 48, 32, requires_grad=True)
        target = torch.randn(8, 2)
        output = model(x)
        self.assertEqual(tuple(output.shape), (8, 2))
        self.assertTrue(torch.isfinite(output).all().item())
        loss = (output - target).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in model.parameters()
                if p.requires_grad
            )
        )
        self.assertLess(sum(p.numel() for p in model.parameters()), 100_000)

    def test_left_padding_and_order(self):
        torch.manual_seed(7)
        model = TransformerForecaster(n_features=3, sequence_length=5, n_targets=3)
        model.eval()
        x = torch.arange(15, dtype=torch.float32).reshape(1, 5, 3)
        # Three invalid rows precede the first real observation.
        patches = model._patchify(x).reshape(1, 2, 4, 4)
        rows = patches.reshape(1, 8, 4)
        self.assertTrue(torch.equal(rows[0, :3], torch.zeros(3, 4)))
        self.assertTrue(torch.equal(rows[0, 3:, :3], x[0]))
        self.assertTrue(torch.equal(rows[0, 3:, 3], torch.ones(5)))
        with torch.no_grad():
            pred = model(x)
            self.assertEqual(tuple(pred.shape), (1, 3))
            self.assertTrue(torch.equal(pred, model(x)))
            self.assertTrue(torch.isfinite(pred).all().item())

    def test_single_hour_history(self):
        model = TransformerForecaster(2, sequence_length=1)
        self.assertEqual(tuple(model(torch.ones(2, 1, 2)).shape), (2, 2))

    def test_invalid_configuration_and_input(self):
        with self.assertRaises(ValueError):
            TransformerForecaster(2, sequence_length=0)
        model = TransformerForecaster(2, sequence_length=5)
        with self.assertRaises(ValueError):
            model(torch.ones(2, 4, 2))


if __name__ == "__main__":
    unittest.main()
