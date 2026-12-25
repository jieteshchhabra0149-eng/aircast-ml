"""Smoke checks for the GRU's causal features and supervised gradients."""

import unittest

import torch

from aircast.gru_model import GRUForecaster


class GRUForecasterTest(unittest.TestCase):
    def test_shape_finite_predictions_and_gradients(self):
        torch.manual_seed(123)
        model = GRUForecaster(n_features=30, sequence_length=48, n_targets=2)
        x = torch.randn(4, 48, 30)
        y = torch.randn(4, 2)
        predictions = model(x)
        self.assertEqual(predictions.shape, (4, 2))
        self.assertTrue(torch.isfinite(predictions).all().item())

        # The direct prediction head must have a differentiable route through
        # each learnable block.
        loss = torch.nn.functional.mse_loss(predictions, y)
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all().item(), name)

        self.assertLess(sum(p.numel() for p in model.parameters()), 100_000)
        model.eval()
        with torch.no_grad():
            self.assertEqual(model(x[:1]).shape, (1, 2))

    def test_causal_convolution_does_not_see_future_inputs(self):
        torch.manual_seed(123)
        model = GRUForecaster(5, 48).eval()
        a = torch.randn(2, 48, 5)
        b = a.clone()
        b[:, 24:, :] += 100.0
        with torch.no_grad():
            original = model._local_features(a)
            modified = model._local_features(b)
        torch.testing.assert_close(original[:, :24], modified[:, :24])

    def test_single_timestep(self):
        model = GRUForecaster(1, 1, 1).eval()
        with torch.no_grad():
            result = model(torch.tensor([[[0.0]]]))
        self.assertEqual(result.shape, (1, 1))
        self.assertTrue(torch.isfinite(result).all().item())

    def test_invalid_shapes(self):
        model = GRUForecaster(5, 48)
        for shape in ((5, 48), (2, 47, 5), (2, 48, 4)):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    model(torch.zeros(shape))


if __name__ == "__main__":
    unittest.main()
