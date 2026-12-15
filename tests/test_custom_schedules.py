import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.optim as optim

from simpletuner.helpers.training.custom_schedule import (
    enforce_zero_terminal_snr,
    get_polynomial_decay_schedule_with_warmup,
    patch_scheduler_betas,
    segmented_timestep_selection,
)


class TestPolynomialDecayWithWarmup(unittest.TestCase):
    def test_polynomial_decay_schedule_with_warmup(self):
        optimizer = optim.SGD([torch.randn(2, 2, requires_grad=True)], lr=0.1)
        scheduler = get_polynomial_decay_schedule_with_warmup(optimizer, num_warmup_steps=10, num_training_steps=100)

        # Test warmup
        ranges = [0, 0.01, 0.02, 0.03, 0.04, 0.05]
        first_lr = round(scheduler.get_last_lr()[0], 2)
        for step in range(len(ranges)):
            last_lr = round(scheduler.get_last_lr()[0], 2)
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(last_lr, ranges[-1], places=3)

        # Test decay
        for step in range(len(ranges), 100):
            optimizer.step()
            scheduler.step()
        # Implement your decay formula here to check
        expected_lr = 1e-7
        self.assertAlmostEqual(scheduler.get_last_lr()[0], expected_lr, places=4)

    def test_enforce_zero_terminal_snr(self):
        betas = torch.tensor([0.9, 0.8, 0.7])
        new_betas = enforce_zero_terminal_snr(betas)
        final_beta = new_betas[-1]
        self.assertEqual(final_beta, 1.0)

    def test_patch_scheduler_betas(self):
        # Create a dummy scheduler with betas attribute
        class DummyScheduler:
            def __init__(self):
                self.betas = torch.tensor([0.9, 0.8, 0.7])

        scheduler = DummyScheduler()
        # Check value before.
        final_beta = scheduler.betas[-1]
        self.assertEqual(final_beta, 0.7)

        patch_scheduler_betas(scheduler)

        final_beta = scheduler.betas[-1]
        self.assertEqual(final_beta, 1.0)

    def test_inverted_schedule(self):
        with patch(
            "simpletuner.helpers.training.state_tracker.StateTracker.get_args",
            return_value=MagicMock(
                refiner_training=True,
                refiner_training_invert_schedule=True,
                refiner_training_strength=0.35,
            ),
        ):
            weights = torch.ones(1000)  # Uniform weights
            selected_timesteps = segmented_timestep_selection(
                1000,
                10,
                weights,
                config=MagicMock(
                    refiner_training=True,
                    refiner_training_invert_schedule=True,
                    refiner_training_strength=0.35,
                ),
                use_refiner_range=False,
            )
            self.assertTrue(
                all(350 <= t <= 999 for t in selected_timesteps),
                f"Selected timesteps: {selected_timesteps}",
            )

    def test_normal_schedule(self):
        with patch(
            "simpletuner.helpers.training.state_tracker.StateTracker.get_args",
            return_value=MagicMock(
                refiner_training=True,
                refiner_training_invert_schedule=False,
                refiner_training_strength=0.35,
            ),
        ):
            weights = torch.ones(1000)  # Uniform weights
            selected_timesteps = segmented_timestep_selection(
                1000,
                10,
                weights,
                use_refiner_range=False,
                config=MagicMock(
                    refiner_training=True,
                    refiner_training_invert_schedule=False,
                    refiner_training_strength=0.35,
                ),
            )
            self.assertTrue(all(0 <= t < 350 for t in selected_timesteps))


class TestSegmentedTimestepSelection(unittest.TestCase):
    def _sample_probabilities(self, weights, batch_size, config):
        probabilities = []

        def capture(segment_weights, num_samples):
            self.assertEqual(num_samples, 1)
            values = segment_weights.double()
            probabilities.append(values / values.sum())
            return segment_weights.argmax().reshape(1)

        with patch("torch.multinomial", side_effect=capture):
            selected = segmented_timestep_selection(len(weights), batch_size, weights, config)
        self.assertEqual(len(probabilities), batch_size)
        self.assertEqual(selected.shape, (batch_size,))
        self.assertTrue(torch.all(selected >= 0))
        self.assertTrue(torch.all(selected < len(weights)))
        return probabilities

    def test_keeps_input_weights_unchanged(self):
        for dtype in (torch.float16, torch.float32, torch.float64):
            for batch_size in (1, 2, 3):
                with self.subTest(dtype=dtype, batch_size=batch_size):
                    weights = torch.arange(1, 9, dtype=dtype)
                    original = weights.clone()
                    self._sample_probabilities(weights, batch_size, SimpleNamespace(refiner_training=False))
                    torch.testing.assert_close(weights, original, rtol=0, atol=0)

    def test_preserves_each_segments_relative_weights(self):
        cases = (
            (False, False, 3, ((5, 6, 7), (3, 4, 5), (0, 1, 2, 3))),
            (True, False, 2, ((1, 2, 3), (0, 1))),
            (True, True, 2, ((5, 6, 7), (4, 5))),
            (False, False, 1, (tuple(range(8)),)),
        )
        for dtype in (torch.float16, torch.float32, torch.float64):
            for refiner, invert, batch_size, segments in cases:
                with self.subTest(dtype=dtype, refiner=refiner, invert=invert, batch_size=batch_size):
                    weights = torch.tensor([1, 2, 0, 4, 8, 2, 16, 32], dtype=dtype)
                    original = weights.clone().double()
                    config = SimpleNamespace(
                        refiner_training=refiner,
                        refiner_training_invert_schedule=invert,
                        refiner_training_strength=0.5,
                    )
                    probabilities = self._sample_probabilities(weights, batch_size, config)
                    for actual, indices in zip(probabilities, segments):
                        expected = original[list(indices)]
                        expected = expected / expected.sum()
                        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=0)

    def test_equivalent_weight_scales_have_the_same_probabilities(self):
        for dtype in (torch.float16, torch.float32, torch.float64):
            for values in ([1, 1, 1, 1], [1, 2, 4, 8]):
                with self.subTest(dtype=dtype, values=values):
                    config = SimpleNamespace(refiner_training=False)
                    weights = torch.tensor(values, dtype=dtype)
                    original_probabilities = self._sample_probabilities(weights.clone(), 2, config)
                    scaled_probabilities = self._sample_probabilities(weights / 8, 2, config)
                    for original, scaled in zip(original_probabilities, scaled_probabilities):
                        torch.testing.assert_close(original, scaled, rtol=1e-3, atol=0)


if __name__ == "__main__":
    unittest.main()
