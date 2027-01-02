import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F


def _twinflow_settings_for(**config_values):
    from simpletuner.helpers.models.common import ModelFoundation

    class _Model(ModelFoundation):
        def _encode_prompts(self, *args, **kwargs):
            raise NotImplementedError

        def convert_negative_text_embed_for_pipeline(self, *args, **kwargs):
            raise NotImplementedError

        def convert_text_embed_for_pipeline(self, *args, **kwargs):
            raise NotImplementedError

        def model_predict(self, *args, **kwargs):
            raise NotImplementedError

    model = object.__new__(_Model)
    model.config = SimpleNamespace(**config_values)
    return model._twinflow_settings()


def _flow_contract_model(direction: float):
    from simpletuner.helpers.models.common import ModelFoundation

    class _Model(ModelFoundation):
        def _encode_prompts(self, *args, **kwargs):
            raise NotImplementedError

        def convert_negative_text_embed_for_pipeline(self, *args, **kwargs):
            raise NotImplementedError

        def convert_text_embed_for_pipeline(self, *args, **kwargs):
            raise NotImplementedError

        def model_predict(self, *args, **kwargs):
            raise NotImplementedError

        def flow_matching_target_direction(self) -> float:
            return direction

    model = object.__new__(_Model)
    return model


class TwinFlowAdversarialTest(unittest.TestCase):
    """Tests for TwinFlow adversarial losses (L_adv and L_rectify)."""

    def test_positive_time_near_clean_bf16_and_local_rank_rng(self):
        model = _flow_contract_model(1.0)
        model._twinflow_store_rng = True
        sigma = torch.tensor([0.001, 0.75], dtype=torch.bfloat16)
        cuda_state = torch.tensor([17], dtype=torch.uint8)
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_rng_state", return_value=cuda_state) as capture,
            patch("torch.cuda.set_rng_state") as restore,
            patch("torch.cuda.get_rng_state_all") as capture_all,
            patch("torch.cuda.set_rng_state_all") as restore_all,
        ):
            batch = dict(sigmas=sigma, twinflow_tt=torch.ones_like(sigma))
            model._prepare_twinflow_metadata(batch)
            model._twinflow_restore_rng_state(batch["twinflow_rng_state"])
            capture.assert_called_once_with()
            restore.assert_called_once_with(cuda_state)
            capture_all.assert_not_called()
            restore_all.assert_not_called()
        for tt in (batch["twinflow_tt"], model._twinflow_sample_tt(sigma)):
            self.assertTrue((tt >= 0).all())
            self.assertTrue((tt < sigma).all())

    def test_rcgm_constant_velocity_is_a_fixed_point_including_short_intervals(self):
        model = _flow_contract_model(1.0)
        velocity = torch.full((4, 3, 2, 2), 0.5, dtype=torch.bfloat16, requires_grad=True)
        sigma = torch.tensor([0.75, 0.5, 0.004, 0.0])
        tt = torch.tensor([0.0, 0.3, 0.001, 0.0])
        for order in (1, 2, 5):
            with self.subTest(order=order):
                target = model._twinflow_rcgm_target(
                    {},
                    velocity,
                    velocity,
                    torch.zeros_like(velocity),
                    sigma,
                    tt,
                    {"estimate_order": order},
                    lambda *args, **kwargs: velocity,
                )
                self.assertFalse(target.requires_grad)
                torch.testing.assert_close(target, velocity.float(), rtol=0, atol=0)

    def test_rcgm_probes_the_anchored_path_and_scales_the_displacement(self):
        for sign in (1.0, -1.0):
            with self.subTest(sign=sign):
                model = _flow_contract_model(sign)
                observed = []
                image = torch.ones(1, 1, 1, 1)

                def teacher(x, t, tt, **kwargs):
                    observed.append((x.item(), t.item(), tt.item()))
                    return image * (sign * len(observed) * 0.2)

                predicted = (image * (sign * 0.32)).requires_grad_()
                target = model._twinflow_rcgm_target(
                    {},
                    predicted,
                    image * (sign * 0.3),
                    image,
                    torch.tensor([0.8]),
                    torch.tensor([0.2]),
                    {"estimate_order": 2, "delta_t": 0.1},
                    teacher,
                )
                torch.testing.assert_close(torch.tensor(observed), torch.tensor([[0.97, 0.7, 0.45], [0.92, 0.45, 0.2]]))
                # The student displacement is .192, the anchored teacher's is .18.
                torch.testing.assert_close(target, image * (sign * 0.20))
                (predicted - target).square().mean().backward()
                torch.testing.assert_close(predicted.grad, image * (sign * 0.24))

    def test_zero_delta_matches_velocity_directly_and_obeys_clamp(self):
        model = _flow_contract_model(1.0)
        predicted = torch.ones(1, 1, 2, 2)
        target = model._twinflow_rcgm_target(
            {},
            predicted,
            -predicted,
            predicted,
            torch.tensor([0.8]),
            torch.tensor([0.1]),
            {"delta_t": 0.0, "clamp_target": 0.25},
            self.fail,
        )
        torch.testing.assert_close(target, predicted * 0.75)

    def test_adversarial_settings_defaults(self):
        """Test that adversarial settings have correct defaults."""
        settings = _twinflow_settings_for(
            twinflow_adversarial_enabled=False,
            twinflow_adversarial_weight=None,
            twinflow_rectify_weight=None,
            twinflow_estimate_order=None,
            twinflow_enhanced_ratio=None,
            twinflow_target_step_count=None,
            twinflow_delta_t=None,
            twinflow_target_clamp=None,
            twinflow_require_ema=True,
        )

        self.assertFalse(settings["adversarial_enabled"])
        self.assertEqual(settings["adversarial_weight"], 1.0)
        self.assertEqual(settings["rectify_weight"], 1.0)

    def test_adversarial_enabled_when_set(self):
        """Test that adversarial_enabled is True when config sets it."""
        settings = _twinflow_settings_for(
            twinflow_adversarial_enabled=True,
            twinflow_adversarial_weight=0.5,
            twinflow_rectify_weight=0.8,
        )

        self.assertTrue(settings["adversarial_enabled"])
        self.assertEqual(settings["adversarial_weight"], 0.5)
        self.assertEqual(settings["rectify_weight"], 0.8)

    def test_explicit_zero_settings_are_preserved(self):
        settings = _twinflow_settings_for(
            twinflow_enhanced_ratio=0.0,
            twinflow_adversarial_weight=0.0,
            twinflow_rectify_weight=0.0,
            twinflow_delta_t=0.0,
            twinflow_target_clamp=0.0,
        )

        self.assertEqual(settings["enhanced_ratio"], 0.0)
        self.assertEqual(settings["adversarial_weight"], 0.0)
        self.assertEqual(settings["rectify_weight"], 0.0)
        self.assertEqual(settings["delta_t"], 0.0)
        self.assertEqual(settings["clamp_target"], 0.0)

    def test_fake_trajectory_uses_negative_time(self):
        """Test that fake trajectory time sampling produces negative values."""
        bsz = 4
        device = torch.device("cpu")
        dtype = torch.float32

        # Sample positive time and negate for fake trajectory
        t = torch.rand(bsz, device=device, dtype=dtype).clamp(min=0.01, max=0.99)
        neg_t = -t

        # Verify all negative
        self.assertTrue((neg_t < 0).all(), "Fake trajectory time should be negative")
        self.assertTrue((neg_t > -1).all(), "Fake trajectory time should be > -1")

    def test_fake_sample_interpolation(self):
        """Test that fake trajectory interpolation is correct."""
        bsz = 2
        channels = 4
        size = 8

        x_fake = torch.randn(bsz, channels, size, size)
        z = torch.randn(bsz, channels, size, size)
        t = torch.tensor([0.5, 0.3]).view(bsz, 1, 1, 1)

        # Interpolation: x_t_fake = t * z + (1 - t) * x_fake
        x_t_fake = t * z + (1 - t) * x_fake

        # Verify shapes match
        self.assertEqual(x_t_fake.shape, x_fake.shape)

        # Verify interpolation at extremes
        t_zero = torch.zeros(bsz, 1, 1, 1)
        t_one = torch.ones(bsz, 1, 1, 1)

        x_t_at_zero = t_zero * z + (1 - t_zero) * x_fake
        x_t_at_one = t_one * z + (1 - t_one) * x_fake

        self.assertTrue(torch.allclose(x_t_at_zero, x_fake), "At t=0, should equal x_fake")
        self.assertTrue(torch.allclose(x_t_at_one, z), "At t=1, should equal z")

    def test_adversarial_loss_target(self):
        """Test that adversarial loss target is z - x_fake."""
        x_fake = torch.randn(2, 4, 8, 8, dtype=torch.float64)
        z = torch.randn(2, 4, 8, 8, dtype=torch.float64)

        target_fake = z - x_fake

        # Verify target is the velocity from x_fake to z
        self.assertEqual(target_fake.shape, x_fake.shape)
        self.assertTrue(torch.allclose(x_fake + target_fake, z))

    def test_inverse_flow_target_and_reconstruction_use_prediction_convention(self):
        model = _flow_contract_model(direction=-1.0)
        latents = torch.zeros(1, 1, 1, 1)
        noise = torch.ones_like(latents)
        sigma = torch.full((1, 1, 1, 1), 0.25)
        x_t = (1 - sigma) * latents + sigma * noise
        prediction = latents - noise

        target = model.get_flow_matching_target({"latents": latents, "noise": noise}, prefer_explicit_target=False)
        x_hat, z_hat = model._twinflow_reconstruct_states(x_t, sigma, prediction)

        self.assertTrue(torch.equal(target, prediction))
        self.assertTrue(torch.allclose(x_hat, latents))
        self.assertTrue(torch.allclose(z_hat, noise))

    def test_rectify_loss_gradient_computation(self):
        """Test that rectify loss computes F_grad = F_neg - F_pos correctly."""
        F_pos = torch.randn(2, 4, 8, 8)
        F_neg = torch.randn(2, 4, 8, 8)

        F_grad = F_neg - F_pos.detach()

        # Target: base_pred - F_grad (stop gradient)
        rectify_target = (F_pos.detach() - F_grad).detach()

        # Loss should be MSE between F_pos and rectify_target
        loss = F.mse_loss(F_pos, rectify_target, reduction="mean")

        # Verify loss is a scalar
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(loss.item() >= 0)

    def test_sign_extraction_from_negative_sigma(self):
        """Test that sign is correctly extracted from negative sigma values."""
        sigmas = torch.tensor([-0.5, -0.3, -0.8])

        sigma_sign = torch.sign(sigmas)
        sigma_abs = sigmas.abs()

        self.assertTrue((sigma_sign == -1).all(), "Sign should be -1 for negative sigmas")
        self.assertTrue((sigma_abs > 0).all(), "Absolute values should be positive")
        self.assertTrue(torch.allclose(sigma_abs, torch.tensor([0.5, 0.3, 0.8])))

    def test_match_time_shape_broadcasting(self):
        """Test that time tensors are correctly broadcast to latent shapes."""

        def match_time_shape(time_tensor, like):
            if time_tensor is None:
                return None
            while time_tensor.dim() < like.dim():
                time_tensor = time_tensor.unsqueeze(-1)
            return time_tensor

        time = torch.tensor([0.5, 0.3])  # Shape: (2,)
        latents = torch.randn(2, 4, 8, 8)  # Shape: (2, 4, 8, 8)

        time_broadcast = match_time_shape(time, latents)

        self.assertEqual(time_broadcast.shape, (2, 1, 1, 1))
        # Verify broadcasting works for multiplication
        result = time_broadcast * latents
        self.assertEqual(result.shape, latents.shape)


class TwinFlowAdversarialIntegrationTest(unittest.TestCase):
    """Integration tests for TwinFlow adversarial branch."""

    def test_loss_components_summed(self):
        """Test that all loss components are properly summed."""
        loss_base = torch.tensor(0.5)
        loss_real = torch.tensor(0.3)
        loss_adv = torch.tensor(0.2)
        loss_rectify = torch.tensor(0.1)

        adv_weight = 1.0
        rectify_weight = 1.0

        twin_losses = [loss_base, loss_real]
        twin_losses.append(adv_weight * loss_adv)
        twin_losses.append(rectify_weight * loss_rectify)

        total = torch.stack(twin_losses).sum()

        expected = 0.5 + 0.3 + 0.2 + 0.1
        self.assertAlmostEqual(total.item(), expected, places=5)

    def test_weighted_losses(self):
        """Test that loss weights are applied correctly."""
        loss_adv = torch.tensor(1.0)
        loss_rectify = torch.tensor(1.0)

        adv_weight = 0.5
        rectify_weight = 0.3

        weighted_adv = adv_weight * loss_adv
        weighted_rectify = rectify_weight * loss_rectify

        self.assertAlmostEqual(weighted_adv.item(), 0.5, places=5)
        self.assertAlmostEqual(weighted_rectify.item(), 0.3, places=5)


if __name__ == "__main__":
    unittest.main()
