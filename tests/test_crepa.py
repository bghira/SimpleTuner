import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from simpletuner.helpers.models.common import ImageModelFoundation, ModelFoundation, ModelTypes
from simpletuner.helpers.training.crepa import (
    CrepaFeatureSource,
    CrepaMode,
    CrepaRegularizer,
    CrepaScheduler,
    SpatialConvProjector,
    UrepaRegularizer,
    spatial_zscore,
)
from simpletuner.helpers.training.ema import EMAModel
from simpletuner.helpers.utils.hidden_state_buffer import UNetMidBlockCapture


class _DummyVAE(torch.nn.Module):
    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        # Parameter establishes the VAE's dtype/device.
        self.register_parameter("_dummy", torch.nn.Parameter(torch.zeros(1, dtype=dtype), requires_grad=False))
        self.config = SimpleNamespace(scaling_factor=1.0, shift_factor=None)

    def decode(self, latents):
        # Ensure inputs arrive in the same dtype as the VAE parameters.
        assert latents.dtype == self._dummy.dtype
        # Return a minimal video tensor: (B, C, T, H, W)
        sample = torch.ones(latents.shape[0], 3, latents.shape[2], 2, 2, device=latents.device, dtype=latents.dtype)
        return SimpleNamespace(sample=sample)


class _DummyEncoder(torch.nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.register_parameter("_w", torch.nn.Parameter(torch.ones(1, dtype=dtype), requires_grad=False))

    def forward(self, x):
        # Ensure incoming dtype matches encoder weights.
        assert x.dtype == self._w.dtype
        # Return patch tokens shaped like (BT, tokens, dim)
        bt = x.shape[0]
        tokens = torch.ones(bt, 2, 4, device=x.device, dtype=x.dtype)
        return {"x_norm_patchtokens": tokens}

    forward_features = forward


class _DummyQwenProcessor:
    image_token = "<image>"
    vision_start_token = "<vision_start>"
    vision_end_token = "<vision_end>"

    def __init__(self):
        self.calls = []

    def __call__(self, *, images, text, return_tensors):
        self.calls.append(
            {
                "image_count": len(images),
                "text": text,
                "return_tensors": return_tensors,
            }
        )
        return {
            "pixel_values": torch.ones(len(images), 4),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * len(images), dtype=torch.long),
        }


class _DummyQwenVLModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_parameter("_w", torch.nn.Parameter(torch.ones(1), requires_grad=False))
        self.feature_calls = []

    def get_image_features(self, *, pixel_values, image_grid_thw, return_dict):
        self.feature_calls.append(
            {
                "pixel_values_shape": pixel_values.shape,
                "pixel_values_dtype": pixel_values.dtype,
                "image_grid_thw": image_grid_thw.detach().cpu().clone(),
                "return_dict": return_dict,
            }
        )
        features = tuple(
            torch.full((2, 6), float(index + 1), device=pixel_values.device, dtype=pixel_values.dtype)
            for index in range(image_grid_thw.shape[0])
        )
        return SimpleNamespace(pooler_output=features)


class IrepaTests(unittest.TestCase):
    def test_transformer_irepa_requires_crepa(self):
        foundation = SimpleNamespace(
            config=SimpleNamespace(irepa_enabled=True, crepa_enabled=False),
            MODEL_TYPE=ModelTypes.TRANSFORMER,
        )

        with self.assertRaisesRegex(ValueError, "requires crepa_enabled"):
            ImageModelFoundation._init_crepa_regularizer(foundation)

    def test_unet_irepa_requires_urepa(self):
        foundation = SimpleNamespace(
            config=SimpleNamespace(irepa_enabled=True, urepa_enabled=False),
            MODEL_TYPE=ModelTypes.UNET,
        )

        with self.assertRaisesRegex(ValueError, "requires urepa_enabled"):
            ImageModelFoundation._init_urepa_regularizer(foundation)

    def test_irepa_rejects_lycoris(self):
        foundation = SimpleNamespace(
            config=SimpleNamespace(irepa_enabled=True, model_type="lora", lora_type="lycoris"),
        )

        with self.assertRaisesRegex(ValueError, "LyCORIS is not supported"):
            ImageModelFoundation._validate_irepa_adapter_support(foundation)

    def test_peft_saves_alignment_projectors(self):
        model = torch.nn.Module()
        model.crepa_projector = SpatialConvProjector(4, 8)
        foundation = SimpleNamespace(get_trained_component=lambda unwrap_model=False: model)

        self.assertEqual(ModelFoundation.get_lora_save_layers(foundation), ["crepa_projector"])

    def test_peft_refreshes_and_trains_wrapped_alignment_projector(self):
        from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model

        model = torch.nn.Module()
        model.linear = torch.nn.Linear(4, 4)
        original = SpatialConvProjector(4, 8)
        model.crepa_projector = original
        foundation = SimpleNamespace(
            crepa_regularizer=SimpleNamespace(projector=original),
            urepa_regularizer=None,
            get_trained_component=lambda unwrap_model=False: model,
        )
        inject_adapter_in_model(
            LoraConfig(r=2, target_modules=["linear"], modules_to_save=["crepa_projector"]),
            model,
        )

        ModelFoundation.refresh_representation_alignment_projectors(foundation)
        hidden = torch.randn(1, 1, 4, 4)
        foundation.crepa_regularizer.projector(hidden, spatial_shape=(2, 2)).sum().backward()
        projector_grads = [parameter.grad for parameter in model.crepa_projector.parameters() if parameter.requires_grad]
        saved_keys = get_peft_model_state_dict(model)

        self.assertIs(foundation.crepa_regularizer.projector, model.crepa_projector)
        self.assertTrue(projector_grads)
        self.assertTrue(all(gradient is not None for gradient in projector_grads))
        self.assertTrue(any("crepa_projector" in key for key in saved_keys))

    def test_irepa_reinitializes_projector_after_quantization(self):
        config = SimpleNamespace(
            crepa_enabled=True,
            crepa_block_index=1,
            crepa_feature_source="backbone",
            irepa_enabled=True,
            irepa_projector_kernel_size=3,
        )
        regularizer = CrepaRegularizer(
            config,
            SimpleNamespace(device=torch.device("cpu")),
            hidden_size=4,
        )
        model = torch.nn.Module()
        regularizer.attach_to_model(model)
        original = model.crepa_projector

        regularizer.reinitialize_projector(model)

        self.assertIs(model.crepa_projector, regularizer.projector)
        self.assertIsNot(model.crepa_projector, original)
        self.assertEqual(next(model.crepa_projector.parameters()).dtype, torch.float32)

    def test_spatial_conv_projector_rejects_invalid_kernel(self):
        with self.assertRaisesRegex(ValueError, "positive odd integer"):
            SpatialConvProjector(8, 8, kernel_size=0)

        with self.assertRaisesRegex(ValueError, "positive odd integer"):
            SpatialConvProjector(8, 8, kernel_size=2)

    def test_spatial_zscore_normalizes_each_frame(self):
        features = torch.tensor(
            [
                [
                    [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]],
                    [[10.0, 1.0], [20.0, 2.0], [30.0, 3.0], [40.0, 4.0]],
                ]
            ]
        )

        normalized = spatial_zscore(features, alpha=1.0)

        torch.testing.assert_close(normalized.mean(dim=2), torch.zeros(1, 2, 2), atol=1e-6, rtol=0)
        torch.testing.assert_close(normalized.std(dim=2), torch.ones(1, 2, 2), atol=1e-6, rtol=0)

    def test_spatial_conv_projector_preserves_rectangular_frame_layout(self):
        projector = SpatialConvProjector(1, 1, kernel_size=3)
        projector.projection.weight.data.fill_(1.0)
        projector.projection.bias.data.zero_()
        hidden = torch.cat(
            [
                torch.ones(1, 1, 6, 1),
                torch.full((1, 1, 6, 1), 10.0),
            ],
            dim=1,
        )

        projected = projector(hidden, spatial_shape=(2, 3))

        self.assertEqual(projected.shape, (1, 2, 6, 1))
        torch.testing.assert_close(projected[0, 0, :, 0], torch.tensor([4.0, 6.0, 4.0, 4.0, 6.0, 4.0]))
        torch.testing.assert_close(projected[0, 1, :, 0], torch.tensor([40.0, 60.0, 40.0, 40.0, 60.0, 40.0]))

    def test_irepa_sigma_scaling_controls_gradients_in_mixed_image_batch(self):
        config = SimpleNamespace(
            crepa_enabled=True,
            irepa_enabled=True,
            crepa_block_index=0,
            crepa_feature_source="backbone",
            crepa_sigma_scaling=True,
            crepa_sigma_floor=0.0,
        )
        reg = CrepaRegularizer(
            config,
            SimpleNamespace(device=torch.device("cpu")),
            hidden_size=4,
            model_foundation=SimpleNamespace(crepa_mode=CrepaMode.IMAGE),
        )
        reg.attach_to_model(torch.nn.Module())
        hidden = torch.randn(1, 4, 4).repeat(3, 1, 1).requires_grad_()
        teacher = torch.randn(1, 1, 4, 4).repeat(3, 1, 1, 1)
        latents = torch.empty(3, 3, 16, 16)
        loss, _ = reg.compute_loss(hidden, latents, frame_features=teacher, sigmas=torch.tensor([0.6, 0.7, 0.8]))
        loss.backward()
        self.assertEqual(hidden.grad[0].count_nonzero().item(), 0)
        self.assertGreater(hidden.grad[2].abs().max().item(), 0)
        torch.testing.assert_close(hidden.grad[1], hidden.grad[2] * 0.5)
        reg.projector.zero_grad()
        zero, logs = reg.compute_loss(hidden, latents, frame_features=teacher, sigmas=torch.zeros(3))
        zero.backward()
        self.assertEqual(zero.item(), 0)
        self.assertFalse(logs["crepa_cutoff"])
        self.assertTrue(all(p.grad is not None and not p.grad.count_nonzero() for p in reg.projector.parameters()))

    def test_irepa_uses_framewise_video_geometry(self):
        config = SimpleNamespace(
            irepa_enabled=True,
            irepa_spatial_norm_alpha=0.6,
            irepa_projector_kernel_size=3,
            crepa_enabled=True,
            crepa_block_index=0,
            crepa_feature_source="backbone",
            crepa_adjacent_distance=1,
            crepa_adjacent_tau=1.0,
            crepa_lambda=0.5,
        )
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=4)
        model = torch.nn.Module()

        reg.attach_to_model(model)
        hidden = torch.randn(1, 12, 4)
        latents = torch.randn(1, 4, 2, 2, 3)
        projected = reg._project_hidden_states(hidden, latents=latents)

        self.assertTrue(reg.enabled)
        self.assertIsInstance(model.crepa_projector, SpatialConvProjector)
        self.assertEqual(projected.shape, (1, 2, 6, 4))

    def test_irepa_resamples_equal_token_counts_with_different_layouts(self):
        config = SimpleNamespace(
            irepa_enabled=True,
            crepa_enabled=True,
            crepa_block_index=0,
            crepa_feature_source="backbone",
            crepa_adjacent_distance=1,
            crepa_adjacent_tau=1.0,
            crepa_lambda=0.5,
        )
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=1)
        projected = torch.zeros(1, 1, 16, 1)
        teacher = torch.arange(16, dtype=torch.float32).reshape(1, 1, 16, 1)

        _, aligned_teacher = reg._maybe_align_tokens(
            projected,
            teacher,
            projected_spatial_shape=(2, 8),
            feature_spatial_shape=(4, 4),
        )

        self.assertFalse(torch.equal(aligned_teacher, teacher))

    def test_irepa_uses_conv_projector_for_urepa(self):
        config = SimpleNamespace(
            irepa_enabled=True,
            irepa_spatial_norm_alpha=0.6,
            irepa_projector_kernel_size=3,
            urepa_enabled=True,
            urepa_lambda=0.5,
            urepa_manifold_weight=3.0,
        )
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = UrepaRegularizer(config, accelerator, hidden_size=4)
        reg.encoder_dim = 8
        reg._load_encoder = lambda: None
        model = torch.nn.Module()

        reg.attach_to_model(model)
        projected = reg._project_hidden_states(torch.randn(1, 4, 2, 3))

        self.assertTrue(reg.enabled)
        self.assertIsInstance(model.urepa_projector, SpatialConvProjector)
        self.assertEqual(projected.shape, (1, 6, 8))

    def test_legacy_crepa_projector_is_unchanged(self):
        config = SimpleNamespace(
            irepa_enabled=False,
            crepa_enabled=True,
            crepa_block_index=0,
            crepa_feature_source="backbone",
            crepa_adjacent_distance=1,
            crepa_adjacent_tau=1.0,
            crepa_lambda=0.5,
        )
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=4)
        model = torch.nn.Module()

        reg.attach_to_model(model)

        self.assertIsInstance(model.crepa_projector, torch.nn.Sequential)
        self.assertIsInstance(model.crepa_projector[0], torch.nn.LayerNorm)
        self.assertIsInstance(model.crepa_projector[1], torch.nn.Linear)


class CrepaDecodeTests(unittest.TestCase):
    def test_decode_preserves_vae_dtype(self):
        config = SimpleNamespace(
            crepa_enabled=True,
            crepa_block_index=0,
            crepa_adjacent_distance=1,
            crepa_adjacent_tau=1.0,
            crepa_lambda=0.5,
            crepa_model=None,
            crepa_encoder_image_size=8,
            crepa_normalize_by_frames=True,
            crepa_spatial_align=True,
            crepa_cumulative_neighbors=False,
        )
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=8)

        vae = _DummyVAE(dtype=torch.bfloat16)
        latents = torch.randn(1, 4, 2, 2, 2, dtype=torch.float32)

        decoded = reg._decode_latents_legacy(latents, vae)
        self.assertEqual(decoded.dtype, vae._dummy.dtype)
        self.assertEqual(decoded.shape, (1, 2, 3, 2, 2))

    def test_encoder_inputs_cast_to_encoder_dtype(self):
        config = SimpleNamespace(
            crepa_enabled=True,
            crepa_block_index=0,
            crepa_adjacent_distance=1,
            crepa_adjacent_tau=1.0,
            crepa_lambda=0.5,
            crepa_model=None,
            crepa_encoder_image_size=8,
            crepa_normalize_by_frames=True,
            crepa_spatial_align=True,
            crepa_cumulative_neighbors=False,
        )
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=8)
        reg.encoder = _DummyEncoder(dtype=torch.float32)
        reg.encoder_dim = 4
        reg.projector = torch.nn.Identity()

        video = torch.randn(1, 2, 3, 4, 4, dtype=torch.bfloat16)
        tokens = reg._encode_frames(video)
        self.assertEqual(tokens.dtype, torch.float32)
        self.assertEqual(tokens.shape, (1, 2, 2, 4))

    def test_hidden_projection_casts_to_projector_dtype(self):
        config = SimpleNamespace(
            crepa_enabled=True,
            crepa_block_index=0,
            crepa_adjacent_distance=1,
            crepa_adjacent_tau=1.0,
            crepa_lambda=0.5,
            crepa_model=None,
            crepa_encoder_image_size=8,
            crepa_normalize_by_frames=True,
            crepa_spatial_align=True,
            crepa_cumulative_neighbors=False,
        )
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=4)
        reg.encoder = _DummyEncoder(dtype=torch.float32)
        reg.encoder_dim = 4
        reg.projector = torch.nn.Sequential(torch.nn.LayerNorm(4), torch.nn.Linear(4, 4))
        reg.projector = reg.projector.to(dtype=torch.float32)

        hidden = torch.randn(1, 2, 3, 4, dtype=torch.bfloat16)
        projected = reg._project_hidden_states(hidden)
        self.assertEqual(projected.dtype, torch.float32)
        self.assertEqual(projected.shape, (1, 2, 3, 4))


class CrepaQwenVLEncoderTests(unittest.TestCase):
    def _make_config(self, **kwargs):
        defaults = {
            "crepa_enabled": True,
            "crepa_block_index": 0,
            "crepa_adjacent_distance": 1,
            "crepa_adjacent_tau": 1.0,
            "crepa_lambda": 0.5,
            "crepa_model": "qwen3-vl-4b",
            "crepa_encoder_image_size": 8,
            "crepa_encoder_frames_batch_size": -1,
            "crepa_normalize_by_frames": True,
            "crepa_spatial_align": True,
            "crepa_cumulative_neighbors": False,
            "weight_dtype": torch.bfloat16,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def test_qwen3_alias_resolves_to_huggingface_model(self):
        config = self._make_config(crepa_model="qwen3-vl-4b")
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=8)

        self.assertEqual(reg.encoder_name, "Qwen/Qwen3-VL-4B-Instruct")

    def test_qwen_vl_encoder_uses_fp32_on_cpu(self):
        config = self._make_config(weight_dtype=torch.bfloat16)
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=8)

        self.assertEqual(reg._encoder_dtype(), torch.float32)

    def test_qwen_vl_encoder_processes_frames_through_transformers(self):
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=8)
        processor = _DummyQwenProcessor()
        model = _DummyQwenVLModel()

        with (
            patch("transformers.AutoProcessor.from_pretrained", return_value=processor) as processor_from_pretrained,
            patch("transformers.Qwen3VLModel.from_pretrained", return_value=model) as model_from_pretrained,
        ):
            reg._load_encoder()
            video = torch.rand(1, 2, 3, 4, 4)
            tokens = reg._encode_frames(video)

        processor_from_pretrained.assert_called_once_with("Qwen/Qwen3-VL-4B-Instruct")
        model_from_pretrained.assert_called_once_with("Qwen/Qwen3-VL-4B-Instruct", torch_dtype=torch.float32)
        self.assertEqual(tokens.shape, (1, 2, 2, 6))
        self.assertEqual(processor.calls[-1]["image_count"], 2)
        self.assertEqual(
            processor.calls[-1]["text"],
            ["<vision_start><image><vision_end>", "<vision_start><image><vision_end>"],
        )
        self.assertEqual(model.feature_calls[-1]["pixel_values_shape"], torch.Size([2, 4]))
        self.assertEqual(model.feature_calls[-1]["pixel_values_dtype"], torch.float32)


class CrepaSchedulerTests(unittest.TestCase):
    def _make_config(self, **kwargs):
        defaults = {
            "crepa_scheduler": "constant",
            "crepa_lambda": 0.5,
            "crepa_warmup_steps": 0,
            "crepa_decay_steps": 0,
            "crepa_lambda_end": 0.0,
            "crepa_cutoff_step": 0,
            "crepa_similarity_threshold": None,
            "crepa_similarity_ema_decay": 0.99,
            "crepa_threshold_mode": "permanent",
            "crepa_power": 1.0,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def test_constant_scheduler_returns_base_weight(self):
        config = self._make_config(crepa_scheduler="constant", crepa_lambda=0.5)
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        self.assertAlmostEqual(scheduler.get_weight(0), 0.5)
        self.assertAlmostEqual(scheduler.get_weight(500), 0.5)
        self.assertAlmostEqual(scheduler.get_weight(1000), 0.5)

    def test_warmup_ramps_from_zero(self):
        config = self._make_config(
            crepa_scheduler="constant",
            crepa_lambda=1.0,
            crepa_warmup_steps=100,
        )
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        self.assertAlmostEqual(scheduler.get_weight(0), 0.0)
        self.assertAlmostEqual(scheduler.get_weight(50), 0.5)
        self.assertAlmostEqual(scheduler.get_weight(100), 1.0)
        self.assertAlmostEqual(scheduler.get_weight(200), 1.0)

    def test_linear_decay(self):
        config = self._make_config(
            crepa_scheduler="linear",
            crepa_lambda=1.0,
            crepa_lambda_end=0.0,
            crepa_warmup_steps=0,
            crepa_decay_steps=100,
        )
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        self.assertAlmostEqual(scheduler.get_weight(0), 1.0)
        self.assertAlmostEqual(scheduler.get_weight(50), 0.5)
        self.assertAlmostEqual(scheduler.get_weight(100), 0.0)

    def test_cosine_decay(self):
        config = self._make_config(
            crepa_scheduler="cosine",
            crepa_lambda=1.0,
            crepa_lambda_end=0.0,
            crepa_warmup_steps=0,
            crepa_decay_steps=100,
        )
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        self.assertAlmostEqual(scheduler.get_weight(0), 1.0)
        expected_midpoint = 0.5  # Cosine decay at 50% should give 0.5
        self.assertAlmostEqual(scheduler.get_weight(50), expected_midpoint, places=2)
        self.assertAlmostEqual(scheduler.get_weight(100), 0.0, places=5)

    def test_polynomial_decay_with_power(self):
        config = self._make_config(
            crepa_scheduler="polynomial",
            crepa_lambda=1.0,
            crepa_lambda_end=0.0,
            crepa_warmup_steps=0,
            crepa_decay_steps=100,
            crepa_power=2.0,
        )
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        self.assertAlmostEqual(scheduler.get_weight(0), 1.0)
        # At 50%: (1 - 0.5)^2 = 0.25
        expected = (1.0 - 0.0) * ((1 - 0.5) ** 2.0) + 0.0
        self.assertAlmostEqual(scheduler.get_weight(50), expected, places=5)
        self.assertAlmostEqual(scheduler.get_weight(100), 0.0, places=5)

    def test_step_cutoff(self):
        config = self._make_config(
            crepa_scheduler="constant",
            crepa_lambda=1.0,
            crepa_cutoff_step=50,
        )
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        self.assertAlmostEqual(scheduler.get_weight(0), 1.0)
        self.assertAlmostEqual(scheduler.get_weight(49), 1.0)
        self.assertAlmostEqual(scheduler.get_weight(50), 0.0)
        self.assertAlmostEqual(scheduler.get_weight(100), 0.0)

    def test_similarity_threshold_permanent_cutoff(self):
        config = self._make_config(
            crepa_scheduler="constant",
            crepa_lambda=1.0,
            crepa_similarity_threshold=0.9,
            crepa_similarity_ema_decay=0.0,  # No smoothing for predictable tests
            crepa_threshold_mode="permanent",
        )
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        # Below threshold - should return weight
        self.assertAlmostEqual(scheduler.get_weight(0, similarity=0.5), 1.0)
        self.assertAlmostEqual(scheduler.get_weight(1, similarity=0.8), 1.0)

        # At threshold - should trigger cutoff
        self.assertAlmostEqual(scheduler.get_weight(2, similarity=0.95), 0.0)

        # Permanent: even if similarity drops, stays cut off
        self.assertAlmostEqual(scheduler.get_weight(3, similarity=0.5), 0.0)
        self.assertTrue(scheduler.is_cutoff())

    def test_similarity_threshold_recoverable_cutoff(self):
        config = self._make_config(
            crepa_scheduler="constant",
            crepa_lambda=1.0,
            crepa_similarity_threshold=0.9,
            crepa_similarity_ema_decay=0.0,  # No smoothing for predictable tests
            crepa_threshold_mode="recoverable",
        )
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        # Below threshold
        self.assertAlmostEqual(scheduler.get_weight(0, similarity=0.5), 1.0)

        # At threshold - should return 0
        self.assertAlmostEqual(scheduler.get_weight(1, similarity=0.95), 0.0)

        # Recoverable: if similarity drops, CREPA re-enables
        self.assertAlmostEqual(scheduler.get_weight(2, similarity=0.5), 1.0)

    def test_similarity_ema_tracking(self):
        config = self._make_config(
            crepa_scheduler="constant",
            crepa_lambda=1.0,
            crepa_similarity_threshold=0.95,
            crepa_similarity_ema_decay=0.5,  # Fast decay for testing
            crepa_threshold_mode="permanent",
        )
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        # First call initializes EMA
        scheduler.get_weight(0, similarity=0.5)
        self.assertAlmostEqual(scheduler.get_similarity_ema(), 0.5)

        # Second call updates EMA: 0.5 * 0.5 + 0.5 * 0.9 = 0.7
        scheduler.get_weight(1, similarity=0.9)
        self.assertAlmostEqual(scheduler.get_similarity_ema(), 0.7)

    def test_warmup_then_decay(self):
        config = self._make_config(
            crepa_scheduler="linear",
            crepa_lambda=1.0,
            crepa_lambda_end=0.0,
            crepa_warmup_steps=100,
            crepa_decay_steps=200,
        )
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        # Warmup phase
        self.assertAlmostEqual(scheduler.get_weight(0), 0.0)
        self.assertAlmostEqual(scheduler.get_weight(50), 0.5)
        self.assertAlmostEqual(scheduler.get_weight(100), 1.0)

        # Decay phase: starts at step 100, ends at step 200
        # At step 150: (150-100)/(200-100) = 0.5 progress
        self.assertAlmostEqual(scheduler.get_weight(150), 0.5)
        self.assertAlmostEqual(scheduler.get_weight(200), 0.0)

    def test_combined_warmup_decay_cutoff(self):
        config = self._make_config(
            crepa_scheduler="linear",
            crepa_lambda=1.0,
            crepa_lambda_end=0.2,
            crepa_warmup_steps=50,
            crepa_decay_steps=150,
            crepa_cutoff_step=100,
        )
        scheduler = CrepaScheduler(config, max_train_steps=1000)

        # Warmup
        self.assertAlmostEqual(scheduler.get_weight(25), 0.5)

        # After warmup, before cutoff
        weight_at_75 = scheduler.get_weight(75)
        self.assertGreater(weight_at_75, 0.2)
        self.assertLess(weight_at_75, 1.0)

        # After cutoff
        self.assertAlmostEqual(scheduler.get_weight(100), 0.0)

    def test_decay_steps_zero_uses_max_train_steps(self):
        config = self._make_config(
            crepa_scheduler="linear",
            crepa_lambda=1.0,
            crepa_lambda_end=0.0,
            crepa_warmup_steps=0,
            crepa_decay_steps=0,  # Should use max_train_steps
        )
        scheduler = CrepaScheduler(config, max_train_steps=100)

        self.assertAlmostEqual(scheduler.get_weight(0), 1.0)
        self.assertAlmostEqual(scheduler.get_weight(50), 0.5)
        self.assertAlmostEqual(scheduler.get_weight(100), 0.0)


class CrepaModeTests(unittest.TestCase):
    """Tests for CrepaMode-based shape interpretation."""

    def _make_config(self, **kwargs):
        defaults = {
            "crepa_enabled": True,
            "crepa_block_index": 0,
            "crepa_adjacent_distance": 1,
            "crepa_adjacent_tau": 1.0,
            "crepa_lambda": 0.5,
            "crepa_model": None,
            "crepa_encoder_image_size": 8,
            "crepa_normalize_by_frames": True,
            "crepa_spatial_align": True,
            "crepa_cumulative_neighbors": False,
            "crepa_use_backbone_features": False,
            "crepa_use_tae": False,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def test_default_mode_is_video_for_backward_compat(self):
        """Without model_foundation, mode should default to VIDEO."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=8, model_foundation=None)

        self.assertEqual(reg.mode, CrepaMode.VIDEO)

    def test_mode_from_model_foundation_image(self):
        """Model foundation with crepa_mode=IMAGE should set IMAGE mode."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        model_foundation = SimpleNamespace(crepa_mode=CrepaMode.IMAGE)
        reg = CrepaRegularizer(config, accelerator, hidden_size=8, model_foundation=model_foundation)

        self.assertEqual(reg.mode, CrepaMode.IMAGE)

    def test_mode_from_model_foundation_video(self):
        """Model foundation with crepa_mode=VIDEO should set VIDEO mode."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        model_foundation = SimpleNamespace(crepa_mode=CrepaMode.VIDEO)
        reg = CrepaRegularizer(config, accelerator, hidden_size=8, model_foundation=model_foundation)

        self.assertEqual(reg.mode, CrepaMode.VIDEO)

    def _make_projector(self, hidden_size=4):
        """Create a minimal projector with parameters for dtype detection."""
        return torch.nn.Sequential(torch.nn.LayerNorm(hidden_size), torch.nn.Linear(hidden_size, hidden_size))

    def test_video_mode_hidden_state_reshape_3d(self):
        """VIDEO mode: (B, T, D) -> (B, T, 1, D)."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        model_foundation = SimpleNamespace(crepa_mode=CrepaMode.VIDEO)
        reg = CrepaRegularizer(config, accelerator, hidden_size=4, model_foundation=model_foundation)
        reg.projector = self._make_projector(4)

        hidden = torch.randn(2, 5, 4)  # (B=2, T=5, D=4)
        projected = reg._project_hidden_states(hidden)

        # Should become (B=2, T=5, P=1, D=4)
        self.assertEqual(projected.shape, (2, 5, 1, 4))

    def test_image_mode_hidden_state_reshape_3d(self):
        """IMAGE mode: (B, S, D) -> (B, 1, S, D)."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        model_foundation = SimpleNamespace(crepa_mode=CrepaMode.IMAGE)
        reg = CrepaRegularizer(config, accelerator, hidden_size=4, model_foundation=model_foundation)
        reg.projector = self._make_projector(4)

        hidden = torch.randn(2, 64, 4)  # (B=2, S=64 spatial tokens, D=4)
        projected = reg._project_hidden_states(hidden)

        # Should become (B=2, T=1, P=64, D=4)
        self.assertEqual(projected.shape, (2, 1, 64, 4))

    def test_projector_uses_active_peft_copy_dtype(self):
        from peft.utils.other import ModulesToSaveWrapper

        reg = CrepaRegularizer(self._make_config(), SimpleNamespace(device=torch.device("cpu")), hidden_size=4)
        reg.projector = ModulesToSaveWrapper(self._make_projector(), "default")
        reg.projector.modules_to_save["default"].to(torch.bfloat16)
        hidden = torch.randn(1, 2, 4)
        self.assertEqual(reg._project_hidden_states(hidden).dtype, torch.bfloat16)
        reg.projector.enable_adapters(False)
        self.assertEqual(reg._project_hidden_states(hidden).dtype, torch.float32)

    def test_4d_input_unchanged_regardless_of_mode(self):
        """4D inputs should pass through unchanged in both modes."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))

        for mode in [CrepaMode.IMAGE, CrepaMode.VIDEO]:
            model_foundation = SimpleNamespace(crepa_mode=mode)
            reg = CrepaRegularizer(config, accelerator, hidden_size=4, model_foundation=model_foundation)
            reg.projector = self._make_projector(4)

            hidden = torch.randn(2, 5, 16, 4)  # Already (B, T, P, D)
            projected = reg._project_hidden_states(hidden)

            self.assertEqual(projected.shape, (2, 5, 16, 4))


class CrepaFeatureSourceTests(unittest.TestCase):
    def _make_config(self, **kwargs):
        defaults = {
            "crepa_enabled": True,
            "crepa_block_index": 0,
            "crepa_adjacent_distance": 1,
            "crepa_adjacent_tau": 1.0,
            "crepa_lambda": 0.5,
            "crepa_model": None,
            "crepa_encoder_image_size": 8,
            "crepa_normalize_by_frames": True,
            "crepa_spatial_align": True,
            "crepa_cumulative_neighbors": False,
            "crepa_use_backbone_features": False,
            "crepa_use_tae": False,
            "crepa_feature_source": None,
            "crepa_self_flow": False,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def test_default_source_is_encoder(self):
        source = CrepaFeatureSource.from_config(self._make_config())
        self.assertEqual(source, CrepaFeatureSource.ENCODER)

    def test_legacy_backbone_flag_maps_to_backbone(self):
        source = CrepaFeatureSource.from_config(self._make_config(crepa_use_backbone_features=True))
        self.assertEqual(source, CrepaFeatureSource.BACKBONE)

    def test_self_flow_alias_maps_to_self_flow(self):
        source = CrepaFeatureSource.from_config(self._make_config(crepa_self_flow=True))
        self.assertEqual(source, CrepaFeatureSource.SELF_FLOW)

    def test_explicit_source_conflicts_with_legacy_backbone_flag(self):
        with self.assertRaises(ValueError):
            CrepaFeatureSource.from_config(
                self._make_config(
                    crepa_feature_source="encoder",
                    crepa_use_backbone_features=True,
                )
            )

    def test_backbone_and_self_flow_flags_conflict(self):
        with self.assertRaises(ValueError):
            CrepaFeatureSource.from_config(
                self._make_config(
                    crepa_use_backbone_features=True,
                    crepa_self_flow=True,
                )
            )


class _IdentityProjector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._dtype_anchor = torch.nn.Parameter(torch.ones(1))

    def forward(self, hidden_states):
        return hidden_states


class CrepaNeighbourSumTests(unittest.TestCase):
    def _make_config(self, **kwargs):
        defaults = {
            "crepa_enabled": True,
            "crepa_block_index": 0,
            "crepa_adjacent_distance": 1,
            "crepa_adjacent_tau": 1.0,
            "crepa_lambda": 0.5,
            "crepa_model": None,
            "crepa_encoder_image_size": 8,
            "crepa_normalize_by_frames": True,
            "crepa_spatial_align": True,
            "crepa_cumulative_neighbors": False,
            "crepa_use_backbone_features": True,
            "crepa_use_tae": False,
            "crepa_normalize_neighbour_sum": False,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def _make_regularizer(self, **kwargs):
        config = self._make_config(**kwargs)
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=3)
        reg.projector = _IdentityProjector()
        return reg

    def test_sigma_ramp_weights_samples_before_reduction(self):
        reg = self._make_regularizer(crepa_sigma_scaling=True, crepa_warmup_steps=10)
        features = torch.eye(3).view(3, 1, 1, 3)
        teacher = features.clone()
        teacher[1].neg_()
        sigma = torch.tensor([0.1, 0.7, 0.9]).view(3, 1, 1, 1, 1)
        loss, logs = reg.compute_loss(features, None, frame_features=teacher, sigmas=sigma, step=5)
        self.assertAlmostEqual(loss.item(), -0.25 * (0.1 - 0.55 + 1.0) / 3)
        self.assertAlmostEqual(logs["crepa_weight"], 0.25 * 0.55)
        self.assertAlmostEqual(logs["crepa_alignment_score"], 1.0 / 3)
        self.assertFalse(logs["crepa_cutoff"])

    def test_sigma_bounds_and_patchwise_weights(self):
        reg = self._make_regularizer(
            crepa_sigma_scaling=True, crepa_sigma_min=0.25, crepa_sigma_max=0.75, crepa_sigma_floor=0.0
        )
        sigma = torch.tensor([[0.25, 0.5], [0.75, 1.0], [0.0, 0.0]], dtype=torch.bfloat16)
        torch.testing.assert_close(reg._sigma_factors(sigma, 3), torch.tensor([0.25, 1.0, 0.0]))
        for bad in (None, torch.tensor(0.4), torch.ones(2), torch.empty(3, 0)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "crepa_sigma_scaling"):
                reg._sigma_factors(bad, 3)

    def test_sigma_scaling_requires_valid_ramp(self):
        for options in [
            dict(crepa_sigma_min=0.8),
            dict(crepa_sigma_min=-0.01),
            dict(crepa_sigma_max=1.01),
            dict(crepa_sigma_max=0.3),
            dict(crepa_sigma_floor=-1),
            dict(crepa_sigma_floor=1.1),
        ]:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "crepa_sigma_"):
                self._make_regularizer(crepa_sigma_scaling=True, **options)

    def test_sigma_scaling_disabled_and_scheduler_cutoff(self):
        features = torch.eye(3).view(3, 1, 1, 3)
        reg = self._make_regularizer()
        first, _ = reg.compute_loss(features, None, frame_features=features)
        second, _ = reg.compute_loss(features, None, frame_features=features, sigmas=torch.zeros(3))
        self.assertEqual(first.item(), second.item())
        reg = self._make_regularizer(crepa_sigma_scaling=True, crepa_cutoff_step=5)
        loss, logs = reg.compute_loss(features, None, frame_features=features, sigmas=torch.ones(3), step=5)
        self.assertIsNone(loss)
        self.assertTrue(logs["crepa_cutoff"])

    def test_paper_neighbour_sum_can_exceed_one(self):
        reg = self._make_regularizer(crepa_normalize_neighbour_sum=False)
        feature = torch.tensor([1.0, 0.0, 0.0]).view(1, 1, 1, 3).expand(1, 4, 1, 3).clone()

        loss, logs = reg.compute_loss(
            hidden_states=feature.clone(),
            latents=None,
            frame_features=feature.clone(),
            step=0,
        )

        expected_score = 1.0 + 1.5 * math.exp(-1.0)
        self.assertAlmostEqual(logs["crepa_alignment_score"], expected_score, places=6)
        self.assertAlmostEqual(logs["crepa_similarity_self"], 1.0, places=6)
        self.assertAlmostEqual(loss.item(), -0.5 * expected_score, places=6)

    def test_normalized_neighbour_sum_keeps_alignment_score_bounded(self):
        reg = self._make_regularizer(crepa_normalize_neighbour_sum=True)
        feature = torch.tensor([1.0, 0.0, 0.0]).view(1, 1, 1, 3).expand(1, 4, 1, 3).clone()

        loss, logs = reg.compute_loss(
            hidden_states=feature.clone(),
            latents=None,
            frame_features=feature.clone(),
            step=0,
        )

        self.assertAlmostEqual(logs["crepa_alignment_score"], 1.0, places=6)
        self.assertAlmostEqual(logs["crepa_similarity_self"], 1.0, places=6)
        self.assertAlmostEqual(loss.item(), -0.5, places=6)


class CrepaBackboneDetachTests(unittest.TestCase):
    """Tests for CREPA backbone feature handling."""

    def _make_config(self, **kwargs):
        defaults = {
            "crepa_enabled": True,
            "crepa_block_index": 0,
            "crepa_adjacent_distance": 1,
            "crepa_adjacent_tau": 1.0,
            "crepa_lambda": 0.5,
            "crepa_model": None,
            "crepa_encoder_image_size": 8,
            "crepa_normalize_by_frames": True,
            "crepa_spatial_align": True,
            "crepa_cumulative_neighbors": False,
            "crepa_use_backbone_features": True,
            "crepa_use_tae": False,
        }
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def _make_projector(self, hidden_size=4):
        return torch.nn.Sequential(torch.nn.LayerNorm(hidden_size), torch.nn.Linear(hidden_size, hidden_size))

    def test_backbone_features_do_not_receive_grad(self):
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=4)
        reg.projector = self._make_projector(4)

        hidden_states = torch.randn(1, 2, 3, 4, requires_grad=True)
        frame_features = torch.randn(1, 2, 3, 4, requires_grad=True)

        loss, _ = reg.compute_loss(
            hidden_states=hidden_states,
            latents=None,
            frame_features=frame_features,
            step=0,
        )
        self.assertIsNotNone(loss)

        loss.backward()

        self.assertIsNone(frame_features.grad)
        self.assertIsNotNone(hidden_states.grad)

    def test_logs_include_self_similarity(self):
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = CrepaRegularizer(config, accelerator, hidden_size=4)
        reg.projector = self._make_projector(4)

        hidden_states = torch.randn(1, 2, 3, 4)
        frame_features = torch.randn(1, 2, 3, 4)

        _, logs = reg.compute_loss(
            hidden_states=hidden_states,
            latents=None,
            frame_features=frame_features,
            step=0,
        )

        self.assertIn("crepa_alignment_score", logs)
        self.assertIn("crepa_similarity_self", logs)


class _DummyCrepaFoundation(ModelFoundation):
    NAME = "DummyCrepaFoundation"

    def __init__(self, config, component=None, ema_model=None):
        self.config = config
        self._component = component
        self.ema_model = ema_model

    def get_trained_component(self, base_model: bool = False, unwrap_model: bool = True):
        return self._component

    def _encode_prompts(self, prompts, is_negative_prompt=False):
        raise NotImplementedError

    def convert_text_embed_for_pipeline(self, text_embedding):
        raise NotImplementedError

    def convert_negative_text_embed_for_pipeline(self, text_embedding):
        raise NotImplementedError

    def model_predict(self, prepared_batch):
        raise NotImplementedError


class _RecordingCrepaFoundation(_DummyCrepaFoundation):
    def __init__(self, config, component=None, ema_model=None):
        super().__init__(config, component=component, ema_model=ema_model)
        self.predict_calls = []

    def supports_crepa_self_flow(self) -> bool:
        return True

    def model_predict(self, prepared_batch):
        capture_block = prepared_batch.get("crepa_capture_block_index")
        self.predict_calls.append(
            {
                "capture_block": capture_block,
                "weight_snapshot": self._component.weight.detach().clone() if self._component is not None else None,
            }
        )
        return {
            "crepa_hidden_states": torch.full((1, 2, 3, 4), float(capture_block or 0)),
            "hidden_states_buffer": None,
        }


class CrepaModelFoundationTests(unittest.TestCase):
    def test_validate_crepa_self_flow_requires_supported_family(self):
        foundation = _DummyCrepaFoundation(
            SimpleNamespace(
                crepa_enabled=True,
                crepa_feature_source="self_flow",
                crepa_teacher_block_index=8,
                use_ema=True,
            )
        )

        with self.assertRaises(ValueError):
            foundation._validate_crepa_configuration()

    def test_validate_crepa_self_flow_requires_ema(self):
        foundation = _RecordingCrepaFoundation(
            SimpleNamespace(
                crepa_enabled=True,
                crepa_feature_source="self_flow",
                crepa_teacher_block_index=8,
                use_ema=False,
            )
        )

        with self.assertRaises(ValueError):
            foundation._validate_crepa_configuration()

    def test_validate_crepa_self_flow_requires_teacher_block(self):
        foundation = _RecordingCrepaFoundation(
            SimpleNamespace(
                crepa_enabled=True,
                crepa_feature_source="self_flow",
                crepa_teacher_block_index=None,
                use_ema=True,
            )
        )

        with self.assertRaises(ValueError):
            foundation._validate_crepa_configuration()

    def test_validate_crepa_self_flow_rejects_invalid_mask_ratio(self):
        foundation = _RecordingCrepaFoundation(
            SimpleNamespace(
                crepa_enabled=True,
                crepa_feature_source="self_flow",
                crepa_teacher_block_index=8,
                crepa_self_flow_mask_ratio=0.75,
                use_ema=True,
            )
        )

        with self.assertRaises(ValueError):
            foundation._validate_crepa_configuration()

    def test_validate_crepa_self_flow_rejects_twinflow(self):
        foundation = _RecordingCrepaFoundation(
            SimpleNamespace(
                crepa_enabled=True,
                crepa_feature_source="self_flow",
                crepa_teacher_block_index=8,
                twinflow_enabled=True,
                use_ema=True,
            )
        )

        with self.assertRaises(ValueError):
            foundation._validate_crepa_configuration()

    def test_validate_crepa_self_flow_accepts_valid_config(self):
        foundation = _RecordingCrepaFoundation(
            SimpleNamespace(
                crepa_enabled=True,
                crepa_feature_source="self_flow",
                crepa_teacher_block_index=12,
                use_ema=True,
            )
        )

        source = foundation._validate_crepa_configuration()
        self.assertEqual(source, CrepaFeatureSource.SELF_FLOW)

    def test_self_flow_crepa_requests_hidden_state_buffer(self):
        foundation = _DummyCrepaFoundation(SimpleNamespace())
        foundation.layersync_regularizer = None
        foundation.crepa_regularizer = SimpleNamespace(enabled=True, wants_hidden_states=lambda: True)

        self.assertTrue(foundation._needs_hidden_state_buffer())

    def test_ema_teacher_context_swaps_and_restores_weights(self):
        component = torch.nn.Linear(2, 2)
        component.bias.requires_grad_(False)
        original_weight = component.weight.detach().clone()
        original_bias = component.bias.detach().clone()
        args = SimpleNamespace(ema_update_interval=None, ema_device="cpu", ema_cpu_only=True)
        ema_model = EMAModel(
            args=args,
            accelerator=None,
            parameters=[component.weight],
            decay=0.999,
            min_decay=0.999,
            update_after_step=-1,
            use_ema_warmup=False,
            foreach=False,
        )
        for shadow_param in ema_model.shadow_params:
            shadow_param.fill_(3.0)

        foundation = _DummyCrepaFoundation(SimpleNamespace(use_ema=True), component=component, ema_model=ema_model)

        with foundation._ema_teacher_weights_context():
            self.assertTrue(torch.allclose(component.weight, torch.full_like(component.weight, 3.0)))
            torch.testing.assert_close(component.bias, original_bias)
            self.assertEqual(len(ema_model.temp_stored_params), 1)

        torch.testing.assert_close(component.weight, original_weight)
        torch.testing.assert_close(component.bias, original_bias)

    def test_run_crepa_teacher_forward_uses_teacher_block_and_ema_weights(self):
        component = torch.nn.Linear(2, 2)
        original_weight = component.weight.detach().clone()
        args = SimpleNamespace(ema_update_interval=None, ema_device="cpu", ema_cpu_only=True)
        ema_model = EMAModel(
            args=args,
            accelerator=None,
            parameters=component.parameters(),
            decay=0.999,
            min_decay=0.999,
            update_after_step=-1,
            use_ema_warmup=False,
            foreach=False,
        )
        for shadow_param in ema_model.shadow_params:
            shadow_param.fill_(7.0)

        foundation = _RecordingCrepaFoundation(SimpleNamespace(use_ema=True), component=component, ema_model=ema_model)
        crepa = SimpleNamespace(teacher_block_index=20)

        teacher_hidden = foundation._run_crepa_teacher_forward({"timesteps": torch.tensor([1.0])}, crepa)

        self.assertEqual(len(foundation.predict_calls), 1)
        self.assertEqual(foundation.predict_calls[0]["capture_block"], 20)
        self.assertTrue(
            torch.allclose(foundation.predict_calls[0]["weight_snapshot"], torch.full_like(original_weight, 7.0))
        )
        self.assertTrue(torch.allclose(teacher_hidden, torch.full_like(teacher_hidden, 20.0)))
        torch.testing.assert_close(component.weight, original_weight)

    def test_build_crepa_teacher_batch_overrides_audio_fields(self):
        foundation = _DummyCrepaFoundation(SimpleNamespace(use_ema=True))
        crepa = SimpleNamespace(teacher_block_index=9)

        teacher_batch = foundation._build_crepa_teacher_batch(
            {
                "timesteps": torch.tensor([1.0]),
                "audio_timesteps": torch.tensor([2.0]),
                "audio_noisy_latents": torch.tensor([3.0]),
                "audio_sigmas": torch.tensor([4.0]),
                "crepa_teacher_timesteps": torch.tensor([10.0]),
                "crepa_teacher_audio_timesteps": torch.tensor([20.0]),
                "crepa_teacher_audio_noisy_latents": torch.tensor([30.0]),
                "crepa_teacher_audio_sigmas": torch.tensor([40.0]),
            },
            crepa,
        )

        self.assertEqual(teacher_batch["crepa_capture_block_index"], 9)
        self.assertTrue(torch.equal(teacher_batch["timesteps"], torch.tensor([10.0])))
        self.assertTrue(torch.equal(teacher_batch["audio_timesteps"], torch.tensor([20.0])))
        self.assertTrue(torch.equal(teacher_batch["audio_noisy_latents"], torch.tensor([30.0])))
        self.assertTrue(torch.equal(teacher_batch["audio_sigmas"], torch.tensor([40.0])))


class UrepaInitTests(unittest.TestCase):
    """Tests for UrepaRegularizer initialization and configuration."""

    def _make_config(self, **overrides):
        defaults = {
            "urepa_enabled": True,
            "urepa_lambda": 0.5,
            "urepa_manifold_weight": 3.0,
            "urepa_model": None,
            "urepa_encoder_image_size": 64,
            "urepa_use_tae": False,
            "urepa_scheduler": "constant",
            "urepa_warmup_steps": 0,
            "urepa_cutoff_step": 0,
        }
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def test_initialization_defaults(self):
        """U-REPA initializes with correct defaults."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = UrepaRegularizer(config, accelerator, hidden_size=1280)

        self.assertTrue(reg.enabled)
        self.assertEqual(reg.base_weight, 0.5)
        self.assertEqual(reg.manifold_weight, 3.0)
        self.assertEqual(reg.hidden_size, 1280)

    def test_disabled_when_urepa_enabled_false(self):
        """U-REPA should be disabled when config says so."""
        config = self._make_config(urepa_enabled=False)
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = UrepaRegularizer(config, accelerator, hidden_size=1280)

        self.assertFalse(reg.enabled)

    def test_scheduler_creation(self):
        """U-REPA should create scheduler when enabled."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = UrepaRegularizer(config, accelerator, hidden_size=1280, max_train_steps=1000)

        self.assertIsNotNone(reg.scheduler)


class UrepaProjectionTests(unittest.TestCase):
    """Tests for UrepaRegularizer hidden state projection."""

    def _make_config(self):
        return SimpleNamespace(
            urepa_enabled=True,
            urepa_lambda=0.5,
            urepa_manifold_weight=3.0,
            urepa_model=None,
            urepa_encoder_image_size=64,
            urepa_use_tae=False,
            urepa_scheduler="constant",
            urepa_warmup_steps=0,
            urepa_cutoff_step=0,
        )

    def _make_projector(self, in_dim, out_dim):
        """Create a projector matching UrepaRegularizer's internal structure."""
        return torch.nn.Sequential(torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, out_dim))

    def test_conv_to_sequence_projection(self):
        """UNet hidden states (B, C, H, W) should be converted to (B, H*W, D)."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = UrepaRegularizer(config, accelerator, hidden_size=1280)
        reg.projector = self._make_projector(1280, 768)

        # Simulate SDXL mid-block output: (B=2, C=1280, H=16, W=16)
        hidden = torch.randn(2, 1280, 16, 16)
        projected = reg._project_hidden_states(hidden)

        # Should become (B=2, H*W=256, D=768)
        self.assertEqual(projected.shape, (2, 256, 768))

    def test_4d_input_required(self):
        """UrepaRegularizer requires 4D (B, C, H, W) input."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = UrepaRegularizer(config, accelerator, hidden_size=1280)
        reg.projector = self._make_projector(1280, 768)

        # 3D input should raise error
        hidden = torch.randn(2, 256, 1280)
        with self.assertRaises(ValueError):
            reg._project_hidden_states(hidden)


class UrepaManifoldLossTests(unittest.TestCase):
    """Tests for U-REPA manifold loss computation."""

    def _make_config(self):
        return SimpleNamespace(
            urepa_enabled=True,
            urepa_lambda=0.5,
            urepa_manifold_weight=3.0,
            urepa_model=None,
            urepa_encoder_image_size=64,
            urepa_use_tae=False,
            urepa_scheduler="constant",
            urepa_warmup_steps=0,
            urepa_cutoff_step=0,
        )

    def test_manifold_loss_computation(self):
        """Manifold loss should compute Frobenius norm of similarity difference."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = UrepaRegularizer(config, accelerator, hidden_size=1280)

        # Create normalized features
        projected = torch.randn(2, 64, 128)
        projected = torch.nn.functional.normalize(projected, dim=-1)
        encoder_features = torch.randn(2, 64, 128)
        encoder_features = torch.nn.functional.normalize(encoder_features, dim=-1)

        loss = reg._compute_manifold_loss(projected, encoder_features)

        # Loss should be non-negative
        self.assertGreaterEqual(loss.item(), 0.0)

    def test_manifold_loss_zero_when_identical(self):
        """Manifold loss should be zero when features have identical similarity structure."""
        config = self._make_config()
        accelerator = SimpleNamespace(device=torch.device("cpu"))
        reg = UrepaRegularizer(config, accelerator, hidden_size=1280)

        # Same features should have zero manifold loss
        features = torch.randn(2, 64, 128)
        features = torch.nn.functional.normalize(features, dim=-1)

        loss = reg._compute_manifold_loss(features, features.clone())

        self.assertAlmostEqual(loss.item(), 0.0, places=5)


class UNetMidBlockCaptureTests(unittest.TestCase):
    """Tests for UNetMidBlockCapture utility."""

    def _make_dummy_unet(self):
        """Create a minimal UNet-like structure with mid_block."""

        class DummyMidBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(4, 4, 1)

            def forward(self, x):
                return self.conv(x)

        class DummyUNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mid_block = DummyMidBlock()

            def forward(self, x):
                return self.mid_block(x)

        return DummyUNet()

    def test_capture_mid_block_output(self):
        """UNetMidBlockCapture should capture mid_block output."""
        unet = self._make_dummy_unet()
        capture = UNetMidBlockCapture(unet)

        # Run forward pass with capture enabled
        capture.enable()
        x = torch.randn(2, 4, 8, 8)
        _ = unet(x)
        captured = capture.get_captured()
        capture.disable()

        # Should have captured the mid_block output
        self.assertIsNotNone(captured)
        self.assertEqual(captured.shape, (2, 4, 8, 8))

    def test_capture_preserves_gradient_graph(self):
        unet = self._make_dummy_unet()
        x = torch.randn(2, 4, 8, 8, requires_grad=True)

        with UNetMidBlockCapture(unet) as capture:
            _ = unet(x)
            captured = capture.get_captured()
            captured.sum().backward()

        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(unet.mid_block.conv.weight.grad)

    def test_context_manager_usage(self):
        """UNetMidBlockCapture should work as context manager."""
        unet = self._make_dummy_unet()

        x = torch.randn(2, 4, 8, 8)
        with UNetMidBlockCapture(unet) as capture:
            _ = unet(x)
            captured = capture.get_captured()

        self.assertIsNotNone(captured)

    def test_capture_clears_after_get(self):
        """Captured output should be cleared after get_captured()."""
        unet = self._make_dummy_unet()
        capture = UNetMidBlockCapture(unet)

        capture.enable()
        x = torch.randn(2, 4, 8, 8)
        _ = unet(x)
        _ = capture.get_captured()
        # Second get should return None
        captured_again = capture.get_captured()
        capture.disable()

        self.assertIsNone(captured_again)

    def test_error_when_no_mid_block(self):
        """Should raise error if UNet has no mid_block."""

        class NoMidBlockUNet(torch.nn.Module):
            def forward(self, x):
                return x

        unet = NoMidBlockUNet()
        capture = UNetMidBlockCapture(unet)

        with self.assertRaises(ValueError):
            capture.enable()


class LatentDenormalizationTests(unittest.TestCase):
    """Tests for latent denormalization with buffer-based statistics (e.g., LTX-2)."""

    def _make_mock_model_foundation(self, use_buffer_stats=False, latents_mean=None, latents_std=None):
        """Create a minimal model foundation mock for testing denormalization."""
        from simpletuner.helpers.models.common import ModelFoundation

        class MockVAE(torch.nn.Module):
            def __init__(self, use_buffers, mean_val, std_val):
                super().__init__()
                self.config = SimpleNamespace(scaling_factor=1.0)
                if use_buffers:
                    # LTX-2 style: stats as registered buffers
                    self.register_buffer("latents_mean", torch.tensor(mean_val))
                    self.register_buffer("latents_std", torch.tensor(std_val))
                else:
                    # SDXL style: stats in config
                    self.config.latents_mean = mean_val
                    self.config.latents_std = std_val

        class MockFoundation(ModelFoundation):
            NAME = "MockFoundation"
            AUTOENCODER_CLASS = MockVAE
            LATENT_CHANNEL_COUNT = 4

            def __init__(self, vae):
                self._vae = vae

            def get_vae(self):
                return self._vae

            def _vae_scaling_factor(self):
                return 1.0

            # Stub abstract methods - not needed for this test
            def _encode_prompts(self, prompts, is_negative_prompt=False):
                raise NotImplementedError

            def convert_text_embed_for_pipeline(self, text_embedding):
                raise NotImplementedError

            def convert_negative_text_embed_for_pipeline(self, text_embedding):
                raise NotImplementedError

            def model_predict(self, prepared_batch):
                raise NotImplementedError

        mean = latents_mean if latents_mean is not None else [0.1, 0.2, 0.3, 0.4]
        std = latents_std if latents_std is not None else [1.1, 1.2, 1.3, 1.4]
        vae = MockVAE(use_buffer_stats, mean, std)
        return MockFoundation(vae), mean, std

    def test_config_based_stats_work(self):
        """Config-based latent stats (like SDXL) should be applied correctly."""
        foundation, mean, std = self._make_mock_model_foundation(use_buffer_stats=False)

        latents = torch.ones(1, 4, 2, 2)  # (B, C, H, W)
        result = foundation.denormalize_latents_for_preview(latents)

        expected_mean = torch.tensor(mean).view(1, 4, 1, 1)
        expected_std = torch.tensor(std).view(1, 4, 1, 1)
        expected = latents * expected_std + expected_mean

        torch.testing.assert_close(result, expected)

    def test_buffer_based_stats_work(self):
        """Buffer-based latent stats (like LTX-2) should be applied correctly."""
        foundation, mean, std = self._make_mock_model_foundation(use_buffer_stats=True)

        latents = torch.ones(1, 4, 2, 2)  # (B, C, H, W)
        result = foundation.denormalize_latents_for_preview(latents)

        expected_mean = torch.tensor(mean).view(1, 4, 1, 1)
        expected_std = torch.tensor(std).view(1, 4, 1, 1)
        expected = latents * expected_std + expected_mean

        torch.testing.assert_close(result, expected)

    def test_buffer_stats_5d_latents(self):
        """Buffer-based stats should work with 5D video latents."""
        foundation, mean, std = self._make_mock_model_foundation(use_buffer_stats=True)

        latents = torch.ones(1, 4, 3, 2, 2)  # (B, C, T, H, W)
        result = foundation.denormalize_latents_for_preview(latents)

        expected_mean = torch.tensor(mean).view(1, 4, 1, 1, 1)
        expected_std = torch.tensor(std).view(1, 4, 1, 1, 1)
        expected = latents * expected_std + expected_mean

        torch.testing.assert_close(result, expected)

    def test_fallback_to_scaling_only_when_no_stats(self):
        """When no stats are available, should fall back to scaling factor only."""
        from simpletuner.helpers.models.common import ModelFoundation

        class BareVAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(scaling_factor=2.0)

        class BareFoundation(ModelFoundation):
            NAME = "BareFoundation"

            def __init__(self, vae):
                self._vae = vae

            def get_vae(self):
                return self._vae

            def _vae_scaling_factor(self):
                return 2.0

            # Stub abstract methods - not needed for this test
            def _encode_prompts(self, prompts, is_negative_prompt=False):
                raise NotImplementedError

            def convert_text_embed_for_pipeline(self, text_embedding):
                raise NotImplementedError

            def convert_negative_text_embed_for_pipeline(self, text_embedding):
                raise NotImplementedError

            def model_predict(self, prepared_batch):
                raise NotImplementedError

        foundation = BareFoundation(BareVAE())
        latents = torch.ones(1, 4, 2, 2) * 4.0
        result = foundation.denormalize_latents_for_preview(latents)

        expected = latents / 2.0
        torch.testing.assert_close(result, expected)


if __name__ == "__main__":
    unittest.main()
