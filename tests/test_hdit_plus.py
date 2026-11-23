"""Training and sampling coverage for the HDiT+ RGB prototype."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import FlowMatchEulerDiscreteScheduler
from torch import nn

from simpletuner.helpers.models.hdit_plus.model import TEXT_FIELDS, HDiTPlus
from simpletuner.helpers.models.hdit_plus.pipeline import HDiTPlusPipeline
from simpletuner.helpers.models.hdit_plus.text import encode_stream
from simpletuner.helpers.models.hdit_plus.transformer import HDiTPlusTransformer2DModel
from simpletuner.helpers.training.optimizer_param import optimizer_parameters
from simpletuner.helpers.training.validation import ValidationPreviewer, _PreviewMetadata


def reference_neighborhood(q, k, v, *, spatial_shape, window_size):
    height, width = spatial_shape
    row, col = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    row, col = row.flatten(), col.flatten()
    top = (row - window_size // 2).clamp(0, height - window_size)
    left = (col - window_size // 2).clamp(0, width - window_size)
    row_offset = row[None] - top[:, None]
    col_offset = col[None] - left[:, None]
    mask = (row_offset >= 0) & (row_offset < window_size) & (col_offset >= 0) & (col_offset < window_size)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class SmallVisionTeacher(nn.Module):
    patch_size = 14

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.last_frame_shape = None

    def forward_features(self, image):
        self.last_frame_shape = tuple(image.shape[-2:])
        return F.avg_pool2d(image * self.scale, self.patch_size).flatten(2).transpose(1, 2)


class HDiTPlusTests(unittest.TestCase):
    def make_model(self):
        return HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=2)

    def conditioning(self, batch):
        return (
            torch.randn(batch, 256, 1152),
            torch.ones(batch, 256, dtype=torch.bool),
            torch.randn(batch, 512, 768),
            torch.ones(batch, 512, dtype=torch.bool),
        )

    def test_both_streams_reach_every_block(self):
        model = self.make_model()
        siglip, siglip_mask, umt5, umt5_mask = self.conditioning(1)
        blocks = [*model.encoder, *model.coarse, *model.decoder]
        contexts = []
        for block in blocks:
            handle = block.text_attention.register_forward_pre_hook(lambda _, args: contexts.append(args[1]))
            self.addCleanup(handle.remove)
        with torch.no_grad():
            model.rgb_out.weight.normal_(std=0.01)
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            model(
                torch.randn(1, 3, 24, 32), torch.tensor([0.5]), siglip, siglip_mask, umt5, umt5_mask
            ).square().mean().backward()
        self.assertEqual(len(contexts), len(blocks))
        self.assertTrue(all(context is contexts[0] for context in contexts))
        torch.testing.assert_close(contexts[0], torch.cat((model.siglip_proj(siglip), model.umt5_proj(umt5)), dim=1))
        for layer in [model.siglip_proj, model.umt5_proj, *(block.text_attention.to_v for block in blocks)]:
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_encoder_layer_selection_and_padding(self):
        batch = SimpleNamespace(input_ids=torch.ones(2, 2), attention_mask=torch.tensor([[1, 1], [1, 0]]))
        batch.to = lambda device: batch
        tokenizer = Mock(return_value=batch)
        encoder = Mock(device=torch.device("cpu"))
        states = torch.rand(2, 2, 4)
        encoder.return_value = SimpleNamespace(last_hidden_state=states + 5, hidden_states=(states, states + 1, states + 2))
        for penultimate, expected in ((True, states + 1), (False, states + 5)):
            actual, mask = encode_stream(tokenizer, encoder, ["abc", ""], 4, penultimate=penultimate)
            torch.testing.assert_close(actual, F.pad(expected, (0, 0, 0, 2)))
            self.assertEqual(mask.tolist(), [[True, True, False, False], [False] * 4])
            self.assertIs(encoder.call_args.kwargs["output_hidden_states"], penultimate)

    def test_embedding_cache_uses_the_checkpoint_conditioning_before_weight_loading(self):
        for interval, expected in ((None, "hdit-plus-penultimate"), (2, None)):
            foundation = HDiTPlus.__new__(HDiTPlus)
            with tempfile.TemporaryDirectory() as directory:
                model = HDiTPlusTransformer2DModel(
                    width_multiplier=1, local_depth=1, coarse_depth=2, text_attention_interval=interval
                )
                model.save_config(directory)
                foundation.config = SimpleNamespace(
                    pretrained_transformer_model_name_or_path=directory, pretrained_transformer_subfolder=None, revision=None
                )
                self.assertEqual(foundation.text_embed_cache_namespace(), expected)

    def test_original_checkpoint_preserves_sparse_attention(self):
        original = HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=2, text_attention_interval=2)
        with tempfile.TemporaryDirectory() as path:
            original.save_pretrained(path)
            restored = type(original).from_pretrained(path)
        self.assertEqual(
            [b.text_attention is not None for b in [*restored.encoder, *restored.coarse, *restored.decoder]],
            [False, False, True, False],
        )

    def test_training_drop_modes_and_irepa_backward(self):
        config = SimpleNamespace(
            pretrained_model_name_or_path=None,
            pretrained_vae_model_name_or_path=None,
            vae_path=None,
            model_flavour="64px-all-blocks",
            flow_schedule_shift=1.0,
            crepa_enabled=True,
            irepa_enabled=True,
            crepa_block_index=0,
            crepa_encoder_image_size=112,
            crepa_lambda=0.2,
            weight_dtype=torch.float32,
            controlnet=False,
        )
        foundation = HDiTPlus(config, Accelerator(cpu=True))
        foundation.model = self.make_model()
        with patch("simpletuner.helpers.training.crepa.load_torch_hub_model", return_value=SmallVisionTeacher()):
            foundation.post_model_load_setup()

        foundation.post_quantization_setup()
        projected = foundation.crepa_regularizer.projector.projection.weight
        self.assertTrue(hasattr(projected, "infshape"))
        foundation.model.bfloat16()
        preset = (
            Path(__file__).resolve().parents[1] / "simpletuner/examples/hdit_plus/64px/default/webshart-irepa/config.json"
        )
        args = SimpleNamespace(**json.loads(preset.read_text()), optimizer_release_gradients=False)
        cls, details = optimizer_parameters(args.optimizer, args)
        optimizer = cls(foundation.model.parameters(), lr=args.learning_rate, **details["default_settings"])
        rgb = torch.rand(4, 3, 32, 48) * 2 - 1
        sigma = torch.full((4,), 0.5)
        noise = torch.randn_like(rgb)
        hidden = torch.lerp(rgb, noise, 0.5)
        text = dict(zip(TEXT_FIELDS, self.conditioning(4), strict=True))
        batch = {"text_encoder_output": text, "latents": rgb, "noisy_latents": hidden, "sigmas": sigma}
        draw = torch.tensor([[0.5], [0.75], [0.85], [0.95]])
        with patch("simpletuner.helpers.models.hdit_plus.model.torch.rand", return_value=draw):
            batch = foundation.prepare_batch_conditions(batch, {})
        _, siglip_mask, _, umt5_mask = batch["hdit_conditioning"]
        self.assertEqual(siglip_mask.any(-1).tolist(), [True, True, False, False])
        self.assertEqual(umt5_mask.any(-1).tolist(), [True, False, True, False])
        self.assertTrue(text["attention_masks"].all() and text["attention_masks_2"].all())

        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
        ):
            output = foundation.model_predict(batch)
        self.assertEqual(output["model_prediction"].shape, rgb.shape)
        target = foundation.get_prediction_target(batch)
        torch.testing.assert_close(target, noise - rgb, atol=1e-6, rtol=1e-6)
        loss = F.mse_loss(output["model_prediction"], target)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, logs = foundation.auxiliary_loss(output, batch, loss)
        self.assertEqual(foundation.crepa_regularizer.encoder.last_frame_shape, (98, 140))
        self.assertIn("crepa_loss", logs)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(projected.grad).all())
        optimizer.step()
        self.assertEqual(optimizer.state[projected]["shift"].dtype, torch.bfloat16)

    def test_128px_expanded_flavour_builds_419m_conditioned_denoiser(self):
        foundation = HDiTPlus.__new__(HDiTPlus)
        foundation.config = SimpleNamespace(
            model_flavour="128px-419m", pretrained_model_name_or_path=None, pretrained_transformer_model_name_or_path=None
        )
        with (
            torch.device("meta"),
            patch.object(foundation, "apply_gradient_checkpointing_settings"),
            patch.object(foundation, "post_model_load_setup"),
        ):
            foundation.load_model(move_to_device=False)
        model = foundation.model
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 419_234_177)
        self.assertEqual((model.local_width, model.width), (384, 1536))
        self.assertTrue(all(block.text_attention is not None for block in [*model.encoder, *model.coarse, *model.decoder]))

    def test_256px_caption_and_stream_dropout(self):
        config = SimpleNamespace(
            model_flavour="256px",
            caption_dropout_probability=0.1,
            flow_schedule_shift=1.0,
            pretrained_model_name_or_path=None,
            pretrained_vae_model_name_or_path=None,
            vae_path=None,
            controlnet=False,
        )
        foundation = HDiTPlus(config, Accelerator(cpu=True))
        self.assertEqual(config.caption_dropout_probability, 0.1)
        self.assertTrue(foundation._penultimate_text)
        foundation.model = self.make_model()
        first, first_mask, second, second_mask = self.conditioning(4)
        first_mask[0] = False
        second_mask[0] = False
        text = dict(zip(TEXT_FIELDS, (first, first_mask, second, second_mask), strict=True))
        draws = torch.tensor([[0.5], [0.5], [0.85], [0.95]])
        with patch("simpletuner.helpers.models.hdit_plus.model.torch.rand", return_value=draws):
            batch = foundation.prepare_batch_conditions({"text_encoder_output": text}, {})
        _, first_mask, _, second_mask = batch["hdit_conditioning"]
        self.assertEqual(first_mask.any(-1).tolist(), [False, True, True, False])
        self.assertEqual(second_mask.any(-1).tolist(), [False, True, False, True])

    def test_masked_stream_and_absent_stream_agree(self):
        model = self.make_model().eval()
        rgb = torch.randn(2, 3, 24, 32)
        sigma = torch.full((2,), 0.5)
        embeddings, mask, second_embeddings, second_mask = self.conditioning(2)
        with (
            torch.no_grad(),
            patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
        ):
            model.rgb_out.weight.normal_(std=0.01)
            actual = model(rgb, sigma, embeddings, mask, second_embeddings, torch.zeros_like(second_mask))
            expected = model(rgb, sigma, embeddings, mask)
            blank = model(rgb, sigma, embeddings, torch.zeros_like(mask), second_embeddings, torch.zeros_like(second_mask))
            unconditional = model(rgb, sigma)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(blank, unconditional)

    @patch("simpletuner.helpers.training.validation.StateTracker")
    def test_preview_streams_guided_clean_rgb_without_changing_sampling(self, tracker):
        model = self.make_model()
        pipeline = HDiTPlusPipeline(model, FlowMatchEulerDiscreteScheduler())
        pipeline.set_progress_bar_config(disable=True)
        foundation = HDiTPlus.__new__(HDiTPlus)
        config = SimpleNamespace(validation_preview=True, validation_preview_steps=3)
        preview = ValidationPreviewer(foundation, None, config)
        metadata = _PreviewMetadata("test", "test prompt", (32, 24), "checkpoint", 4)
        kwargs = dict(
            height=24,
            width=32,
            prompt_embeds=torch.ones(1, 1, 1152),
            guidance_scale=2.0,
            num_inference_steps=4,
            output_type="latent",
        )

        def predict(image, sigma, siglip, *args):
            return torch.full_like(image, 0.25 if siglip is not None else 0.0)

        with patch.object(model, "forward", side_effect=predict):
            baseline = pipeline(**kwargs, generator=torch.Generator().manual_seed(42)).images
            with preview.attach(pipeline, kwargs, metadata):
                actual = pipeline(**kwargs, generator=torch.Generator().manual_seed(42)).images
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        calls = tracker.get_webhook_handler.return_value.send_raw.call_args_list
        self.assertEqual([call.kwargs["structured_data"]["data"]["step"] for call in calls], [1, 3])
        for call in calls:
            image = call.kwargs["images"][0]
            self.assertEqual(image.size, (32, 24))
            self.assertEqual(image.getextrema(), ((191, 191),) * 3)

    def test_checkpoint_round_trip_and_rgb_sampling(self):
        model = self.make_model()
        with tempfile.TemporaryDirectory() as path:
            model.save_pretrained(path)
            restored = type(model).from_pretrained(path)
        self.assertEqual(restored.rgb_out.width_mult(), model.rgb_out.width_mult())
        torch.testing.assert_close(restored.rgb_out.weight, model.rgb_out.weight)

        pipeline = HDiTPlusPipeline(restored, FlowMatchEulerDiscreteScheduler())
        embeddings, mask, _, _ = self.conditioning(1)
        pipeline.set_progress_bar_config(disable=True)
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            outputs = pipeline(
                width=32,
                height=24,
                prompt_embeds=embeddings,
                prompt_attention_mask=mask,
                guidance_scale=3,
                num_inference_steps=2,
                num_images_per_prompt=2,
            )
        self.assertEqual([image.size for image in outputs.images], [(32, 24), (32, 24)])
