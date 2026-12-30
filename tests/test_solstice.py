import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from peft import LoraConfig, get_peft_model_state_dict
from PIL import Image
from safetensors import safe_open

from simpletuner.helpers.image_manipulation.load import load_image
from simpletuner.helpers.models.solstice.model import Solstice, encode_sprite, pixel_loss_weight
from simpletuner.helpers.models.solstice.pipeline import SolsticePipeline
from simpletuner.helpers.models.solstice.text import PROMPT_MAX_LENGTH, encode_prompts
from simpletuner.helpers.models.solstice.transformer import SolsticeTransformer2DModel
from simpletuner.helpers.training.save_hooks import LORA_SAFETENSORS_FILENAME
from simpletuner.helpers.training.state_tracker import StateTracker

TEXT_DIM = 8


def tiny_transformer():
    torch.manual_seed(0)
    return SolsticeTransformer2DModel(
        text_dim=TEXT_DIM,
        cond_dim=16,
        outer_blocks=1,
        core_blocks=1,
        pix_depth=1,
        outer_dim=16,
        core_dim=16,
        outer_heads=2,
        core_heads=2,
        pix_heads=2,
        outer_hidden=16,
        core_hidden=16,
        pix_hidden=16,
        stem=16,
    )


def solstice_model(transformer=None):
    model = Solstice.__new__(Solstice)
    model.config = SimpleNamespace(
        weight_dtype=torch.float32,
        loss_type="l2",
        init_lora=None,
        controlnet=False,
        model_type="lora",
        lora_type="standard",
        peft_lora_target_modules=None,
        slider_lora_target=False,
    )
    model.accelerator = SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda value: value)
    model.diff2flow_bridge = None
    model.model = transformer
    return model


def text_conditioning(batch_size):
    return (
        torch.randn(batch_size, PROMPT_MAX_LENGTH, TEXT_DIM),
        torch.ones(batch_size, PROMPT_MAX_LENGTH, dtype=torch.bool),
        torch.randn(batch_size, TEXT_DIM),
    )


def prepared_batch(batch_size=2):
    states, mask, pooled = text_conditioning(batch_size)
    latents, noise = torch.randn(batch_size, 4, 32, 32), torch.randn(batch_size, 4, 32, 32)
    sigmas = torch.linspace(0.2, 0.8, batch_size).view(-1, 1, 1, 1)
    return {
        "latents": latents,
        "noise": noise,
        "sigmas": sigmas,
        "timesteps": sigmas.flatten() * 1000,
        "noisy_latents": (1 - sigmas) * latents + sigmas * noise,
        "encoder_hidden_states": states,
        "encoder_attention_mask": mask.float(),
        "added_cond_kwargs": {"text_embeds": pooled},
    }


class SolsticeImageTests(unittest.TestCase):
    def test_loader_keeps_alpha_only_for_models_that_request_it(self):
        buffer = BytesIO()
        Image.new("RGBA", (32, 32), (255, 0, 0, 0)).save(buffer, format="PNG")
        with patch.object(StateTracker, "model", Solstice):
            self.assertEqual(load_image(buffer.getvalue()).getpixel((0, 0)), (255, 0, 0, 0))
        with patch.object(StateTracker, "model", None):
            self.assertEqual(load_image(buffer.getvalue()).mode, "RGB")

    def test_transform_zeroes_hidden_colour_and_thresholds_alpha(self):
        image = Image.new("RGBA", (32, 32), (255, 0, 0, 127))
        image.putpixel((3, 0), (255, 0, 0, 128))
        encoded = solstice_model().get_transforms()(image)
        self.assertEqual(encoded[:, 0, 3].tolist(), [1, -1, -1, 1])
        self.assertEqual(encoded[:, 0, 0].tolist(), [0, 0, 0, -1])

    def test_transform_rejects_other_sizes(self):
        with self.assertRaisesRegex(ValueError, "32x32"):
            encode_sprite(torch.zeros(4, 64, 64))

    def test_loss_weight_marks_background_sprite_and_outline(self):
        image = -torch.ones(1, 4, 32, 32)
        image[:, 3, 10:20, 10:20] = 1
        weight = pixel_loss_weight(image)[0]
        for position, color, alpha in (((0, 0), 0.15, 1), ((15, 15), 1, 1), ((10, 10), 1.5, 2), ((9, 9), 0.65, 2)):
            self.assertAlmostEqual(weight[0][position].item(), color, places=6)
            self.assertEqual(weight[3][position].item(), alpha)


class SolsticeTextTests(unittest.TestCase):
    def test_empty_prompt_has_no_template_and_padding_is_zeroed(self):
        seen = []

        class Tokens(dict):
            attention_mask = torch.tensor([[1, 0], [1, 1]])

            def to(self, device):
                return self

        def tokenizer(prompts, **kwargs):
            seen.extend(prompts)
            return Tokens()

        class Encoder:
            device = torch.device("cpu")

            def __call__(self):
                return SimpleNamespace(last_hidden_state=torch.tensor([[[1.0], [5.0]], [[1.0], [3.0]]]))

        states, mask, pooled = encode_prompts(tokenizer, Encoder(), ["", "red apple"])
        self.assertEqual(seen, ["", "pixel art, 32px, red apple"])
        self.assertEqual(states.flatten().tolist(), [1, 0, 1, 3])
        self.assertEqual(pooled.flatten().tolist(), [1, 2])

    def test_collate_accepts_cached_and_fresh_embeds(self):
        fresh = {
            "prompt_embeds": torch.ones(3, 2),
            "attention_masks": torch.ones(3),
            "pooled_prompt_embeds": torch.ones(2),
        }
        cached = {key: value.unsqueeze(0) for key, value in fresh.items()}
        collated = solstice_model().collate_prompt_embeds([fresh, cached])
        self.assertEqual(
            [tuple(value.shape) for value in collated.values()],
            [(2, 3, 2), (2, 3), (2, 2)],
        )


class SolsticeTrainingTests(unittest.TestCase):
    def test_training_self_conditions_and_evaluation_does_not(self):
        model = solstice_model(tiny_transformer())
        calls = []
        model.model.register_forward_pre_hook(
            lambda module, args, kwargs: calls.append(kwargs["self_condition"]), with_kwargs=True
        )
        model.model.train()
        model.model_predict(prepared_batch())
        self.assertIsNone(calls[0])
        self.assertLessEqual(calls[1].abs().max(), 1)
        self.assertEqual(len(calls), 2)
        with torch.no_grad():
            model.model_predict(prepared_batch())
        self.assertEqual(len(calls), 3)

    def test_loss_applies_pixel_weight_to_squared_error(self):
        model = solstice_model()
        batch = prepared_batch()
        prediction = torch.randn_like(batch["latents"])
        with patch("simpletuner.helpers.models.common.apply_reflexflow", lambda model, batch, pred, loss, mask=None: loss):
            loss = model.loss(batch, {"model_prediction": prediction})
        error = (prediction - (batch["noise"] - batch["latents"])).square()
        torch.testing.assert_close(loss, (pixel_loss_weight(batch["latents"]) * error).mean())

    def test_lora_file_round_trip(self):
        model = solstice_model(tiny_transformer())
        model.lora_config = LoraConfig(r=4, lora_alpha=2, target_modules=Solstice.DEFAULT_LORA_TARGET)
        model.model.add_adapter(model.lora_config)
        state = {key: torch.randn_like(value) for key, value in get_peft_model_state_dict(model.model).items()}
        with tempfile.TemporaryDirectory() as directory:
            model.save_lora_weights(directory, transformer_lora_layers=state)
            with safe_open(Path(directory) / LORA_SAFETENSORS_FILENAME, framework="pt") as weights:
                self.assertEqual(len(weights.keys()), len(state))
                self.assertEqual(tuple(weights.get_tensor("bottleneck.0.self_attn.qkv.A").shape), (4, 16))
                self.assertEqual(tuple(weights.get_tensor("bottleneck.0.self_attn.qkv.B").shape), (48, 4))
                self.assertEqual(weights.metadata()["alpha"], "2")
                self.assertEqual(weights.metadata()["blocks"], "all+pix")
            with patch.object(model, "unwrap_model", lambda value: value):
                model.load_lora_weights([model.model], directory)
            initial = model._load_init_lora_state_dict(str(Path(directory) / LORA_SAFETENSORS_FILENAME))
        for key, value in get_peft_model_state_dict(model.model).items():
            torch.testing.assert_close(value, state[key])
        kwargs = model._init_lora_config_kwargs(initial)
        self.assertEqual((kwargs["r"], kwargs["lora_alpha"]), (4, 2))


class SolsticePipelineTests(unittest.TestCase):
    def test_pipeline_returns_binary_alpha_and_skips_guidance_at_high_noise(self):
        transformer = tiny_transformer().eval()
        calls = []
        transformer.register_forward_pre_hook(lambda module, args: calls.append(args[1][0].item()))
        pipeline = SolsticePipeline(transformer, FlowMatchEulerDiscreteScheduler())
        states, mask, pooled = text_conditioning(1)
        images = pipeline(
            prompt_embeds=states,
            prompt_attention_mask=mask,
            pooled_prompt_embeds=pooled,
            negative_prompt_embeds=states,
            negative_prompt_attention_mask=mask,
            negative_pooled_prompt_embeds=pooled,
            num_inference_steps=2,
            num_images_per_prompt=2,
            output_type="np",
        ).images
        self.assertEqual(images.shape, (2, 32, 32, 4))
        self.assertLessEqual(set(images[..., 3].flatten().tolist()), {0.0, 1.0})
        self.assertEqual(calls, [1.0, 0.5, 0.5, 0.5, 0.5])

    def test_pipeline_rejects_mismatched_conditioning_batches(self):
        pipeline = SolsticePipeline(tiny_transformer().eval(), FlowMatchEulerDiscreteScheduler())
        states, mask, pooled = text_conditioning(2)

        def run(count):
            negative_states, negative_mask, negative_pooled = text_conditioning(count)
            return pipeline(
                prompt_embeds=states,
                prompt_attention_mask=mask,
                pooled_prompt_embeds=pooled,
                negative_prompt_embeds=negative_states,
                negative_prompt_attention_mask=negative_mask,
                negative_pooled_prompt_embeds=negative_pooled,
                num_inference_steps=1,
                num_images_per_prompt=2,
                output_type="np",
            ).images

        for count in (1, 2):
            self.assertEqual(run(count).shape, (4, 32, 32, 4))
        for count in (3, 4, 8):
            with self.assertRaisesRegex(ValueError, "Conditioning batch sizes"):
                run(count)

    def test_pipeline_streams_rgb_previews(self):
        pipeline = SolsticePipeline(tiny_transformer().eval(), FlowMatchEulerDiscreteScheduler())
        states, mask, pooled = text_conditioning(1)
        previews = []

        def callback(pipe, step, timestep, tensors):
            previews.append((step, tensors["pred_original_sample"]))
            return tensors

        name = Solstice.PIXEL_PREVIEW_INPUTS[SolsticePipeline]
        pipeline(
            prompt_embeds=states,
            prompt_attention_mask=mask,
            pooled_prompt_embeds=pooled,
            guidance_scale=1,
            num_inference_steps=2,
            callback_on_step_end=callback,
            callback_on_step_end_tensor_inputs=[name],
        )
        self.assertEqual([step for step, _ in previews], [0, 1])
        for _, preview in previews:
            self.assertEqual(preview.shape, (1, 3, 32, 32))
            self.assertLessEqual(preview.abs().max().item(), 1)

    def test_pipeline_rejects_other_sizes(self):
        pipeline = SolsticePipeline(tiny_transformer(), FlowMatchEulerDiscreteScheduler())
        with self.assertRaisesRegex(ValueError, "64x64"):
            pipeline("apple", height=64, width=64)


if __name__ == "__main__":
    unittest.main()
