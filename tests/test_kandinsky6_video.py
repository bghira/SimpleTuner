import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from accelerate import Accelerator
from diffusers import FlowMatchEulerDiscreteScheduler, Kandinsky6Transformer3DModel, PiflowScheduler
from safetensors.torch import save_file
from sdnq.training.tensor import SDNQTensor

from simpletuner.helpers.models.kandinsky6_video import transformer as k6_transformer
from simpletuner.helpers.models.kandinsky6_video.model import Kandinsky6Pipeline, Kandinsky6Video
from simpletuner.helpers.models.kandinsky6_video.transformer import Kandinsky6Transformer
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.training.diffusion_blocks import DiffusionBlocksConfig, DiffusionBlocksController
from simpletuner.helpers.training.internal_guidance import (
    InternalGuidanceRegularizer,
    infer_internal_guidance_output_features,
)
from simpletuner.helpers.training.layersync import LayerSyncRegularizer
from simpletuner.helpers.training.tread import TREADRouter
from simpletuner.helpers.utils.hidden_state_buffer import HiddenStateBuffer

TINY_CONFIG = {
    "in_visual_dim": 2,
    "out_visual_dim": 20,
    "in_text_dim": 16,
    "in_text_dim2": 8,
    "time_dim": 16,
    "patch_size": (1, 2, 2),
    "model_dim": 256,
    "ff_dim": 32,
    "num_text_blocks": 1,
    "num_visual_blocks": 1,
    "axes_dims": (4, 4, 8),
    "in_audio_dim": 4,
    "out_audio_dim": 40,
    "visual_token_type_num_embeddings": 2,
    "text_token_padding": True,
    "fix_modulation": True,
}
KEY = "visual_transformer_blocks.0.video_dec_block.self_attention.to_query.weight"
FORMAT = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}


def write_checkpoint(directory, *, scale_shape=(256, 1), metadata=FORMAT):
    transformer = Kandinsky6Transformer.from_config(TINY_CONFIG)
    config = {**TINY_CONFIG, "quantization_config": {"quant_method": "comfy"}, "is_multimodal": True}
    state = {
        key: value.to(torch.bfloat16) if "modulation" in key else value for key, value in transformer.state_dict().items()
    }
    state[KEY] = torch.randint(-64, 64, state[KEY].shape, dtype=torch.int8, generator=torch.Generator().manual_seed(19))
    state[f"{KEY}_scale"] = torch.full(scale_shape, 0.001)
    state[f"{KEY.removesuffix('.weight')}.comfy_quant"] = torch.tensor(
        list(json.dumps(metadata).encode()), dtype=torch.uint8
    )
    target = Path(directory, "transformer")
    target.mkdir()
    (target / "config.json").write_text(json.dumps(config))
    save_file(state, target / "diffusion_pytorch_model.safetensors")
    return state


class Kandinsky6VideoTests(unittest.TestCase):
    def test_registry_and_frame_alignment(self):
        self.assertEqual(ModelRegistry.get("kandinsky6_video").NAME, Kandinsky6Video.NAME)
        self.assertEqual(Kandinsky6Video.adjust_video_frames(120), 117)
        self.assertEqual(Kandinsky6Video.adjust_video_frames(121), 121)

    def test_config_accepts_alignment_string_from_cli_and_rejects_unaligned_buckets(self):
        model = Kandinsky6Video.__new__(Kandinsky6Video)
        model.config = SimpleNamespace(
            model_type="lora",
            lora_type="standard",
            base_model_precision="no_change",
            weight_dtype=torch.bfloat16,
            aspect_bucket_alignment="16",
            framerate=None,
        )
        model.check_user_config()
        self.assertEqual(model.config.framerate, 24)
        model.config.aspect_bucket_alignment = "24"
        with self.assertRaisesRegex(ValueError, "multiple of 16"):
            model.check_user_config()

    def test_load_preserves_int8_and_matches_regular_hadamard_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            state = write_checkpoint(directory)
            transformer = Kandinsky6Transformer.from_pretrained(directory)
        self.assertFalse(any(tensor.is_meta for tensor in transformer.parameters()))
        self.assertFalse(any(tensor.is_meta for tensor in transformer.buffers()))
        self.assertEqual(transformer.video_time_embeddings.timestep_embedder.linear_1.weight.dtype, torch.float32)
        self.assertEqual(transformer.out_layer.modulation.out_layer.weight.dtype, torch.bfloat16)
        layer = transformer.get_submodule(KEY.removesuffix(".weight"))
        self.assertIsInstance(layer.weight, SDNQTensor)
        self.assertFalse(layer.weight.requires_grad)
        torch.testing.assert_close(layer.weight.weight, state[KEY])
        h4 = torch.ones(4, 4) - 2 * torch.eye(4).flip(1)
        h256 = torch.kron(torch.kron(h4, h4), torch.kron(h4, h4)) / 16
        x = torch.linspace(-1, 1, 256, dtype=torch.bfloat16).reshape(1, -1)
        reference = torch.nn.functional.linear(
            x, ((state[KEY].float() * state[f"{KEY}_scale"]) @ h256).bfloat16(), layer.bias
        )
        torch.testing.assert_close(layer(x), reference, atol=0.004, rtol=0.02)

    def test_loader_rejects_a_scalar_scale_even_with_convrot_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            write_checkpoint(directory, scale_shape=(1,))
            with self.assertRaisesRegex(ValueError, "one scale per row"):
                Kandinsky6Transformer.from_pretrained(directory)

    @staticmethod
    def video_inputs():
        return dict(
            hidden_states=torch.randn(2, 2, 4, 4, 5),
            encoder_hidden_states=torch.randn(2, 4, 16),
            pooled_projections=torch.randn(2, 8),
            timestep=torch.tensor([400.0, 600.0]),
            encoder_attention_mask=torch.tensor([[True, True, False, False], [True, True, True, False]]),
        )

    def training_fixture(self, **config):
        model = Kandinsky6Video.__new__(Kandinsky6Video)
        model.accelerator = Accelerator(cpu=True)
        model.config = SimpleNamespace(weight_dtype=torch.float32, controlnet=False, **config)
        model.model = Kandinsky6Transformer.from_config({**TINY_CONFIG, "num_visual_blocks": 2})
        video = torch.randn(2, 2, 2, 4, 4)
        text = self.video_inputs()
        batch = {
            "latents": video,
            "input_noise": torch.randn_like(video),
            "timesteps": torch.tensor([300.0, 600.0]),
            "sigmas": torch.tensor([0.3, 0.6]),
            "audio_latent_batch": torch.randn(2, 4, 6),
            "conditioning_latents": [video[:, :, :1], video[:, :, -1:]],
            "encoder_hidden_states": text["encoder_hidden_states"],
            "added_cond_kwargs": {"text_embeds": text["pooled_projections"]},
            "encoder_attention_mask": text["encoder_attention_mask"],
        }
        return model, batch

    def test_joint_mixflow_uses_same_interpolation_sigma_for_audio_and_video(self):
        model, batch = self.training_fixture(mixflow_enabled=True, mixflow_gamma=0.8)
        with patch("torch.rand_like", return_value=torch.full((2,), 0.5)):
            model._prepare_flow_noisy_latents(batch)
        model.prepare_batch_conditions(batch, {})
        torch.testing.assert_close(batch["mixflow_interpolation_sigmas"], torch.tensor([0.58, 0.76]))
        torch.testing.assert_close(batch["timesteps"], torch.tensor([300.0, 600.0]))
        sigma = batch["mixflow_interpolation_sigmas"].view(2, 1, 1)
        torch.testing.assert_close(batch["audio_noisy_latents"], batch["audio_latents"].lerp(batch["audio_noise"], sigma))
        torch.testing.assert_close(
            batch["noisy_latents"], batch["latents"].lerp(batch["input_noise"], sigma.view(2, 1, 1, 1, 1))
        )

    def test_self_flow_uses_tokenwise_video_time_and_scalar_audio_time_for_student_and_teacher(self):
        model, batch = self.training_fixture(crepa_self_flow_mask_ratio=0.5)
        model.model = Kandinsky6Transformer.from_config({**TINY_CONFIG, "cross_gates": True, "ca_rope": True})
        model.model.enable_self_flow()
        model.model.set_router(
            TREADRouter(seed=7, device="cpu"), [{"start_layer_idx": 0, "end_layer_idx": 0, "selection_ratio": 0.25}]
        )
        model.model.enable_gradient_checkpointing()
        # Cached masks and pooled vectors can have a singleton prompt dimension.
        collated = model.collate_prompt_embeds(
            [
                {
                    "prompt_embeds": text.unsqueeze(0),
                    "pooled_prompt_embeds": pooled.unsqueeze(0),
                    "attention_masks": mask.unsqueeze(0),
                }
                for text, pooled, mask in zip(
                    batch["encoder_hidden_states"],
                    batch["added_cond_kwargs"]["text_embeds"],
                    batch["encoder_attention_mask"],
                )
            ]
        )
        batch["encoder_hidden_states"] = collated["prompt_embeds"]
        batch["added_cond_kwargs"]["text_embeds"] = collated["pooled_prompt_embeds"]
        batch["encoder_attention_mask"] = collated["attention_masks"]
        teacher_sigma = torch.tensor([0.2, 0.6])
        model.sample_flow_sigmas = Mock(return_value=(torch.tensor([0.2, 0.8]), torch.tensor([200.0, 800.0])))
        model._prepare_crepa_self_flow_batch(batch, {})
        model.prepare_batch_conditions(batch, {})
        torch.testing.assert_close(batch["audio_timesteps"], torch.tensor([300.0, 600.0]))
        torch.testing.assert_close(batch["crepa_teacher_audio_timesteps"], teacher_sigma * 1000)
        torch.testing.assert_close(
            batch["crepa_teacher_audio_noisy_latents"],
            batch["audio_latents"].lerp(batch["audio_noise"], teacher_sigma.view(2, 1, 1)),
        )
        self.assertEqual(batch["timesteps"].shape, (2, 8))
        student_output = model.model_predict(batch)
        teacher = model._build_crepa_teacher_batch(batch, SimpleNamespace(teacher_block_index=1))
        with torch.no_grad():
            teacher_output = model.model_predict(teacher)
        student_output["model_prediction"].square().mean().backward()
        for output in (student_output, teacher_output):
            self.assertEqual(output["model_prediction"].shape, batch["latents"].shape)
            self.assertEqual(output["audio_prediction"].shape, batch["audio_latents"].shape)

    @unittest.skipUnless(
        torch.cuda.is_available() or torch.backends.mps.is_available(), "Accelerator required for block swap"
    )
    def test_self_flow_teacher_forward_preserves_musubi_checkpoint_replay(self):
        from peft import LoraConfig

        device = "cuda" if torch.cuda.is_available() else "mps"
        config = {**TINY_CONFIG, "num_visual_blocks": 2, "cross_gates": True, "ca_rope": True}
        model = Kandinsky6Transformer.from_config(config)
        model.add_adapter(LoraConfig(r=2, target_modules=["video_dec_block.self_attention.to_query"]))
        model.to(device)
        model.enable_self_flow()
        model.enable_gradient_checkpointing()
        model.configure_block_swap(1, "cpu")
        inputs = {key: value.to(device) for key, value in self.video_inputs().items()}
        inputs["audio_hidden_states"] = torch.randn(2, 6, 4, device=device)
        clip_time = inputs["timestep"]
        student = model(
            **dict(inputs, timestep=clip_time[:, None].expand(-1, 8), text_timestep=clip_time, audio_timestep=clip_time)
        )
        with torch.no_grad():
            model(**inputs)
        student.sample.square().mean().backward()
        query = model.visual_transformer_blocks[-1].video_dec_block.self_attention.to_query
        self.assertTrue(query.lora_B["default"].weight.grad.isfinite().all())

    def test_internal_guidance_preserves_piflow_grid_spacing_and_reference_outputs(self):
        model, batch = self.training_fixture(internal_guidance_enabled=True, internal_guidance_block_index=1)
        model._init_internal_guidance_regularizer()
        self.assertEqual(infer_internal_guidance_output_features(model.model), 8)
        self.assertIn(InternalGuidanceRegularizer.MODULE_NAME, model.get_lora_save_layers())
        latents, roles, rope, _ = model._video_inputs(batch["latents"], batch["conditioning_latents"], None)
        kwargs = {
            **self.video_inputs(),
            "hidden_states": latents,
            "visual_token_type_ids": roles,
            "visual_rope_pos": rope,
            "audio_hidden_states": batch["audio_latent_batch"].transpose(1, 2),
        }
        with torch.no_grad():
            original = model.model(**kwargs)
            with model.internal_guidance_regularizer.inference_context(scale=1.5):
                guided = model.model(**kwargs)
        frames = batch["latents"].shape[2]
        original_grid = original.sample.unflatten(-1, (10, 2))
        expected_grid = original_grid.clone()
        expected_grid[:, :frames] += 0.5 * original_grid[:, :frames, ..., -1:, :]
        torch.testing.assert_close(guided.sample, expected_grid.flatten(-2))
        torch.testing.assert_close(guided.audio_sample, original.audio_sample)

    def test_slider_targets_known_kandinsky_modules_for_both_modalities(self):
        from peft import LoraConfig

        model, _ = self.training_fixture(slider_lora_target=True, lora_type="standard")
        model._data_has_audio = True
        targets = model.get_lora_target_layers()
        all_paths = [name for name, _ in model.model.named_modules()]
        self.assertTrue(all(any(path.endswith(target) for path in all_paths) for target in targets))
        self.assertFalse(any("cross_attention" in target for target in targets))
        model.model.add_adapter(LoraConfig(r=2, target_modules=targets))
        trained = [name for name, value in model.model.named_parameters() if value.requires_grad]
        self.assertTrue(any("audio_time_embeddings.timestep_embedder.linear_1.lora_A" in name for name in trained))
        self.assertTrue(any("video_dec_block.self_attention.to_query.lora_A" in name for name in trained))

    def test_training_forward_matches_stock_video_and_audio(self):
        ours = Kandinsky6Transformer.from_config(TINY_CONFIG)
        upstream = Kandinsky6Transformer3DModel.from_config(TINY_CONFIG)
        upstream.load_state_dict(ours.state_dict())
        kwargs = self.video_inputs()
        for audio in (None, torch.randn(2, 6, 4)):
            actual = ours(**kwargs, audio_hidden_states=audio)
            expected = upstream(**kwargs, audio_hidden_states=audio)
            torch.testing.assert_close(actual.sample, expected.sample)
            torch.testing.assert_close(actual.audio_sample, expected.audio_sample)

    def test_checkpoint_backends_preserve_audio_video_outputs_and_gradients(self):
        config = {**TINY_CONFIG, "num_visual_blocks": 2}
        reference = Kandinsky6Transformer.from_config(config)
        inputs = {**self.video_inputs(), "audio_hidden_states": torch.randn(2, 6, 4)}
        expected = reference(**inputs)
        (expected.sample.square().mean() + expected.audio_sample.square().mean()).backward()
        for backend in ("torch", "torch-ffn", "unsloth", "unsloth-ffn"):
            with self.subTest(backend=backend):
                model = Kandinsky6Transformer.from_config(config)
                model.load_state_dict(reference.state_dict())
                model.set_gradient_checkpointing_offload_attention(True)
                with (
                    patch.object(
                        k6_transformer, "offloaded_checkpoint", wraps=k6_transformer.offloaded_checkpoint
                    ) as offload,
                    patch.object(
                        k6_transformer, "activation_offload_context", wraps=k6_transformer.activation_offload_context
                    ) as attention_offload,
                ):
                    model.set_gradient_checkpointing_backend(backend)
                    model.enable_gradient_checkpointing()
                    actual = model(**inputs)
                    torch.testing.assert_close(actual.sample, expected.sample)
                    torch.testing.assert_close(actual.audio_sample, expected.audio_sample)
                    (actual.sample.square().mean() + actual.audio_sample.square().mean()).backward()
                    expected_attention = {f"{stream}_text_transformer_blocks.0.attn" for stream in ("video", "audio")}
                    for index in range(2):
                        expected_attention.update(
                            f"visual_transformer_blocks.{index}.{part}"
                            for part in (
                                "video_dec_block.self_attention",
                                "video_dec_block.cross_attention",
                                "audio_dec_block.self_attention",
                                "audio_dec_block.cross_attention",
                                "va_cross_attention",
                                "av_cross_attention",
                            )
                        )
                    self.assertEqual({call.kwargs["label"] for call in attention_offload.call_args_list}, expected_attention)
                    if backend.endswith("-ffn"):
                        self.assertEqual(attention_offload.call_count, len(expected_attention))
                    self.assertEqual(offload.call_count, {"unsloth": 4, "unsloth-ffn": 6}.get(backend, 0))
                self.assertEqual(model.state_dict().keys(), reference.state_dict().keys())
                for name, param in model.named_parameters():
                    torch.testing.assert_close(
                        param.grad, reference.get_parameter(name).grad, msg=lambda msg: f"{name}: {msg}"
                    )

    def test_ffn_checkpoint_selection_follows_interval_stride_and_disable(self):
        model = Kandinsky6Transformer.from_config({**TINY_CONFIG, "num_visual_blocks": 3})
        model.set_gradient_checkpointing_backend("torch-ffn")
        model.set_gradient_checkpointing_interval(2)
        model.enable_gradient_checkpointing()
        video_ffns = [block.video_dec_block.feed_forward for block in model.visual_transformer_blocks]

        def selected():
            return [getattr(ffn, "_checkpoint_fn", None) is not None for ffn in video_ffns]

        # Video blocks follow one text block in the checkpoint index.
        self.assertEqual(selected(), [False, True, False])
        model.set_gradient_checkpointing_segment_stride(4)
        self.assertEqual(selected(), [True, False, False])
        model.disable_gradient_checkpointing()
        self.assertEqual(selected(), [False, False, False])
        model.enable_gradient_checkpointing()
        self.assertEqual(selected(), [True, False, False])
        model.set_gradient_checkpointing_backend("torch")
        self.assertEqual(selected(), [False, False, False])
        self.assertTrue(model._checkpoint_block(1))

    def test_attention_offload_can_run_without_checkpointing_and_be_disabled(self):
        model = Kandinsky6Transformer.from_config(TINY_CONFIG)
        attention = model.visual_transformer_blocks[0].video_dec_block.self_attention
        original_type, processor = type(attention), attention.processor
        with patch.object(
            k6_transformer, "activation_offload_context", wraps=k6_transformer.activation_offload_context
        ) as offload:
            model.set_gradient_checkpointing_offload_attention(True)
            self.assertIs(attention, model.visual_transformer_blocks[0].video_dec_block.self_attention)
            self.assertIs(attention.processor, processor)
            model(**self.video_inputs()).sample.square().mean().backward()
            self.assertEqual(offload.call_count, 3)
            with torch.no_grad():
                model(**self.video_inputs())
            self.assertEqual(offload.call_count, 3)
            model.set_gradient_checkpointing_offload_attention(False)
            self.assertIs(type(attention), original_type)
            model(**self.video_inputs())
            self.assertEqual(offload.call_count, 3)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA for actual activation transfers")
    def test_activation_offload_moves_saved_tensors_to_cpu_in_each_cuda_mode(self):
        from simpletuner.helpers.training.offloaded_gradient_checkpointer import CPUOffloadHooks

        inputs = {key: value.cuda() for key, value in self.video_inputs().items()}
        inputs["audio_hidden_states"] = torch.randn(2, 6, 4, device="cuda")
        original_copy = CPUOffloadHooks._copy_to_cpu
        for backend, attention, checkpointing in (
            ("unsloth", False, True),
            ("unsloth-ffn", False, True),
            ("torch-ffn", True, True),
            ("torch", True, False),
        ):
            with self.subTest(backend=backend, attention=attention, checkpointing=checkpointing):
                model = Kandinsky6Transformer.from_config(TINY_CONFIG).cuda()
                model.set_gradient_checkpointing_backend(backend)
                model.set_gradient_checkpointing_offload_attention(attention)
                if checkpointing:
                    model.enable_gradient_checkpointing()
                moved = []

                def track(hooks, tensor):
                    result = original_copy(hooks, tensor)
                    moved.append((tensor.device.type, result[0].device.type))
                    return result

                with patch.object(CPUOffloadHooks, "_copy_to_cpu", track):
                    output = model(**inputs)
                    (output.sample.square().mean() + output.audio_sample.square().mean()).backward()
                self.assertIn(("cuda", "cpu"), moved)
                self.assertTrue(model.get_parameter(KEY).grad.isfinite().all())

    def test_fp32_teacher_latents_can_enter_a_bf16_transformer(self):
        with tempfile.TemporaryDirectory() as directory:
            write_checkpoint(directory)
            transformer = Kandinsky6Transformer.from_pretrained(directory)
            inputs = self.video_inputs()
            self.assertEqual(inputs["hidden_states"].dtype, torch.float32)
            prediction = transformer(**inputs).sample
            self.assertEqual(prediction.dtype, torch.bfloat16)
            self.assertTrue(prediction.isfinite().all())

    def test_batch_tread_checkpointing_and_layersync_restore_video_grid(self):
        model = Kandinsky6Transformer.from_config({**TINY_CONFIG, "num_visual_blocks": 2})
        model.enable_gradient_checkpointing()
        model.set_router(TREADRouter(seed=7, device="cpu"), [dict(start_layer_idx=0, end_layer_idx=1, selection_ratio=0.5)])
        keep = torch.zeros((2, 8), dtype=torch.bool)
        keep[0, 0] = True
        keep[1, -1] = True
        capture = HiddenStateBuffer(capture_layers={0, 1})
        result = model(**self.video_inputs(), force_keep_mask=keep, hidden_states_buffer=capture).sample
        self.assertEqual(result.shape, (2, 2, 4, 4, 20))
        self.assertEqual(capture["layer_0"].shape, (2, 2, 4, 256))
        regularizer = LayerSyncRegularizer(
            SimpleNamespace(layersync_enabled=True, layersync_student_block=0, layersync_teacher_block=1)
        )
        loss, logs = regularizer.compute_loss(capture)
        self.assertIn("layersync_loss", logs)
        (loss + result.square().mean()).backward()
        self.assertTrue(
            model.visual_transformer_blocks[0].video_dec_block.self_attention.to_query.weight.grad.isfinite().all()
        )

    def test_tokenwise_time_reduces_to_single_time_when_uniform(self):
        transformer = Kandinsky6Transformer.from_config(TINY_CONFIG).eval()
        inputs = self.video_inputs()
        timestep = inputs.pop("timestep")
        baseline = transformer(**inputs, timestep=timestep).sample
        actual = transformer(**inputs, timestep=timestep[:, None].expand(-1, 8), text_timestep=timestep).sample
        torch.testing.assert_close(actual, baseline, atol=1e-5, rtol=1e-5)

    def test_plain_flow_cfg_and_distillation_embeddings(self):
        transformer = Kandinsky6Transformer.from_config({**TINY_CONFIG, "out_visual_dim": 2})
        transformer.enable_flowmap_time_conditioning()
        transformer.enable_time_sign_conditioning()
        inputs = self.video_inputs()
        inputs["encoder_attention_mask"] = None
        example = transformer(**inputs, timestep_sign=torch.tensor([1, -1]), r_timestep=torch.tensor([100.0, 200.0])).sample
        example.square().mean().backward()
        self.assertGreater(transformer.time_sign_embedding.weight.grad.abs().sum().item(), 0)
        self.assertGreater(transformer.delta_time_embed.timestep_embedder.linear_1.weight.grad.abs().sum().item(), 0)
        front = Kandinsky6Video.__new__(Kandinsky6Video)
        front.config = SimpleNamespace(framerate=24, validation_num_video_frames=5)
        kwargs = front.update_pipeline_call_kwargs({"guidance_scale": 1.0, "guidance_scale_real": 2.0})
        self.assertEqual(kwargs["guidance_scale"], 2.0)
        pipeline = Kandinsky6Pipeline(transformer.eval(), None, None, None, None, None, FlowMatchEulerDiscreteScheduler())
        with patch.object(transformer, "forward", wraps=transformer.forward) as forward:
            output = pipeline(
                height=32,
                width=32,
                num_inference_steps=2,
                output_type="latent",
                prompt_embeds=inputs["encoder_hidden_states"],
                pooled_prompt_embeds=inputs["pooled_projections"],
                negative_prompt_embeds=torch.zeros_like(inputs["encoder_hidden_states"]),
                negative_pooled_prompt_embeds=torch.zeros_like(inputs["pooled_projections"]),
                **kwargs,
            )
        self.assertTrue(pipeline.do_classifier_free_guidance)
        self.assertTrue(output.frames.isfinite().all())
        self.assertEqual(forward.call_count, 4)
        self.assertTrue(forward.call_args_list[1].kwargs["encoder_hidden_states"].eq(0).all())

    def test_first_and_last_latents_keep_both_references_in_tread(self):
        foundation = Kandinsky6Video.__new__(Kandinsky6Video)
        foundation.config = SimpleNamespace()
        foundation.accelerator = Accelerator(cpu=True)
        foundation.model = Kandinsky6Transformer.from_config(TINY_CONFIG)
        noisy = torch.randn(2, 2, 3, 4, 4)
        first, last = torch.randn_like(noisy[:, :, :1]), torch.randn_like(noisy[:, :, :1])
        inputs, roles, rope, keep = foundation._video_inputs(noisy, [first, last], None)
        torch.testing.assert_close(inputs[:, 3, ..., :2], first[:, :, 0].permute(0, 2, 3, 1))
        torch.testing.assert_close(inputs[:, 4, ..., :2], last[:, :, 0].permute(0, 2, 3, 1))
        self.assertEqual(rope[0].tolist(), [0, 1, 2, 0, 2])
        self.assertEqual(roles[0].tolist(), [0, 0, 0, 1, 1])
        self.assertTrue(keep[:, -8:].all())
        self.assertFalse(keep[:, :-8].any())

    def test_first_and_last_images_condition_validation_without_leaking_hooks(self):
        transformer = Kandinsky6Transformer.from_config({**TINY_CONFIG, "out_visual_dim": 2}).eval()
        pipeline = Kandinsky6Pipeline(transformer, None, None, None, None, None, FlowMatchEulerDiscreteScheduler())
        inputs = self.video_inputs()
        first, last = object(), object()

        def encode(image, height, width, device, dtype, *_):
            value = 1 if image is first else 2
            factor = pipeline.vae_scale_factor_spatial
            return torch.full((1, height // factor, width // factor, 2), value, device=device, dtype=dtype)

        with (
            patch.object(pipeline, "encode_image", side_effect=encode) as encode_image,
            patch.object(transformer, "forward", wraps=transformer.forward) as forward,
        ):
            output = pipeline(
                image=(first, last),
                height=32,
                width=32,
                num_frames=5,
                guidance_scale=1.0,
                num_inference_steps=2,
                sample_audio=False,
                output_type="latent",
                prompt_embeds=inputs["encoder_hidden_states"][:1],
                pooled_prompt_embeds=inputs["pooled_projections"][:1],
            )
        self.assertEqual(encode_image.call_count, 2)
        self.assertEqual(forward.call_count, 2)
        for call in forward.call_args_list:
            self.assertEqual(call.kwargs["visual_rope_pos"][0].tolist(), [0, 1, 0, 1])
            self.assertEqual(call.kwargs["visual_token_type_ids"].tolist(), [[0, 0, 1, 1]])
            self.assertTrue((call.kwargs["hidden_states"][:, -1, ..., :2] == 2).all())
        self.assertEqual(output.frames.shape[1], 2)
        self.assertFalse(transformer._forward_pre_hooks)
        self.assertFalse(transformer._forward_hooks)

    def test_block_swap_streams_only_managed_visual_block(self):
        transformer = Kandinsky6Transformer.from_config({**TINY_CONFIG, "num_visual_blocks": 2})
        transformer.configure_block_swap(1, "cpu")
        self.assertEqual(transformer._musubi_block_swap.block_indices, {1})
        manager = Mock()
        manager.is_managed_block.side_effect = lambda index: index == 1
        transformer._musubi_block_swap = manager
        transformer(**self.video_inputs())
        manager.stream_in.assert_called_once_with(
            transformer.visual_transformer_blocks[1], torch.device("cpu"), checkpointed=False
        )
        manager.stream_out.assert_called_once_with(transformer.visual_transformer_blocks[1])

    def test_diffusion_blocks_clips_tread_routes_to_physical_layer_indices(self):
        transformer = Kandinsky6Transformer.from_config({**TINY_CONFIG, "num_visual_blocks": 3})
        transformer.set_router(
            TREADRouter(seed=4, device=torch.device("cpu")),
            [{"start_layer_idx": 0, "end_layer_idx": 2, "selection_ratio": 0.5}],
        )
        controller = DiffusionBlocksController(transformer, DiffusionBlocksConfig(layers_per_block=1))
        controller.set_training_block(1)
        self.assertEqual(transformer._tread_routes, [{"start_layer_idx": 1, "end_layer_idx": 1, "selection_ratio": 0.5}])
        buffer = HiddenStateBuffer()
        transformer(**self.video_inputs(), hidden_states_buffer=buffer, capture_video_frames=2)
        self.assertIsNone(buffer.get("layer_0"))
        self.assertEqual(buffer["layer_1"].shape, (2, 2, 4, 256))
        self.assertIsNone(buffer.get("layer_2"))

    def test_xm_expands_reference_latents_and_selects_a_video_prediction(self):
        model = Kandinsky6Video.__new__(Kandinsky6Video)
        model.config = SimpleNamespace()
        model.xm_config = SimpleNamespace(enabled=True, candidate_count=2, training_target="noise", selection_scope="sample")
        model.model = Kandinsky6Transformer.from_config(TINY_CONFIG)
        model.accelerator = Accelerator(cpu=True)
        mocked_inputs = self.video_inputs()
        latents = torch.randn(2, 2, 2, 4, 4)
        batch = {
            "latents": latents,
            "noisy_latents": latents,
            "conditioning_latents": [latents[:, :, :1]],
            "sigmas": torch.tensor([0.5, 0.5]),
            "timesteps": torch.tensor([500.0, 500.0]),
            "encoder_hidden_states": mocked_inputs["encoder_hidden_states"],
            "encoder_attention_mask": mocked_inputs["encoder_attention_mask"],
            "added_cond_kwargs": {"text_embeds": mocked_inputs["pooled_projections"]},
        }
        output = model.model_predict(batch)
        self.assertEqual(output["model_prediction"].shape, (4, 2, 2, 4, 4))
        self.assertEqual(output["xm_candidate_count"], 2)
        torch.testing.assert_close(batch["conditioning_latents"][0][2:], latents[:, :, :1])
        loss, _ = model.loss_with_logs(batch, output, apply_conditioning_mask=False)
        self.assertTrue(loss.isfinite())
        self.assertEqual(output["model_prediction"].shape, latents.shape)

    def test_video_lora_updates_and_validates_with_piflow(self):
        from peft import LoraConfig, get_peft_model_state_dict

        with tempfile.TemporaryDirectory() as directory:
            write_checkpoint(directory)
            transformer = Kandinsky6Transformer.from_pretrained(directory)
            transformer.add_adapter(LoraConfig(r=2, target_modules=Kandinsky6Video.DEFAULT_LORA_TARGET))
            transformer.train()
            transformer.enable_gradient_checkpointing()
            trainable = {name: weight for name, weight in transformer.named_parameters() if weight.requires_grad}
            before = {name: weight.detach().clone() for name, weight in trainable.items()}
            optimizer = torch.optim.SGD(trainable.values(), lr=0.1)
            model = Kandinsky6Video.__new__(Kandinsky6Video)
            model.config = SimpleNamespace(framerate=24, validation_num_video_frames=6)
            model.model = transformer
            model.accelerator = Accelerator(cpu=True)
            model.piflow_scheduler = PiflowScheduler(n_grid=10)
            noisy_latents = torch.randn(1, 2, 2, 4, 4, dtype=torch.bfloat16)
            prompt_embeds = torch.randn(1, 3, 16, dtype=torch.bfloat16)
            mask = torch.tensor([[True, True, False]])
            pooled = torch.randn(1, 8, dtype=torch.bfloat16)
            result = model.model_predict(
                {
                    "noisy_latents": noisy_latents,
                    "encoder_hidden_states": prompt_embeds,
                    "encoder_attention_mask": mask,
                    "added_cond_kwargs": {"text_embeds": pooled},
                    "timesteps": torch.tensor([500.0]),
                }
            )["model_prediction"]
            self.assertEqual(result.shape, noisy_latents.shape)
            result.float().square().mean().backward()
            optimizer.step()
            self.assertTrue(any(not torch.equal(before[name], weight) for name, weight in trainable.items()))
            self.assertTrue(all("lora_" in name for name in trainable))
            Kandinsky6Pipeline.save_lora_weights(directory, transformer_lora_layers=get_peft_model_state_dict(transformer))
            self.assertTrue(Path(directory, "pytorch_lora_weights.safetensors").is_file())

            pipeline = Kandinsky6Pipeline(transformer.eval(), None, None, None, None, None, PiflowScheduler(n_grid=10))
            embeddings = model.convert_text_embed_for_pipeline(
                {"prompt_embeds": prompt_embeds, "attention_masks": mask, "pooled_prompt_embeds": pooled}
            )
            self.assertEqual(embeddings["prompt_embeds"].shape, (1, 2, 16))
            kwargs = model.update_pipeline_call_kwargs({**embeddings, "guidance_scale": 5.0})
            self.assertEqual(kwargs["num_frames"], 5)
            output = pipeline(height=32, width=32, num_inference_steps=2, output_type="latent", **kwargs)
            self.assertEqual(output.frames.shape, noisy_latents.shape)
            self.assertTrue(output.frames.isfinite().all())
            self.assertIsNone(output.audio)


if __name__ == "__main__":
    unittest.main()
