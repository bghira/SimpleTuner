import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from peft import LoraConfig

from simpletuner.helpers.distillation.anyflow2.distiller import AnyFlow2Distiller
from simpletuner.helpers.distillation.anyflow2.scheduler import AnyFlow2EulerScheduler, NativeAnyFlow2EulerScheduler
from simpletuner.helpers.models.anyflow2 import (
    NativeIntervalProjection,
    install_native_projections,
    native_adapter_targets,
    native_interval,
)


class NativeAnyFlow2Tests(unittest.TestCase):
    def run_objective(self, model, family, raw_batch, *, prepared=False, guidance=1.0):
        config = {
            "num_horizon_basis": 4,
            "shift": 2.0,
            "dm_warmup_iters": 0,
            "model_family": family,
            "guidance_scale": guidance,
        }
        model.config.model_type = "lora"
        model.config.lora_type = "standard"
        model.config.model_family = family
        model.accelerator.process_index = 0
        model.accelerator.num_processes = 1
        model.accelerator.gradient_accumulation_steps = 1
        model.accelerator.is_main_process = True
        model.get_trained_component = lambda unwrap_model=True: model.model
        model.unwrap_model = lambda model=None, **kwargs: model
        component = model.model.requires_grad_(False)
        AnyFlow2Distiller.prepare_model_for_adapter(model, config)
        component.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=native_adapter_targets(component, ["to_q"])))
        component.enable_gradient_checkpointing()
        distiller = AnyFlow2Distiller(model, config=config, noise_scheduler=AnyFlow2EulerScheduler())
        distiller.initialize_training()
        distiller.prepare_optimizers_after_wrap()
        state = {"global_step": 0}
        batch = raw_batch if prepared else model.prepare_batch(raw_batch, state)
        import numpy as np

        batch["filepaths"] = [np.str_("example")]
        batch["prompts"] = [np.str_("a test prompt")] * len(batch["latents"])
        batch["data_backend_id"] = "native-test"
        batch = distiller.prepare_batch(batch, model, state)
        self.assertEqual(tuple(batch["generator_state"].latents.shape), tuple(batch["latents"].shape))
        heads = [m for m in component.modules() if isinstance(m, NativeIntervalProjection)]
        optimizer = torch.optim.AdamW(p for p in component.parameters() if p.requires_grad)
        initial = [h.basis_proj.lora_B[distiller.student_adapter].weight.detach().clone() for h in heads]
        loss, logs = distiller.compute_training_objective(batch)
        self.assertIn("anyflow2_distribution_loss", logs)
        loss.backward()
        self.assertTrue(any(h.basis_proj.lora_B[distiller.student_adapter].weight.grad is not None for h in heads))
        optimizer.step()
        self.assertTrue(
            any(not torch.equal(w, h.basis_proj.lora_B[distiller.student_adapter].weight) for w, h in zip(initial, heads))
        )
        result = distiller.discriminator_step(batch)
        self.assertTrue(torch.isfinite(torch.tensor(result["anyflow2_fake_loss"])))
        self.assertTrue(any(p.abs().sum() > 0 for name, p in distiller.fake_params.items() if "basis_proj.lora_B" in name))
        with tempfile.TemporaryDirectory() as directory:
            distiller.on_save_checkpoint(1, directory)
            expected = distiller.carries.copy()
            distiller.carries.clear()
            distiller.on_load_checkpoint(directory)
            self.assertEqual(expected.keys(), distiller.carries.keys())
            for key in expected:
                torch.testing.assert_close(distiller.carries[key][0], expected[key][0])
        return distiller

    def test_dense_hdit_plus_resumes_pixel_trajectory_across_aspect_ratios(self):
        self._check_hdit_plus_trajectory(coarse_loops=2)

    def test_hdit_plus_resumes_pixel_trajectory_across_aspect_ratios(self):
        self._check_hdit_plus_trajectory(expert_sigma_boundaries=(0.5,), expert_routing="fixed")

    def _check_hdit_plus_trajectory(self, **architecture):
        from simpletuner.helpers.models.hdit_plus.model import HDiTPlus
        from simpletuner.helpers.models.hdit_plus.transformer import HDiTPlusTransformer2DModel
        from tests.test_hdit_plus import reference_neighborhood

        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(xm_enabled=False, controlnet=False, distillation_method="anyflow2")
        family.accelerator = SimpleNamespace(device=torch.device("cpu"))
        family.crepa_regularizer = None
        family.model = HDiTPlusTransformer2DModel(
            width_multiplier=1,
            local_depth=1,
            coarse_depth=1,
            pixel_size=4,
            **architecture,
        )
        for expert in getattr(family.model, "experts", [family.model]):
            torch.nn.init.normal_(expert.rgb_out.weight, std=0.01)
        batch = dict(
            latents=torch.zeros(2, 3, 24, 32),
            noisy_latents=torch.randn(2, 3, 24, 32),
            noise=torch.randn(2, 3, 24, 32),
            sigmas=torch.ones(2),
            timesteps=torch.ones(2),
            pixel_size=torch.tensor([2, 4]),
            hdit_conditioning=(None, None, None, None),
        )
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            distiller = self.run_objective(family, "hdit_plus", batch, prepared=True)
            batch["latents"] = torch.zeros(2, 3, 32, 24)
            for i in range(1, 4):
                prepared = distiller.prepare_batch(batch, family, {"global_step": i})
                state = prepared["generator_state"]
                self.assertEqual(tuple(state.latents.shape), (2, 3, 24, 32))
                self.assertEqual(state.index, i)
                loss, logs = distiller.compute_training_objective(prepared)
                total, count = logs["progress_loss_totals"]["hdit_endpoint_grid_loss"]
                self.assertEqual(count.item(), 2 if i == 3 else 0)
                expected = logs["anyflow2_trajectory_loss"] + logs["anyflow2_distribution_loss"]
                self.assertAlmostEqual(
                    loss.item(), expected + family.ANYFLOW_ENDPOINT_GRID_WEIGHT * total.item() / 2, places=5
                )
            next_batch = distiller.prepare_batch(batch, family, {"global_step": 4})
            self.assertEqual(tuple(next_batch["generator_state"].latents.shape), (2, 3, 32, 24))

    def test_qwen_edit_keeps_reference_tokens(self):
        from simpletuner.helpers.models.qwen_image.transformer import QwenImageTransformer2DModel
        from tests.test_qwen_edit import TestableQwenImage

        transformer = QwenImageTransformer2DModel(
            in_channels=16,
            out_channels=4,
            num_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=8,
            axes_dims_rope=(4, 6, 6),
        )
        model = TestableQwenImage(None, transformer, None, model_flavour="edit-v2")
        x = torch.randn(2, 4, 4, 4)
        prompt = torch.randn(2, 3, 8)
        refs = [[torch.randn(4, 4, 4)] for _ in range(2)]
        batch = dict(
            noisy_latents=x,
            latents=x,
            noise=torch.randn_like(x),
            sigmas=torch.ones(2),
            timesteps=torch.ones(2),
            prompt_embeds=prompt,
            encoder_hidden_states=prompt,
            control_latent_list=refs,
        )
        distiller = self.run_objective(model, "qwen_image", batch, prepared=True)
        for _, cond, _ in distiller.carries.values():
            torch.testing.assert_close(cond["model_inputs"]["control_latent_list"][1][0], refs[1][0])

    def test_qwen_21_guided_packed_batch(self):
        from simpletuner.helpers.models.qwen_image.model import QwenImage
        from tests.test_qwen_image_21 import QwenImage21Tests

        model = QwenImage.__new__(QwenImage)
        model.model = QwenImage21Tests().make_transformer(num_layers=1)
        model.config = SimpleNamespace(model_flavour="v2.1", weight_dtype=torch.float32)
        model.accelerator = SimpleNamespace(device=torch.device("cpu"))
        x = torch.randn(2, 4, 2, 4)
        prompt = torch.randn(2, 5, 8)
        self.run_objective(
            model,
            "qwen_image",
            dict(
                latents=x,
                noisy_latents=x,
                noise=torch.randn_like(x),
                sigmas=torch.ones(2),
                timesteps=torch.ones(2),
                prompt_embeds=prompt,
                encoder_hidden_states=prompt,
                negative_encoder_hidden_states=torch.zeros_like(prompt),
                encoder_attention_mask=torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]),
            ),
            prepared=True,
            guidance=2.0,
        )

    def test_wan_ti2v_keeps_first_frame_and_token_times(self):
        from simpletuner.helpers.models.wan.model import Wan
        from simpletuner.helpers.models.wan.transformer import WanTransformer3DModel

        model = Wan.__new__(Wan)
        model.model = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=16,
            in_channels=2,
            out_channels=2,
            text_dim=8,
            freq_dim=16,
            ffn_dim=32,
            num_layers=1,
        )
        model.config = SimpleNamespace(model_flavour="ti2v-5b-2.2", weight_dtype=torch.float32, tread_config=None)
        model.accelerator = SimpleNamespace(device=torch.device("cpu"))
        model._wan_expand_timesteps = True
        x = torch.randn(2, 2, 2, 4, 4)

        def verify_anchor(module, args, kwargs):
            torch.testing.assert_close(kwargs["hidden_states"][:, :, 0], x[:, :, 0])
            self.assertEqual(kwargs["timestep"][:, :4].count_nonzero(), 0)

        with model.model.register_forward_pre_hook(verify_anchor, with_kwargs=True):
            self.run_objective(
                model,
                "wan",
                dict(
                    latents=x,
                    noisy_latents=x,
                    noise=torch.randn_like(x),
                    sigmas=torch.ones(2),
                    timesteps=torch.ones(2),
                    is_i2v_data=True,
                    encoder_hidden_states=torch.randn(2, 3, 8),
                ),
                prepared=True,
            )

    def test_minimax_h3_pdd_heads(self):
        from simpletuner.helpers.models.minimaxh3.model import MiniMaxH3
        from tests.test_minimaxh3 import tiny_h3_transformer

        model = MiniMaxH3.__new__(MiniMaxH3)
        model.model = tiny_h3_transformer(num_layers=1, num_pdd_heads=6, audio_enabled=False)
        model.accelerator = SimpleNamespace(device=torch.device("cpu"))
        model.config = SimpleNamespace(model_flavour="h3_image", weight_dtype=torch.float32)
        model.LATENT_CHANNEL_COUNT = 2
        x = torch.randn(2, 2, 1, 4, 4)
        prompt = torch.randn(2, 3, 6)
        self.run_objective(
            model,
            "minimaxh3",
            dict(
                latents=x,
                noisy_latents=x,
                noise=torch.randn_like(x),
                sigmas=torch.ones(2),
                timesteps=torch.zeros(2),
                encoder_hidden_states=prompt,
                h3_pdd_step_index=4,
            ),
            prepared=True,
        )

    def test_native_adapter_exports_restore_weights_and_scale(self):
        from pathlib import Path

        from peft import get_peft_model_state_dict

        from simpletuner.helpers.models.minimaxh3.model import MiniMaxH3
        from simpletuner.helpers.models.sd1x.model import StableDiffusion1
        from tests.test_flowmap_transformer_conditioning import TestFlowMapTransformerConditioning
        from tests.test_minimaxh3 import tiny_h3_transformer

        cases = [
            (StableDiffusion1, TestFlowMapTransformerConditioning()._tiny_unet(), "base", "conv_out"),
            (MiniMaxH3, tiny_h3_transformer(num_layers=1), "ref2va", "proj_out"),
            (
                MiniMaxH3,
                tiny_h3_transformer(num_layers=1, num_pdd_heads=6, audio_enabled=False),
                "h3_image",
                "pdd_proj_out.4",
            ),
        ]
        for foundation, component, flavour, head_path in cases:
            model = foundation.__new__(foundation)
            model.model = component
            model.controlnet = None
            model.accelerator = SimpleNamespace(unwrap_model=lambda model, **kwargs: model)
            model.config = SimpleNamespace(controlnet=False, distillation_method="anyflow2", model_flavour=flavour)
            prefix = model.MODEL_TYPE.value
            install_native_projections(component, 4, 2)
            component.add_adapter(LoraConfig(r=2, lora_alpha=8, target_modules=native_adapter_targets(component, ["to_q"])))
            layer = component.get_submodule(head_path).basis_proj
            expected = layer.lora_A["default"].weight.detach().clone()
            for fmt in ("diffusers", "comfyui"):
                with self.subTest(flavour=flavour, fmt=fmt), tempfile.TemporaryDirectory() as directory:
                    model.config.lora_format = fmt
                    model.save_lora_weights(
                        directory,
                        **{
                            prefix + "_lora_layers": get_peft_model_state_dict(component),
                            prefix + "_lora_adapter_metadata": component.peft_config["default"].to_dict(),
                        },
                    )
                    model.config.init_lora = str(Path(directory) / "pytorch_lora_weights.safetensors")
                    self.assertEqual(model._init_lora_config_kwargs()["r"], 2)
                    if foundation is MiniMaxH3:
                        self.assertIn(head_path + ".basis_proj", model.get_lora_target_layers())
                    with torch.no_grad():
                        layer.lora_A["default"].weight.zero_()
                    model.load_lora_weights([component], directory)
                    torch.testing.assert_close(layer.lora_A["default"].weight, expected, rtol=0, atol=0)
                    self.assertEqual(layer.scaling["default"], 4)

    def test_audio_to_audio_uses_the_trained_grid(self):
        from simpletuner.helpers.models.ace_step.pipeline import ACEStepPipeline

        scheduler = NativeAnyFlow2EulerScheduler(1000, 3, 0.3)
        pipeline = SimpleNamespace(scheduler=scheduler, device="cpu")
        clean = torch.zeros(1, 2, 4)
        noise = torch.ones_like(clean)
        latents, times, solver, steps = ACEStepPipeline.add_latents_noise(pipeline, clean, 0.5, noise, "euler", 4)
        self.assertIs(solver, scheduler)
        self.assertEqual(steps, 2)
        torch.testing.assert_close(latents, noise * 0.5)
        torch.testing.assert_close(times[0], torch.tensor(500.0))
        torch.testing.assert_close(solver.current_interval(), solver.sigmas[:2])
        for t in times:
            latents = solver.step(noise, t, latents).prev_sample
        torch.testing.assert_close(latents, clean)

    def test_convolution_and_sampler(self):
        from tests.test_flowmap_transformer_conditioning import TestFlowMapTransformerConditioning

        case = TestFlowMapTransformerConditioning()
        model = case._tiny_unet().eval()
        inputs = case._tiny_unet_inputs()
        reference = model(*inputs).sample
        install_native_projections(model, 3, 2)
        install_native_projections(model, 3, 2)
        for data_time in (False, True):
            solver = NativeAnyFlow2EulerScheduler(1000, 2, 0.3, data_time=data_time)
            solver.set_timesteps(sigmas=[1, 0.5], mu=0.7)
            self.assertEqual(len(solver.timesteps), 2)
            clean = torch.zeros_like(reference)
            noise = torch.ones_like(reference)
            noised = solver.add_noise(clean, noise, solver.timesteps[1:].expand(clean.shape[0]))
            torch.testing.assert_close(noised, noise * solver.sigmas[1])
            torch.testing.assert_close(solver.current_interval(), solver.sigmas[1:])
            solver.set_timesteps(sigmas=[1, 0.5])
            with solver.prediction_context():
                torch.testing.assert_close(model(*inputs).sample, reference)
                sample = torch.zeros_like(reference)
                for i, t in enumerate(solver.timesteps):
                    torch.testing.assert_close(solver.current_interval(), solver.sigmas[i : i + 2])
                    sample = solver.step(torch.full_like(sample, -1 if data_time else 1), t, sample).prev_sample
                torch.testing.assert_close(sample, -torch.ones_like(sample))
        with torch.no_grad():
            model.conv_out.basis_proj.weight[0].add_(1)
        with native_interval(torch.tensor([1.0, 1.0])):
            self.assertFalse(torch.equal(model(*inputs).sample, reference))
        torch.testing.assert_close(model(*inputs).sample, reference)
