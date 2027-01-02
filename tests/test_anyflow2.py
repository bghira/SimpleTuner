import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from peft import LoraConfig

from simpletuner.helpers.distillation.anyflow2.distiller import AnyFlow2Distiller, query_intervals
from simpletuner.helpers.distillation.anyflow2.scheduler import AnyFlow2EulerScheduler
from simpletuner.helpers.models.anima.transformer import AnimaTransformerModel
from simpletuner.helpers.models.anyflow2 import AnyFlow2CurvatureHead
from simpletuner.helpers.models.wan.transformer import WanTransformer3DModel


class HeadTests(unittest.TestCase):
    def test_integrals_match_independent_quadrature(self):
        for shift in (1.0, 10.0):
            for count in (1, 128):
                head = AnyFlow2CurvatureHead(torch.nn.Linear(3, 5), count, shift)
                a, b = torch.tensor([1.0, 0.855, 0.3]), torch.tensor([0.0, 0.855, 0.05])
                actual = head.interval_coefficients(a, b)
                sigma = torch.lerp(
                    a[:, None].double(), b[:, None].double(), torch.linspace(0, 1, 32769, dtype=torch.float64)
                )
                raw = sigma / (shift - (shift - 1) * sigma)
                centers = torch.linspace(0, 1, count, dtype=torch.float64)
                hats = (1 - (1 - raw[:, :, None] - centers).abs() * (count - 1)).clamp_min(0)
                torch.testing.assert_close(actual, torch.trapezoid(hats, dx=1 / 32768, dim=1).float(), atol=3e-6, rtol=1e-5)
                torch.testing.assert_close(actual.sum(-1), torch.ones_like(a))
        with self.assertRaises(ValueError):
            head.interval_coefficients(b, a)

    def test_head_preserves_native_projection_and_composes(self):
        head = AnyFlow2CurvatureHead(torch.nn.Linear(5, 7), 8, 10)
        x = torch.randn(2, 6, 5)
        pairs = torch.tensor([[1.0, 0.0], [1.0, 0.25], [0.25, 0.0]])[None, None].expand(2, 2, -1, -1)
        out = head(x, pairs)
        torch.testing.assert_close(out, head(x)[:, None].expand_as(out))
        head.basis_proj.requires_grad_(True)
        with torch.no_grad():
            head.basis_proj.weight.normal_()
        out = head(x, pairs)
        torch.testing.assert_close(out[:, 0], 0.75 * out[:, 1] + 0.25 * out[:, 2])
        out.sum().backward()
        self.assertIsNotNone(head.basis_proj.weight.grad)
        self.assertIsNone(head.native_proj.weight.grad)

    def test_cfg_split_and_concat_receive_the_same_terminal_endpoint(self):
        from simpletuner.helpers.models.anima.sampling import _predict_noise_cfg

        scheduler = AnyFlow2EulerScheduler()
        scheduler.set_timesteps(4)
        interval = scheduler.model_interval(3, 2)
        x = torch.zeros(2, 2, 1, 2, 4)
        batches = []

        def transformer(x, t, encoder_hidden_states, anyflow2_intervals, return_dict):
            batches.append(anyflow2_intervals)
            torch.testing.assert_close(t, anyflow2_intervals[:, 0, 0])
            return (x + encoder_hidden_states.reshape(-1, 1, 1, 1, 1),)

        args = dict(
            model_timestep=scheduler.sigmas[-2],
            pos_cond=torch.tensor([1.0, 3.0]),
            neg_cond=torch.tensor([0.0, 1.0]),
            guidance_scale=2.0,
            model_dtype=torch.float32,
            interval=interval,
        )
        split = _predict_noise_cfg(transformer, x, cfg_batch_mode="split", **args)
        concat = _predict_noise_cfg(transformer, x, cfg_batch_mode="concat", **args)
        torch.testing.assert_close(split, concat)
        torch.testing.assert_close(torch.cat(batches[:2]), batches[2])
        self.assertEqual(interval[:, :, 1].count_nonzero(), 0)

    def test_sampler(self):
        scheduler = AnyFlow2EulerScheduler()
        scheduler.set_timesteps(4)
        torch.testing.assert_close(scheduler.sigmas, torch.tensor([1.0, 23 / 24, 13 / 15, 0.5, 0.0]))
        x = torch.tensor([5.0])
        for i, t in enumerate(scheduler.timesteps):
            interval = scheduler.model_interval(i, 2)
            torch.testing.assert_close(interval[1, 0], scheduler.sigmas[i : i + 2])
            x = scheduler.step(torch.tensor([2.0]), t, x).prev_sample
        torch.testing.assert_close(x, torch.tensor([3.0]))
        scheduler.set_timesteps(1)
        torch.testing.assert_close(scheduler.sigmas, torch.tensor([1.0, 0.0]))

    def test_wan_bf16_modulation_matches_reference_block(self):
        from diffusers.models.transformers.transformer_wan import WanTransformerBlock as ReferenceBlock

        with torch.random.fork_rng():
            torch.manual_seed(19)
            source = ReferenceBlock(32, 64, 2, cross_attn_norm=True).to(torch.bfloat16)
            model = WanTransformer3DModel(
                num_attention_heads=2,
                attention_head_dim=16,
                in_channels=2,
                out_channels=2,
                text_dim=32,
                freq_dim=16,
                ffn_dim=64,
                num_layers=1,
                cross_attn_norm=True,
            ).to(torch.bfloat16)
            local = model.blocks[0]
            local.load_state_dict(source.state_dict())
            model.enable_anyflow2_head(8, 10)
            rope = model.rope(torch.zeros(1, 2, 2, 4, 6))
            hidden = torch.randn(1, 12, 32, dtype=torch.bfloat16)
            text = torch.randn(1, 8, 32, dtype=torch.bfloat16)
            time = torch.randn(1, 6, 32, dtype=torch.bfloat16)

        with torch.no_grad():
            expected = source(hidden, text, time, rope)
            actual = local(hidden, text, time, rope)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_anima_query_and_spatial_axes(self):
        model = AnimaTransformerModel(
            in_channels=2,
            out_channels=2,
            num_attention_heads=2,
            attention_head_dim=4,
            num_layers=1,
            mlp_ratio=2.0,
            text_embed_dim=8,
            adaln_lora_dim=8,
            max_size=(2, 8, 8),
            patch_size=(1, 2, 2),
            adapter_dim=8,
            adapter_layers=1,
            adapter_heads=2,
        )
        x = torch.randn(2, 2, 1, 4, 6)
        t = torch.tensor([1.0, 0.5])
        c = torch.randn(2, 3, 8)
        from simpletuner.helpers.models.anima.pipeline import AnimaPipeline

        scheduler = AnyFlow2EulerScheduler(1000, 3, 0.45)
        vae = torch.nn.Identity()
        vae.config = SimpleNamespace(block_out_channels=[32, 64, 128, 256])
        pipe = AnimaPipeline(transformer=model, scheduler=scheduler, vae=vae, text_encoder=None)
        self.assertIs(pipe.scheduler, scheduler)
        with torch.no_grad():
            base = model(x, t, c).sample
            model.enable_anyflow2_head(8, 3.0)
            intervals = query_intervals((t, t), (t, t * 0))
            pred = model(x, t, c, anyflow2_intervals=intervals).sample
            torch.testing.assert_close(pred, base[:, None].expand(2, 2, 2, 1, 4, 6))
            one = model(x, t, c, anyflow2_intervals=intervals[:, :, 1]).sample
            torch.testing.assert_close(one, base)


class ConverterTests(unittest.TestCase):
    def test_model_card_uses_the_head_aware_loader(self):
        from simpletuner.helpers.publishing.metadata import code_example

        args = SimpleNamespace(
            distillation_method="anyflow2",
            model_family="wan",
            distillation_config={"anyflow2": {"num_horizon_basis": 64, "shift": 2.0, "final_step_size_scale": 0.8}},
            pretrained_model_name_or_path="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        )
        card = code_example(args, repo_id="example/adapter")
        self.assertIn('"distillation_method": "anyflow2"', card)
        for setting in ('"num_horizon_basis": 64', '"shift": 2.0', '"final_step_size_scale": 0.8'):
            self.assertIn(setting, card)
        self.assertIn("hf download example/adapter", card)
        self.assertIn('"validation_num_inference_steps": 4', card)

    def test_diffusers_and_comfyui_adapter_scale_round_trip(self):
        from peft import get_peft_model_state_dict

        from simpletuner.helpers.models.wan.model import Wan

        foundation = object.__new__(Wan)
        foundation.model = WanStudent().model
        foundation.controlnet = None
        foundation.accelerator = SimpleNamespace(unwrap_model=lambda model, **kwargs: model)
        foundation.config = SimpleNamespace(controlnet=False, distillation_method="anyflow2")
        adapter = foundation.model.peft_config["default"].to_dict()
        adapter.update(lora_alpha=8, alpha_pattern={"basis_proj": 12})
        weights = get_peft_model_state_dict(foundation.model)
        for fmt in ("diffusers", "comfyui"):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as directory:
                foundation.config.lora_format = fmt
                foundation.save_lora_weights(
                    directory, transformer_lora_layers=weights, transformer_lora_adapter_metadata=adapter
                )
                foundation.config.lora_format = "diffusers"
                foundation.config.init_lora = str(Path(directory) / "pytorch_lora_weights.safetensors")
                config = foundation._init_lora_config_kwargs()
                self.assertEqual(config["r"], 2)
                self.assertEqual(config["lora_alpha"], 8)
                self.assertEqual(config["alpha_pattern"]["proj_out.basis_proj"], 12)
                layer = foundation.model.proj_out.basis_proj
                expected = layer.lora_A["default"].weight.detach().clone()
                with torch.no_grad():
                    layer.lora_A["default"].weight.zero_()
                foundation.load_lora_weights([torch.compile(foundation.model, backend="eager")], directory)
                torch.testing.assert_close(layer.lora_A["default"].weight, expected, rtol=0, atol=0)
                self.assertEqual(foundation.model.proj_out.basis_proj.scaling["default"], 6)
                self.assertEqual(foundation.model.blocks[0].attn1.to_q.scaling["default"], 4)

    def test_official_wan_layout_and_rejected_shape(self):
        from scripts.convert_anyflow2_wan import convert_snapshot
        from simpletuner.helpers.models.anyflow2 import WAN_BLOCK_TARGETS

        weights = {}
        modules = [f"blocks.{i}.{name}" for i in range(40) for name in WAN_BLOCK_TARGETS] + ["proj_out.basis_proj"]
        for name in modules:
            input_dim = 13824 if name.endswith("ffn.net.2") else 5120
            output_dim = 8192 if name == "proj_out.basis_proj" else 13824 if name.endswith("ffn.net.0.proj") else 5120
            for factor, shape in (("A", (256, input_dim)), ("B", (output_dim, 256))):
                weights[f"base_model.model.{name}.lora_{factor}.real.weight"] = torch.empty(shape, device="meta")
        with (
            patch("scripts.convert_anyflow2_wan.torch.load", return_value={"ema": weights}),
            patch("scripts.convert_anyflow2_wan.save_file") as save,
        ):
            convert_snapshot("source", "target", "ema")
            mapped = save.call_args.args[0]
            self.assertEqual(len(mapped), 802)
            self.assertEqual(mapped["transformer.proj_out.basis_proj.lora_B.weight"].shape, (8192, 256))
            key = "base_model.model.proj_out.basis_proj.lora_A.real.weight"
            weights[key] = torch.empty(2, 2)
            with self.assertRaisesRegex(ValueError, "Unexpected shape"):
                convert_snapshot("source", "target", "ema")
            weights.pop(key)
            with self.assertRaisesRegex(ValueError, "missing="):
                convert_snapshot("source", "target", "ema")


class WanStudent:
    PREDICTION_TYPE = SimpleNamespace(is_flow_prediction=True)

    def __init__(self):
        self.model = WanTransformer3DModel(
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
        self.model.requires_grad_(False)
        self.model.enable_anyflow2_head(8, 3.0)
        self.model.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=["to_q", "basis_proj"]))
        self.accelerator = SimpleNamespace(
            device=torch.device("cpu"), process_index=0, num_processes=1, is_main_process=True, gradient_accumulation_steps=1
        )

    def get_trained_component(self, unwrap_model=True):
        return self.model if unwrap_model else getattr(self, "wrapped", self.model)

    def flow_matching_timesteps_from_sigmas(self, sigma):
        return sigma * 1000

    def model_predict(self, batch):
        return {
            "model_prediction": self.get_trained_component(unwrap_model=False)(
                batch["noisy_latents"],
                batch["timesteps"],
                batch["encoder_hidden_states"],
                anyflow2_intervals=batch.get("anyflow2_intervals"),
                skip_layers=batch.get("skip_layers"),
            ).sample
        }


def _train_ddp_rank(rank, directory, compiled):
    torch.distributed.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=(Path(directory) / "rendezvous").as_uri()
    )
    try:
        torch.manual_seed(42)
        model = WanStudent()
        model.accelerator.process_index = rank
        model.accelerator.is_main_process = rank == 0
        model.accelerator.num_processes = 2
        model.accelerator.gradient_accumulation_steps = 2
        model.model.enable_gradient_checkpointing()
        d = AnyFlow2Distiller(
            model,
            noise_scheduler=AnyFlow2EulerScheduler(),
            config=dict(model_family="wan", data_free_latent_shape=[2, 2, 4, 6], dm_warmup_iters=0),
        )
        d.initialize_training()
        model.wrapped = torch.nn.parallel.DistributedDataParallel(model.model)
        if compiled:
            model.wrapped = torch.compile(model.wrapped, backend="eager")
        d.prepare_optimizers_after_wrap()
        student = torch.optim.AdamW(p for p in model.model.parameters() if p.requires_grad)
        cond = {"encoder_hidden_states": torch.randn(1, 3, 8) + rank}
        for step in range(2):
            for microbatch in range(2):
                state = d._rollout("student", cond)
                loss, _ = d.compute_training_objective(
                    dict(generator_state=state, fake_condition=cond, negative=cond, global_step=step)
                )
                (loss / 2).backward()
            student.step()
            student.zero_grad()
            d.discriminator_step({})
            for param in d.fake_params.values():
                reference = param.detach().clone()
                torch.distributed.broadcast(reference, src=0)
                torch.testing.assert_close(param, reference, rtol=0, atol=0)
    finally:
        torch.distributed.destroy_process_group()


class ObjectiveTests(unittest.TestCase):
    @unittest.skipUnless(torch.distributed.is_available() and torch.distributed.is_gloo_available(), "requires Gloo")
    def test_multiple_optimizers_on_two_ddp_ranks(self):
        for compiled in (False, True):
            with self.subTest(compiled=compiled), tempfile.TemporaryDirectory() as directory:
                torch.multiprocessing.spawn(_train_ddp_rank, args=(directory, compiled), nprocs=2)

    def test_curve_and_score_surrogate_match_fixed_tensors(self):
        from simpletuner.helpers.distillation.anyflow2.distiller import RolloutState
        from simpletuner.helpers.distillation.anyflow2.scheduler import shift_time

        d = AnyFlow2Distiller(
            WanStudent(),
            noise_scheduler=AnyFlow2EulerScheduler(),
            config=dict(model_family="wan", data_free_latent_shape=[2, 2, 4, 6], shift=3),
        )
        d.initialize_training()
        t, r, q = (torch.tensor([v]) for v in (0.8, 0.2, 0.35))
        x = torch.tensor([[[[[0.9, -0.4]]]]])
        gain = torch.tensor(1.7, requires_grad=True)
        state = RolloutState(x, {}, t, r, ("student", 4, "captions", 1), 1)

        def predict(x, sigma, cond, intervals):
            start, end = intervals[:, 0].unbind(-1)
            return (gain * (start + 2 * end)).view(1, -1, 1, 1, 1, 1).expand(-1, -1, *x.shape[1:])

        with patch.object(d, "_sample_between", return_value=q), patch.object(d, "_predict", side_effect=predict) as trunk:
            clean, points, query, transition = d._curve(state, True)
        self.assertEqual(trunk.call_count, 1)
        t, r, q, mirror = [shift_time(v, 3) for v in (t, r, q, t + r - q)]
        for (at_x, at_t, velocity), time in zip(points, (q, mirror), strict=True):
            torch.testing.assert_close(at_x, x - (t - time) * gain * (t + 2 * time))
            torch.testing.assert_close(at_t, time)
            torch.testing.assert_close(velocity, (3 * time * gain).expand_as(x))
        torch.testing.assert_close(transition, gain * (t + 2 * r).expand_as(x))
        torch.testing.assert_close(d.carries[state.key][0], x - (t - r) * gain * (t + 2 * r))
        torch.testing.assert_close(clean, x - t * gain * (t + 2 * q))
        self.assertEqual(d.carries[state.key][2], 2)
        self.assertFalse(d.carries[state.key][0].requires_grad)
        tau = torch.tensor([0.55])
        noise = torch.tensor([[[[[0.3, -0.2]]]]])
        noisy = (1 - tau) * clean.detach() + tau * noise
        real, fake = 0.6 * noisy, -0.2 * noisy
        with (
            patch.object(d, "_score_inputs", return_value=(noisy, tau, noise)),
            patch.object(d, "_predict", return_value=fake[:, None]) as fake_forward,
            patch.object(d, "_teacher", return_value=real),
        ):
            dm = d._distribution_loss(state, clean, query, {})
        self.assertIs(fake_forward.call_args.args[3], query)
        real_score = -(noisy + (1 - tau) * real) / tau
        fake_score = -(noisy + (1 - tau) * fake) / tau
        grad = (fake_score - real_score) / (-noise / tau - real_score).abs().mean()
        torch.testing.assert_close(dm, 0.5 * grad.square().mean())
        dm.backward()
        torch.testing.assert_close(gain.grad, (-t * (t + 2 * q) * grad.mean()).squeeze())

    def test_partial_accumulation_restores_gradients_and_fake_captions(self):
        model = WanStudent()
        d = AnyFlow2Distiller(
            model,
            noise_scheduler=AnyFlow2EulerScheduler(),
            config=dict(model_family="wan", data_free_latent_shape=[2, 2, 4, 6]),
        )
        d.initialize_training()
        d.prepare_optimizers_after_wrap()

        def microbatch(backend, size):
            cond = {"encoder_hidden_states": torch.full((size, 3, 8), float(size))}
            state = d._rollout("student", cond, backend)
            loss, _ = d.compute_training_objective(
                dict(generator_state=state, fake_condition=cond, negative=cond, data_backend_id=backend, global_step=0)
            )
            (loss / 2).backward()
            return state

        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(microbatch("a", 1).index, 0)
            d.on_save_checkpoint(0, directory)

            def finish():
                state = microbatch("b", 2)
                self.assertEqual((state.index, state.latents.size(0)), (0, 2))
                self.assertEqual(d._rollout("student", state.conditioning, "a").index, 0)
                self.assertEqual(d._rollout("student", state.conditioning, "c").index, 0)
                grads = [p.grad.clone() for p in model.model.parameters() if p.grad is not None]
                d.discriminator_step({})
                return grads + [p.detach().clone() for p in d.fake_params.values()]

            expected = finish()
            model.model.zero_grad()
            d.on_load_checkpoint(directory)
            for actual, target in zip(finish(), expected, strict=True):
                torch.testing.assert_close(actual, target, rtol=0, atol=0)

    def test_fake_adapter_precision(self):
        model = WanStudent()
        model.model.to(dtype=torch.bfloat16)
        model.config = SimpleNamespace(adapter_model_precision="fp32")
        d = AnyFlow2Distiller(
            model,
            noise_scheduler=AnyFlow2EulerScheduler(),
            config=dict(model_family="wan", data_free_latent_shape=[2, 2, 4, 6]),
        )
        d.initialize_training()
        d.prepare_optimizers_after_wrap()
        self.assertEqual({p.dtype for p in d.fake_params.values()}, {torch.float32})
        self.assertEqual(model.model.patch_embedding.weight.dtype, torch.bfloat16)

    def test_invalid_metadata_and_incompatible_resume(self):
        from safetensors.torch import save_file

        model = WanStudent()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.safetensors"
            save_file({"weight": torch.zeros(2)}, str(path))
            model.config = SimpleNamespace(
                model_type="lora", lora_type="standard", model_family="anima", init_lora=str(path)
            )
            with self.assertRaisesRegex(ValueError, "AnyFlow 2 adapter"):
                AnyFlow2Distiller.prepare_model_for_adapter(model, {})
            d = AnyFlow2Distiller(
                model,
                noise_scheduler=AnyFlow2EulerScheduler(),
                config=dict(model_family="wan", data_free_latent_shape=[2, 2, 4, 6]),
            )
            d.initialize_training()
            d.prepare_optimizers_after_wrap()
            with self.assertRaises(FileNotFoundError):
                d.on_load_checkpoint(directory)
            d.on_save_checkpoint(0, directory)
            d.steps = (8,)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                d.on_load_checkpoint(directory)

    def test_real_wan_peft_roles_and_midrollout_restore(self):
        model = WanStudent()
        d = AnyFlow2Distiller(
            model,
            noise_scheduler=AnyFlow2EulerScheduler(),
            config=dict(
                model_family="wan",
                num_horizon_basis=8,
                shift=3.0,
                data_free_latent_shape=[2, 2, 4, 6],
                guidance_scale=2.0,
                teacher_guidance_skip_layers=[],
                dm_warmup_iters=200,
                seed=4,
            ),
        )
        d.initialize_training()
        d.prepare_optimizers_after_wrap()
        cond = {"encoder_hidden_states": torch.randn(2, 3, 8)}
        neg = {"encoder_hidden_states": torch.zeros(1, 3, 8)}

        def train(step):
            state = d._rollout("student", cond)
            loss, logs = d.compute_training_objective(
                dict(generator_state=state, fake_condition=cond, negative=neg, global_step=step)
            )
            self.assertEqual("anyflow2_distribution_loss" in logs, step >= 200)
            loss.backward()
            self.assertTrue(all(p.grad is None for p in d.fake_params.values()))
            self.assertTrue(any(p.grad is not None for n, p in model.model.named_parameters() if ".default." in n))
            model.model.zero_grad()
            d.discriminator_step({})
            return loss.detach()

        train(199)
        with tempfile.TemporaryDirectory() as directory:
            d.on_save_checkpoint(1, directory)
            expected = train(200)
            expected_fake = {k: v.detach().clone() for k, v in d.fake_params.items()}
            d.on_load_checkpoint(directory)
            torch.testing.assert_close(expected, train(200), rtol=0, atol=0)
            for k, p in d.fake_params.items():
                torch.testing.assert_close(p, expected_fake[k], rtol=0, atol=0)
