"""Training and sampling coverage for the HDiT+ RGB prototype."""

import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, DistributedType
from diffusers import FlowMatchEulerDiscreteScheduler
from skrample.diffusers import SkrampleWrapperScheduler
from skrample.sampling.models import DataModel
from skrample.sampling.structured import UniPC
from skrample.scheduling import Linear
from torch import nn

from simpletuner.helpers.models.hdit_plus.model import TEXT_FIELDS, HDiTPlus
from simpletuner.helpers.models.hdit_plus.pipeline import HDiTPlusPipeline
from simpletuner.helpers.models.hdit_plus.pixel_grid import endpoint_grid_loss, pixel_grid_variance, project_grid
from simpletuner.helpers.models.hdit_plus.router import sample_expert_sigmas
from simpletuner.helpers.models.hdit_plus.text import encode_stream
from simpletuner.helpers.models.hdit_plus.transformer import DepthResidualMixer, HDiTPlusTransformer2DModel
from simpletuner.helpers.publishing.metadata import _model_imports
from simpletuner.helpers.scheduled_sampling.plan import ScheduledSamplingPlan
from simpletuner.helpers.scheduled_sampling.rollout import apply_scheduled_sampling_rollout
from simpletuner.helpers.training.ema import EMAModel
from simpletuner.helpers.training.explorative_modeling import ExplorativeModelingConfig
from simpletuner.helpers.training.optimizer_param import optimizer_parameters
from simpletuner.helpers.training.save_hooks import SaveHookManager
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
    def test_cosmap_mixture_preserves_logit_normal_rng_and_shifts_each_example(self):
        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(flow_sigmoid_scale=1.0, flow_schedule_shift=3.0)
        family.accelerator = Accelerator(cpu=True)
        family.noise_schedule = None
        batch = {"latents": torch.empty(4, 1), "noise": torch.empty(4, 1)}
        with patch.object(family, "_get_dataset_timestep_sampling_offset", return_value=math.log(2)):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(5)
                baseline = super(HDiTPlus, family).sample_default_flow_sigmas(batch, {})
                original_state = torch.get_rng_state()
                torch.manual_seed(5)
                torch.testing.assert_close(family.sample_default_flow_sigmas(batch, {}), baseline, atol=0, rtol=0)
                self.assertTrue(torch.equal(torch.get_rng_state(), original_state))
                torch.manual_seed(5)
                family.config.hdit_cosmap_probability = 0.01
                quantiles = torch.tensor([0.0, 0.25, 0.5, 0.75])
                selectors = torch.tensor([0.0, 0.009, 0.01, 0.008])
                with patch("torch.rand_like", side_effect=[quantiles, selectors]):
                    mixed = family.sample_default_flow_sigmas(batch, {})
                odds = 6 * (quantiles.double() * math.pi / 2).tan()
                expected = torch.where(selectors < 0.01, (odds / (1 + odds)).float(), baseline)
                torch.testing.assert_close(mixed, expected, atol=1e-6, rtol=1e-6)
                self.assertTrue(((mixed > 0) & (mixed < 1)).all())

    def test_fixed_gate_preserves_mixed_sigma_distribution_and_batches_one_expert(self):
        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(flow_sigmoid_scale=0.8, flow_schedule_shift=3.0, hdit_cosmap_probability=0.27)
        family.accelerator = SimpleNamespace(device="cpu", process_index=0, num_processes=8)
        family.noise_schedule = None
        edges = [0.25, 0.7, 0.88]
        family.__dict__["_checkpoint_config"] = {"expert_sigma_boundaries": edges, "near_clean_probability": 0.14}
        edge_tensor = torch.tensor(edges)

        def draw(n, step):
            batch = {"latents": torch.empty(n, 1), "noise": torch.empty(n, 1)}
            return family.sample_default_flow_sigmas(batch, {"global_step": step})

        with (
            torch.random.fork_rng(devices=[]),
            patch.object(family, "_get_dataset_timestep_sampling_offset", return_value=0.7),
        ):
            torch.manual_seed(17)
            baseline = draw(65536, 0)
            family.config.hdit_expert_routing = "fixed"
            samples = []
            for step in range(96):
                for rank in range(8):
                    family.accelerator.process_index = rank
                    sigma = draw(32, step)
                    self.assertEqual(torch.bucketize(sigma, edge_tensor).unique().numel(), 1)
                    self.assertGreater(sigma.unique().numel(), 1)
                    samples.append(sigma)
            points = torch.linspace(0.05, 0.95, 19)
            empirical_cdf = lambda values: (values[:, None] <= points).float().mean(0)
            torch.testing.assert_close(empirical_cdf(torch.cat(samples)), empirical_cdf(baseline), atol=0.016, rtol=0)
            rng = torch.get_rng_state()
            sample = draw(32, 427)
            torch.set_rng_state(rng)
            torch.testing.assert_close(draw(32, 427), sample, atol=0, rtol=0)

    def test_fixed_ddp_bucket_fits_all_trainable_experts(self):
        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(hdit_expert_routing="fixed")
        model = nn.ParameterList([nn.Parameter(torch.empty(1 << 20, device="meta", dtype=torch.bfloat16)) for _ in range(2)])
        model.append(nn.Parameter(torch.empty(1, device="meta")))
        model.append(nn.Parameter(torch.empty(1 << 20, device="meta"), requires_grad=False))
        handler = DistributedDataParallelKwargs(find_unused_parameters=True)
        family.accelerator = SimpleNamespace(distributed_type=DistributedType.MULTI_GPU, ddp_handler=handler)
        with patch.object(family, "get_trained_component", return_value=model):
            family.before_accelerator_prepare()
            self.assertEqual(handler.bucket_cap_mb, 5)
            self.assertTrue(handler.find_unused_parameters)
            for routing, backend in (("learned", DistributedType.MULTI_GPU), ("fixed", DistributedType.FSDP)):
                family.config.hdit_expert_routing = routing
                family.accelerator.distributed_type = backend
                handler.bucket_cap_mb = 25
                family.before_accelerator_prepare()
                self.assertEqual(handler.bucket_cap_mb, 25)

    def test_fixed_band_sampler_handles_zero_scale_on_the_available_device(self):
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        sigma = sample_expert_sigmas(
            [0.25, 0.75],
            16,
            device=device,
            rank=0,
            replicas=1,
            step=0,
            shift=3,
            scale=0,
            offset=2,
            cosmap=0,
            near_clean=0,
        )
        torch.testing.assert_close(sigma, torch.full_like(sigma, 0.75), atol=0, rtol=0)

    def test_fixed_router_runs_full_batch_and_accepts_mixed_sigmas_at_inference(self):
        model = HDiTPlusTransformer2DModel(
            width_multiplier=1, local_depth=1, coarse_depth=1, expert_sigma_boundaries=(0.5,), expert_routing="fixed"
        )
        with (
            torch.random.fork_rng(devices=[]),
            patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
            patch.object(model.router, "forward", side_effect=AssertionError("learned gate called")),
        ):
            for expert in model.experts:
                nn.init.normal_(expert.rgb_out.weight, std=0.01)
            rows = torch.randn(3, 3, 24, 24)
            sigma = torch.tensor([0.1, 0.3, 0.5])
            calls = []
            hooks = [
                expert.register_forward_pre_hook(lambda _, args: calls.append(len(args[0]))) for expert in model.experts
            ]
            states = {}
            result = model(rows, sigma, hidden_states_buffer=states)
            self.assertEqual(calls, [3])
            self.assertIn("layer_0", states)
            result.sum().backward()
            self.assertTrue(all(p.grad is None for p in model.router.parameters()))
            self.assertTrue(all(p.grad is None for p in model.experts[1].parameters()))
            for hook in hooks:
                hook.remove()
            sigma = torch.tensor([0.8, 0.0, 1.0])
            with torch.no_grad():
                result = model(rows, sigma)
                for expert, indices in ((0, [1]), (1, [0, 2])):
                    expected = model.experts[expert](rows[indices], sigma[indices])
                    torch.testing.assert_close(result[indices], expected, atol=0, rtol=0)

    def test_anyflow_fixed_groups_preserve_ordered_uniform_intervals_and_branch_counts(self):
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import DistributedBatchLayout
        from simpletuner.helpers.distillation.anyflow.distiller import AnyFlowDistiller

        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(hdit_expert_routing="fixed")
        family.accelerator = Accelerator(cpu=True)
        boundaries = (0.25, 0.65, 0.8, 0.92, 0.97)
        family.model = HDiTPlusTransformer2DModel(
            width_multiplier=1, local_depth=1, coarse_depth=1, expert_sigma_boundaries=boundaries, expert_routing="fixed"
        )
        d = AnyFlowDistiller(family, config={"schedule_shift": 3, "seed": 123})
        values, ratios = [], []
        layout_path = "simpletuner.helpers.distillation.anyflow.distiller.resolve_distributed_batch_layout"
        with patch(layout_path) as layout:
            for rank in range(4):
                layout.return_value = DistributedBatchLayout(32, 128, 32 * rank, rank, 4, 1, 4, (32,) * 4)
                for step in range(128):
                    batch = {"latents": torch.zeros(32, 1), "noise": torch.ones(32, 1), "timesteps": torch.ones(32)}
                    t, r = d._prepare_meanflow_pair(batch, family, step=step)
                    self.assertEqual(batch["_anyflow_probe_start"], 16)
                    self.assertTrue(torch.equal(t[:16], r[:16]))
                    self.assertTrue((r[16:24] == 0).all())
                    self.assertTrue(((0 < r[24:]) & (r[24:] < t[24:])).all())
                    self.assertLessEqual(family.model.router.fixed_ids(t).unique().numel(), 2)
                    values.append(batch["anyflow_t_base"])
                    ratios.append(batch["anyflow_r_base"][24:] / batch["anyflow_t_base"][24:])
        # The maximum of two uniforms has CDF x**2, separately for each branch.
        draws = torch.stack(values)
        for section in (draws[:, :16], draws[:, 16:24], draws[:, 24:]):
            for x in (0.25, 0.5, 0.75):
                self.assertAlmostEqual((section < x).float().mean().item(), x**2, delta=0.025)

        for x in (0.25, 0.5, 0.75):
            self.assertAlmostEqual((torch.cat(ratios) < x).float().mean().item(), x, delta=0.025)

    def test_anyflow_uses_separate_probes_when_packing_would_overfill_a_rank(self):
        from simpletuner.helpers.data_backend.runtime.context_parallel_sync import DistributedBatchLayout
        from simpletuner.helpers.distillation.anyflow.distiller import AnyFlowDistiller

        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace()
        family.accelerator = Accelerator(cpu=True)
        family.model = self.make_model()
        d = AnyFlowDistiller(family, config={"seed": 9})
        layout_path = "simpletuner.helpers.distillation.anyflow.distiller.resolve_distributed_batch_layout"
        with patch(layout_path) as layout:
            for sizes in ((1, 3), (3, 3)):
                for rank, count in enumerate(sizes):
                    layout.return_value = DistributedBatchLayout(count, sum(sizes), sum(sizes[:rank]), rank, 2, 1, 2, sizes)
                    batch = {"latents": torch.zeros(count, 1), "noise": torch.ones(count, 1), "timesteps": torch.ones(count)}
                    d._prepare_meanflow_pair(batch, family)
                    self.assertNotIn("_anyflow_probe_start", batch)

    def test_anyflow_packed_probes_match_full_targets_and_gradients(self):
        from simpletuner.helpers.distillation.anyflow.distiller import AnyFlowDistiller

        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(xm_enabled=False, controlnet=False)
        family.accelerator = Accelerator(cpu=True)
        family.crepa_regularizer = None
        with (
            torch.random.fork_rng(devices=[]),
            patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
        ):
            torch.manual_seed(17)
            model = family.model = HDiTPlusTransformer2DModel(
                width_multiplier=1,
                local_depth=1,
                coarse_depth=1,
                expert_sigma_boundaries=(0.5,),
                expert_routing="fixed",
                pixel_size=2,
                coarse_loops=2,
            )
            for expert in model.experts:
                nn.init.normal_(expert.rgb_out.weight, std=0.02)
            # Finite differences amplify CPU rounding changes when packing reorders rows within an expert.
            model.double()
            d = AnyFlowDistiller(family, config={"fuse_guidance_scale": 4, "central_difference_boundary_mode": "clamp"})
            text = tuple(v[:, :5] for v in self.conditioning(4))
            batch = {
                "latents": torch.randn(4, 3, 24, 24),
                "noise": torch.randn(4, 3, 24, 24),
                "timesteps": torch.zeros(4),
                "sigmas": torch.zeros(4, 1, 1, 1),
                "noisy_latents": torch.zeros(4, 3, 24, 24),
                "pixel_size": torch.tensor([4, 2, 2, 4]),
                "hdit_conditioning": text,
                "negative_text_encoder_output": dict(zip(TEXT_FIELDS, (torch.zeros_like(x) for x in text), strict=True)),
                "text_conditioning_mask": torch.tensor([True, False, False, True]),
            }
            draws = [torch.tensor([0.2, 0.9, 0.499, 0.999]), torch.tensor([0.1, 0.7, 0.1, 0.4])]

            def run(packed):
                model.zero_grad(set_to_none=True)
                select = family.anyflow_probe_batch if packed else None
                with (
                    patch.object(family, "anyflow_probe_batch", select),
                    patch.object(d, "_rand", side_effect=draws),
                    patch.object(family, "model_predict", wraps=family.model_predict) as predict,
                ):
                    ready = d.prepare_batch(dict(batch), family, {})
                    self.assertEqual(predict.call_count, 1 if packed else 2)
                pred = family.model_predict(ready)
                native, logs = family.loss_with_logs(ready, pred)
                loss, distill = d.compute_distill_loss(ready, pred, native)
                self.assertGreater(distill["anyflow_auxiliary_loss"], 0)
                self.assertAlmostEqual(
                    loss.item(), distill["anyflow_forward_loss"] + distill["anyflow_auxiliary_loss"], places=5
                )
                self.assertEqual(logs["progress_loss_totals"]["hdit_endpoint_grid_loss_2px"][1], 1)
                loss.backward()
                return ready["target"], loss.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]

            expected = run(False)
            actual = run(True)
            self.assertTrue(actual[2])
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)

    def test_anyflow_endpoints_follow_fixed_experts_and_reload(self):
        with (
            torch.random.fork_rng(devices=[]),
            patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
            tempfile.TemporaryDirectory() as directory,
        ):
            torch.manual_seed(35)
            model = HDiTPlusTransformer2DModel(
                width_multiplier=1, local_depth=1, coarse_depth=1, expert_sigma_boundaries=(0.5,), expert_routing="fixed"
            )
            for expert in model.experts:
                nn.init.normal_(expert.rgb_out.weight, std=0.02)
            image = torch.randn(3, 3, 24, 24)
            sigma = torch.tensor([0.75, 0.31, 0.85])
            endpoint = torch.tensor([0.3, 0.1, 0.6])
            initial = model(image, sigma)
            model.enable_flowmap_time_conditioning()
            torch.testing.assert_close(model(image, sigma, r_timestep=sigma), initial, rtol=0, atol=0)
            prediction = model(image, sigma, r_timestep=endpoint)
            self.assertFalse(torch.equal(initial, prediction))
            for index, rows in ((0, [1]), (1, [0, 2])):
                expected = model.experts[index](image[rows], sigma[rows], r_timestep=endpoint[rows])
                torch.testing.assert_close(prediction[rows], expected)
            prediction.square().mean().backward()
            for expert in model.experts:
                weight = expert.delta_time_embed.linear_2.weight
                self.assertTrue(hasattr(weight, "infshape"))
                self.assertGreater(weight.grad.norm().item(), 0)
            ema = EMAModel(
                SimpleNamespace(ema_device="cpu", ema_cpu_only=True),
                Accelerator(cpu=True),
                model.parameters(),
                model_cls=type(model),
                model_config=model.config,
            )
            ema.save_pretrained(directory)
            restored = HDiTPlusTransformer2DModel.from_pretrained(directory)
            self.assertEqual(list(dict(model.named_parameters())), list(dict(restored.named_parameters())))
            torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
            # Compare inference separately from the exact FP32 export check.
            with torch.no_grad():
                expected = model.eval().double()(image, sigma, r_timestep=endpoint)
                torch.testing.assert_close(restored.double()(image, sigma, r_timestep=endpoint), expected)

    def test_anyflow_unconditional_and_derivative_use_correct_streams_and_expert(self):
        from simpletuner.helpers.distillation.anyflow.distiller import AnyFlowDistiller

        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(xm_enabled=False, controlnet=False)
        family.accelerator = Accelerator(cpu=True)
        family.crepa_regularizer = None
        model = family.model = HDiTPlusTransformer2DModel(
            width_multiplier=1,
            local_depth=1,
            coarse_depth=1,
            expert_sigma_boundaries=(0.5,),
            expert_routing="fixed",
            deltatime_type="r",
        )
        positive = self.conditioning(1)
        negative = tuple(torch.zeros_like(value) for value in positive)
        batch = dict(
            noisy_latents=torch.randn(1, 3, 24, 24),
            sigmas=torch.tensor([0.501]),
            anyflow_t_sigmas=torch.tensor([0.496]),
            flowmap_r_timesteps=torch.tensor([250.0]),
            hdit_conditioning=positive,
            negative_text_encoder_output=dict(zip(TEXT_FIELDS, negative, strict=True)),
        )
        with (
            torch.no_grad(),
            patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
            patch.object(model.experts[0], "forward", wraps=model.experts[0].forward) as forward,
        ):
            family.model_predict(batch)
            family.model_predict(AnyFlowDistiller._unconditional_batch(batch))
            self.assertEqual(forward.call_count, 2)
            for call, streams in zip(forward.call_args_list, (positive, negative), strict=True):
                for actual, expected in zip(call.args[2:], streams, strict=True):
                    torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(call.kwargs["r_timestep"], torch.tensor([0.25]))

    @patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood)
    def test_anyflow2_mup_intervals_preserve_teacher_and_use_one_expert_pass(self):
        from peft import LoraConfig

        from simpletuner.helpers.distillation.anyflow2.scheduler import NativeAnyFlow2EulerScheduler
        from simpletuner.helpers.models.anyflow2 import install_native_projections, native_adapter_targets, native_interval

        model = HDiTPlusTransformer2DModel(
            width_multiplier=2,
            local_depth=1,
            coarse_depth=1,
            expert_sigma_boundaries=(0.5,),
            expert_routing="fixed",
            pixel_size=4,
        ).eval()
        image = torch.randn(2, 3, 24, 24)
        sigma = torch.full((2,), 0.9)
        for expert in model.experts:
            nn.init.normal_(expert.rgb_out.weight, std=0.01)
        model.requires_grad_(False)
        baseline = model(image, sigma)
        install_native_projections(model, 4, 3)
        targets = native_adapter_targets(model, HDiTPlus.DEFAULT_LORA_TARGET)
        model.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=targets))
        head = model.experts[1].rgb_out.basis_proj
        intervals = torch.tensor([[0.9, 0.0], [0.9, 0.6], [0.6, 0.6]])
        with patch.object(head, "forward", wraps=head.forward) as projection, native_interval(intervals):
            queried = model(image, sigma)
            self.assertEqual(projection.call_count, 1)
        torch.testing.assert_close(queried, baseline[:, None].expand_as(queried))
        queried.square().mean().backward()
        self.assertGreater(head.lora_B["default"].weight.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for p in model.experts[0].parameters()))
        nn.init.normal_(head.lora_B["default"].weight, std=0.03)
        with torch.no_grad():
            with native_interval(intervals):
                many = model(image, sigma)
            self.assertFalse(torch.equal(many[:, 0], many[:, 2]))
            for column, pair in enumerate(intervals):
                with native_interval(pair):
                    torch.testing.assert_close(model(image, sigma), many[:, column])
            model.disable_lora()
            torch.testing.assert_close(model(image, sigma), baseline, rtol=0, atol=0)
            model.enable_lora()
        pipe = HDiTPlusPipeline(model, NativeAnyFlow2EulerScheduler(shift=3))
        with patch.object(head, "forward", wraps=head.forward) as projection:
            pipe(height=24, width=24, num_inference_steps=3, guidance_scale=1, output_type="latent")
        self.assertTrue(projection.called)

    def test_anyflow_validation_and_standalone_use_the_next_sigma(self):
        from simpletuner.helpers.distillation.anyflow.scheduler import AnyFlowValidationScheduler

        model = self.make_model()
        model.enable_flowmap_time_conditioning()
        pipe = HDiTPlusPipeline(model, FlowMatchEulerDiscreteScheduler(shift=3.0))
        for wrapped in (False, True):
            if wrapped:
                scheduler = AnyFlowValidationScheduler(pipe.scheduler, num_train_timesteps=1000)
                scheduler.install_pipeline_hooks(pipe, component_names=["transformer"])
                pipe.scheduler = scheduler
            with (
                patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
                patch.object(model, "forward", wraps=model.forward) as forward,
            ):
                pipe(height=24, width=24, num_inference_steps=3, output_type="latent")
                endpoints = torch.cat([call.kwargs["r_timestep"] for call in forward.call_args_list])
                torch.testing.assert_close(endpoints, pipe.scheduler.sigmas[1:])

    def make_model(self):
        return HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=2)

    def conditioning(self, batch):
        return (
            torch.randn(batch, 256, 1152),
            torch.ones(batch, 256, dtype=torch.bool),
            torch.randn(batch, 512, 768),
            torch.ones(batch, 512, dtype=torch.bool),
        )

    def test_expert_dispatch_preserves_dense_predictions_taps_and_checkpoint(self):
        from simpletuner.helpers.utils.hidden_state_buffer import HiddenStateBuffer

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(47)
            model = HDiTPlusTransformer2DModel(
                width_multiplier=1,
                local_depth=1,
                coarse_depth=2,
                coarse_loops=2,
                expert_sigma_boundaries=(0.3, 0.6),
                near_clean_probability=0.1,
            )
            with torch.no_grad():
                for expert in model.experts:
                    expert.rgb_out.weight.normal_(std=0.01)
            with tempfile.TemporaryDirectory() as directory:
                model.save_pretrained(directory)
                model = HDiTPlusTransformer2DModel.from_pretrained(directory)
            image = torch.randn(3, 3, 24, 24)
            sigma = torch.tensor([0.8, 0.1, 0.4])
            text = tuple(x[:, :4] for x in self.conditioning(3))
            states = HiddenStateBuffer(capture_layers={1})
            with (
                patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
                torch.no_grad(),
            ):
                ids = model.router(sigma, *text).argmax(-1)
                self.assertEqual(ids.tolist(), [2, 0, 1])
                actual = model(image, sigma, *text, hidden_states_buffer=states, return_loop_predictions=True)
                self.assertEqual(set(states), {"layer_1"})
                for row, expert in enumerate(ids):
                    section = slice(row, row + 1)
                    dense_states = {}
                    expected = model.experts[expert](
                        image[section],
                        sigma[section],
                        *(x[section] for x in text),
                        hidden_states_buffer=dense_states,
                        return_loop_predictions=True,
                    )
                    for merged, dense in zip(actual, expected, strict=True):
                        torch.testing.assert_close(merged[section], dense, atol=0, rtol=0)
                    torch.testing.assert_close(states["layer_1"][section], dense_states["layer_1"], atol=0, rtol=0)

    def test_cfg_routes_positive_and_negative_through_the_same_expert(self):
        model = HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=1, expert_sigma_boundaries=(0.5,))
        pipe = HDiTPlusPipeline(model, FlowMatchEulerDiscreteScheduler())
        text = torch.ones(1, 2, 1152)
        mask = torch.ones(1, 2, dtype=torch.bool)

        def choose(sigma, positive, *rest):
            return torch.tensor([[0.0, 1.0]]) if positive.mean() > 0 else torch.tensor([[1.0, 0.0]])

        with (
            patch.object(model.router, "forward", side_effect=choose) as gate,
            patch.object(model, "forward", side_effect=lambda image, *args, **kwargs: torch.zeros_like(image)) as denoise,
        ):
            pipe(
                prompt_embeds=text,
                prompt_attention_mask=mask,
                negative_prompt_embeds=-text,
                negative_prompt_attention_mask=mask,
                height=24,
                width=24,
                guidance_scale=4,
                num_inference_steps=2,
                output_type="latent",
            )
        self.assertEqual(gate.call_count, 2)
        self.assertEqual([c.kwargs["expert_ids"].tolist() for c in denoise.call_args_list], [[1]] * 4)

    def test_router_comparison_learns_from_the_lower_error_expert(self):
        from simpletuner.helpers.models.hdit_plus.router import HDiTPlusRouter, route_batch

        class ConstantExpert(nn.Module):
            def __init__(self, value):
                super().__init__()
                self.value = nn.Parameter(torch.tensor(value))

            def forward(self, image, sigma, *args, **kwargs):
                return self.value.expand_as(image)

        router = HDiTPlusRouter([0.5], (2, 3))
        experts = nn.ModuleList([ConstantExpert(1.0), ConstantExpert(0.0)])
        sigma = torch.full((256,), 0.4)
        target = torch.zeros(256, 3, 2, 2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(43)
            out, loss = route_batch(experts, router, target, sigma, (None,) * 4, None, None, None, False, target, None)
        before = router(sigma, None, None, None, None).detach()
        optimizer = torch.optim.SGD(router.parameters(), lr=0.01)
        (out.square().mean() + loss).backward()
        self.assertIsNotNone(experts[1].value.grad)
        self.assertEqual(experts[1].value.grad.item(), 0.0)
        optimizer.step()
        change = router(sigma, None, None, None, None).detach() - before
        self.assertTrue(torch.all(change[:, 1] > change[:, 0]))

    def test_looped_bottleneck_reuses_blocks_with_final_pass_taps_and_shared_decoder(self):
        base = HDiTPlusTransformer2DModel(width_multiplier=1, coarse_depth=2, local_depth=1, deep_cross_attention=True)
        with torch.no_grad():
            base.rgb_out.weight.normal_(std=0.01)
        model = HDiTPlusTransformer2DModel.from_config(base.config, coarse_loops=3)
        model.load_state_dict(base.state_dict(), strict=True)
        image = torch.randn(1, 3, 24, 32)
        sigma = torch.tensor([0.4])
        calls = Counter()

        def count(name):
            def hook(module, args, output):
                calls[name] += 1

            return hook

        for name in ("encoder", "coarse", "decoder"):
            for block in getattr(model, name):
                block.register_forward_hook(count(name))
        states = {}
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            model.enable_gradient_checkpointing()
            predictions = model(image, sigma, return_loop_predictions=True, hidden_states_buffer=states)
            self.assertEqual(calls, {"encoder": 1, "coarse": 6, "decoder": 3})
            self.assertEqual(set(states), {"layer_0", "layer_1"})
            for pred in predictions:
                pred.retain_grad()
            sum(pred.square().mean() for pred in predictions).backward()
            self.assertTrue(all(pred.grad.abs().sum() > 0 for pred in predictions))
            self.assertTrue(torch.isfinite(model.coarse[0].attention.to_v.weight.grad).all())
            calls.clear()
            with torch.no_grad(), tempfile.TemporaryDirectory() as path:
                model.save_pretrained(path)
                loaded = HDiTPlusTransformer2DModel.from_pretrained(path)
                self.assertEqual(loaded.config.coarse_loops, 3)
                for key, weight in model.state_dict().items():
                    torch.testing.assert_close(loaded.state_dict()[key], weight, atol=0, rtol=0)
                expected_exits = model(image, sigma, return_loop_predictions=True)
                calls.clear()
                for loops, expected in enumerate(expected_exits, 1):
                    torch.testing.assert_close(model(image, sigma, coarse_loops=loops), expected)
                self.assertEqual(calls, {"encoder": 3, "coarse": 12, "decoder": 3})
                for invalid in (0, -1, True, 1.5):
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        loaded(image, sigma, coarse_loops=invalid)

    def test_segmented_experts_preserve_loop_gradients_history_and_consumed_taps(self):
        model = HDiTPlusTransformer2DModel(
            width_multiplier=1,
            local_depth=3,
            coarse_depth=5,
            coarse_loops=2,
            deep_cross_attention=True,
            expert_sigma_boundaries=(0.5,),
            expert_routing="fixed",
        )
        nn.init.normal_(model.experts[0].rgb_out.weight, std=0.01)
        image, sigma = torch.randn(1, 3, 24, 24), torch.tensor([0.3])

        def run():
            model.zero_grad(set_to_none=True)
            taps = {}
            outputs = model(image, sigma, return_loop_predictions=True, hidden_states_buffer=taps)
            aux = taps.pop("layer_0").square().mean()
            (sum(x.square().mean() for x in outputs) + aux).backward()
            self.assertNotIn("layer_0", taps)
            return outputs, {k: p.grad for k, p in model.named_parameters() if p.grad is not None}

        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            reference = run()
            model.set_gradient_checkpointing_interval(2)
            model.set_gradient_checkpointing_segment_stride(4)
            checkpoint = Mock(
                side_effect=lambda fn, *args: torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
            )
            model.enable_gradient_checkpointing(gradient_checkpointing_func=checkpoint)
            for expert in model.experts:
                self.assertEqual(expert.gradient_checkpointing_interval, 2)
                self.assertEqual(expert.gradient_checkpointing_segment_stride, 4)
            actual = run()
            # One encoder, two coarse segments per pass (including the tail), two decoder exits.
            self.assertEqual(checkpoint.call_count, 7)
            torch.testing.assert_close(actual, reference)
            with torch.no_grad():
                model(image, sigma)
            self.assertEqual(checkpoint.call_count, 7)

    def test_exclusive_self_attention_removes_each_heads_own_value(self):
        attention = self.make_model().coarse[0].attention
        x = torch.randn(2, 5, attention.to_q.in_features)
        with torch.no_grad():
            attention.to_out.weight.copy_(torch.eye(attention.to_out.in_features))
            v = attention._heads(attention.to_v(x))
            ordinary = attention._heads(attention(x, x))
            direction = F.normalize(v, dim=-1)
            exclusive = attention._heads(attention(x, x, exclusive=True))
            torch.testing.assert_close(exclusive, ordinary - (ordinary * direction).sum(-1, keepdim=True) * direction)

    def test_loop_supervision_uses_same_target_and_xm_winners_for_every_exit(self):
        family = HDiTPlus.__new__(HDiTPlus)
        for use_xm in (False, True):
            family.config = SimpleNamespace(xm_enabled=use_xm, xm_candidate_count=2, controlnet=False)
            family.accelerator = Accelerator(cpu=True)
            family.model = HDiTPlusTransformer2DModel.from_config(self.make_model().config, coarse_loops=3)
            family.xm_config = ExplorativeModelingConfig.from_config(family.config)
            family.crepa_regularizer = None
            with torch.no_grad():
                family.model.rgb_out.weight.normal_(std=0.01)
            rgb = torch.randn(1, 3, 24, 32)
            sigma = torch.tensor([0.35])
            batch = dict(
                latents=rgb,
                noisy_latents=torch.randn_like(rgb),
                sigmas=sigma,
                timesteps=sigma * 1000,
                hdit_conditioning=self.conditioning(1),
            )
            with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
                output = family.model_predict(batch)
                target = family.get_prediction_target(batch)
                exits = [*output["intermediate_predictions"], output["model_prediction"]]
                losses = torch.stack([(pred - target).square().flatten(1).mean(1) for pred in exits])
                winner = losses[-1].argmin()
                expected = losses[-1, winner] + losses[:-1, winner].mean()
                loss, logs = family.loss_with_logs(batch, output)
                torch.testing.assert_close(loss, expected)
                torch.testing.assert_close(logs["hdit_intermediate_loss"], losses[:-1, winner].mean())
                loss.backward()
                self.assertGreater(family.model.coarse[0].attention.to_q.weight.grad.abs().sum().item(), 0)

    def test_ema_export_matches_late_registered_time_embedding_by_name(self):
        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(model_type="full", controlnet=False, use_ema=True, validation_using_datasets=False)
        family.accelerator = Accelerator(cpu=True)
        model = family.model = HDiTPlusTransformer2DModel(
            width_multiplier=3, local_depth=1, coarse_depth=1, base_widths=(64, 64, 192)
        )
        # Simulate adding conditioning after loading. The constructor builds it before the encoder.
        embedding = model.time_embed
        del model.time_embed
        model.time_embed = embedding
        ema = EMAModel(
            family.config, family.accelerator, model.parameters(), model_cls=type(model), model_config=model.config
        )
        expected = {name: param.detach().clone() for name, param in model.named_parameters()}
        with torch.no_grad():
            model.time_embed.linear_1.weight.add_(1)

        manager = SaveHookManager(family.config, family, ema, family.accelerator, use_deepspeed_optimizer=False)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "checkpoint-1"
            output.mkdir()
            manager._save_full_model([model], [model.state_dict()], str(output), distributed_type=DistributedType.NO)
            exported = type(model).from_pretrained(output / manager.ema_model_subdir)
            torch.testing.assert_close(dict(exported.named_parameters()), expected, rtol=0, atol=0)

    def test_looped_checkpoint_resume_and_ema_export(self):
        manager = SaveHookManager.__new__(SaveHookManager)
        manager.denoiser_class = HDiTPlusTransformer2DModel
        manager.denoiser_subdir = "transformer"
        args = manager.args = SimpleNamespace(
            model_family="hdit_plus", model_type="full", hdit_coarse_loops=None, ema_device="cpu"
        )
        model = self.make_model()
        manager.ema_model = EMAModel(
            args, Accelerator(cpu=True), model.parameters(), model_cls=type(model), model_config=model.config
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "transformer"
            model.save_pretrained(path)
            cfg_file = path / "config.json"
            cfg = json.loads(cfg_file.read_text())
            del cfg["coarse_loops"]
            cfg_file.write_text(json.dumps(cfg))
            for requested, expected in ((None, 1), (3, 3), (None, 3), (2, 2)):
                args.hdit_coarse_loops = requested
                manager._load_full_model([model], folder)
                self.assertEqual(model.config.coarse_loops, expected)
                model.save_pretrained(path)
                manager.ema_model.save_pretrained(Path(folder) / "ema")
                self.assertEqual(type(model).load_config(Path(folder) / "ema")["coarse_loops"], expected)

    def test_resume_fixed_routing_from_learned_checkpoint_and_export_ema(self):
        model = HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=1, expert_sigma_boundaries=(0.5,))
        manager = SaveHookManager.__new__(SaveHookManager)
        manager.denoiser_class, manager.denoiser_subdir = type(model), "transformer"
        args = manager.args = SimpleNamespace(
            model_family="hdit_plus", model_type="full", hdit_expert_routing="fixed", ema_device="cpu"
        )
        manager.ema_model = EMAModel(
            args, Accelerator(cpu=True), model.parameters(), model_cls=type(model), model_config=model.config
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            model.save_pretrained(path / "transformer")
            manager._load_full_model([model], folder)
            self.assertEqual(model.config.expert_routing, "fixed")
            model.save_pretrained(path / "transformer")
            args.hdit_expert_routing = None
            manager._load_full_model([model], folder)
            manager.ema_model.save_pretrained(path / "ema")
            self.assertEqual(type(model).load_config(path / "ema")["expert_routing"], "fixed")

    def test_pipeline_loop_override_applies_to_both_cfg_passes(self):
        model = self.make_model().eval()
        model.register_to_config(coarse_loops=3)
        pipeline = HDiTPlusPipeline(model, FlowMatchEulerDiscreteScheduler())
        pipeline.set_progress_bar_config(disable=True)
        with (
            patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
            patch.object(model.coarse[0], "forward", wraps=model.coarse[0].forward) as coarse,
            patch.object(model.decoder[0], "forward", wraps=model.decoder[0].forward) as decoder,
        ):
            sample = pipeline(
                height=24, width=32, coarse_loops=2, num_inference_steps=2, guidance_scale=3, output_type="latent"
            ).images
        self.assertEqual(coarse.call_count, 8)
        self.assertEqual(decoder.call_count, 4)
        self.assertTrue(torch.isfinite(sample).all())

    def test_pixel_size_training_penalizes_within_cell_errors(self):
        model = HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=1, pixel_size=4)
        nn.init.normal_(model.rgb_out.weight, std=0.01)
        image = torch.randn(2, 3, 24, 32, dtype=torch.bfloat16)
        with (
            patch(
                "simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention",
                reference_neighborhood,
            ),
            torch.autocast("cpu", dtype=torch.bfloat16),
        ):
            clean = model(image, torch.ones(2), pixel_size=torch.tensor([2, 8]))
        self.assertEqual(clean.dtype, image.dtype)
        # This residual cancels exactly under any even-width cell average.
        loss = (clean.float()[..., ::2] - clean.float()[..., 1::2]).square().mean()
        loss.backward()
        self.assertGreater(model.rgb_out.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.pixel_embed.weight.grad.abs().sum().item(), 0)

    def test_pixel_size_preserves_unpooled_rgb_for_mixed_experts_at_both_exits(self):
        dense = HDiTPlusTransformer2DModel(
            width_multiplier=1,
            local_depth=1,
            coarse_depth=1,
            coarse_loops=2,
            expert_sigma_boundaries=(0.5,),
            expert_routing="fixed",
        )
        for expert in dense.experts:
            nn.init.normal_(expert.rgb_out.weight, std=0.01)
        model = HDiTPlusTransformer2DModel.from_config(dense.config, pixel_size=4)
        missing, unexpected = model.load_state_dict(dense.state_dict(), strict=False)
        self.assertEqual(missing, [f"experts.{i}.pixel_embed.weight" for i in range(2)])
        self.assertFalse(unexpected)
        x = torch.randn(4, 3, 24, 48)
        sigma = torch.tensor([0.6, 0.4, 0.2, 0.7])
        sizes = torch.tensor([2, 8, 3, 1])
        with patch(
            "simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention",
            reference_neighborhood,
        ):
            expected = dense(x, sigma, return_loop_predictions=True)
            actual = model(x, sigma, pixel_size=sizes, return_loop_predictions=True)
            for original, prediction in zip(expected, actual, strict=True):
                self.assertTrue(torch.equal(original, prediction))
            sum(t.square().mean() for t in actual).backward()
            for expert in model.experts:
                self.assertIsNone(expert.reference_patch_in)
                self.assertGreater(expert.pixel_embed.weight.grad.abs().sum().item(), 0)
            with tempfile.TemporaryDirectory() as tmp:
                model.save_pretrained(tmp)
                loaded = HDiTPlusTransformer2DModel.from_pretrained(tmp)
                self.assertEqual(loaded.config.pixel_size, 4)
                self.assertTrue(torch.equal(loaded(x, sigma, pixel_size=1), dense(x, sigma)))
        with self.assertRaisesRegex(ValueError, "whole"):
            model(x, sigma, pixel_size=5)
        with self.assertRaisesRegex(ValueError, "whole"):
            model(x, sigma, pixel_size=torch.tensor([2, 5, 3, 1]))
        with self.assertRaisesRegex(ValueError, "integer"):
            model(x, sigma, pixel_size=sizes.float())
        with self.assertRaisesRegex(ValueError, "positive"):
            model(x, sigma, pixel_size=0)
        with self.assertRaisesRegex(ValueError, "no pixel-size"):
            dense(x, sigma, pixel_size=2)

    def test_pixel_grid_variance_penalizes_only_within_cell_errors(self):
        # An alternating signal with variance 1, plus distinct per-cell and per-channel offsets.
        stripes = torch.tensor([-1.0, 1.0]).repeat(3, 3, 8, 6)
        stripes[:, 1] += 5
        stripes[..., 4:] -= 3
        stripes[2] = project_grid(stripes[2:], 4)[0]
        x = stripes.bfloat16().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            values = pixel_grid_variance((x, 2 * x, 3 * x), torch.tensor([2, 1, 4]))
        torch.testing.assert_close(values, torch.tensor([11.5, 0.0, 0.0]))
        values.sum().backward()
        self.assertFalse(x.grad[1:].any())
        self.assertGreater(x.grad[0].abs().sum().item(), 0.0)
        self.assertFalse(project_grid(x.grad, 2).any())
        torch.testing.assert_close(pixel_grid_variance((x,), 2), torch.tensor([1.0, 1.0, 0.0]))
        self.assertEqual(project_grid(x, 2).dtype, x.dtype)

    def test_pixel_grid_loss_uses_clean_rgb_and_clamped_velocity_scale(self):
        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(controlnet=False)
        family.accelerator = Accelerator(cpu=True)
        family.crepa_regularizer = None
        family.model = HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=1, pixel_size=2)
        clean = torch.tensor([-1.0, 1.0]).repeat(2, 3, 24, 16).requires_grad_()
        sigma = torch.tensor([0.01, 0.5])
        batch = dict(
            latents=torch.zeros_like(clean),
            noisy_latents=torch.randn_like(clean),
            sigmas=sigma,
            timesteps=sigma * 1000,
            hdit_conditioning=self.conditioning(2),
        )
        with patch.object(family.model, "forward", return_value=(clean,)):
            output = family.model_predict(batch)
        loss, logs = family.loss_with_logs(batch, output)
        expected = torch.tensor((1 / 0.05**2 + 1 / 0.5**2) / 2)
        torch.testing.assert_close(logs["hdit_grid_loss"], expected)
        torch.testing.assert_close(loss, 2 * expected)
        self.assertFalse(logs["hdit_grid_loss"].requires_grad)
        loss.backward()
        self.assertTrue(torch.isfinite(clean.grad).all())
        self.assertTrue((clean.grad * clean > 0).all())

    def test_anyflow_grid_supervises_only_final_clean_endpoints(self):
        from simpletuner.helpers.distillation.anyflow.distiller import AnyFlowDistiller

        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(xm_enabled=False, controlnet=False)
        family.accelerator = Accelerator(cpu=True)
        family.crepa_regularizer = None
        family.model = HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=1, pixel_size=4)
        distiller = AnyFlowDistiller(family, config={"loss_weight": 0.5, "fuse_guidance_scale": 1.0})
        clean = torch.tensor([-1.0, 1.0]).repeat(4, 3, 24, 16).requires_grad_()
        early = clean.detach().clone().requires_grad_()
        sigma = torch.tensor([0.5, 0.5, 0.5, 0.01])
        end = torch.tensor([0.5, 0.2, 0.0, 0.0])
        batch = dict(
            latents=torch.zeros_like(clean),
            noisy_latents=torch.zeros_like(clean),
            sigmas=sigma,
            timesteps=sigma * 1000,
            anyflow_r_sigmas=end,
            hdit_conditioning=self.conditioning(4),
        )
        with patch.object(family.model, "forward", return_value=(early, clean)):
            output = family.model_predict(batch)
        native, logs = family.loss_with_logs(batch, output)
        # Isolate the regularizer from the MeanFlow gradient.
        with (
            patch.object(distiller, "_meanflow_loss", return_value=torch.tensor(1.0)),
            patch.object(distiller, "_forward_logs", return_value={}),
        ):
            loss, _ = distiller.compute_distill_loss(batch, output, native)
        # At sigma 0.01 the solver integrates only 0.01/0.05 of the model's clean output.
        expected = 0.5 * (1 + 0.1 * (1 + 0.2**2) / 4)
        self.assertAlmostEqual(loss.item(), expected)
        totals = logs["progress_loss_totals"]
        self.assertEqual(totals["hdit_endpoint_grid_loss_4px"][1], 2)
        self.assertEqual(totals["hdit_endpoint_grid_loss_2px"][1], 0)
        self.assertFalse(totals["hdit_endpoint_grid_loss"][0].requires_grad)
        loss.backward()
        self.assertIsNone(early.grad)
        self.assertFalse(clean.grad[:2].any())
        self.assertTrue((clean.grad[2:] * clean[2:] > 0).all())
        torch.testing.assert_close(clean.grad[3], clean.grad[2] * 0.04)

    def test_anyflow_grid_empty_and_mixed_endpoint_groups(self):
        image = torch.zeros(3, 3, 8, 8)
        velocity = torch.tensor([-1.0, 1.0]).repeat(3, 3, 8, 4).requires_grad_()
        sizes = torch.tensor([2, 4, 8])
        sigma = torch.tensor([0.8, 0.4, 0.6])
        penalty, totals = endpoint_grid_loss(image, velocity, sigma, sigma, sizes)
        self.assertEqual(penalty.item(), 0)
        self.assertTrue(all(count == 0 for _, count in totals.values()))
        penalty.backward()
        self.assertFalse(velocity.grad.any())
        penalty, totals = endpoint_grid_loss(image, velocity, sigma, torch.tensor([0.0, 0.1, 0.0]), sizes)
        self.assertAlmostEqual(penalty.item(), 1 / 3)
        for key, expected in [("", (1.0, 2)), ("_2px", (0.64, 1)), ("_4px", (0, 0)), ("_8px", (0.36, 1))]:
            total, count = totals["hdit_endpoint_grid_loss" + key]
            self.assertAlmostEqual(total.item(), expected[0])
            self.assertEqual(count.item(), expected[1])

    def test_pixel_size_cfg_projects_only_after_the_last_callback(self):
        model = HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=1, pixel_size=2)
        nn.init.normal_(model.rgb_out.weight, std=0.01)
        pipe = HDiTPlusPipeline(model, FlowMatchEulerDiscreteScheduler(shift=3.0))
        pipe.set_progress_bar_config(disable=True)
        calls = []

        def callback(pipeline, step, timestep, kwargs):
            clean = kwargs["pred_original_sample"]
            self.assertFalse(torch.equal(clean[..., ::2], clean[..., 1::2]))
            calls.append(torch.randn_like(clean))
            return {"latents": calls[-1]}

        args = dict(
            height=24,
            width=32,
            guidance_scale=3,
            num_inference_steps=2,
            output_type="latent",
            callback_on_step_end=callback,
            callback_on_step_end_tensor_inputs=("pred_original_sample",),
        )
        with (
            patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
            patch("simpletuner.helpers.models.hdit_plus.pipeline.project_grid", wraps=project_grid) as project,
        ):
            x = pipe(**args, pixel_size=8).images
            self.assertEqual(len(calls), 2)
            self.assertEqual(project.call_count, 1)
            torch.testing.assert_close(x, F.avg_pool2d(calls[-1], 8).repeat_interleave(8, 2).repeat_interleave(8, 3))
            raw = pipe(**args, enforce_pixel_grid=False).images
            self.assertEqual(project.call_count, 1)
            self.assertTrue(torch.equal(raw, calls[-1]))
            default = pipe(**args).images
            self.assertEqual(project.call_count, 2)
            torch.testing.assert_close(default, project_grid(calls[-1], 2))

    def test_reference_projection_preserves_t2i_and_learns_from_paired_rgb(self):
        base = self.make_model().eval()
        with torch.no_grad():
            base.rgb_out.weight.normal_()
        edit = HDiTPlusTransformer2DModel.from_config(base.config, reference_conditioning=True)
        missing, unexpected = edit.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(missing, ["reference_patch_in.weight"])
        self.assertFalse(unexpected)
        image = torch.randn(2, 3, 40, 48)
        reference = torch.randn_like(image)
        sigma = torch.ones(2)
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            baseline = base(image, sigma).detach()
            for source in (None, reference):
                torch.testing.assert_close(edit(image, sigma, reference=source), baseline, rtol=0, atol=0)
            edit(image, sigma).mean().backward()
            self.assertEqual(edit.reference_patch_in.weight.grad.count_nonzero().item(), 0)
            edit.zero_grad(set_to_none=True)
            edit(image, sigma, reference=reference).square().mean().backward()
            gradient = edit.reference_patch_in.weight.grad
            self.assertTrue(torch.isfinite(gradient).all() and gradient.count_nonzero() > 0)
            with torch.no_grad():
                edit.reference_patch_in.weight.copy_(edit.patch_in.weight)
            predicted = edit(image, sigma, reference=reference)
            self.assertFalse(torch.equal(predicted, edit(image, sigma, reference=reference.flip(0))))
            torch.testing.assert_close(edit(image, sigma), baseline, rtol=0, atol=0)

    def test_depth_mixer_matches_three_independent_grn_inputs(self):
        mixer = DepthResidualMixer(width=8, history_size=4)
        with torch.no_grad():
            mixer.feature_offsets.normal_()
            mixer.token_weights.normal_()
        history = tuple(torch.randn(2, 6, 8) for _ in range(4))
        stack = torch.stack(history, dim=-2)
        for route, correction in enumerate(mixer(history)):
            feature_weights = 1 + mixer.feature_offsets[:, route]
            token_weights = (stack @ mixer.token_weights[route]).relu()[..., None]
            expected = (stack * (feature_weights + token_weights)).sum(dim=-2)
            torch.testing.assert_close(stack.sum(dim=-2) + correction, expected)

    def test_depth_mixing_preserves_checkpoint_and_learns_independent_routes(self):
        layout = dict(width_multiplier=1, local_depth=2, coarse_depth=6, window_size=3)
        plain = HDiTPlusTransformer2DModel(**layout)
        model = HDiTPlusTransformer2DModel(**layout, deep_cross_attention=True)
        with torch.no_grad():
            plain.rgb_out.weight.normal_(std=0.01)
        missing, unexpected = model.load_state_dict(plain.state_dict(), strict=False)
        self.assertTrue(missing and all(".depth_mixer." in name for name in missing))
        self.assertFalse(unexpected)
        image = torch.randn(1, 3, 16, 24)
        sigma = torch.tensor([0.5])
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            result = model(image, sigma)
            torch.testing.assert_close(plain(image, sigma), result, atol=0, rtol=0)
            result.square().mean().backward()
            for block in [*model.encoder, *model.coarse, *model.decoder]:
                for grad in (block.depth_mixer.token_weights.grad, block.depth_mixer.feature_offsets.grad):
                    self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            with torch.no_grad():
                model.coarse[3].depth_mixer.feature_offsets[0, 2].fill_(0.5)
            changed = model(image, sigma)
            self.assertFalse(torch.equal(result, changed))
            with tempfile.TemporaryDirectory() as tmp:
                model.save_pretrained(tmp)
                restored = HDiTPlusTransformer2DModel.from_pretrained(tmp)
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
                torch.testing.assert_close(restored(image, sigma), changed, atol=1e-3, rtol=1e-3)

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

    def test_scheduled_sampling_crosses_fixed_gate_with_batched_text_and_reference(self):
        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(
            scheduled_sampling_max_step_offset=1, scheduled_sampling_probability=1.0, scheduled_sampling_step_stride=32
        )
        family.accelerator = Accelerator(cpu=True)
        family.crepa_regularizer = None
        family.noise_schedule = FlowMatchEulerDiscreteScheduler(shift=3.0)
        family.model = HDiTPlusTransformer2DModel(
            width_multiplier=1,
            local_depth=1,
            coarse_depth=1,
            expert_sigma_boundaries=(0.5,),
            expert_routing="fixed",
            reference_conditioning=True,
        )
        rgb = torch.randn(2, 3, 24, 32)
        sigma = torch.tensor([0.47, 0.48])
        noise = torch.randn_like(rgb)
        batch = dict(
            latents=rgb,
            noise=noise,
            noisy_latents=rgb.lerp(noise, sigma[:, None, None, None]),
            sigmas=sigma,
            timesteps=sigma * 1000,
            hdit_conditioning=self.conditioning(2),
            conditioning_latents=rgb.clone(),
        )
        calls = []
        for index, expert in enumerate(family.model.experts):
            expert.register_forward_pre_hook(
                lambda _, args, index=index: calls.append((index, len(args[0]), torch.is_grad_enabled()))
            )
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            apply_scheduled_sampling_rollout(family, batch, family.noise_schedule, family.config)
            output = family.model_predict(batch)
            loss, _ = family.loss_with_logs(batch, output)
            loss.backward()
        self.assertEqual(calls, [(1, 2, False), (0, 2, True)])
        self.assertIsNone(family.model.experts[1].rgb_out.weight.grad)
        self.assertGreater(family.model.experts[0].rgb_out.weight.grad.abs().sum().item(), 0)

    def test_xm_rolls_candidate_batch_once_and_reuses_winners_across_exits(self):
        self._check_xm_rollout(pixel_art=False)

    def test_xm_expands_grid_sizes_for_each_candidate_and_rollout(self):
        self._check_xm_rollout(pixel_art=True)

    def _check_xm_rollout(self, *, pixel_art):
        family = HDiTPlus.__new__(HDiTPlus)
        family.config = SimpleNamespace(
            xm_enabled=True,
            xm_candidate_count=2,
            scheduled_sampling_max_step_offset=2,
            scheduled_sampling_reflexflow=True,
            controlnet=False,
        )
        family.xm_config = ExplorativeModelingConfig.from_config(family.config)
        family.accelerator = Accelerator(cpu=True)
        family.crepa_regularizer = None
        family.noise_schedule = FlowMatchEulerDiscreteScheduler(shift=3.0)
        family.model = HDiTPlusTransformer2DModel(
            width_multiplier=1,
            local_depth=1,
            coarse_depth=1,
            coarse_loops=2,
            reference_conditioning=not pixel_art,
            pixel_size=4 if pixel_art else None,
        )
        with torch.no_grad():
            family.model.rgb_out.weight.normal_(std=0.02)
        image = torch.randn(2, 3, 24, 32)
        text = self.conditioning(2)
        text[0].requires_grad_(True)
        t = torch.tensor([400, 610])
        steps = torch.tensor([2, 0])
        sigma = t / 1000
        batch = dict(
            latents=image,
            noise=torch.randn_like(image),
            noisy_latents=image,
            sigmas=sigma,
            timesteps=t.float(),
            hdit_conditioning=text,
            conditioning_latents=None if pixel_art else image.clone(),
            scheduled_sampling_plan=ScheduledSamplingPlan(t, t + steps, steps),
        )
        if pixel_art:
            batch["pixel_size"] = torch.tensor([2, 8])
        calls = []
        family.model.register_forward_pre_hook(lambda _, args: calls.append((len(args[0]), torch.is_grad_enabled())))
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            apply_scheduled_sampling_rollout(family, batch, family.noise_schedule, family.config)
            if pixel_art:
                self.assertEqual(batch["pixel_size"].tolist(), [2, 8, 2, 8])
            rolled = batch["noisy_latents"]
            self.assertEqual(len(rolled), 4)
            self.assertEqual(batch["_reflexflow_mask"].tolist(), [True, False, True, False])
            self.assertFalse(batch["_reflexflow_clean_pred"].requires_grad)
            self.assertTrue(batch["hdit_conditioning"][0].requires_grad)
            normal = batch["latents"].lerp(batch["noise"], batch["sigmas"][:, None, None, None])
            torch.testing.assert_close(rolled[1::2], normal[1::2])
            self.assertFalse(torch.allclose(rolled[::2], normal[::2]))
            self.assertFalse(torch.equal(batch["noise"][0], batch["noise"][2]))
            output = family.model_predict(batch)
            self.assertIs(rolled, batch["noisy_latents"])
            self.assertEqual(calls, [(4, False)] * 3 + [(4, True)])
            candidate_loss = family._xm_diffusion_loss_tensor(batch, output, True).flatten(1).mean(1).view(2, 2)
            final, winners = candidate_loss.min(0)
            target = family.get_prediction_target(batch)
            early = (output["intermediate_predictions"][0] - target).square().flatten(1).mean(1).view(2, 2)
            expected = final.mean() + early.gather(0, winners[None]).mean()
            if pixel_art:
                # Reconstruct the winning clean RGB independently of the variance implementation.
                grid = 0
                for pred in (output["model_prediction"], output["intermediate_predictions"][0]):
                    for col, size in enumerate((2, 8)):
                        row = winners[col] * 2 + col
                        clean = rolled[row : row + 1] - pred[row : row + 1] * sigma[col]
                        cells = F.avg_pool2d(clean, size).repeat_interleave(size, 2).repeat_interleave(size, 3)
                        grid += (clean - cells).square().mean() / sigma[col].square() / 2
                expected += grid
            loss, logs = family.loss_with_logs(batch, output)
            if pixel_art:
                torch.testing.assert_close(logs["hdit_grid_loss"], grid)
                self.assertEqual(output["hdit_grid_variance"].shape, (2,))
            else:
                self.assertNotIn("hdit_grid_loss", logs)
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(batch["xm_winner_indices"], winners)
            torch.testing.assert_close(batch["noisy_latents"], rolled[winners * 2 + torch.arange(2)])
            self.assertEqual(batch["_reflexflow_mask"].tolist(), [True, False])
            self.assertEqual(len(batch["_reflexflow_clean_pred"]), 2)
            self.assertEqual(len(batch["hdit_conditioning"]), 4)
            loss.backward()
            self.assertGreater(family.model.rgb_out.weight.grad.abs().sum().item(), 0)
            if pixel_art:
                self.assertGreater(family.model.pixel_embed.weight.grad.abs().sum().item(), 0)
            self.assertIsNotNone(text[0].grad)

    def test_xm_selects_one_draw_per_image(self):
        model = HDiTPlus.__new__(HDiTPlus)
        model.config = SimpleNamespace(
            xm_enabled=True,
            xm_candidate_count=2,
            controlnet=False,
        )
        model.accelerator = Accelerator(cpu=True)
        model.model = self.make_model()
        model.xm_config = ExplorativeModelingConfig.from_config(model.config)
        model.crepa_regularizer = None
        rgb = torch.randn(2, 3, 24, 32)
        sigma = torch.tensor([0.025, 0.8])
        conditioning = self.conditioning(2)
        batch = dict(latents=rgb, noisy_latents=rgb, sigmas=sigma, timesteps=sigma * 1000, hdit_conditioning=conditioning)
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            output = model.model_predict(batch)
        losses = (model.get_prediction_target(batch) - output["model_prediction"]).square().mean(dim=(1, 2, 3))
        expected, winners = losses.reshape(2, 2).min(dim=0)
        loss, logs = model.loss_with_logs(batch, output)
        torch.testing.assert_close(loss, expected.mean())
        torch.testing.assert_close(batch["xm_winner_indices"], winners)
        self.assertEqual(logs["xm_candidate_0_wins"] + logs["xm_candidate_1_wins"], 2)
        for actual, original in zip(batch["hdit_conditioning"], conditioning, strict=True):
            torch.testing.assert_close(actual, original)
        loss.backward()
        self.assertGreater(model.model.rgb_out.weight.grad.abs().sum().item(), 0)

    def test_rejects_nextlat_for_hdit_plus(self):
        model = HDiTPlus.__new__(HDiTPlus)
        model.config = SimpleNamespace(model_type="full", nextlat_enabled=True)
        with patch("simpletuner.helpers.models.hdit_plus.model.ImageModelFoundation.check_user_config"):
            with self.assertRaisesRegex(ValueError, "NextLat is unsupported"):
                model.check_user_config()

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

    def test_umt5_mixed_batch_encodes_complete_json_with_special_tokens(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[PAD]": 1, "</s>": 2}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 2)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]")
        encoder = Mock(device=torch.device("cpu"))
        encoder.side_effect = lambda **kw: SimpleNamespace(last_hidden_state=kw["input_ids"].unsqueeze(-1).float())
        short = '{"high_level_description":"a ship"}'
        long = json.dumps({"high_level_description": "a ship", "inventory": {"items": "many " * 40}})
        _, mask = encode_stream(tokenizer, encoder, [short, long, "sea " * 60, ""], 24, penultimate=False, fit_json=True)
        self.assertEqual(mask.sum(1).tolist(), [len(tokenizer(short).input_ids)] * 2 + [24, 0])
        self.assertTrue(torch.equal(*encoder.call_args.kwargs["input_ids"][:2]))

    def test_structured_caption_routes_to_each_encoder_in_training_and_sampling(self):
        caption = json.dumps({"high_level_description": "A blue heron", "style_description": {"medium": "photo"}})
        prompts = [caption, "plain text", "", "{literal", '{"other": "text"}']
        foundation = HDiTPlus.__new__(HDiTPlus)
        foundation.tokenizers, foundation.text_encoders = [Mock(), Mock()], [Mock(), Mock()]
        foundation._penultimate_text = True
        pipeline = SimpleNamespace(
            transformer=SimpleNamespace(config=SimpleNamespace(text_attention_interval=None)),
            tokenizer=foundation.tokenizers[0],
            tokenizer_2=foundation.tokenizers[1],
            text_encoder=foundation.text_encoders[0],
            text_encoder_2=foundation.text_encoders[1],
        )
        for module, encode in (
            ("model", foundation._encode_prompts),
            ("pipeline", lambda batch: HDiTPlusPipeline.encode_prompt(pipeline, batch)),
        ):
            with (
                self.subTest(module=module),
                patch(f"simpletuner.helpers.models.hdit_plus.{module}.encode_stream", return_value=(None, None)) as stream,
            ):
                encode(prompts)
                siglip, umt5 = stream.call_args_list
                self.assertEqual(siglip.args[2], ["A blue heron", *prompts[1:]])
                self.assertEqual(umt5.args[2], prompts)
                self.assertTrue(umt5.kwargs["fit_json"])
                self.assertFalse(siglip.kwargs.get("fit_json", False))
        self.assertIsNotNone(foundation.text_embed_cache_context_key({}, prompt=caption))
        self.assertIsNone(foundation.text_embed_cache_context_key({}, prompt="plain text"))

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

    def test_edit_flavours_warm_start_from_a_text_only_checkpoint(self):
        base = self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            base.save_pretrained(Path(directory) / "transformer")
            for flavour in ("128px-edit", "128px-edit-dca"):
                family = HDiTPlus.__new__(HDiTPlus)
                family.config = SimpleNamespace(
                    pretrained_model_name_or_path=directory, model_flavour=flavour, revision=None
                )
                with self.subTest(flavour=flavour):
                    model = type(base).from_pretrained(directory, subfolder="transformer", **family.pretrained_load_args({}))
                    self.assertTrue(family.supports_conditioning_dataset())
                    self.assertTrue(model.config.reference_conditioning)
                    self.assertEqual(model.config.deep_cross_attention, flavour == "128px-edit-dca")
                    original = base.state_dict()
                    for name, value in model.state_dict().items():
                        if name in original:
                            torch.testing.assert_close(value, original[name], rtol=0, atol=0, msg=name)
                        else:
                            self.assertEqual(value.count_nonzero().item(), 0, name)

    def test_twinflow_samples_full_short_and_arbitrary_intervals_before_interpolation(self):
        family = object.__new__(HDiTPlus)
        family.config = SimpleNamespace(flow_sigmoid_scale=1.0, flow_schedule_shift=1.0, twinflow_enabled=True)
        family.model = None
        family.accelerator = Accelerator(cpu=True)
        family.noise_schedule = None
        batch = {"latents": torch.zeros(30, 3, 8, 8), "input_noise": torch.ones(30, 3, 8, 8)}
        batch["noise"] = batch["input_noise"]
        with (
            torch.random.fork_rng(devices=[]),
            patch.object(family, "_get_dataset_timestep_sampling_offset", return_value=0),
        ):
            torch.manual_seed(12)
            t = family.sample_default_flow_sigmas(batch, {})
        batch.update(sigmas=t, timesteps=1000 * t)
        family._prepare_flow_noisy_latents(batch)
        family._twinflow_store_rng = False
        family._prepare_twinflow_metadata(batch)
        r = batch["twinflow_tt"]
        self.assertEqual(r.shape, (30, 1, 1, 1))
        self.assertTrue((r >= 0).all() and (r < batch["sigmas"]).all())
        torch.testing.assert_close(batch["noisy_latents"], batch["sigmas"].expand_as(batch["latents"]))
        self.assertEqual((t == 1).sum(), 10)
        self.assertEqual((r == 0).sum(), 10)
        self.assertGreaterEqual((r >= batch["sigmas"] * 0.95).sum(), 10)

    @torch.no_grad()
    def test_twinflow_upgrade_preserves_base_then_roundtrips_learned_endpoint(self):
        rgb = torch.randn(2, 3, 32, 48)
        t, r = torch.tensor([0.8, 0.6]), torch.tensor([0.3, 0.0])
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            model = HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=2)
            model.rgb_out.weight.normal_(std=0.01)
            original = model(rgb, t)
            model.enable_flowmap_time_conditioning(residual=True)
            torch.testing.assert_close(model(rgb, t, r_timestep=r), original, atol=0, rtol=0)
            self.assertTrue(all(hasattr(p, "infshape") for p in model.delta_time_embed.parameters()))
            model.delta_time_embed.linear_2.weight.normal_(std=0.01)
            expected = model(rgb, t, r_timestep=r)
            self.assertFalse(torch.allclose(model(rgb, t, r_timestep=t), expected))
            with tempfile.TemporaryDirectory() as folder:
                model.save_pretrained(folder)
                restored = HDiTPlusTransformer2DModel.from_pretrained(folder)
                self.assertTrue(restored.config.residual_time_embedding)
                self.assertEqual(list(model.state_dict()), list(restored.state_dict()))
                torch.testing.assert_close(restored(rgb, t, r_timestep=r), expected)

    def test_twinflow_rgb_teacher_guidance_and_four_step_validation(self):
        from simpletuner.helpers.training.custom_schedule import TwinFlowScheduler
        from simpletuner.helpers.training.validation import Validation

        family = HDiTPlus(
            SimpleNamespace(
                pretrained_model_name_or_path=None,
                pretrained_vae_model_name_or_path=None,
                vae_path=None,
                model_flavour="256px",
                model_type="full",
                flow_schedule_shift=3.0,
                weight_dtype=torch.float32,
                controlnet=False,
                twinflow_enabled=True,
                twinflow_target_step_count=4,
                use_ema=True,
                ema_device="cpu",
                ema_cpu_only=True,
            ),
            Accelerator(cpu=True),
        )
        model = family.model = HDiTPlusTransformer2DModel(
            width_multiplier=1, local_depth=1, coarse_depth=2, coarse_loops=2, pixel_size=4
        )
        family.post_model_load_setup()
        with torch.no_grad():
            model.rgb_out.weight.normal_(std=0.01)
        family.ema_model = EMAModel(family.config, family.accelerator, model.parameters())
        with torch.no_grad():
            model.patch_in.weight.add_(0.05)
        original = model.patch_in.weight.detach().clone()
        rgb = torch.randn(2, 3, 32, 48)
        noise = torch.randn_like(rgb)
        sigma = torch.tensor([0.75, 0.01])
        batch = dict(
            latents=rgb,
            noise=noise,
            noisy_latents=torch.lerp(rgb, noise, sigma[:, None, None, None]),
            sigmas=sigma,
            timesteps=sigma * 1000,
            pixel_size=torch.tensor([1, 4]),
            text_encoder_output=dict(zip(TEXT_FIELDS, self.conditioning(2), strict=True)),
        )
        family._prepare_twinflow_metadata(batch)
        batch = family.prepare_batch_conditions(batch, {})
        cond, uncond = family._twinflow_cfg_batches(batch)
        self.assertIs(cond["pixel_size"], uncond["pixel_size"])
        self.assertTrue(any(x is not None for x in cond["hdit_conditioning"]))
        self.assertEqual(uncond["hdit_conditioning"], (None,) * 4)
        torch.testing.assert_close(family._twinflow_velocity_target(batch)[1], (noise - rgb)[1] * 0.2)
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            with patch.object(model, "forward", wraps=model.forward) as forward:
                out = family.model_predict(batch)
                loss, logs = family.loss_with_logs(batch, out)
                loss, _ = family.auxiliary_loss(out, batch, loss)
                self.assertEqual(forward.call_count, 5)
                self.assertTrue(all(call.kwargs["pixel_size"] is batch["pixel_size"] for call in forward.call_args_list))
                student, cond, uncond, first, last = forward.call_args_list
                end = batch["twinflow_tt"].flatten()
                torch.testing.assert_close(student.kwargs["r_timestep"], end)
                for call in (cond, uncond):
                    torch.testing.assert_close(call.kwargs["r_timestep"], sigma)
                torch.testing.assert_close(first.kwargs["r_timestep"], last.args[1])
                torch.testing.assert_close(last.kwargs["r_timestep"], end)
            for key in ("twinflow_base", "twinflow_realvel", "hdit_grid_loss"):
                self.assertGreater(logs[key], 0)
            torch.testing.assert_close(
                loss.detach(), logs["twinflow_base"] + logs["hdit_grid_loss"] + logs["hdit_intermediate_loss"]
            )
            torch.testing.assert_close(model.patch_in.weight, original)
            loss.backward()
            self.assertTrue(torch.isfinite(model.patch_in.weight.grad).all())
            gradient = model.delta_time_embed.linear_2.weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum(), 0)
            for steps, stochastic in ((4, 0.0), (2, 1.0)):
                family.config.twinflow_target_step_count = steps
                scheduler = Validation.setup_scheduler(SimpleNamespace(config=family.config, model=family, distiller=None))
                self.assertIsInstance(scheduler, TwinFlowScheduler)
                self.assertEqual(scheduler.stochast_ratio, stochastic)
                pipe = HDiTPlusPipeline(model.eval(), scheduler)
                pipe.set_progress_bar_config(disable=True)
                with patch.object(model, "forward", wraps=model.forward) as forward:
                    sample = pipe(
                        height=32, width=48, num_inference_steps=steps, guidance_scale=0, pixel_size=4, output_type="latent"
                    ).images
                self.assertTrue(torch.isfinite(sample).all())
                endpoints = torch.cat([call.kwargs["r_timestep"] for call in forward.call_args_list])
                expected = torch.zeros(steps) if stochastic else pipe.scheduler.sigmas[1:]
                torch.testing.assert_close(endpoints, expected)

    def test_self_flow_grid_centers_rgb_across_noise_patches(self):
        image = torch.randn(3, 3, 32, 48)
        scale = torch.rand(3, 1, 4, 6).clamp_min(0.05).repeat_interleave(8, 2).repeat_interleave(8, 3)
        sizes = torch.tensor([16, 1, 4])
        actual = pixel_grid_variance((image,), sizes, velocity_scale=scale)
        expected = torch.stack(
            [
                ((rgb - project_grid(rgb, size)) / sigma).square().mean()
                for rgb, size, sigma in zip(image.split(1), sizes.tolist(), scale.split(1), strict=True)
            ]
        )
        torch.testing.assert_close(actual, expected)

    @torch.no_grad()
    def test_self_flow_teacher_stops_at_final_loop_tap(self):
        rgb = torch.randn(2, 3, 32, 48)
        sigma = torch.tensor([0.1, 0.7])
        for loops, tap in ((1, 0), (2, 1), (2, 2)):
            with (
                self.subTest(loops=loops, tap=tap),
                patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
            ):
                model = HDiTPlusTransformer2DModel(width_multiplier=1, local_depth=1, coarse_depth=3, coarse_loops=loops)
                states = {}
                model(rgb, sigma, hidden_states_buffer=states)
                with (
                    patch.object(model.coarse[-1], "forward", wraps=model.coarse[-1].forward) as last,
                    patch.object(model.decoder[0], "forward", wraps=model.decoder[0].forward) as decode,
                ):
                    features = model(rgb, sigma, return_coarse_layer=tap)
                torch.testing.assert_close(features, states[f"layer_{tap}"], rtol=0, atol=0)
                self.assertEqual(last.call_count, loops if tap == 2 else loops - 1)
                decode.assert_not_called()

    def test_dense_self_flow_patches_preserve_coarse_times_and_pixel_scales(self):
        torch.manual_seed(13)
        family = HDiTPlus(
            SimpleNamespace(
                pretrained_model_name_or_path=None,
                pretrained_vae_model_name_or_path=None,
                vae_path=None,
                model_flavour="256px",
                flow_schedule_shift=3.0,
                weight_dtype=torch.float32,
                controlnet=False,
                crepa_enabled=True,
                irepa_enabled=True,
                crepa_feature_source="self_flow",
                crepa_self_flow_mask_ratio=0.1,
                crepa_block_index=0,
                crepa_teacher_block_index=1,
                crepa_lambda=0.05,
                crepa_sigma_scaling=True,
                use_ema=True,
                ema_device="cpu",
                ema_cpu_only=True,
            ),
            Accelerator(cpu=True),
        )
        model = family.model = HDiTPlusTransformer2DModel(
            width_multiplier=1, local_depth=1, coarse_depth=2, coarse_loops=2, pixel_size=4
        )
        family.post_model_load_setup()
        with torch.no_grad():
            model.rgb_out.weight.normal_(std=0.01)
        family.ema_model = EMAModel(family.config, family.accelerator, model.parameters())
        with torch.no_grad():
            model.patch_in.weight.add_(0.05)
        original = model.patch_in.weight.detach().clone()
        rgb = torch.randn(2, 3, 32, 48)
        noise = torch.randn_like(rgb)
        base = torch.tensor([0.75, 0.25])
        alt = 1 - base
        batch = dict(
            latents=rgb,
            noise=noise,
            input_noise=noise,
            sigmas=base,
            timesteps=base * 1000,
            pixel_size=torch.tensor([1, 16]),
            hdit_conditioning=self.conditioning(2),
        )
        draw = torch.ones(2, 4, 6)
        draw[:, ::2, 1::2] = 0
        with (
            patch.object(family, "sample_flow_sigmas", return_value=(alt, alt * 1000)),
            patch("torch.rand", return_value=draw),
        ):
            family._prepare_crepa_self_flow_batch(batch, {})
        expected = torch.where(draw.bool(), base[:, None, None], alt[:, None, None])
        expected = expected.repeat_interleave(8, 1).repeat_interleave(8, 2)[:, None]
        torch.testing.assert_close(batch["sigmas"], expected)
        torch.testing.assert_close(batch["crepa_teacher_noisy_latents"], torch.lerp(rgb, noise, 0.25))
        torch.testing.assert_close(family.get_prediction_target(batch), noise - rgb)
        with patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood):
            with torch.no_grad():
                same = base[:, None, None, None].expand_as(expected)
                p = model(rgb, same, *batch["hdit_conditioning"], pixel_size=batch["pixel_size"])
                q = model(rgb, base, *batch["hdit_conditioning"], pixel_size=batch["pixel_size"])
                # Projecting a pair changes GEMM rounding before BF16 neighborhood attention.
                torch.testing.assert_close(p, q, atol=2e-3, rtol=1e-3)
            out = family.model_predict(batch)
            self.assertEqual(set(out["hidden_states_buffer"]), {"layer_0", "layer_1"})
            loss, logs = family.loss_with_logs(batch, out)
            self.assertEqual(out["hdit_spatial_grid_loss"][0].item(), 0.0)
            self.assertGreater(logs["hdit_grid_loss"].item(), 0)
            with (
                patch.object(family.config, "ema_device", "accelerator"),
                patch.object(family.ema_model, "store", wraps=family.ema_model.store) as store,
                patch.object(model.decoder[0], "forward", wraps=model.decoder[0].forward) as decode,
            ):
                loss, aux = family.auxiliary_loss(out, batch, loss)
                self.assertTrue(store.call_args.kwargs["on_device"])
                decode.assert_not_called()
            self.assertIn("crepa_loss", aux)
            torch.testing.assert_close(model.patch_in.weight, original)
            loss.backward()
        for param in (model.patch_in.weight, model.crepa_projector.projection.weight, model.pixel_embed.weight):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().max().item(), 0)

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
            crepa_sigma_scaling=True,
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
            Path(__file__).resolve().parents[1]
            / "simpletuner/examples/hdit_plus/64px-all-blocks/default/webshart-irepa/config.json"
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
        self.assertEqual(set(output["hidden_states_buffer"]), {"layer_0"})
        self.assertNotIn("crepa_hidden_states", output)
        target = foundation.get_prediction_target(batch)
        torch.testing.assert_close(target, noise - rgb, atol=1e-6, rtol=1e-6)
        loss = F.mse_loss(output["model_prediction"], target)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, logs = foundation.auxiliary_loss(output, batch, loss)
        self.assertEqual(foundation.crepa_regularizer.encoder.last_frame_shape, (98, 140))
        self.assertIn("crepa_loss", logs)
        self.assertAlmostEqual(logs["crepa_weight"], 0.02)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(projected.grad).all())
        optimizer.step()
        self.assertEqual(optimizer.state[projected]["shift"].dtype, torch.bfloat16)

        optimizer.zero_grad(set_to_none=True)
        foundation.crepa_regularizer.base_weight = 0
        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
        ):
            output = foundation.model_predict(batch)
            loss = F.mse_loss(output["model_prediction"], target)
            loss, _ = foundation.auxiliary_loss(output, batch, loss)
        loss.backward()
        for param in foundation.crepa_regularizer.projector.parameters():
            self.assertIsNotNone(param.grad)
            self.assertEqual(param.grad.count_nonzero().item(), 0)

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

    def test_edit_flavour_keeps_penultimate_conditioning_in_every_block(self):
        foundation = HDiTPlus.__new__(HDiTPlus)
        foundation.config = SimpleNamespace(
            model_flavour="128px-edit", pretrained_model_name_or_path=None, pretrained_transformer_model_name_or_path=None
        )
        with (
            torch.device("meta"),
            patch.object(foundation, "apply_gradient_checkpointing_settings"),
            patch.object(foundation, "post_model_load_setup"),
        ):
            foundation.load_model(move_to_device=False)
        model = foundation.model
        self.assertIsNone(model.config.text_attention_interval)
        self.assertTrue(foundation._penultimate_text)
        self.assertTrue(foundation.supports_conditioning_dataset())
        self.assertEqual(model.reference_patch_in.weight.shape, model.patch_in.weight.shape)

    def test_128px_reference_layout_and_mup_shapes(self):
        foundation = HDiTPlus.__new__(HDiTPlus)
        foundation.config = SimpleNamespace(
            model_flavour="128px", pretrained_model_name_or_path=None, pretrained_transformer_model_name_or_path=None
        )
        with (
            torch.device("meta"),
            patch.object(foundation, "apply_gradient_checkpointing_settings"),
            patch.object(foundation, "post_model_load_setup"),
        ):
            foundation.load_model(move_to_device=False)
        model = foundation.model
        model.set_mup_shapes(rescale_params=False)
        self.assertEqual((model.local_width, model.width, model.time_embed.linear_1.out_features), (384, 768, 768))
        self.assertEqual((len(model.encoder), len(model.coarse), len(model.decoder)), (2, 11, 2))
        self.assertEqual((model.config.patch_size, model.config.window_size, model.rgb_out.width_mult()), (4, 7, 3))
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
        # Padded and unpadded text attention can use different reduction orders before BF16 image attention.
        model = self.make_model().double().eval()
        rgb = torch.randn(2, 3, 24, 32, dtype=torch.float64)
        sigma = torch.full((2,), 0.5)
        embeddings, mask, second_embeddings, second_mask = self.conditioning(2)
        mask[1] = False
        with (
            torch.no_grad(),
            patch("simpletuner.helpers.models.hdit_plus.transformer.neighborhood_attention", reference_neighborhood),
        ):
            model.rgb_out.weight.normal_(std=0.01)
            model.null_text.normal_()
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

    def test_skrample_follows_shifted_rgb_flow_to_the_guided_clean_endpoint(self):
        model = self.make_model()
        seed = 29
        noise = torch.randn((1, 3, 24, 32), generator=torch.Generator().manual_seed(seed))
        guided = torch.full_like(noise, 0.5)

        def predict(image, sigma, siglip, *args):
            return torch.full_like(image, 0.25 if siglip is not None else 0.0)

        with patch.object(model, "forward", side_effect=predict):
            for shift, steps in ((0.0, 6), (1.0, 50), (3.0, 30)):
                with self.subTest(shift=shift, steps=steps):
                    pipe = HDiTPlusPipeline(model, FlowMatchEulerDiscreteScheduler(shift=shift))
                    pipe.set_progress_bar_config(disable=True)
                    expected = FlowMatchEulerDiscreteScheduler(shift=shift or 1.0)
                    expected.set_timesteps(steps)
                    seen = []

                    def check_step(pipe, step, timestep, values):
                        seen.append(timestep.item())
                        want = torch.lerp(guided, noise, expected.sigmas[step + 1])
                        torch.testing.assert_close(values["latents"], want, atol=2e-6, rtol=2e-6)
                        return {}

                    result = pipe(
                        height=24,
                        width=32,
                        num_inference_steps=steps,
                        guidance_scale=2,
                        prompt_embeds=torch.ones(1, 1, 1152),
                        generator=torch.Generator().manual_seed(seed),
                        callback_on_step_end=check_step,
                        output_type="latent",
                    ).images
                    self.assertEqual(seen, expected.timesteps.tolist())
                    torch.testing.assert_close(result, guided, rtol=0, atol=0)

    def test_explicit_skrample_and_stochastic_flow_schedulers_use_their_own_steps(self):
        model = self.make_model()
        with patch.object(model, "forward", side_effect=lambda image, *args: torch.full_like(image, 0.25)):
            for scheduler in (
                SkrampleWrapperScheduler(UniPC(), Linear(), DataModel()),
                FlowMatchEulerDiscreteScheduler(shift=3.0, stochastic_sampling=True),
            ):
                with self.subTest(scheduler=type(scheduler).__name__):
                    pipe = HDiTPlusPipeline(model, scheduler)
                    pipe.set_progress_bar_config(disable=True)
                    trajectory = []

                    def record(pipe, step, timestep, values):
                        trajectory.append(values["latents"])
                        return {}

                    runs = []
                    for _ in range(2):
                        trajectory.clear()
                        final = pipe(
                            height=24,
                            width=32,
                            num_inference_steps=6,
                            output_type="latent",
                            generator=torch.Generator().manual_seed(42),
                            callback_on_step_end=record,
                        ).images
                        torch.testing.assert_close(final, torch.full_like(final, 0.25), atol=1e-6, rtol=0)
                        runs.append(torch.stack(trajectory))
                    torch.testing.assert_close(*runs, atol=0, rtol=0)

    def test_encoderless_pipeline_rejects_text_but_allows_unconditional_prompts(self):
        pipe = HDiTPlusPipeline(self.make_model(), FlowMatchEulerDiscreteScheduler())
        self.assertEqual(pipe.encode_prompt(""), (None,) * 4)
        with self.assertRaisesRegex(ValueError, "text encoder or precomputed embeddings"):
            pipe(prompt=["", "a red bicycle"])
        with self.assertRaisesRegex(ValueError, "text encoder or precomputed embeddings"):
            pipe(prompt_embeds=torch.ones(1, 1, 1152), negative_prompt="blue", guidance_scale=2.0)

    def test_model_card_pipeline_import_reopens_the_export(self):
        pipe = HDiTPlusPipeline(self.make_model(), FlowMatchEulerDiscreteScheduler(shift=3))
        with tempfile.TemporaryDirectory() as folder:
            pipe.save_pretrained(folder)
            namespace = {}
            args = SimpleNamespace(model_family="hdit_plus", model_type="full", lora_type="standard")
            exec(_model_imports(args), namespace)
            restored = namespace["DiffusionPipeline"].from_pretrained(folder, local_files_only=True)
            self.assertIsInstance(restored, HDiTPlusPipeline)
            self.assertEqual(restored.scheduler.config.shift, 3)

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
