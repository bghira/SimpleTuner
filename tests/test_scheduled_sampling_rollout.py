import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from torch.testing import assert_close

from simpletuner.diff2flow.bridge import DiffusionToFlowBridge
from simpletuner.helpers.models.common import ModelFoundation, PredictionTypes
from simpletuner.helpers.scheduled_sampling.plan import ScheduledSamplingPlan, build_rollout_schedule, rollout_probability
from simpletuner.helpers.scheduled_sampling.reflexflow import apply_reflexflow, flow_coordinates
from simpletuner.helpers.scheduled_sampling.rollout import apply_scheduled_sampling_rollout
from simpletuner.helpers.scheduled_sampling.skrample_adapter import make_sampler, make_sigma_schedule_from_ddpm


class _DummySampler:
    require_previous = 0

    def sample(self, current, x_pred, *, step, model_transform, schedule, noise, previous):
        # Return the provided x_pred as the next state; sufficient to validate rollout wiring.
        return types.SimpleNamespace(final=x_pred)


class _DummyModel:
    PREDICTION_TYPE = PredictionTypes.EPSILON

    def model_predict(self, prepared_batch):
        # Provide a small correction so rollout actually moves the state.
        return torch.full_like(prepared_batch["noisy_latents"], 0.2)


class _DummyFlowScheduler:
    def __init__(self, num_train_timesteps: int = 4):
        self.config = SimpleNamespace(num_train_timesteps=num_train_timesteps)
        self.sigmas = torch.linspace(0.0, 1.0, num_train_timesteps)

    def add_noise(self, latents, noise, timesteps):
        sigma = self.sigmas[timesteps.long()].to(device=latents.device, dtype=latents.dtype)
        while sigma.dim() < latents.dim():
            sigma = sigma.view(-1, *([1] * (latents.dim() - 1)))
        return (1 - sigma) * latents + sigma * noise


class _DummyFlowModel:
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING

    flow_matching_timesteps_from_sigmas = ModelFoundation.flow_matching_timesteps_from_sigmas
    scheduled_sampling_prediction = ModelFoundation.scheduled_sampling_prediction
    prediction_to_noiseward_flow = ModelFoundation.prediction_to_noiseward_flow
    flow_matching_target_direction = ModelFoundation.flow_matching_target_direction

    def __init__(self, value: float = 0.1):
        self.value = value

    def model_predict(self, prepared_batch):
        return torch.full_like(prepared_batch["noisy_latents"], self.value)


class ScheduledSamplingRolloutTests(unittest.TestCase):
    def test_batched_shifted_flow_preserves_conditioning_and_target_coordinates(self):
        scheduler = _DummyFlowScheduler(1000)
        scheduler.sigmas = torch.linspace(1, 0, 1000)
        model = _DummyFlowModel()
        sigmas = torch.tensor([0.79925, 0.8, 0.2]).reshape(-1, 1, 1, 1)
        target = sigmas.flatten() * 1000
        steps = torch.tensor([2, 1, 0])
        references = [torch.arange(3), torch.arange(3) + 4]
        text = (torch.randn(3, 4, 2), torch.ones(3, 4), None, None)
        batch = dict(
            latents=torch.zeros_like(sigmas),
            input_noise=torch.ones_like(sigmas),
            noise=torch.zeros_like(sigmas),
            noisy_latents=sigmas.clone(),
            sigmas=sigmas,
            timesteps=target,
            hdit_conditioning=text,
            model_inputs={"video": {"conditioning_latents": references}},
            scheduled_sampling_plan=ScheduledSamplingPlan(target.long(), target.long() + steps, steps),
        )
        calls = []

        def predict(prepared_batch):
            self.assertFalse(torch.is_grad_enabled())
            self.assertIs(prepared_batch["hdit_conditioning"], text)
            self.assertIs(prepared_batch["model_inputs"]["video"]["conditioning_latents"], references)
            self.assertEqual(len(prepared_batch["noisy_latents"]), 3)
            assert_close(prepared_batch["sigmas"].flatten() * 1000, prepared_batch["timesteps"])
            calls.append(prepared_batch["sigmas"].flatten())
            return torch.zeros_like(sigmas)

        model.controlnet_predict = predict
        apply_scheduled_sampling_rollout(model, batch, scheduler, SimpleNamespace(controlnet=True))
        self.assertEqual(len(calls), 2)
        assert_close(calls[0], torch.tensor([0.80125, 0.801, 0.2]))
        assert_close(calls[1], torch.tensor([0.80025, 0.8, 0.2]))
        assert_close(batch["noisy_latents"].flatten(), calls[0])
        self.assertIs(batch["timesteps"], target)
        self.assertIs(batch["sigmas"], sigmas)

    def test_native_inverse_time_and_velocity_with_generated_plan(self):
        model = _DummyFlowModel(-1.0)
        model.flow_matching_timesteps_from_sigmas = lambda sigma, **kwargs: 1 - sigma
        model.flow_matching_target_direction = lambda: -1
        sigma = torch.tensor([0.3, 0.9995, 1.0])
        latents = torch.zeros(3, 2, 2)
        batch = dict(
            latents=latents,
            noise=torch.ones_like(latents),
            sigmas=sigma,
            timesteps=1 - sigma,
            noisy_latents=sigma[:, None, None].expand_as(latents),
        )
        with patch.object(model, "model_predict", wraps=model.model_predict) as predict:
            apply_scheduled_sampling_rollout(
                model,
                batch,
                _DummyFlowScheduler(1000),
                SimpleNamespace(scheduled_sampling_max_step_offset=1, scheduled_sampling_probability=1.0),
            )
        predict.assert_called_once()
        assert_close(predict.call_args.kwargs["prepared_batch"]["timesteps"], torch.tensor([0.699, 0.0, 0.0]))
        assert_close(batch["noisy_latents"][:, 0, 0], sigma)

    def test_edm_rollout_in_normalized_coordinates(self):
        model = _DummyModel()
        model.PREDICTION_TYPE = PredictionTypes.SAMPLE
        model.sigma_max = 80.0
        sigma = torch.tensor([0.2, 1.0, 80.0])
        latents = torch.randn(3, 2, 3, 2, 2)
        noise = torch.randn_like(latents)
        base = latents + sigma.view(3, 1, 1, 1, 1) * noise
        batch = dict(latents=latents, noise=noise, noisy_latents=base, sigmas=sigma, timesteps=sigma)

        def predict(prepared_batch):
            assert_close(prepared_batch["noisy_latents"], latents + prepared_batch["sigmas"].view(3, 1, 1, 1, 1) * noise)
            return latents

        model.model_predict = predict
        apply_scheduled_sampling_rollout(
            model, batch, None, SimpleNamespace(scheduled_sampling_max_step_offset=1, scheduled_sampling_probability=1.0)
        )
        assert_close(batch["noisy_latents"], base)

    def test_batched_diffusion_matches_single_trajectories(self):
        scheduler = DDPMScheduler(num_train_timesteps=100)
        target = torch.tensor([12, 22, 12, 45, 25])
        steps = torch.tensor([3, 2, 3, 0, 1])
        latents = torch.randn(5, 2, 2, 2)
        noise = torch.randn_like(latents)
        model = _DummyModel()

        def run(index):
            t, k = target[index], steps[index]
            batch = dict(
                latents=latents[index],
                noise=noise[index],
                timesteps=t,
                noisy_latents=scheduler.add_noise(latents[index], noise[index], t),
                scheduled_sampling_plan=ScheduledSamplingPlan(t, t + k, k),
            )
            return apply_scheduled_sampling_rollout(model, batch, scheduler, config)["noisy_latents"]

        for kind in (PredictionTypes.EPSILON, PredictionTypes.V_PREDICTION, PredictionTypes.SAMPLE):
            model.PREDICTION_TYPE = kind
            for sampler in ("euler", "unip", "unipc", "dpm"):
                with self.subTest(kind=kind, sampler=sampler):
                    config = SimpleNamespace(scheduled_sampling_sampler=sampler)
                    with patch.object(model, "model_predict", wraps=model.model_predict) as predict:
                        result = run(slice(None))
                    self.assertEqual(predict.call_count, 3)
                    self.assertEqual([len(c.kwargs["prepared_batch"]["timesteps"]) for c in predict.call_args_list], [5] * 3)
                    assert_close(result, torch.cat([run(slice(i, i + 1)) for i in range(5)]))

    def test_stride_changes_distance_without_adding_forwards(self):
        model = _DummyFlowModel(0.0)
        scheduler = _DummyFlowScheduler(1000)
        sigma = torch.tensor([0.48, 0.9905, 1.0])
        batch = dict(
            latents=torch.zeros(3, 1),
            noise=torch.ones(3, 1),
            timesteps=sigma * 1000,
            sigmas=sigma,
            noisy_latents=sigma[:, None],
        )
        config = SimpleNamespace(
            scheduled_sampling_step_stride=32, scheduled_sampling_max_step_offset=1, scheduled_sampling_probability=1.0
        )
        with patch.object(model, "model_predict", wraps=model.model_predict) as predict:
            apply_scheduled_sampling_rollout(model, batch, scheduler, config)
        predict.assert_called_once()
        assert_close(batch["noisy_latents"].flatten(), torch.tensor([0.512, 1.0, 1.0]))
        assert_close(batch["sigmas"], sigma)
        assert_close(predict.call_args.kwargs["prepared_batch"]["timesteps"], torch.tensor([512.0, 1000.0, 1000.0]))

    def test_discrete_stride_clips_first_step_and_preserves_solver_history(self):
        scheduler = DDPMScheduler(num_train_timesteps=100)
        target = torch.tensor([5, 72, 91, 99])
        clean = torch.randn(4, 2, 2, 2)
        noise = torch.randn_like(clean)
        model = _DummyModel()
        model.PREDICTION_TYPE = PredictionTypes.SAMPLE
        with patch("torch.randint", return_value=torch.tensor([3, 3, 3, 3])):
            plan = build_rollout_schedule(
                num_train_timesteps=100, batch_size=4, max_step_offset=3, device="cpu", base_timesteps=target, step_stride=20
            )
        self.assertEqual(plan.source_timesteps.tolist(), [65, 99, 99, 99])
        self.assertEqual(plan.rollout_steps.tolist(), [3, 2, 1, 0])
        for sampler in ("euler", "unip", "unipc", "dpm"):
            with self.subTest(sampler=sampler):
                times = []

                def predict(prepared_batch):
                    times.append(prepared_batch["timesteps"].tolist())
                    return clean

                model.model_predict = predict
                expected = scheduler.add_noise(clean, noise, target)
                batch = dict(
                    latents=clean, noise=noise, timesteps=target, noisy_latents=expected, scheduled_sampling_plan=plan
                )
                apply_scheduled_sampling_rollout(
                    model, batch, scheduler, SimpleNamespace(scheduled_sampling_sampler=sampler)
                )
                self.assertEqual(times, [[65, 99, 99, 99], [45, 92, 91, 99], [25, 72, 91, 99]])
                assert_close(batch["noisy_latents"], expected, rtol=2e-5, atol=2e-5)

    def test_stride_requires_positive_integer(self):
        for stride in (0, -2, 1.5, True):
            with self.assertRaisesRegex(ValueError, "scheduled_sampling_step_stride"):
                build_rollout_schedule(
                    num_train_timesteps=10, batch_size=1, max_step_offset=1, device="cpu", step_stride=stride
                )

    def test_ramp_respects_zero_endpoints_and_delayed_start(self):
        cfg = SimpleNamespace(
            scheduled_sampling_probability=0.7,
            scheduled_sampling_prob_start=0.0,
            scheduled_sampling_prob_end=1.0,
            scheduled_sampling_ramp_steps=10,
            scheduled_sampling_start_step=5,
        )
        self.assertEqual([rollout_probability(cfg, i) for i in (0, 5, 10, 15)], [0.0, 0.0, 0.5, 1.0])
        cfg.scheduled_sampling_prob_end = 0.0
        self.assertEqual(rollout_probability(cfg, 15), 0.0)
        cfg.scheduled_sampling_ramp_steps = 0
        self.assertEqual(rollout_probability(cfg, 4), 0.0)

    def test_diff2flow_bridge_matches_flow_target(self):
        scheduler = DDPMScheduler(num_train_timesteps=8)
        bridge = DiffusionToFlowBridge(alphas_cumprod=scheduler.alphas_cumprod)

        latents = torch.full((1, 4, 2, 2), 0.3, dtype=torch.float32)
        noise = torch.full_like(latents, 0.7)
        timesteps = torch.tensor([3], dtype=torch.long)

        noisy = scheduler.add_noise(latents, noise, timesteps)

        eps_flow = bridge.prediction_to_flow(noise, noisy, timesteps, prediction_type="epsilon")
        assert_close(eps_flow, noise - latents, atol=1e-5, rtol=1e-5)

        v_pred = scheduler.get_velocity(latents, noise, timesteps)
        v_flow = bridge.prediction_to_flow(v_pred, noisy, timesteps, prediction_type="v_prediction")
        assert_close(v_flow, noise - latents, atol=1e-5, rtol=1e-5)

    def test_rollout_schedule_respects_base_timesteps(self):
        torch.manual_seed(0)
        base_ts = torch.tensor([3, 1, 0], dtype=torch.long)
        plan = build_rollout_schedule(
            num_train_timesteps=10,
            batch_size=3,
            max_step_offset=2,
            device="cpu",
            base_timesteps=base_ts,
            strategy="uniform",
            apply_probability=1.0,
        )

        self.assertTrue(torch.equal(plan.target_timesteps, base_ts))
        self.assertTrue(torch.all(plan.source_timesteps >= base_ts))
        self.assertTrue(torch.all(plan.source_timesteps <= base_ts + 2))
        self.assertTrue(torch.equal(plan.rollout_steps, plan.source_timesteps - base_ts))

    def test_make_sigma_schedule_from_ddpm_matches_scheduler_alphas(self):
        scheduler = DDPMScheduler(num_train_timesteps=6)
        schedule = make_sigma_schedule_from_ddpm(scheduler)

        point = schedule.ipoint(2.0 / 6.0)
        alpha_bar = scheduler.alphas_cumprod[2]

        assert_close(torch.tensor(point.sigma), torch.sqrt(1.0 - alpha_bar), atol=1e-6, rtol=1e-6)
        assert_close(torch.tensor(point.alpha), torch.sqrt(alpha_bar), atol=1e-6, rtol=1e-6)

    def test_real_samplers_preserve_ddpm_prediction_across_multiple_steps(self):
        from simpletuner.helpers.scheduled_sampling.skrample_adapter import make_data_prediction_transform

        scheduler = DDPMScheduler(num_train_timesteps=32)
        schedule = make_sigma_schedule_from_ddpm(scheduler)
        clean = torch.full((2, 4), 0.25)
        noise = torch.full_like(clean, 0.5)
        for name in ("euler", "dpm", "unip", "unipc"):
            with self.subTest(sampler=name):
                sampler = make_sampler(name, 2)
                current = scheduler.add_noise(clean, noise, torch.tensor([20, 20]))
                previous = []
                for timestep in range(20, 17, -1):
                    result = sampler.sample(
                        current,
                        clean,
                        step=(timestep / 32, (timestep - 1) / 32),
                        model_transform=make_data_prediction_transform(),
                        schedule=schedule,
                        noise=None,
                        previous=tuple(previous),
                    )
                    expected = scheduler.add_noise(clean, noise, torch.tensor([timestep - 1, timestep - 1]))
                    assert_close(result.final, expected, atol=1e-6, rtol=1e-6)
                    current = result.final
                    if sampler.require_previous:
                        previous = (previous + [result])[-sampler.require_previous :]

    def test_make_sampler_rejects_unknown_name(self):
        with self.assertRaisesRegex(ValueError, "Unsupported scheduled sampling sampler: bogus"):
            make_sampler("bogus", 2)

    def test_make_sampler_rejects_rk4_without_structured_support(self):
        with self.assertRaisesRegex(ImportError, "sampler 'rk4' is not available"):
            make_sampler("rk4", 4)

    @patch("simpletuner.helpers.scheduled_sampling.rollout.make_sampler", return_value=_DummySampler())
    def test_apply_scheduled_sampling_rollout_updates_noisy_latents(self, _sampler_ctor):
        scheduler = DDPMScheduler(num_train_timesteps=6)
        latents = torch.zeros((2, 1, 1, 1), dtype=torch.float32)
        noise = torch.full_like(latents, 0.5)
        target_timesteps = torch.tensor([1, 1], dtype=torch.long)
        source_timesteps = torch.tensor([2, 1], dtype=torch.long)
        rollout_steps = torch.tensor([1, 0], dtype=torch.long)

        initial_noisy = scheduler.add_noise(latents, noise, target_timesteps)
        prepared_batch = {
            "latents": latents,
            "noise": noise,
            "input_noise": noise,
            "noisy_latents": initial_noisy.clone(),
            "timesteps": target_timesteps.clone(),
            "scheduled_sampling_plan": ScheduledSamplingPlan(
                target_timesteps=target_timesteps,
                source_timesteps=source_timesteps,
                rollout_steps=rollout_steps,
            ),
        }

        model = _DummyModel()
        config = SimpleNamespace(controlnet=False)

        updated = apply_scheduled_sampling_rollout(model, prepared_batch, scheduler, config)

        # Item 0 should be advanced from source(2)->target(1) with our dummy sampler/transform.
        source_noisy = scheduler.add_noise(latents[0:1], noise[0:1], torch.tensor([2], dtype=torch.long))
        alpha_bar = scheduler.alphas_cumprod[2]
        sigma_u = torch.sqrt(1.0 - alpha_bar)
        sigma_v = torch.sqrt(alpha_bar)
        expected_noisy_0 = (source_noisy - sigma_u * 0.2) / sigma_v
        assert_close(updated["noisy_latents"][0], expected_noisy_0.squeeze(0), atol=1e-5, rtol=1e-5)
        self.assertEqual(updated["timesteps"][0].item(), 1)

        # Item 1 had no rollout; it should be unchanged.
        assert_close(updated["noisy_latents"][1], initial_noisy[1], atol=1e-5, rtol=1e-5)
        self.assertEqual(updated["timesteps"][1].item(), target_timesteps[1].item())

    @patch("simpletuner.helpers.scheduled_sampling.rollout.make_sampler", return_value=_DummySampler())
    def test_apply_scheduled_sampling_rollout_mutates_batch_in_place(self, _sampler_ctor):
        scheduler = DDPMScheduler(num_train_timesteps=6)
        latents = torch.zeros((2, 1, 1, 1), dtype=torch.float32)
        noise = torch.full_like(latents, 0.5)
        target_timesteps = torch.tensor([1, 1], dtype=torch.long)
        source_timesteps = torch.tensor([2, 1], dtype=torch.long)
        rollout_steps = torch.tensor([1, 0], dtype=torch.long)

        initial_noisy = scheduler.add_noise(latents, noise, target_timesteps)
        prepared_batch = {
            "latents": latents,
            "noise": noise,
            "input_noise": noise,
            "noisy_latents": initial_noisy.clone(),
            "timesteps": target_timesteps.clone(),
            "scheduled_sampling_plan": ScheduledSamplingPlan(
                target_timesteps=target_timesteps,
                source_timesteps=source_timesteps,
                rollout_steps=rollout_steps,
            ),
        }

        original_noisy = prepared_batch["noisy_latents"].clone()

        model = _DummyModel()
        config = SimpleNamespace(controlnet=False)

        updated = apply_scheduled_sampling_rollout(model, prepared_batch, scheduler, config)

        self.assertIs(updated, prepared_batch)
        # First item should change due to rollout
        self.assertFalse(torch.equal(prepared_batch["noisy_latents"][0], original_noisy[0]))
        # Second item should remain the same
        assert_close(prepared_batch["noisy_latents"][1], original_noisy[1], atol=1e-5, rtol=1e-5)
        self.assertEqual(prepared_batch["timesteps"][1].item(), target_timesteps[1].item())

    def test_flow_matching_rollout_updates_sigmas_and_caches(self):
        scheduler = _DummyFlowScheduler(num_train_timesteps=4)
        latents = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
        noise = torch.ones_like(latents)
        target_timesteps = torch.tensor([1], dtype=torch.long)
        source_timesteps = torch.tensor([3], dtype=torch.long)
        rollout_steps = torch.tensor([2], dtype=torch.long)

        initial_noisy = scheduler.add_noise(latents, noise, target_timesteps)
        prepared_batch = {
            "latents": latents,
            "noise": noise,
            "input_noise": noise,
            "sigmas": scheduler.sigmas[target_timesteps].clone(),
            "noisy_latents": initial_noisy.clone(),
            "timesteps": target_timesteps.clone().float(),
            "scheduled_sampling_plan": ScheduledSamplingPlan(
                target_timesteps=target_timesteps,
                source_timesteps=source_timesteps,
                rollout_steps=rollout_steps,
            ),
        }

        model = _DummyFlowModel(value=0.1)
        config = SimpleNamespace(controlnet=False, scheduled_sampling_reflexflow=True)

        updated = apply_scheduled_sampling_rollout(model, prepared_batch, scheduler, config)

        expected = torch.tensor([1 / 3 + 0.5 * 0.9], dtype=torch.float32)
        assert_close(updated["noisy_latents"].flatten(), expected, atol=1e-3, rtol=1e-3)
        self.assertEqual(updated["timesteps"][0].item(), 1)
        assert_close(updated["sigmas"][0], scheduler.sigmas[1], atol=1e-6, rtol=1e-6)
        # ReflexFlow caches should be populated
        assert "_reflexflow_clean_pred" in updated
        self.assertNotIn("_reflexflow_biased_pred", updated)
        assert_close(updated["_reflexflow_mask"], torch.tensor([True]))

    def test_continuous_flow_rollout_batches_references_and_advances_paired_audio(self):
        class _JointFlowModel(_DummyFlowModel):

            def model_predict(self, prepared_batch):
                self.calls.append(prepared_batch)
                return {
                    "model_prediction": torch.zeros_like(prepared_batch["noisy_latents"]),
                    "audio_prediction": torch.full_like(prepared_batch["audio_noisy_latents"], 2.0),
                }

        model = _JointFlowModel()
        model.calls = []
        video = torch.zeros(2, 1, 2, 1, 1)
        audio = torch.zeros(2, 3, 1)
        base_timesteps = torch.tensor([500.25, 400.5])
        sigmas = base_timesteps / 1000
        batch = {
            "latents": video,
            "noise": torch.ones_like(video),
            "sigmas": sigmas.clone(),
            "noisy_latents": torch.ones_like(video) * sigmas[:, None, None, None, None],
            "timesteps": base_timesteps.clone(),
            "audio_latents": audio,
            "audio_noise": torch.ones_like(audio),
            "audio_noisy_latents": torch.ones_like(audio) * sigmas[:, None, None],
            "conditioning_latents": [torch.full_like(video[:, :, :1], value) for value in (1.0, 2.0)],
            "scheduled_sampling_plan": ScheduledSamplingPlan(
                target_timesteps=torch.tensor([500, 400]),
                source_timesteps=torch.tensor([502, 400]),
                rollout_steps=torch.tensor([2, 0]),
            ),
        }
        apply_scheduled_sampling_rollout(
            model, batch, _DummyFlowScheduler(1000), SimpleNamespace(scheduled_sampling_reflexflow=True)
        )
        assert_close(torch.stack([call["timesteps"][0] for call in model.calls]), torch.tensor([500.25, 502.25, 501.25]))
        self.assertTrue(all(ref.shape[0] == 2 for call in model.calls for ref in call["conditioning_latents"]))
        assert_close(batch["timesteps"], base_timesteps)
        assert_close(batch["sigmas"], sigmas)
        assert_close(batch["noisy_latents"][:, 0, 0, 0, 0], torch.tensor([0.50225, 0.4005]))
        assert_close(batch["audio_noisy_latents"][:, 0, 0], torch.tensor([0.49825, 0.4005]))


class ReflexFlowDefaultToggleTests(unittest.TestCase):
    def _make_model(self, prediction_type, config):
        class _StubModel(ModelFoundation):
            PREDICTION_TYPE = prediction_type

            def __init__(self, cfg):
                self.config = cfg

            def model_predict(self, prepared_batch, custom_timesteps: list | None = None):
                return prepared_batch

            def _encode_prompts(self, *args, **kwargs):
                return None

            def convert_text_embed_for_pipeline(self, text_encoder_output, pooling_encode_output=None):
                return text_encoder_output

            def convert_negative_text_embed_for_pipeline(self, text_encoder_output, pooling_encode_output=None):
                return text_encoder_output

        return _StubModel(config)

    def test_auto_enables_when_unset_for_flow_matching(self):
        config = SimpleNamespace(scheduled_sampling_max_step_offset=3, scheduled_sampling_reflexflow=None)
        model = self._make_model(PredictionTypes.FLOW_MATCHING, config)

        changed = model._maybe_enable_reflexflow_default()

        self.assertTrue(changed)
        self.assertTrue(config.scheduled_sampling_reflexflow)

    def test_respects_user_opt_out(self):
        config = SimpleNamespace(scheduled_sampling_max_step_offset=3, scheduled_sampling_reflexflow=False)
        model = self._make_model(PredictionTypes.FLOW_MATCHING, config)

        changed = model._maybe_enable_reflexflow_default()

        self.assertFalse(changed)
        self.assertFalse(config.scheduled_sampling_reflexflow)

    def test_skips_non_flow_matching_models(self):
        config = SimpleNamespace(scheduled_sampling_max_step_offset=3, scheduled_sampling_reflexflow=None)
        model = self._make_model(PredictionTypes.EPSILON, config)

        changed = model._maybe_enable_reflexflow_default()

        self.assertFalse(changed)
        self.assertIsNone(config.scheduled_sampling_reflexflow)


class _FlowLossModel(ModelFoundation):
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    NAME = "dummy"
    TEXT_ENCODER_CONFIGURATION = []

    def __init__(self):
        self.config = SimpleNamespace(
            loss_type="l2",
            snr_weight=1.0,
            snr_gamma=None,
            masked_loss_probability=0.0,
            flow_matching=True,
            scheduled_sampling_reflexflow=True,
            scheduled_sampling_reflexflow_alpha=1.0,
            scheduled_sampling_reflexflow_beta1=10.0,
            scheduled_sampling_reflexflow_beta2=1.0,
        )
        self.noise_schedule = SimpleNamespace(config=SimpleNamespace(prediction_type="flow_matching"))
        self.diff2flow_bridge = None

    # Satisfy abstract methods not relevant for this unit test.
    def model_predict(self, prepared_batch, custom_timesteps: list | None = None):
        return prepared_batch

    def _encode_prompts(self, *args, **kwargs):
        return None, None, None, None

    def convert_text_embed_for_pipeline(self, text_encoder_output, pooling_encode_output=None):
        return text_encoder_output

    def convert_negative_text_embed_for_pipeline(self, text_encoder_output, pooling_encode_output=None):
        return text_encoder_output


class ReflexFlowLossTests(unittest.TestCase):
    def test_disabled_or_inactive_rows_keep_exact_base_loss_and_gradient(self):
        model = _FlowLossModel()
        model.config.scheduled_sampling_reflexflow_alpha = 0
        model.config.scheduled_sampling_reflexflow_beta2 = 2
        x = torch.zeros(2, 1, 1, 2)
        pred = torch.tensor([0.0, 1.0]).repeat(2, 1).reshape_as(x).requires_grad_()
        noise = torch.tensor([1.0, 0.0]).repeat(2, 1).reshape_as(x)
        batch = dict(latents=x, noise=noise, noisy_latents=noise / 2, sigmas=torch.tensor([0.5, 0.5]))
        output = {"model_prediction": pred}
        base = model.loss(batch, output)
        grad = torch.autograd.grad(base, pred)[0]
        self.assertEqual(base.item(), 1.0)
        batch["_reflexflow_mask"] = torch.tensor([True, False])
        loss = model.loss(batch, output)
        # Orthogonal predicted and target directions give ADR=2 for the first row.
        assert_close(loss, torch.tensor((2 + 20 + 1) / 2))
        loss.backward()
        assert_close(pred.grad[1], grad[1], atol=0, rtol=0)
        self.assertLess(pred.grad[0, 0, 0, 0].item(), grad[0, 0, 0, 0].item())

    def test_native_prediction_conversions_agree_and_backpropagate(self):
        model = _FlowLossModel()
        model.noise_schedule = scheduler = DDPMScheduler(num_train_timesteps=100)
        x = torch.randn(2, 2, 3, 4)
        noise = torch.randn_like(x)
        t = torch.tensor([17, 89])
        state = scheduler.add_noise(x, noise, t)
        targets = {
            PredictionTypes.SAMPLE: x,
            PredictionTypes.EPSILON: noise,
            PredictionTypes.V_PREDICTION: scheduler.get_velocity(x, noise, t),
        }
        for kind, native in targets.items():
            with self.subTest(kind=kind):
                model.PREDICTION_TYPE = kind
                pred = native.clone().requires_grad_()
                batch = dict(
                    noisy_latents=state,
                    latents=x,
                    noise=noise,
                    timesteps=t,
                    _reflexflow_mask=torch.tensor([True, False]),
                    _reflexflow_clean_pred=noise - x,
                )
                normalized, velocity = flow_coordinates(model, batch, pred)
                assert_close(velocity, noise - x, atol=2e-5, rtol=1e-5)
                assert_close(
                    F.normalize((normalized - x).flatten(1)), F.normalize(velocity.flatten(1)), atol=2e-5, rtol=1e-5
                )
                loss = model.loss(batch, {"model_prediction": pred})
                self.assertLess(loss.item(), 1e-8)
                loss.backward()
                self.assertTrue(pred.grad.isfinite().all())

    def test_direction_is_native_and_excludes_masked_pixels(self):
        model = _FlowLossModel()
        model.flow_matching_target_direction = lambda: -1.0
        model.config.scheduled_sampling_reflexflow_alpha = 0
        noisy = torch.tensor([[[[0.5, 1.0]]]])
        batch = dict(
            noisy_latents=noisy,
            latents=torch.zeros_like(noisy),
            sigmas=torch.tensor([0.5]),
            _reflexflow_mask=torch.tensor([True]),
        )
        pred = torch.tensor([[[[-1.0, 100.0]]]])
        result = apply_reflexflow(model, batch, pred, torch.zeros_like(pred), mask=torch.tensor([[[[1, 0]]]]))
        assert_close(result, torch.zeros_like(result))

    def test_adr_only_skips_clean_forward_and_never_backprops_through_rollout(self):
        model = _DummyFlowModel()
        config = SimpleNamespace(
            scheduled_sampling_max_step_offset=1,
            scheduled_sampling_probability=1.0,
            scheduled_sampling_reflexflow=True,
            scheduled_sampling_reflexflow_alpha=0,
        )
        x = torch.zeros(2, 3)
        batch = dict(
            latents=x,
            noise=torch.ones_like(x),
            noisy_latents=x + 0.5,
            sigmas=torch.full((2,), 0.5),
            timesteps=torch.full((2,), 500.0),
        )
        with patch.object(model, "model_predict", wraps=model.model_predict) as predict:
            apply_scheduled_sampling_rollout(model, batch, _DummyFlowScheduler(1000), config)
            predict.assert_called_once()
        self.assertNotIn("_reflexflow_clean_pred", batch)
        self.assertFalse(batch["noisy_latents"].requires_grad)

    def test_reflexflow_weighting_and_adr(self):
        model = _FlowLossModel()
        latents = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
        noise = torch.ones_like(latents)
        prepared_batch = {
            "latents": latents,
            "noise": noise,
            "noisy_latents": torch.full_like(latents, 0.3),
            "timesteps": torch.tensor([1.0]),
            "_reflexflow_clean_pred": torch.full_like(latents, 0.6),
            "_reflexflow_mask": torch.tensor([True]),
            "sigmas": torch.tensor([0.3]),
        }
        model_output = {"model_prediction": torch.full_like(latents, 0.7)}

        loss = model.loss(prepared_batch, model_output, apply_conditioning_mask=False)
        # The residual is doubled before squaring. The predicted and noise-facing directions agree.
        self.assertAlmostEqual(loss.item(), 0.36, places=4)


if __name__ == "__main__":
    unittest.main()
