from typing import Any

import torch

from simpletuner.helpers.models.common import PredictionTypes
from simpletuner.helpers.scheduled_sampling.skrample_adapter import (
    make_data_prediction_transform,
    make_sampler,
    make_sigma_schedule_from_ddpm,
)


def _slice_batch_for_index(
    batch: dict[str, Any], idx: int, device: torch.device, *, batched_references: bool = False
) -> dict[str, Any]:
    """
    Create a shallow copy of the batch with tensors sliced to a single item.
    Non-tensor entries are reused.
    """
    sliced = {}
    for key, value in batch.items():
        if key in ["scheduled_sampling_plan"]:
            continue
        if isinstance(value, torch.Tensor):
            if value.dim() > 0 and value.shape[0] > idx:
                sliced[key] = value[idx : idx + 1].to(device=device)
            else:
                sliced[key] = value.to(device=device)
        elif isinstance(value, dict):
            # Recursively slice dict values
            sliced[key] = _slice_batch_for_index(value, idx, device)
        elif batched_references and key == "conditioning_latents" and isinstance(value, list):
            sliced[key] = [reference[idx : idx + 1].to(device=device) for reference in value]
        else:
            sliced[key] = value
    return sliced


def _prediction_to_x(
    noisy_latents: torch.Tensor,
    model_pred: torch.Tensor,
    point,
    prediction_type: PredictionTypes,
) -> torch.Tensor:
    """
    Convert model prediction (eps or v) to a denoised sample x0 compatible with Skrample samplers.
    """
    sigma = torch.as_tensor(point.sigma, device=noisy_latents.device, dtype=noisy_latents.dtype)
    alpha = torch.as_tensor(point.alpha, device=noisy_latents.device, dtype=noisy_latents.dtype)

    if prediction_type is PredictionTypes.EPSILON:
        return (noisy_latents - sigma * model_pred) / alpha
    if prediction_type is PredictionTypes.V_PREDICTION:
        return alpha * noisy_latents - sigma * model_pred
    return model_pred


def _flow_timestep_to_sigma(noise_schedule, timestep: int, num_train_timesteps: int) -> float:
    """
    Map an integer timestep index to a flow-matching sigma value.
    Prefer the scheduler's native sigmas if available, otherwise fall back to a linear map.
    """
    try:
        schedule_sigmas = getattr(noise_schedule, "sigmas", None)
        if schedule_sigmas is not None and int(timestep) < len(schedule_sigmas):
            return float(schedule_sigmas[int(timestep)])
    except Exception:
        pass

    denom = max(float(num_train_timesteps - 1), 1.0)
    return float(timestep) / denom


def _apply_flow_matching_rollout(model, prepared_batch: dict, noise_schedule, config) -> dict:
    """
    Scheduled sampling rollout for flow-matching models with optional ReflexFlow caches.
    This runs tiny self-inference bursts to replace noisy_latents/timesteps/sigmas.
    """
    plan = prepared_batch.get("scheduled_sampling_plan")
    if plan is None:
        return prepared_batch

    rollout_steps = getattr(plan, "rollout_steps", None)
    source_ts = getattr(plan, "source_timesteps", None)
    target_ts = getattr(plan, "target_timesteps", None)
    if rollout_steps is None or source_ts is None or target_ts is None:
        return prepared_batch

    latents = prepared_batch["latents"]
    noise = prepared_batch.get("input_noise", prepared_batch.get("noise"))
    if noise is None:
        return prepared_batch

    device = latents.device
    dtype = latents.dtype
    base_noisy = prepared_batch["noisy_latents"]
    base_timesteps = prepared_batch["timesteps"]
    base_sigmas = prepared_batch.get("sigmas")
    num_train_timesteps = int(getattr(getattr(noise_schedule, "config", None), "num_train_timesteps", 1000) or 1000)
    denom = max(float(num_train_timesteps - 1), 1.0)
    timestep_scale = getattr(model, "SCHEDULED_SAMPLING_FLOW_TIMESTEP_SCALE", None)
    batched_references = getattr(model, "SCHEDULED_SAMPLING_BATCHED_REFERENCES", False)
    joint_audio = (
        getattr(model, "SCHEDULED_SAMPLING_JOINT_AUDIO", False) and prepared_batch.get("audio_noisy_latents") is not None
    )
    new_audio = prepared_batch["audio_noisy_latents"].clone() if joint_audio else None

    reflex_enabled = bool(getattr(config, "scheduled_sampling_reflexflow", False))
    clean_preds = torch.zeros_like(latents) if reflex_enabled else None
    biased_preds = torch.zeros_like(latents) if reflex_enabled else None

    new_noisy = base_noisy.clone()
    new_timesteps = base_timesteps.clone()
    new_sigmas = base_sigmas.clone() if base_sigmas is not None else torch.zeros_like(base_timesteps, dtype=dtype)

    def predict(sample_batch):
        if getattr(config, "controlnet", False):
            return model.controlnet_predict(prepared_batch=sample_batch)
        return model.model_predict(prepared_batch=sample_batch)

    def video_prediction(output):
        return output["model_prediction"] if isinstance(output, dict) else output

    bsz = latents.shape[0]
    for i in range(bsz):
        offset = int(rollout_steps[i].item())
        target_t = int(target_ts[i].item())
        source_t = int(source_ts[i].item())
        target_t = max(0, min(target_t, num_train_timesteps - 1))
        source_t = max(0, min(source_t, num_train_timesteps - 1))
        sample_batch = _slice_batch_for_index(prepared_batch, i, device, batched_references=batched_references)
        target_time = float(base_timesteps[i]) if timestep_scale is not None else float(target_t)

        def coordinates(step):
            if timestep_scale is not None:
                # Preserve fractional model time and use the same sigma for noising and Euler integration.
                model_time = target_time + (step - target_t)
                sigma = model_time / timestep_scale
                return model_time, sigma, sigma
            return float(step), float(step) / denom, _flow_timestep_to_sigma(noise_schedule, step, num_train_timesteps)

        # Always record the "clean" prediction at the target timestep for ReflexFlow weighting.
        if reflex_enabled:
            clean_pred = video_prediction(predict(dict(sample_batch)))
            clean_preds[i : i + 1] = clean_pred.to(device=device, dtype=dtype)

        # No rollout requested; keep original noisy/step/prediction.
        if offset <= 0 or source_t <= target_t:
            if reflex_enabled:
                biased_preds[i : i + 1] = clean_preds[i : i + 1]
            continue

        current_time, source_frac, current_sigma = coordinates(source_t)
        _, _, target_sigma = coordinates(target_t)
        clean, input_noise = latents[i : i + 1], noise[i : i + 1]
        if timestep_scale is not None:
            clean, input_noise = clean.float(), input_noise.float()
        current = (1 - source_frac) * clean + source_frac * input_noise
        current_frac = source_frac
        current_audio = (
            sample_batch["audio_latents"].float().lerp(sample_batch["audio_noise"].float(), source_frac)
            if joint_audio
            else None
        )

        def predict_state(time, sigma):
            mini_batch = dict(
                sample_batch,
                noisy_latents=current,
                timesteps=base_timesteps.new_tensor([time]),
                sigmas=latents.new_tensor([sigma]),
            )
            if joint_audio:
                mini_batch["audio_noisy_latents"] = current_audio
            return predict(mini_batch)

        for t in range(source_t, target_t, -1):
            if t <= 0:
                break
            next_t = max(target_t, t - 1)
            next_time, next_frac, next_sigma = coordinates(next_t)
            model_out = predict_state(current_time, current_sigma)
            delta_t = next_frac - current_frac
            current = current + delta_t * video_prediction(model_out)
            if joint_audio:
                current_audio = current_audio + delta_t * model_out["audio_prediction"]
            current_time = next_time
            current_frac = next_frac
            current_sigma = next_sigma

        # One final prediction at the target state for FC weighting
        if reflex_enabled:
            final_pred = video_prediction(predict_state(target_time, max(current_sigma, target_sigma)))
            biased_preds[i : i + 1] = final_pred.to(device=device, dtype=dtype)

        new_noisy[i : i + 1] = current.to(device=device, dtype=dtype)
        new_timesteps[i] = target_time
        if new_sigmas is not None:
            new_sigmas[i] = target_sigma
        if joint_audio:
            new_audio[i : i + 1] = current_audio

    prepared_batch["noisy_latents"] = new_noisy
    prepared_batch["timesteps"] = new_timesteps
    if new_sigmas is not None:
        prepared_batch["sigmas"] = new_sigmas
    if joint_audio:
        prepared_batch["audio_noisy_latents"] = new_audio

    if reflex_enabled:
        prepared_batch["_reflexflow_clean_pred"] = clean_preds.detach()
        prepared_batch["_reflexflow_biased_pred"] = biased_preds.detach()
        prepared_batch["_reflexflow_pre_rollout_noisy"] = base_noisy
        prepared_batch["_reflexflow_pre_rollout_timesteps"] = base_timesteps
        prepared_batch["_reflexflow_pre_rollout_sigmas"] = base_sigmas

    return prepared_batch


@torch.no_grad()
def apply_scheduled_sampling_rollout(model, prepared_batch: dict, noise_schedule, config) -> dict:
    """
    Apply scheduled sampling rollout to replace noisy_latents/timesteps for EPS/V models.
    Uses the model's own predictions with the current scheduler to step from source->target.
    """
    plan = prepared_batch.get("scheduled_sampling_plan")
    if plan is None:
        return prepared_batch

    if model.PREDICTION_TYPE.is_flow_prediction:
        return _apply_flow_matching_rollout(model, prepared_batch, noise_schedule, config)

    if model.PREDICTION_TYPE not in [PredictionTypes.EPSILON, PredictionTypes.V_PREDICTION]:
        return prepared_batch

    rollout_steps = getattr(plan, "rollout_steps", None)
    source_ts = getattr(plan, "source_timesteps", None)
    target_ts = getattr(plan, "target_timesteps", None)
    if rollout_steps is None or source_ts is None or target_ts is None:
        return prepared_batch

    try:
        schedule = make_sigma_schedule_from_ddpm(noise_schedule)
    except Exception:
        return prepared_batch

    sampler_name = getattr(config, "scheduled_sampling_sampler", "unipc")
    sampler_order = getattr(config, "scheduled_sampling_order", 2)
    sampler = make_sampler(sampler_name, sampler_order)
    model_transform = make_data_prediction_transform()

    device = prepared_batch["noisy_latents"].device
    dtype = prepared_batch["noisy_latents"].dtype

    latents = prepared_batch["latents"]
    noise = prepared_batch.get("input_noise", prepared_batch.get("noise"))
    if noise is None:
        return prepared_batch

    # Buffers for updated latents/timesteps
    new_noisy = prepared_batch["noisy_latents"].clone()
    new_timesteps = prepared_batch["timesteps"].clone()

    bsz = latents.shape[0]
    schedule_len = len(getattr(noise_schedule, "alphas_cumprod", []))
    if schedule_len <= 0:
        return prepared_batch

    # Track previous samples per batch for multistep samplers
    prev_cache: list[list] = [[] for _ in range(bsz)]
    for i in range(bsz):
        offset = int(rollout_steps[i].item())
        if offset <= 0:
            continue
        source_t = int(source_ts[i].item())
        target_t = int(target_ts[i].item())
        if source_t <= target_t or source_t >= schedule_len:
            continue

        # Recreate noisy latents at source timestep using the same latents/noise
        current = noise_schedule.add_noise(
            latents[i : i + 1].float(),
            noise[i : i + 1].float(),
            torch.tensor([source_t], device=device),
        ).to(device=device, dtype=dtype)

        prev_samples = prev_cache[i]

        # Step down from source_t -> target_t with the model using skrample sampler
        for t in range(source_t, target_t, -1):
            if t <= 0:
                break
            next_t = t - 1
            step = (float(t) / float(schedule_len), float(next_t) / float(schedule_len))
            point = schedule.ipoint(step[0])

            # Build a sliced batch for this sample/timestep
            mini_batch = _slice_batch_for_index(prepared_batch, i, device)
            mini_batch["noisy_latents"] = current
            mini_batch["timesteps"] = torch.tensor([t], device=device, dtype=torch.long)
            mini_batch["input_noise"] = noise[i : i + 1].to(device=device, dtype=dtype)
            mini_batch.pop("scheduled_sampling_plan", None)

            if getattr(config, "controlnet", False):
                model_out = model.controlnet_predict(prepared_batch=mini_batch)
            else:
                model_out = model.model_predict(prepared_batch=mini_batch)

            if isinstance(model_out, dict):
                model_pred = model_out.get("model_prediction", None)
                if model_pred is None:
                    continue
            else:
                model_pred = model_out

            x_pred = _prediction_to_x(current, model_pred, point, model.PREDICTION_TYPE)
            sk_result = sampler.sample(
                current,
                x_pred,
                step=step,
                model_transform=model_transform,
                schedule=schedule,
                noise=None,
                previous=tuple(prev_samples),
            )
            if sampler.require_previous > 0:
                prev_samples.append(sk_result)
                prev_samples = prev_samples[-sampler.require_previous :]
            current = sk_result.final.to(device=device, dtype=dtype)

        if sampler.require_previous > 0:
            prev_cache[i] = prev_samples[-sampler.require_previous :]
        else:
            prev_cache[i] = []
        new_noisy[i : i + 1] = current
        new_timesteps[i] = target_t

    prepared_batch["noisy_latents"] = new_noisy
    prepared_batch["timesteps"] = new_timesteps
    return prepared_batch
