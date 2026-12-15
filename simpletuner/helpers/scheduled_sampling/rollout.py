import torch
import torch.distributed as dist

from simpletuner.helpers.models.prediction import PredictionTypes
from simpletuner.helpers.scheduled_sampling.plan import build_rollout_schedule, rollout_probability
from simpletuner.helpers.scheduled_sampling.reflexflow import flow_coordinates
from simpletuner.helpers.scheduled_sampling.skrample_adapter import (
    make_data_prediction_transform,
    make_sampler,
    make_sigma_schedule_from_ddpm,
)


def _grid(values, like):
    return values.reshape(-1, *([1] * (like.ndim - 1)))


def _predict(model, batch, config):
    predict = model.controlnet_predict if getattr(config, "controlnet", False) else model.model_predict
    result = predict(prepared_batch=batch)
    return result if isinstance(result, dict) else {"model_prediction": result}


def _audio_prediction(output):
    return output["audio_prediction"] if "audio_prediction" in output else output["audio_model_prediction"]


def _continuous_rollout(model, batch, config, target, steps, depth, scale, edm, stride):
    """Euler in noise fraction. Keep the entire conditioning tree aligned at every depth."""
    latents = batch["latents"]
    noise = batch["input_noise"] if "input_noise" in batch else batch["noise"]
    original = batch["noisy_latents"]
    joint = batch.get("audio_noisy_latents") is not None
    limit = model.sigma_max / (1 + model.sigma_max) if edm else 1.0

    def coordinate(remaining):
        return (target + remaining * stride / scale).clamp_max(limit)

    sigma = coordinate(steps)
    active = steps > 0
    mask = _grid(active, latents)
    if batch.get("vision_loss_mask") is not None:
        mask = mask & batch["vision_loss_mask"].bool()
    current = latents.float().lerp(noise.float(), _grid(sigma, latents))
    current = torch.where(mask, current, original.float())
    if joint:
        audio = batch["audio_latents"]
        original_audio = batch["audio_noisy_latents"]
        current_audio = audio.float().lerp(batch["audio_noise"].float(), _grid(sigma, audio))
        current_audio = torch.where(_grid(active, audio), current_audio, original_audio.float())

    for index in range(depth):
        remaining = (steps - index).clamp_min(0)
        next_sigma = coordinate((remaining - 1).clamp_min(0))
        delta = next_sigma - sigma
        if edm:
            native = sigma / (1 - sigma)
            noisy = torch.where(mask, current * _grid(1 + native, latents), original)
            time = native
        else:
            native = 1 - sigma if getattr(model, "SCHEDULED_SAMPLING_DATA_FRACTION", False) else sigma
            time = model.flow_matching_timesteps_from_sigmas(sigma, reference_timesteps=batch["timesteps"])
            noisy = current

        state = dict(
            batch,
            noisy_latents=noisy.to(original.dtype),
            sigmas=native.reshape_as(batch["sigmas"]),
            timesteps=time.reshape_as(batch["timesteps"]),
        )
        if joint:
            state["audio_noisy_latents"] = current_audio.to(original_audio.dtype)
            if "audio_timesteps" in batch:
                state["audio_timesteps"] = time.reshape_as(batch["audio_timesteps"])
            if "audio_sigmas" in batch:
                state["audio_sigmas"] = sigma.reshape_as(batch["audio_sigmas"])

        output = _predict(model, state, config)
        prediction = output["model_prediction"].float()
        if edm:
            velocity = (current - prediction) / _grid(sigma, current)
        else:
            velocity = model.scheduled_sampling_prediction(prediction, current, _grid(sigma, current))
        update = current + _grid(delta, current) * velocity
        current = torch.where(mask & _grid(remaining > 0, current), update, current)
        if joint:
            audio_pred = _audio_prediction(output)
            update = current_audio + _grid(delta, audio) * model.prediction_to_noiseward_flow(audio_pred.float())
            current_audio = torch.where(_grid(remaining > 0, audio), update, current_audio)
        sigma = next_sigma

    if edm:
        current = current / _grid(1 - target, current)
    batch["noisy_latents"] = torch.where(mask, current.to(original.dtype), original)
    if joint:
        batch["audio_noisy_latents"] = current_audio.to(original_audio.dtype)


def _discrete_rollout(model, batch, noise_schedule, config, steps, depth, stride):
    """Run one denoiser forward per depth. Skrample's scalar steps share history per trajectory."""
    schedule = make_sigma_schedule_from_ddpm(noise_schedule)
    length = len(noise_schedule.alphas_cumprod)
    sampler = make_sampler(
        getattr(config, "scheduled_sampling_sampler", "unipc"), getattr(config, "scheduled_sampling_order", 2)
    )
    transform = make_data_prediction_transform()
    original = batch["noisy_latents"]
    target = batch["timesteps"].long()

    def coordinate(remaining):
        return (target + remaining * stride).clamp_max(length - 1)

    source = coordinate(steps)
    current = noise_schedule.add_noise(
        batch["latents"].float(), (batch["input_noise"] if "input_noise" in batch else batch["noise"]).float(), source
    )
    current = torch.where(_grid(steps > 0, current), current.to(original.dtype), original)
    groups = {}
    for row, (end, count) in enumerate(torch.stack((target, steps), dim=1).tolist()):
        if count:
            groups.setdefault((end, count), []).append(row)
    trajectories = [(end, count, torch.tensor(rows, device=current.device), []) for (end, count), rows in groups.items()]

    for index in range(depth):
        time = coordinate((steps - index).clamp_min(0))
        state = dict(batch, noisy_latents=current, timesteps=time)
        prediction = _predict(model, state, config)["model_prediction"]
        updated = current.clone()
        for end, count, rows, previous in trajectories:
            if index >= count:
                continue
            next_t = end + (count - 1 - index) * stride
            t = min(next_t + stride, length - 1)
            step = (t / length, next_t / length)
            point = schedule.ipoint(step[0])
            noisy = current.index_select(0, rows).float()
            pred = prediction.index_select(0, rows).float()
            if model.PREDICTION_TYPE is PredictionTypes.EPSILON:
                pred = (noisy - point.sigma * pred) / point.alpha
            elif model.PREDICTION_TYPE is PredictionTypes.V_PREDICTION:
                pred = point.alpha * noisy - point.sigma * pred
            result = sampler.sample(
                noisy, pred, step=step, model_transform=transform, schedule=schedule, noise=None, previous=tuple(previous)
            )
            if sampler.require_previous:
                previous.append(result)
                del previous[: -sampler.require_previous]
            updated.index_copy_(0, rows, result.final.to(original.dtype))
        current = updated
    batch["noisy_latents"] = current


def apply_scheduled_sampling_rollout(model, prepared_batch: dict, noise_schedule, config, *, global_step=0) -> dict:
    """Roll the finalized training batch once, preserving the exact sampled target coordinates."""
    batch = prepared_batch
    plan = batch.pop("scheduled_sampling_plan", None)
    if plan is None:
        if not getattr(config, "scheduled_sampling_max_step_offset", 0):
            return batch
        probability = rollout_probability(config, global_step)
        if probability == 0:
            return batch

    size = batch["latents"].shape[0]
    scale = int(getattr(getattr(noise_schedule, "config", None), "num_train_timesteps", 1000))
    edm = model.PREDICTION_TYPE is PredictionTypes.SAMPLE and "sigmas" in batch
    continuous = model.PREDICTION_TYPE.is_flow_prediction or edm
    if continuous:
        if batch["sigmas"].numel() != size:
            raise ValueError("Scheduled sampling requires one noise level per example.")
        target = batch["sigmas"].float().reshape(size)
        if edm:
            target = target / (1 + target)
        elif getattr(model, "SCHEDULED_SAMPLING_DATA_FRACTION", False):
            target = 1 - target
        ticks = (target * scale).long()
    else:
        ticks = batch["timesteps"].long()

    if plan is None:
        plan = build_rollout_schedule(
            num_train_timesteps=scale + int(continuous),
            batch_size=size,
            max_step_offset=config.scheduled_sampling_max_step_offset,
            device=ticks.device,
            base_timesteps=ticks,
            strategy=getattr(config, "scheduled_sampling_strategy", "uniform"),
            apply_probability=probability,
            step_stride=getattr(config, "scheduled_sampling_step_stride", 1),
        )
    steps = plan.rollout_steps
    stride = plan.step_stride
    if edm:
        limit = model.sigma_max / (1 + model.sigma_max)
        available = ((limit - target).clamp_min(0) * scale / stride).ceil().long()
        steps = torch.minimum(steps, available)
    # Sharded models and DDP buffer broadcasts require the same forward count on every rank.
    depth = steps.max()
    if dist.is_initialized():
        dist.all_reduce(depth, op=dist.ReduceOp.MAX)
    depth = int(depth)
    if not depth:
        return batch

    # Expand once, with autograd for trainable conditioning. Every draw for a given
    # example must compete at the same depth and with the same target coordinates.
    if getattr(model, "XM_SUPPORTS_SCHEDULED_SAMPLING", False) and model._xm_noise_candidates_enabled(batch):
        model._prepare_xm_noise_candidates(batch)
        count = batch["xm_candidate_count"]
        steps = steps.repeat(count)
        if continuous:
            target = target.repeat(count)

    with torch.no_grad():
        if getattr(config, "scheduled_sampling_reflexflow", False):
            batch["_reflexflow_mask"] = steps > 0
            if getattr(config, "scheduled_sampling_reflexflow_alpha", 1.0):
                clean = _predict(model, dict(batch), config)
                batch["_reflexflow_clean_pred"] = flow_coordinates(model, batch, clean["model_prediction"])[1].detach()
                if batch.get("audio_noisy_latents") is not None:
                    batch["_reflexflow_clean_audio"] = flow_coordinates(model, batch, _audio_prediction(clean), audio=True)[
                        1
                    ].detach()
                del clean
        if continuous:
            _continuous_rollout(model, batch, config, target, steps, depth, scale, edm, stride)
        else:
            _discrete_rollout(model, batch, noise_schedule, config, steps, depth, stride)
    return batch
