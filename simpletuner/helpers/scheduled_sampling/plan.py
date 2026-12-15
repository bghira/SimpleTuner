import math
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class ScheduledSamplingPlan:
    target_timesteps: torch.Tensor
    source_timesteps: torch.Tensor
    rollout_steps: torch.Tensor
    step_stride: int = 1


def build_rollout_schedule(
    *,
    num_train_timesteps: int,
    batch_size: int,
    max_step_offset: int,
    device,
    base_timesteps: Optional[torch.Tensor] = None,
    strategy: str = "uniform",
    apply_probability: Optional[float] = None,
    step_stride: int = 1,
) -> ScheduledSamplingPlan:
    """
    Sample target timesteps and optional upstream rollout timesteps for scheduled sampling.

    apply_probability controls how often a non-zero offset is used; when None, every
    sample is eligible, when 0.0 no samples are rolled out.
    base_timesteps can be provided to respect an upstream timestep sampler (e.g., SNR-weighted).
    """
    if not isinstance(step_stride, int) or isinstance(step_stride, bool) or step_stride < 1:
        raise ValueError("scheduled_sampling_step_stride must be a positive integer.")
    if base_timesteps is not None:
        base = base_timesteps.to(device=device)
        if base.shape[0] != batch_size:
            raise ValueError(
                f"base_timesteps shape {tuple(base.shape)} does not match batch_size {batch_size} for scheduled sampling."
            )
        base = base.view(batch_size).long()
    else:
        base = torch.randint(0, num_train_timesteps, (batch_size,), device=device)

    if max_step_offset <= 0:
        return ScheduledSamplingPlan(
            target_timesteps=base, source_timesteps=base, rollout_steps=torch.zeros_like(base), step_stride=step_stride
        )

    if apply_probability is not None and apply_probability < 1.0:
        mask = torch.bernoulli(torch.full((batch_size,), apply_probability, device=device)).bool()
    else:
        mask = torch.ones((batch_size,), device=device, dtype=torch.bool)

    # Probability selects rows. The offset distribution only selects their depth.
    if strategy == "uniform":
        offsets = torch.randint(1, max_step_offset + 1, (batch_size,), device=device)
    elif strategy == "biased_early":
        offsets = 1 + torch.round(torch.rand((batch_size,), device=device) ** 2 * (max_step_offset - 1)).to(torch.long)
    elif strategy == "biased_late":
        offsets = 1 + torch.round((1.0 - torch.rand((batch_size,), device=device) ** 2) * (max_step_offset - 1)).to(
            torch.long
        )
    else:
        raise ValueError(f"Unknown scheduled sampling strategy: {strategy}")

    offsets = offsets * mask
    source = torch.clamp(base + offsets * step_stride, max=num_train_timesteps - 1)
    depth = (source - base + step_stride - 1) // step_stride
    return ScheduledSamplingPlan(
        target_timesteps=base, source_timesteps=source, rollout_steps=depth, step_stride=step_stride
    )


def rollout_probability(config, global_step: int) -> float:
    start = int(getattr(config, "scheduled_sampling_start_step", 0) or 0)
    if global_step < start:
        return 0.0
    probability = float(getattr(config, "scheduled_sampling_probability", 0.0) or 0.0)
    steps = int(getattr(config, "scheduled_sampling_ramp_steps", 0) or 0)
    if steps <= 0:
        return probability
    first = getattr(config, "scheduled_sampling_prob_start", None)
    last = getattr(config, "scheduled_sampling_prob_end", None)
    first = probability if first is None else float(first)
    last = probability if last is None else float(last)
    progress = min(1.0, (global_step - start) / steps)
    if getattr(config, "scheduled_sampling_ramp_shape", "linear") == "cosine":
        progress = 0.5 - 0.5 * math.cos(math.pi * progress)
    return first + (last - first) * progress
