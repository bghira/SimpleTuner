"""Raw-time rollout grids and their shifted Euler intervals."""

import math

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.configuration_utils import register_to_config


def raw_schedule(steps, final_step_size_scale, device=None):
    if steps < 1 or not math.isfinite(final_step_size_scale) or final_step_size_scale <= 0:
        raise ValueError("AnyFlow 2 requires positive steps and final_step_size_scale.")
    grid = 1 - torch.arange(steps, dtype=torch.float64, device="cpu") / (steps - 1 + final_step_size_scale)
    return torch.cat((grid, grid.new_zeros(1))).float().to(device)


def shift_time(raw, shift):
    return shift * raw / (1 + (shift - 1) * raw)


class AnyFlow2EulerScheduler(FlowMatchEulerDiscreteScheduler):
    @register_to_config
    def __init__(self, num_train_timesteps=1000, shift=10.0, final_step_size_scale=0.3):
        if not math.isfinite(shift) or shift <= 0:
            raise ValueError("AnyFlow 2 shift must be positive.")
        super().__init__(num_train_timesteps=num_train_timesteps, shift=shift)

    def set_timesteps(self, num_inference_steps, device=None):
        grid = raw_schedule(num_inference_steps, self.config.final_step_size_scale, device)
        self.sigmas = shift_time(grid, self.config.shift)
        self.timesteps = self.sigmas[:-1] * self.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps
        self._begin_index = None
        self._step_index = None

    def step(self, model_output, timestep, sample, **kwargs):
        return super().step(model_output.float(), timestep, sample.float(), **kwargs)

    def model_interval(self, step, batch_size):
        pair = self.sigmas[step : step + 2]
        return pair.view(1, 1, 2).expand(batch_size, 1, 2)
