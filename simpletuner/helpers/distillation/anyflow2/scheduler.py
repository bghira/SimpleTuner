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


class NativeAnyFlow2EulerScheduler(AnyFlow2EulerScheduler):
    """Euler solver for pipelines that keep their native denoiser signature."""

    init_noise_sigma = 1.0

    @register_to_config
    def __init__(self, num_train_timesteps=1000, shift=1.0, final_step_size_scale=0.3, data_time=False):
        super().__init__(num_train_timesteps, shift, final_step_size_scale)

    def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, timesteps=None, mu=None):
        if sigmas is not None and timesteps is not None:
            raise ValueError("Specify either sigmas or timesteps.")
        if sigmas is None and timesteps is None:
            super().set_timesteps(num_inference_steps, device)
        else:
            times = torch.as_tensor(sigmas if sigmas is not None else timesteps, dtype=torch.float32, device="cpu")
            if timesteps is not None:
                times = 1 - times if self.config.data_time else times / self.config.num_train_timesteps
            if times.ndim != 1 or times.numel() == 0:
                raise ValueError("AnyFlow 2 requires a non-empty, one-dimensional sampling grid.")
            if times[-1] == 0:
                times = times[:-1]
            if not times.numel() or not ((times > 0) & (times <= 1)).all() or not (times[:-1] > times[1:]).all():
                raise ValueError("AnyFlow 2 requires decreasing sigmas in (0, 1].")
            super().set_timesteps(len(times), device)
            # Diffusers pipelines commonly supply this uniform raw grid for their default schedule.
            default = torch.linspace(1, 1 / len(times), len(times))
            if timesteps is not None or not torch.allclose(times, default):
                grid = torch.cat((times, times.new_zeros(1))).to(device)
                self.sigmas = shift_time(grid, self.config.shift) if sigmas is not None else grid
        self.timesteps = (
            1 - self.sigmas[:-1] if self.config.data_time else self.sigmas[:-1] * self.config.num_train_timesteps
        )

    def current_interval(self):
        index = self.step_index if self.step_index is not None else self.begin_index or 0
        return self.sigmas[index : index + 2]

    def prediction_context(self):
        from simpletuner.helpers.models.anyflow2 import native_interval

        return native_interval(self.current_interval)

    def scale_model_input(self, sample, timestep=None):
        return sample

    def add_noise(self, original_samples, noise, timesteps):
        noisy_samples = self.scale_noise(original_samples, timesteps, noise)
        if self.begin_index is None and self.step_index is None and torch.all(timesteps == timesteps.flatten()[0]):
            self.set_begin_index(self.index_for_timestep(timesteps.flatten()[0]))
        return noisy_samples

    def scale_noise(self, sample, timestep, noise=None):
        if self.config.data_time:
            time = torch.as_tensor(timestep, device=sample.device, dtype=sample.dtype)
            while time.ndim < sample.ndim:
                time = time.unsqueeze(-1)
            return time * sample + (1 - time) * noise
        return super().scale_noise(sample, timestep, noise)

    def step(self, model_output, timestep, sample, **kwargs):
        velocity = -model_output if self.config.data_time else model_output
        return FlowMatchEulerDiscreteScheduler.step(self, velocity, timestep, sample, **kwargs)
