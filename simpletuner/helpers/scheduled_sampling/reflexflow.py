"""ReflexFlow-style regularization in a common, noise-ward velocity space."""

import torch
import torch.nn.functional as F

from simpletuner.diff2flow import DiffusionToFlowBridge
from simpletuner.helpers.models.prediction import PredictionTypes


def flow_coordinates(model, batch, prediction, *, audio=False):
    """Return the normalized noisy state and its velocity, both in FP32."""
    prediction = prediction.float()
    if audio:
        return batch["audio_noisy_latents"].float(), model.prediction_to_noiseward_flow(prediction)

    noisy = batch["noisy_latents"].float()
    shape = (-1,) + (1,) * (noisy.ndim - 1)
    kind = model.PREDICTION_TYPE
    if kind.is_flow_prediction:
        sigma = batch["sigmas"].float().reshape(shape)
        if getattr(model, "SCHEDULED_SAMPLING_DATA_FRACTION", False):
            sigma = 1 - sigma
        return noisy, model.scheduled_sampling_prediction(prediction, noisy, sigma)

    if kind is PredictionTypes.SAMPLE and "sigmas" in batch:
        # EDM x = x0 + sigma * eps.
        sigma = batch["sigmas"].float().reshape(shape)
        state = noisy / (1 + sigma)
        fraction = sigma / (1 + sigma)
    else:
        # VP x = a * x0 + b * eps. Normalize both coefficients by their sum.
        t = batch["timesteps"].long()
        alphas = model.noise_schedule.alphas_cumprod.to(device=noisy.device, dtype=torch.float32)
        alpha_bar = alphas[t].reshape(shape)
        a, b = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
        state = noisy / (a + b)
        if kind is not PredictionTypes.SAMPLE:
            bridge = getattr(model, "diff2flow_bridge", None)
            if bridge is None:
                bridge = DiffusionToFlowBridge(alphas_cumprod=alphas)
            return state, bridge.prediction_to_flow(prediction, noisy, t, prediction_type=kind.value)
        fraction = b / (a + b)
    return state, (state - prediction) / fraction.clamp_min(1e-8)


def apply_reflexflow(model, batch, prediction, loss, *, audio=False, mask=None, pack=None):
    """Modify unreduced native loss on rolled examples only, before the model's mask and reduction."""
    active = batch.get("_reflexflow_mask")
    if active is None:
        return loss

    config = model.config
    state, velocity = flow_coordinates(model, batch, prediction, audio=audio)
    if pack is not None:
        velocity = pack(velocity)
    dims = tuple(range(1, velocity.ndim))
    active = active.reshape(-1, *([1] * len(dims)))
    if mask is not None:
        mask = mask.bool()
        velocity = velocity.masked_fill(~mask, 0)
    beta2 = getattr(config, "scheduled_sampling_reflexflow_beta2", 1.0)
    adjusted = loss * (1.0 if beta2 is None else float(beta2))
    alpha = float(getattr(config, "scheduled_sampling_reflexflow_alpha", 1.0) or 0.0)
    if alpha:
        clean = batch["_reflexflow_clean_audio" if audio else "_reflexflow_clean_pred"]
        if pack is not None:
            clean = pack(clean)
        exposure = (clean - velocity.detach()).abs()
        if mask is not None:
            exposure = exposure.masked_fill(~mask, 0)
        # Reweight the residual before squaring. Normalize magnitudes to avoid sign cancellation.
        weight = 1 + alpha * exposure / exposure.sum(dim=dims, keepdim=True).clamp_min(1e-6)
        adjusted = adjusted * weight.square()

    beta1 = float(getattr(config, "scheduled_sampling_reflexflow_beta1", 10.0) or 0.0)
    if beta1:
        target = state - batch["audio_latents" if audio else "latents"].float()
        if pack is not None:
            target = pack(target)
        if mask is not None:
            target = target.masked_fill(~mask, 0)
        direction = F.normalize(target, dim=dims, eps=1e-6)
        predicted = F.normalize(velocity, dim=dims, eps=1e-6)
        adr = (predicted - direction).square().sum(dim=dims, keepdim=True)
        adjusted = adjusted + beta1 * adr
    return torch.where(active, adjusted, loss)
