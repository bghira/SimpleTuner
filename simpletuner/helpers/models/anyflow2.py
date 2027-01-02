# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""AnyFlow 2 continuous-horizon readout for flow-matching models."""

import math
import re
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

WAN_BLOCK_TARGETS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "attn2.to_q",
    "attn2.to_k",
    "attn2.to_v",
    "attn2.to_out.0",
    "ffn.net.0.proj",
    "ffn.net.2",
)


def uses_wan_t2v_readout(config):
    return getattr(config, "model_family", None) == "wan" and getattr(config, "model_flavour", "t2v-480p-1.3b-2.1") in {
        "t2v-480p-1.3b-2.1",
        "t2v-480p-14b-2.1",
    }


def uses_wan_reference_precision(config):
    # The released model keeps its time embedding, modulation, norms, and rotary tables in FP32.
    return uses_wan_t2v_readout(config) and getattr(config, "distillation_method", None) == "anyflow2"


class _HorizonBasis(nn.Module):
    def __init__(self, projection: nn.Linear, num_horizon_basis: int, shift: float):
        super().__init__()
        if not isinstance(projection, nn.Linear):
            raise ValueError("AnyFlow 2 requires a dense output projection before PEFT wrapping.")
        if num_horizon_basis < 1 or not math.isfinite(shift) or shift <= 0:
            raise ValueError("AnyFlow 2 needs a positive basis count and shift.")
        self.num_horizon_basis = num_horizon_basis
        self.shift = shift
        self.native_proj = projection.requires_grad_(False)
        self.basis_proj = nn.Linear(
            projection.in_features,
            projection.out_features * num_horizon_basis,
            bias=projection.bias is not None,
            device=projection.weight.device,
            dtype=projection.weight.dtype,
        )
        with torch.no_grad():
            self.basis_proj.weight.unflatten(0, (num_horizon_basis, -1)).copy_(projection.weight)
            if projection.bias is not None:
                self.basis_proj.bias.view(num_horizon_basis, -1).copy_(projection.bias)
        self.basis_proj.requires_grad_(False)

    def _horizon_weights(self, value: torch.Tensor):
        value = value.float()
        if self.num_horizon_basis == 1:
            return torch.ones(*value.shape, 1, device=value.device, dtype=value.dtype)

        centers = torch.linspace(0.0, 1.0, self.num_horizon_basis, device=value.device, dtype=value.dtype)
        return (1.0 - (value.unsqueeze(-1) - centers).abs() * (self.num_horizon_basis - 1)).clamp_min(0.0)

    def interval_coefficients(self, start_sigma, end_sigma):
        device = start_sigma.device
        # The coefficients are small. Use CPU double precision on MPS.
        calc_device = "cpu" if device.type == "mps" else device
        a, b = torch.broadcast_tensors(start_sigma.to(calc_device).double(), end_sigma.to(calc_device).double())
        qa = a / (self.shift - (self.shift - 1) * a)
        qb = b / (self.shift - (self.shift - 1) * b)
        start, end = 1 - qa, 1 - qb
        eps = 1e-5
        in_range = (start >= -eps) & (start <= 1 + eps) & (end >= -eps) & (end <= 1 + eps) & (start <= end + eps)
        if not torch.all(in_range):
            raise ValueError("Query intervals must follow descending raw time within [0, 1].")
        start, end = start.clamp(0, 1), end.clamp(0, 1)
        point_coeffs = self._horizon_weights(start)
        if self.num_horizon_basis == 1:
            return point_coeffs.to(device)

        spacing = 1.0 / (self.num_horizon_basis - 1)
        centers = torch.linspace(0, 1, self.num_horizon_basis, device=start.device, dtype=start.dtype)
        k = self.shift - 1

        def integrate_segment(left, right, slope, value_at_left):
            length = (right - left).clamp_min(0)
            z_left = 1 + k * (1 - left)
            z_right = z_left - k * length
            mass = self.shift * length / (z_left * z_right)
            beta = k * length / z_left
            # Exact weighted mean position within this segment. Its series avoids
            # cancellation near beta=0 and includes the shift=1 limit.
            small = beta.abs() < 1e-3
            safe_beta = torch.where(small, torch.full_like(beta, 0.5), beta)
            fraction = (safe_beta + (1 - safe_beta) * torch.log1p(-safe_beta)) / safe_beta.square()
            fraction = torch.where(small, 0.5 + beta / 6 + beta.square() / 12 + beta.pow(3) / 20, fraction)
            return mass * (value_at_left + slope * length * fraction)

        # Integrate each linear half of each basis against the positive sigma interval measure.
        left = torch.maximum(start[..., None], centers - spacing)
        right = torch.minimum(end[..., None], centers)
        rising = integrate_segment(left, right, 1 / spacing, 1 + (left - centers) / spacing)
        left = torch.maximum(start[..., None], centers)
        right = torch.minimum(end[..., None], centers + spacing)
        falling = integrate_segment(left, right, -1 / spacing, 1 - (left - centers) / spacing)

        interval = end - start
        z_start = 1 + k * (1 - start)
        z_end = 1 + k * (1 - end)
        delta = self.shift * interval / (z_start * z_end)
        safe_delta = torch.where(delta == 0, torch.ones_like(delta), delta)
        avg_coeffs = (rising + falling) / safe_delta[..., None]
        return torch.where((interval < 1e-6)[..., None], point_coeffs.double(), avg_coeffs).float().to(device)


class AnyFlow2CurvatureHead(_HorizonBasis):
    def forward(self, hidden_states, intervals=None):
        """Read [batch, frame, query, (start, end)] shifted sigmas."""
        if intervals is None:
            return self.native_proj(hidden_states)
        if intervals.ndim != 4 or intervals.shape[-1] != 2:
            raise ValueError("Expected AnyFlow 2 intervals [B,F,Q,2].")
        batch, frames, queries, _ = intervals.shape
        if hidden_states.shape[0] != batch or hidden_states.shape[1] % frames:
            raise ValueError("AnyFlow 2 interval batch and frame axes must match the patch tokens.")
        weights = self.interval_coefficients(*intervals.unbind(-1))
        bases = self.basis_proj(hidden_states).reshape(
            batch, frames, -1, self.num_horizon_basis, self.native_proj.out_features
        )
        return torch.einsum("bfskd,bfqk->bqfsd", bases, weights.to(bases.dtype)).flatten(2, 3)


def install_anyflow2_head(model, num_horizon_basis, shift):
    if isinstance(model.proj_out, AnyFlow2CurvatureHead):
        if (model.proj_out.num_horizon_basis, model.proj_out.shift) != (num_horizon_basis, shift):
            raise ValueError("AnyFlow 2 projection already installed with different basis settings.")
        return
    model.proj_out = AnyFlow2CurvatureHead(model.proj_out, num_horizon_basis, shift)


# A native prediction may pack rows from several modalities, unpatchify them, or
# select a per-step output head. Apply the interval before those family-owned operations.
_NATIVE_INTERVAL = ContextVar("anyflow2_native_interval", default=None)


@contextmanager
def native_interval(interval):
    token = _NATIVE_INTERVAL.set(interval)
    try:
        yield
    finally:
        _NATIVE_INTERVAL.reset(token)


class NativeIntervalProjection(_HorizonBasis):
    """Project one shared interval across all rows, including packed and spatial layouts."""

    def __init__(self, projection, count, shift):
        conv = isinstance(projection, nn.Conv2d)
        if conv:
            if projection.groups != 1 or projection.padding_mode != "zeros":
                raise ValueError("AnyFlow 2 requires an ungrouped, zero-padded convolutional readout.")
            dense = nn.Linear(
                projection.weight[0].numel(),
                projection.out_channels,
                bias=projection.bias is not None,
                device=projection.weight.device,
                dtype=projection.weight.dtype,
            )
            with torch.no_grad():
                dense.weight.copy_(projection.weight.flatten(1))
                if projection.bias is not None:
                    dense.bias.copy_(projection.bias)
        else:
            dense = projection
        super().__init__(dense, count, shift)
        self.native_proj = projection.requires_grad_(False)

    @property
    def weight(self):
        return self.native_proj.weight

    @property
    def out_features(self):
        return self.native_proj.out_channels if isinstance(self.native_proj, nn.Conv2d) else self.native_proj.out_features

    @property
    def bias(self):
        return self.native_proj.bias

    def forward(self, inputs):
        interval = _NATIVE_INTERVAL.get()
        if interval is None:
            return self.native_proj(inputs)
        if callable(interval):
            interval = interval()
        weights = self.interval_coefficients(*interval.unbind(-1))
        if isinstance(self.native_proj, nn.Conv2d):
            conv = self.native_proj
            patches = torch.nn.functional.unfold(inputs, conv.kernel_size, conv.dilation, conv.padding, conv.stride)
            values = self.basis_proj(patches.transpose(1, 2))
            out = values.unflatten(-1, (self.num_horizon_basis, -1)).transpose(-2, -1) @ weights.to(values)
            height = (
                inputs.size(2) + 2 * conv.padding[0] - conv.dilation[0] * (conv.kernel_size[0] - 1) - 1
            ) // conv.stride[0] + 1
            return out.transpose(1, 2).unflatten(-1, (height, -1))
        return self.project_linear(inputs, weights)

    def project_linear(self, inputs, weights):
        values = self.basis_proj(inputs)
        return values.unflatten(-1, (self.num_horizon_basis, -1)).transpose(-2, -1) @ weights.to(values)


def install_native_projections(component, count, shift):
    paths = component.ANYFLOW2_OUTPUT_PROJECTIONS
    # Each wildcard denotes one patch-size or PDD head, excluding its internal PEFT modules.
    pattern = re.compile("|".join(re.escape(path).replace(r"\*", "[^.]+") for path in paths))
    names = [name for name, _ in component.named_modules() if pattern.fullmatch(name)]
    if not names:
        raise ValueError(f"{type(component).__name__} has no matching AnyFlow 2 output projection in {paths}.")
    for name in names:
        projection = component.get_submodule(name)
        if isinstance(projection, NativeIntervalProjection):
            if (projection.num_horizon_basis, projection.shift) != (count, shift):
                raise ValueError("AnyFlow 2 projection already installed with different basis settings.")
        else:
            head = getattr(component, "ANYFLOW2_PROJECTION_CLASS", NativeIntervalProjection)
            component.set_submodule(name, head(projection, count, shift))


def native_adapter_targets(component, targets):
    heads = {n for n, m in component.named_modules() if isinstance(m, NativeIntervalProjection)}
    if not heads:
        return targets
    if (
        isinstance(targets, (tuple, list, set))
        and "all-linear" not in targets
        and not any(head == target or head.endswith("." + target) for head in heads for target in targets)
    ):
        return sorted(set(targets) | {head + ".basis_proj" for head in heads})

    def matches(name, module):
        if targets == "all-linear" or (isinstance(targets, (list, tuple, set)) and "all-linear" in targets):
            return isinstance(module, nn.Linear)
        if isinstance(targets, str):
            return re.fullmatch(targets, name)
        return any(name == t or name.endswith("." + t) for t in targets)

    names = [
        name
        for name, module in component.named_modules()
        if matches(name, module) and name not in heads and not any(name.startswith(head + ".") for head in heads)
    ]
    return names + [name + ".basis_proj" for name in sorted(heads)]


def normalize_adapter_weights(weights, metadata, prefix="transformer", component=None):
    """Restore the PEFT tensor names and per-layer scales used by the portable adapter."""
    from peft.utils.other import get_pattern_key

    from simpletuner.helpers.training.lora_format import collect_lora_alphas, collect_lora_ranks

    unet_names = {}
    if any(key.startswith("lora_unet_") for key in weights):
        unet_names = {"lora_unet_" + name.replace(".", "_"): name for name, _ in component.named_modules()}

    normalized = {}
    for key, tensor in weights.items():
        if key.startswith("lora_unet_"):
            encoded, suffix = key.split(".", 1)
            suffix = {"lora_down.weight": "lora_A.weight", "lora_up.weight": "lora_B.weight"}.get(suffix, suffix)
            key = f"{prefix}.{unet_names[encoded]}.{suffix}"
        if key.startswith("diffusion_model."):
            key = prefix + "." + key.removeprefix("diffusion_model.")
        key = key.replace(".lora.down.weight", ".lora_A.weight").replace(".lora.up.weight", ".lora_B.weight")
        normalized[key] = tensor

    metadata = metadata or {}
    alpha = metadata.get(f"{prefix}.lora_alpha")
    pattern = metadata.get(f"{prefix}.alpha_pattern") or {}
    explicit = collect_lora_alphas(normalized, prefix_to_strip=prefix + ".")
    for name in collect_lora_ranks(normalized, prefix_to_strip=prefix + "."):
        value = pattern.get(get_pattern_key(pattern.keys(), name), alpha)
        if value is not None and name not in explicit:
            normalized[f"{prefix}.{name}.alpha"] = torch.tensor(float(value))
    return normalized
