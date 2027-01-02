"""An RGB hourglass with local image attention and dual-encoder text conditioning."""

from contextlib import contextmanager
from functools import lru_cache

import torch
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import PeftAdapterMixin
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_utils import ModelMixin
from mup import MuReadout, set_base_shapes
from torch import nn

from simpletuner.helpers.models.anyflow2 import NativeIntervalProjection
from simpletuner.helpers.models.flowmap import (
    blend_flowmap_embeddings,
    clone_flowmap_embedder,
    prepare_flowmap_delta_timestep,
    register_flowmap_config,
    register_flowmap_gate_buffer,
    set_flowmap_gate,
    validate_flowmap_deltatime_type,
)
from simpletuner.helpers.models.hdit_plus import mps, mps_block, mps_sdpa, mps_window
from simpletuner.helpers.models.hdit_plus.mps_block import training_projection
from simpletuner.helpers.models.hdit_plus.mps_window import mps_prepare_qk
from simpletuner.helpers.models.hdit_plus.packed_text import (
    CoarseText,
    CompactedText,
    NullText,
    PackedText,
    ProjectedText,
    attend_packed_text,
    pack_text,
    use_packed_text,
)
from simpletuner.helpers.models.hdit_plus.pixel_grid import validate_pixel_batch, validate_pixel_size
from simpletuner.helpers.models.hdit_plus.router import HDiTPlusRouter, route_batch
from simpletuner.helpers.training.gradient_checkpointing_interval import checkpoint_sequential_state
from simpletuner.helpers.training.kohaku_fa_cute import neighborhood_attention
from simpletuner.helpers.training.kohaku_fa_cute.h100_text import compact_text_context

_DEFAULT_NEIGHBORHOOD_ATTENTION = neighborhood_attention
HEAD_DIM = 64
SIGLIP_WIDTH = 1152
UMT5_WIDTH = 768


def _patchify(image, patch):
    batch, channels, height, width = image.shape
    return (
        image.reshape(batch, channels, height // patch, patch, width // patch, patch)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(batch, (height // patch) * (width // patch), patch * patch * channels)
    )


def _unpatchify(tokens, height, width, patch):
    batch, _, features = tokens.shape
    return (
        tokens.reshape(batch, height, width, patch, patch, features // (patch * patch))
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(batch, features // (patch * patch), height * patch, width * patch)
    )


def _rotary(height, width, device):
    if isinstance(device, torch.device) and device.type == "mps":
        if not torch.is_grad_enabled():
            return mps_window.mps_rotary(height, width, device)
        if not torch.compiler.is_compiling() and not torch.is_inference_mode_enabled():
            return _training_rotary(height, width, device)
    return _rotary_tables(height, width, device)


def _rotary_tables(height, width, device):
    row, col = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    positions = torch.stack((row.flatten(), col.flatten()), dim=-1)
    frequencies = 10000 ** (-torch.arange(0, HEAD_DIM // 2, 2, device=device, dtype=torch.float32) / (HEAD_DIM // 2))
    phase = (positions[..., None] * frequencies).flatten(-2)
    return phase.cos(), phase.sin()


# Only the fixed position tables are shared across training steps.
_training_rotary = lru_cache(maxsize=4)(_rotary_tables)


def _rotate(value, rotary):
    cos, sin = rotary
    real, imag = value.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2).to(value.dtype)


class HDiTPlusAttention(nn.Module):
    _fuse_partitions = True
    _fuse_training = True

    def __init__(self, width, context_width=None):
        super().__init__()
        self.to_q = nn.Linear(width, width, bias=False)
        self.to_k = nn.Linear(context_width or width, width, bias=False)
        self.to_v = nn.Linear(context_width or width, width, bias=False)
        self.to_out = nn.Linear(width, width, bias=False)
        self.q_norm = nn.RMSNorm(HEAD_DIM)
        self.k_norm = nn.RMSNorm(HEAD_DIM)

    def _heads(self, value):
        return value.unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2)

    def _project(self, hidden, context, value_context, rotary, window, metal, train_mps=False):
        fuse_training = train_mps and mps_block.plain_module(self.q_norm, nn.RMSNorm)
        shared = None
        if fuse_training and (value_context is None or value_context is context):
            shared = mps_block.training_heads(self, hidden, context)
        if shared is not None:
            q, k, v = shared
            v = self._heads(v)
        else:
            values = context if value_context is None else value_context
            v = self._heads(training_projection(self.to_v, values) if train_mps else self.to_v(values))
            q = training_projection(self.to_q, hidden) if train_mps else self.to_q(hidden)
            k = training_projection(self.to_k, context) if fuse_training or metal else None
        if k is not None and mps_window.can_fuse_qk(q, k, v, self.q_norm, self.k_norm, rotary):
            q, k = mps_prepare_qk(q, k, self.q_norm.weight, self.k_norm.weight, rotary, windowed=window is not None)
        else:
            q = self.q_norm(self._heads(q)).to(v.dtype)
            if k is None:
                k = self.to_k(context)
            k = self.k_norm(self._heads(k)).to(v.dtype)
            if rotary is not None:
                q, k = _rotate(q, rotary), _rotate(k, rotary)
        return q, k, v

    def forward(
        self, hidden, context, *, value_context=None, rotary=None, mask=None, grid=None, window=None, exclusive=False
    ):
        if isinstance(context, NullText):
            # One unmasked key has probability one for every image query.
            # Keep both rounded projections and share their result across queries.
            value = self.to_v(context.values)
            return self.to_out(value).expand(-1, hidden.shape[1], -1)
        if isinstance(context, (CompactedText, ProjectedText)):
            # Normalize before transposing. CuTe preserves query strides so
            # flattening heads for the output projection remains a view.
            reused = isinstance(context, ProjectedText)
            v = self._heads(context.value if reused else self.to_v(context.values))
            q = self.q_norm(self.to_q(hidden).unflatten(-1, (-1, HEAD_DIM))).to(v.dtype)
            key = context.key if reused else self.to_k(context.values)
            k = self.k_norm(key.unflatten(-1, (-1, HEAD_DIM))).to(v.dtype)
            output = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v, attn_mask=context.mask, scale=HEAD_DIM**-0.5
            )
            return self.to_out(output.transpose(1, 2).flatten(2))
        if isinstance(context, PackedText):
            q, k, v = self._project(hidden, context.values, None, None, None, False)
            return self.to_out(attend_packed_text(q, k, v, context.offsets))
        metal = hidden.device.type == "mps" and not torch.is_grad_enabled()
        train_mps = (
            hidden.device.type == "mps"
            and torch.is_grad_enabled()
            and self._fuse_training
            and hidden.dtype == torch.float32
            and not torch.is_autocast_enabled("mps")
            and not torch.compiler.is_compiling()
        )
        projected, dense = None, False
        if metal:
            projected, dense = mps.project_attention(self, hidden, context, value_context, rotary, window, mask, exclusive)
        if projected is not None:
            q, k, v = projected
            if window is not None and not exclusive:
                result = mps_window.project_window(q, k, v, grid, window, self.to_out)
                if result is not None:
                    return result
        else:
            q, k, v = self._project(hidden, context, value_context, rotary, window, metal, train_mps)
        if window is not None:
            kernel_dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            q, k = q.to(kernel_dtype), k.to(kernel_dtype)
            if metal or (
                q.device.type == "mps"
                and neighborhood_attention is _DEFAULT_NEIGHBORHOOD_ATTENTION
                and (
                    not any(t.requires_grad for t in (q, k, v))
                    or (train_mps and mps_window.can_train_window(q, k, v, window))
                )
            ):
                output = mps_window.mps_window_attention(q, k, v, spatial_shape=grid, window_size=window)
            else:
                output = neighborhood_attention(q, k, v.to(kernel_dtype), spatial_shape=grid, window_size=window).to(v.dtype)
        elif projected is not None and dense:
            attend = mps_sdpa.dense_attention if self._fuse_partitions else mps_sdpa.split_attention
            output = attend(q, k, v, mask)
        else:
            output = mps_sdpa.train_dense_attention(q, k, v, mask) if train_mps else None
            if output is None:
                output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=HEAD_DIM**-0.5)
        if exclusive:
            direction = F.normalize(v.float(), dim=-1, eps=1e-6)
            projected = output.float() - (output.float() * direction).sum(dim=-1, keepdim=True) * direction
            output = projected.to(output.dtype)
        merged = output.transpose(1, 2).flatten(2)
        if metal and mps_block.can_use_matmul(self.to_out, merged):
            return merged @ self.to_out.weight.t()
        return training_projection(self.to_out, merged) if train_mps else self.to_out(merged)


class DepthResidualMixer(nn.Module):
    """GRN-v3 corrections to the unit-weight residual sum for image Q, K and V."""

    def __init__(self, width, history_size):
        super().__init__()
        self.feature_offsets = nn.Parameter(torch.zeros(history_size, 3, width))
        self.token_weights = nn.Parameter(torch.zeros(3, width))

    def forward(self, history):
        # Use the right derivative of ReLU at zero so the initial gate can learn.
        corrections = 0
        for index, residual in enumerate(history):
            scores = F.linear(residual, self.token_weights.to(residual))
            gates = torch.where(scores >= 0, scores, 0.0)
            weights = self.feature_offsets[index].to(residual) + gates.unsqueeze(-1)
            corrections = corrections + residual.unsqueeze(-2) * weights
        return corrections.unbind(-2)


class HDiTPlusBlock(nn.Module):
    def __init__(self, width, time_width, *, window=None, text_width=None, history_size=0):
        super().__init__()
        self.depth_mixer = DepthResidualMixer(width, history_size) if history_size else None
        self.window = window
        self.attention_norm = nn.RMSNorm(width)
        self.attention_modulation = nn.Linear(time_width, width, bias=False)
        self.attention = HDiTPlusAttention(width)
        self.text_norm = nn.RMSNorm(width) if text_width is not None else None
        self.text_attention = HDiTPlusAttention(width, text_width) if text_width is not None else None
        if self.depth_mixer is not None and self.text_attention is not None:
            # Depth mixing already supplies distinct Q/K/V for image attention.
            self.text_attention._fuse_partitions = False
        self.mlp_norm = nn.RMSNorm(width)
        self.mlp_modulation = nn.Linear(time_width, width, bias=False)
        self.mlp_in = nn.Linear(width, 6 * width, bias=False)
        self.mlp_out = nn.Linear(3 * width, width, bias=False)

    @staticmethod
    def _scale(projection, time):
        if isinstance(time, tuple):
            pair, select = time
            scales = 1 + projection(pair)
            return torch.where(select, scales[:, 1:], scales[:, :1])
        return 1 + projection(time)[:, None]

    def forward(self, hidden, time, rotary, grid, context=None, mask=None, history=(), exclusive=False):
        if hidden.device.type == "mps" and self.depth_mixer is None and not isinstance(time, tuple):
            if mps.fp32_inference(hidden):
                return mps.block_forward(self, hidden, time, rotary, grid, context, mask, exclusive, HDiTPlusAttention)
            if torch.is_grad_enabled() and mps_block.can_fuse_residual_norm(hidden):
                scale = training_projection(self.attention_modulation, time)
                hidden, query = mps_block.residual_norm(hidden, None, self.attention_norm, scale)
                update = self.attention(
                    query, query, value_context=query, rotary=rotary, grid=grid, window=self.window, exclusive=exclusive
                )
                if self.text_attention is not None:
                    hidden, query = mps_block.residual_norm(hidden, update, self.text_norm)
                    update = self.text_attention(query, context, mask=mask)
                modulation = training_projection(self.mlp_modulation, time)
                hidden, normalized = mps_block.residual_norm(hidden, update, self.mlp_norm, modulation)
                return mps_block.training_mlp(hidden, normalized, self.mlp_in, self.mlp_out)

        scale = self._scale(self.attention_modulation, time)
        if self.depth_mixer is None:
            query = key = value = self.attention_norm(hidden) * scale
            query_offset = 0
        else:
            query_offset, key_offset, value_offset = self.depth_mixer(history)
            query = self.attention_norm(hidden + query_offset) * scale
            key = self.attention_norm(hidden + key_offset) * scale
            value = self.attention_norm(hidden + value_offset) * scale
        hidden = hidden + self.attention(
            query, key, value_context=value, rotary=rotary, grid=grid, window=self.window, exclusive=exclusive
        )
        if self.text_attention is not None:
            hidden = hidden + self.text_attention(self.text_norm(hidden + query_offset), context, mask=mask)
        normalized = self.mlp_norm(hidden + query_offset) * self._scale(self.mlp_modulation, time)
        return mps_block.training_mlp(hidden, normalized, self.mlp_in, self.mlp_out)


class HDiTPlusIntervalProjection(NativeIntervalProjection):
    def project_linear(self, inputs, weights):
        # MuReadout scales its input before the linear operation.
        scaled = self.native_proj.output_mult * inputs / self.native_proj.width_mult()
        if weights.ndim == 1:
            return super().project_linear(scaled, weights)
        # All trajectory queries share the same RGB patch features.
        values = self.basis_proj(scaled).unflatten(-1, (self.num_horizon_basis, -1))
        return torch.einsum("bskd,qk->bqsd", values, weights.to(values))


class HDiTPlusTransformer2DModel(ModelMixin, ConfigMixin, PeftAdapterMixin):
    ANYFLOW2_OUTPUT_PROJECTIONS = ("rgb_out", "experts.*.rgb_out")
    ANYFLOW2_PROJECTION_CLASS = HDiTPlusIntervalProjection
    _repeated_blocks = ["HDiTPlusBlock"]
    _no_split_modules = ["HDiTPlusBlock"]
    _supports_gradient_checkpointing = True
    gradient_checkpointing_interval = 1
    gradient_checkpointing_segment_stride = None

    @register_to_config
    def __init__(
        self,
        width_multiplier: int = 2,
        patch_size: int = 4,
        local_depth: int = 2,
        coarse_depth: int = 8,
        text_attention_interval: int | None = None,
        window_size: int = 5,
        base_widths: tuple[int, int, int] = (64, 256, 192),
        reference_conditioning: bool = False,
        deep_cross_attention: bool = False,
        coarse_loops: int = 1,
        expert_sigma_boundaries: tuple[float, ...] | None = None,
        near_clean_probability: float = 0.0,
        expert_routing: str = "learned",
        pixel_size: int | None = None,
        gate_value: float = 0.25,
        deltatime_type: str | None = None,
        residual_time_embedding: bool = False,
    ):
        super().__init__()
        self._validate_loops(coarse_loops)
        if pixel_size is not None:
            validate_pixel_size(pixel_size)
            if reference_conditioning:
                raise ValueError("HDiT+ pixel-art checkpoints do not accept RGB references.")
        if width_multiplier < 1 or patch_size < 1 or local_depth < 1 or window_size < 1:
            raise ValueError("HDiT+ width, patch size, local depth and window size must be positive.")
        if text_attention_interval is not None and not 1 <= text_attention_interval <= coarse_depth:
            raise ValueError("HDiT+ text attention interval must be between one and the coarse depth.")
        local_width, width, time_width = (value * width_multiplier for value in base_widths)
        if min(base_widths) < 1 or local_width % HEAD_DIM or width % HEAD_DIM:
            raise ValueError("HDiT+ attention widths must be positive multiples of the head dimension.")
        self.local_width = local_width
        self.width = width
        if not 0 <= near_clean_probability < 1 or (near_clean_probability and not expert_sigma_boundaries):
            raise ValueError("Near-clean sampling requires experts and probability in [0, 1).")
        if expert_routing not in {"learned", "fixed"} or (expert_routing == "fixed" and not expert_sigma_boundaries):
            raise ValueError(
                "HDiT+ fixed routing requires expert sigma boundaries. Valid routing modes are learned and fixed."
            )
        if expert_sigma_boundaries is not None:
            self.router = HDiTPlusRouter(expert_sigma_boundaries, (SIGLIP_WIDTH, UMT5_WIDTH))
            self.experts = nn.ModuleList(
                HDiTPlusTransformer2DModel(
                    width_multiplier=width_multiplier,
                    patch_size=patch_size,
                    local_depth=local_depth,
                    coarse_depth=coarse_depth,
                    text_attention_interval=text_attention_interval,
                    window_size=window_size,
                    base_widths=base_widths,
                    reference_conditioning=reference_conditioning,
                    pixel_size=pixel_size,
                    gate_value=gate_value,
                    deltatime_type=deltatime_type,
                    residual_time_embedding=residual_time_embedding,
                    deep_cross_attention=deep_cross_attention,
                    coarse_loops=coarse_loops,
                )
                for _ in range(len(expert_sigma_boundaries) + 1)
            )
            self.gradient_checkpointing = False
            set_base_shapes(self.router, None, rescale_params=False)
            return
        rgb_width = 3 * patch_size**2
        self.patch_in = nn.Linear(rgb_width, local_width, bias=False)
        self.time_proj = Timesteps(192, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embed = TimestepEmbedding(192, time_width)
        # EMA restores by parameter order, including when FlowMap is enabled after loading.
        self.add_module("delta_time_embed", None)
        if deltatime_type is not None:
            self.enable_flowmap_time_conditioning(gate_value, deltatime_type, residual=residual_time_embedding)
        # An explicit interval identifies the original coarse-only checkpoints.
        local_text_width = width if text_attention_interval is None else None
        self.encoder = nn.ModuleList(
            HDiTPlusBlock(
                local_width,
                time_width,
                window=window_size,
                text_width=local_text_width,
                history_size=min(index + 1, 4) if deep_cross_attention else 0,
            )
            for index in range(local_depth)
        )
        self.merge = nn.Linear(4 * local_width, width, bias=False)
        self.siglip_proj = nn.Linear(SIGLIP_WIDTH, width, bias=False)
        self.umt5_proj = nn.Linear(UMT5_WIDTH, width, bias=False)
        self.null_text = nn.Parameter(torch.zeros(width))
        self.coarse = nn.ModuleList(
            HDiTPlusBlock(
                width,
                time_width,
                text_width=width if (index + 1) % (text_attention_interval or 1) == 0 else None,
                history_size=min(index + 1, 4) if deep_cross_attention else 0,
            )
            for index in range(coarse_depth)
        )
        self.split = nn.Linear(width, 4 * local_width, bias=False)
        self.skip = nn.Parameter(torch.zeros(()))
        self.decoder = nn.ModuleList(
            HDiTPlusBlock(
                local_width,
                time_width,
                window=window_size,
                text_width=local_text_width,
                history_size=min(index + 1, 4) if deep_cross_attention else 0,
            )
            for index in range(local_depth)
        )
        self.norm_out = nn.RMSNorm(local_width)
        self.rgb_out = MuReadout(local_width, rgb_width, bias=False, readout_zero_init=True)
        self.reference_patch_in = nn.Linear(rgb_width, local_width, bias=False) if reference_conditioning else None
        if self.reference_patch_in is not None:
            nn.init.zeros_(self.reference_patch_in.weight)
        self.pixel_embed = nn.Linear(192, time_width, bias=False) if pixel_size is not None else None
        if self.pixel_embed is not None:
            nn.init.zeros_(self.pixel_embed.weight)
        self.gradient_checkpointing = False
        if not self.patch_in.weight.is_meta:
            self.set_mup_shapes(rescale_params=True)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        result = super().from_pretrained(*args, **kwargs)
        model = result[0] if isinstance(result, tuple) else result
        model.set_mup_shapes(rescale_params=False)
        return result

    def enable_flowmap_time_conditioning(self, gate_value=0.25, deltatime_type="r", *, residual=False):
        validate_flowmap_deltatime_type(deltatime_type, model_name="HDiT+")
        register_flowmap_config(self, gate_value, deltatime_type)
        defaults = [key for key in self.config.get("_use_default_values", []) if key != "residual_time_embedding"]
        self.register_to_config(residual_time_embedding=residual, _use_default_values=defaults)
        if self.config.expert_sigma_boundaries is not None:
            for expert in self.experts:
                expert.enable_flowmap_time_conditioning(gate_value, deltatime_type, residual=residual)
        elif self.delta_time_embed is None:
            self.delta_time_embed = clone_flowmap_embedder(self.time_embed)
            if residual:
                # Preserve the pretrained velocity at every endpoint until the first update.
                nn.init.zeros_(self.delta_time_embed.linear_2.weight)
                nn.init.zeros_(self.delta_time_embed.linear_2.bias)
            register_flowmap_gate_buffer(self, gate_value)
            # Dynamically added parameters also need the loaded model's µP shapes.
            for source, delta in zip(self.time_embed.parameters(), self.delta_time_embed.parameters(), strict=True):
                if hasattr(source, "infshape"):
                    delta.infshape = source.infshape
        else:
            set_flowmap_gate(self, gate_value)

    @contextmanager
    def anyflow2_role(self, role, fake_adapter, *, train):
        from peft.tuners.tuners_utils import BaseTunerLayer

        training = self.training
        layers = [m for m in self.modules() if isinstance(m, BaseTunerLayer)]
        previous = [layer.active_adapters for layer in layers]
        try:
            self.train(train)
            for layer in layers:
                if role == "teacher":
                    layer.enable_adapters(False)
                elif role == "fake":
                    layer.set_adapter(fake_adapter)
            yield
        finally:
            for layer, names in zip(layers, previous, strict=True):
                if role == "teacher":
                    layer.enable_adapters(True)
                elif role == "fake":
                    layer.set_adapter(names)
            self.train(training)

    def set_mup_shapes(self, *, rescale_params):
        if self.config.expert_sigma_boundaries is not None:
            set_base_shapes(self.router, None, rescale_params=False)
            for expert in self.experts:
                expert.set_mup_shapes(rescale_params=rescale_params)
            return
        shape_keys = (
            "patch_size",
            "local_depth",
            "coarse_depth",
            "text_attention_interval",
            "window_size",
            "base_widths",
            "reference_conditioning",
            "pixel_size",
            "deep_cross_attention",
            "deltatime_type",
        )
        config = {key: self.config[key] for key in shape_keys}
        with torch.device("meta"):
            base = type(self)(**config, width_multiplier=1)
            delta = type(self)(**config, width_multiplier=2)
        set_base_shapes(self, base, delta=delta, rescale_params=rescale_params)

    def _can_compact_text(self, hidden):
        if (
            torch.compiler.is_compiling()
            or hidden.shape[0] != 32
            or self.local_width != 384
            or self.width != 1536
            or not 768 <= hidden.shape[1] <= 16896
        ):
            return False
        # Keep the existing invocation order and input shapes for adapters
        # and hooks. Recheck outside the regionally compiled blocks.
        for stage in (self.encoder, self.coarse, self.decoder):
            for block in stage:
                if not isinstance(block, HDiTPlusBlock):
                    return False
                layer = block.text_attention
                if layer is None:
                    continue
                if not mps_block.plain_module(layer, HDiTPlusAttention):
                    return False
                for projection in (layer.to_q, layer.to_k, layer.to_v, layer.to_out):
                    if not mps_block.plain_module(projection, nn.Linear):
                        return False
                for norm in (layer.q_norm, layer.k_norm):
                    if not mps_block.plain_module(norm, nn.RMSNorm):
                        return False
        return True

    def _context(self, hidden, siglip, siglip_mask, umt5, umt5_mask):
        if mps.fp32_inference(hidden) and not self.config.deep_cross_attention:
            packed = mps_window.project_context(self, hidden, siglip, siglip_mask, umt5, umt5_mask)
            if packed is not None:
                return packed
        streams, masks = [], []
        for embeddings, mask, projection in (
            (siglip, siglip_mask, self.siglip_proj),
            (umt5, umt5_mask, self.umt5_proj),
        ):
            if (embeddings is None) != (mask is None):
                raise ValueError("Each HDiT+ text stream requires both embeddings and an attention mask.")
            if embeddings is not None:
                projected = training_projection(projection, embeddings.to(hidden))
                masks.append(mask.to(device=hidden.device, dtype=torch.bool))
                streams.append(projected.masked_fill(~masks[-1][..., None], 0))
        if not streams:
            null = self.null_text.to(hidden).expand(hidden.shape[0], 1, -1)
            if not torch.is_grad_enabled() and use_packed_text(hidden) and self._can_compact_text(hidden):
                return NullText(null), None
            return null, None
        context = torch.cat(streams, dim=1)
        mask = torch.cat(masks, dim=1)
        empty = ~mask.any(dim=1, keepdim=True)
        first = torch.where(empty[..., None], self.null_text.to(hidden), context[:, :1])
        context = torch.cat((first, context[:, 1:]), dim=1)
        mask = torch.cat((mask[:, :1] | empty, mask[:, 1:]), dim=1)
        if use_packed_text(hidden):
            # The H100 text kernel consumes a per-image key mask. Keep real
            # keys together across both streams and reuse it in every block.
            if context.shape[1] == 768 and self._can_compact_text(hidden):
                return CompactedText(*compact_text_context(context, mask)), None
            return pack_text(context, mask), None
        return context, mask[:, None, None, :]

    @staticmethod
    def _validate_loops(loops):
        if type(loops) is not int or loops < 1:
            raise ValueError("HDiT+ coarse_loops must be a positive integer.")

    def set_gradient_checkpointing_interval(self, interval):
        self.gradient_checkpointing_interval = interval
        for expert in getattr(self, "experts", ()):
            expert.set_gradient_checkpointing_interval(interval)

    def set_gradient_checkpointing_segment_stride(self, stride):
        self.gradient_checkpointing_segment_stride = stride
        for expert in getattr(self, "experts", ()):
            expert.set_gradient_checkpointing_segment_stride(stride)

    def _coarse_text(self, context, loops):
        # Share only within this no-grad model call. Never retain weights or
        # prompt tensors on the model or across checkpoint recomputation.
        if (
            torch.is_grad_enabled()
            or loops != 2
            or not isinstance(context, CompactedText)
            or len(self.coarse) != 16
            or self.config.deep_cross_attention
        ):
            return context
        for block in self.coarse:
            if not mps_block.plain_module(block, HDiTPlusBlock) or block.text_attention is None:
                return context
            for projection in (block.text_attention.to_k, block.text_attention.to_v):
                weight = projection.weight
                if (
                    type(weight) is not nn.Parameter
                    or weight.device != context.values.device
                    or weight.dtype != context.values.dtype
                    or weight.shape != (projection.out_features, projection.in_features)
                ):
                    return context
        layers = []
        for block in self.coarse:
            layer = block.text_attention
            layers.append(ProjectedText(layer.to_k(context.values), layer.to_v(context.values), context.mask))
        return CoarseText(tuple(layers))

    def _stage(self, blocks, hidden, time, rotary, grid, context, mask, states=None, exclusive=False):
        history = (hidden,) if self.config.deep_cross_attention else ()

        def run_block(index, block, previous, *history):
            text = context.layers[index] if isinstance(context, CoarseText) else context
            hidden = block(previous, time, rotary, grid, text, mask, history, exclusive)
            if states is not None:
                states[f"layer_{index}"] = hidden
            if history and index + 1 < len(blocks):
                # Keep the stage input, the sum of older updates, and the last two updates.
                if len(history) == 4:
                    history = (history[0], history[1] + history[2], history[3])
                history = (*history, hidden - previous)
            return (hidden, *history)

        if self.gradient_checkpointing and torch.is_grad_enabled():
            result = checkpoint_sequential_state(
                blocks,
                self.gradient_checkpointing_interval,
                (hidden, *history),
                run_block,
                self._gradient_checkpointing_func,
                segment_stride=self.gradient_checkpointing_segment_stride,
            )
            # Backward replay must not repopulate the caller's consumed iREPA taps.
            states = None
            return result[0]

        for index, block in enumerate(blocks):
            hidden, *history = run_block(index, block, hidden, *history)
        return hidden

    def forward(
        self,
        image,
        sigma,
        siglip=None,
        siglip_mask=None,
        umt5=None,
        umt5_mask=None,
        hidden_states_buffer=None,
        *,
        reference=None,
        coarse_loops=None,
        return_loop_predictions=False,
        routing_target=None,
        expert_ids=None,
        r_timestep=None,
        pixel_size=None,
        return_coarse_layer=None,
    ):
        if return_coarse_layer is not None:
            if self.config.expert_sigma_boundaries is not None or return_loop_predictions:
                raise ValueError("HDiT+ Self-Flow feature extraction requires a dense teacher forward.")
            if not 0 <= return_coarse_layer < len(self.coarse):
                raise ValueError("HDiT+ teacher layer is outside the coarse stage.")
        if r_timestep is not None:
            if self.config.deltatime_type is None:
                raise ValueError("Enable HDiT+ FlowMap conditioning before passing r_timestep.")
            r_timestep = r_timestep.expand_as(sigma)
        if pixel_size is None:
            pixel_size = self.config.pixel_size
        elif self.config.pixel_size is None:
            raise ValueError("This HDiT+ checkpoint has no pixel-size conditioning.")
        if self.config.expert_sigma_boundaries is not None:
            fixed = self.config.expert_routing == "fixed"
            prediction = route_batch(
                self.experts,
                self.router,
                image,
                sigma,
                (siglip, siglip_mask, umt5, umt5_mask),
                hidden_states_buffer,
                reference,
                coarse_loops,
                return_loop_predictions,
                routing_target,
                expert_ids,
                fixed=fixed,
                r_timestep=r_timestep,
                pixel_size=pixel_size,
            )
            if self.training and torch.is_grad_enabled() and hasattr(self, "crepa_projector"):
                # DDP discovers the projector here. Its actual loss is evaluated after forward.
                prediction, gate_loss = prediction if routing_target is not None and not fixed else (prediction, None)
                anchor = sum(p.flatten()[0] * 0 for p in self.crepa_projector.parameters())
                if return_loop_predictions:
                    prediction = (*prediction[:-1], prediction[-1] + anchor)
                else:
                    prediction = prediction + anchor
                if gate_loss is not None:
                    return prediction, gate_loss
            return prediction
        loops = self.config.coarse_loops if coarse_loops is None else coarse_loops
        self._validate_loops(loops)
        patch = self.config.patch_size
        height, width = image.shape[-2:]
        if height % (2 * patch) or width % (2 * patch):
            raise ValueError(f"HDiT+ image dimensions must be divisible by {2 * patch}.")
        height, width = height // patch, width // patch
        if min(height, width) < self.config.window_size:
            raise ValueError("HDiT+ image is too small for its local attention window.")
        hidden = training_projection(self.patch_in, _patchify(image.to(self.patch_in.weight.dtype), patch))
        if reference is not None:
            if self.reference_patch_in is None:
                raise ValueError("This HDiT+ checkpoint has no reference-image projection.")
            if reference.shape != image.shape:
                raise ValueError("HDiT+ requires one aligned RGB reference per target.")
            hidden = hidden + self.reference_patch_in(_patchify(reference.to(image), patch))
        elif self.reference_patch_in is not None and self.training:
            # DDP also reduces this parameter on text-only steps.
            hidden = hidden + self.reference_patch_in.weight[0, 0] * 0
        spatial = sigma.numel() != len(image)
        if spatial:
            if sigma.shape != (len(image), 1, *image.shape[-2:]) or r_timestep is not None:
                raise ValueError("HDiT+ Self-Flow requires a single RGB noise map per image and no interval timestep.")
            # Project only the two Self-Flow times per image, then select modulations per token.
            cells = sigma[:, 0, :: 2 * patch, :: 2 * patch]
            low, high = cells.amin(dim=(1, 2)), cells.amax(dim=(1, 2))
            select = cells > low[:, None, None]
            sigma = torch.stack((low, high), dim=1)
        timestep = sigma.reshape(-1).float() * 1000
        time = self.time_embed(self.time_proj(timestep).to(hidden))
        if r_timestep is not None:
            delta = prepare_flowmap_delta_timestep(
                timestep, r_timestep.reshape(-1).float() * 1000, self.config.deltatime_type, model_name="HDiT+"
            )
            endpoint = self.delta_time_embed(self.time_proj(delta).to(hidden))
            if self.config.residual_time_embedding:
                time = time + endpoint
            else:
                time = blend_flowmap_embeddings(time.float(), endpoint.float(), self.flowmap_delta_emb_gate).to(time)
        if self.pixel_embed is not None:
            validate_pixel_batch(image, pixel_size)
            sizes = torch.as_tensor(pixel_size, device=image.device, dtype=torch.float32).expand(len(image))
            pixel = self.pixel_embed(self.time_proj(sizes.log2() * 16).to(hidden))
            time = time + (pixel.repeat_interleave(2, dim=0) if spatial else pixel)
        if spatial:
            pair = time.reshape(len(image), 2, -1)
            fine_select = select.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
            time = pair, fine_select.flatten(1).unsqueeze(-1)
            coarse_time = pair, select.flatten(1).unsqueeze(-1)
        else:
            coarse_time = time
        fine_grid = (height, width)
        fine_rotary = _rotary(*fine_grid, image.device)
        context, mask = self._context(hidden, siglip, siglip_mask, umt5, umt5_mask)
        hidden = self._stage(self.encoder, hidden, time, fine_rotary, fine_grid, context, mask)
        skip = hidden

        merged = _patchify(hidden.transpose(1, 2).reshape(image.shape[0], self.local_width, height, width), 2)
        hidden = training_projection(self.merge, merged)
        coarse_grid = (height // 2, width // 2)
        coarse_rotary = _rotary(*coarse_grid, image.device)
        predictions = []
        exclusive = self.config.coarse_loops > 1 or loops > 1
        coarse_text = self._coarse_text(context, loops)
        for iteration in range(loops):
            final = iteration == loops - 1
            # Earlier loops feed the final pass and must run to completion.
            capture = final and return_coarse_layer is not None
            hidden = self._stage(
                self.coarse[: return_coarse_layer + 1] if capture else self.coarse,
                hidden,
                coarse_time,
                coarse_rotary,
                coarse_grid,
                coarse_text,
                mask,
                states=hidden_states_buffer if final else None,
                exclusive=exclusive,
            )
            if capture:
                return hidden
            if final or return_loop_predictions:
                fine = _unpatchify(training_projection(self.split, hidden), *coarse_grid, 2).flatten(2).transpose(1, 2)
                fine = torch.lerp(fine, skip, self.skip.sigmoid().to(fine.dtype))
                if fine.device.type == "mps" and torch.is_grad_enabled() and fine.dtype == torch.float32:
                    # Keep the decoder residual stream in the layout used by fused RMSNorm.
                    fine = fine.contiguous()
                fine = self._stage(self.decoder, fine, time, fine_rotary, fine_grid, context, mask)
                tokens = self.rgb_out(self.norm_out(fine))
                if tokens.ndim == 4:
                    clean = _unpatchify(tokens.flatten(0, 1), height, width, patch).unflatten(0, tokens.shape[:2])
                else:
                    clean = _unpatchify(tokens, height, width, patch)
                predictions.append(clean)
        return tuple(predictions) if return_loop_predictions else predictions[-1]

    @staticmethod
    def velocity_scale(sigma):
        if sigma.ndim != 4:
            sigma = sigma.reshape(-1, 1, 1, 1)
        return sigma.float().clamp_min(0.05)

    @classmethod
    def velocity(cls, image, clean, sigma):
        # The scheduler uses sigma=1 for noise and sigma=0 for RGB.
        scale = cls.velocity_scale(sigma)
        if clean.ndim == image.ndim + 1:
            image, scale = image[:, None], scale[:, None]
        return (image.float() - clean.float()) / scale
