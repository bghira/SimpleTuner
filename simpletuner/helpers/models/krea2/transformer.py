# Vendored from huggingface/diffusers#14046 at 3993de59e37344d92aa24ec25bdc39413157b744.
# Copyright 2026 Krea AI and The HuggingFace Team. All rights reserved.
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

import inspect
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import PeftAdapterMixin
from diffusers.models.attention import AttentionMixin, AttentionModuleMixin
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.embeddings import apply_rotary_emb, get_1d_rotary_pos_embed
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import apply_lora_scale, logging

from simpletuner.helpers.models.flowmap import (
    blend_flowmap_embeddings,
    clone_flowmap_embedder,
    prepare_flowmap_delta_timestep,
    register_flowmap_config,
    set_flowmap_gate,
    validate_flowmap_deltatime_type,
)
from simpletuner.helpers.musubi_block_swap import MusubiBlockSwapManager
from simpletuner.helpers.training.attention_backend import maybe_metal_flash_rope_attention
from simpletuner.helpers.training.checkpointing import checkpoint as simpletuner_checkpoint
from simpletuner.helpers.training.gradient_checkpointing_interval import checkpoint_sequential_state
from simpletuner.helpers.training.offloaded_gradient_checkpointer import activation_offload_context
from simpletuner.helpers.training.tread import TREADRouter

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def _krea2_rope_freqs_dtype(device: torch.device) -> torch.dtype:
    return torch.float32 if device.type in {"mps", "neuron", "npu"} else torch.float64


def _store_hidden_state(buffer, key: str, hidden_states: torch.Tensor, image_tokens_start: int | None = None) -> None:
    if buffer is None:
        return
    capture = hidden_states
    if image_tokens_start is not None:
        capture = capture[:, image_tokens_start:]
    buffer[key] = capture


class Krea2RMSNorm(nn.Module):
    """RMSNorm with a zero-centered scale: the effective multiplier is `1 + weight`, matching the Krea 2 checkpoint
    format. The activations are upcast so the normalization runs in float32; the scale weight is kept in float32 by the
    model's `_keep_in_fp32_modules`."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        hidden_states = F.rms_norm(hidden_states.float(), (self.dim,), weight=self.weight + 1.0, eps=self.eps)
        return hidden_states.to(dtype)


class Krea2AttnProcessor:
    _attention_backend = None
    _parallel_config = None

    def __call__(
        self,
        attn: "Krea2Attention",
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if getattr(attn, "fused_projections", False):
            q_dim = attn.head_dim * attn.num_heads
            kv_dim = attn.head_dim * attn.num_kv_heads
            query, key, value = attn.to_qkv(hidden_states).split((q_dim, kv_dim, kv_dim), dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
        query = query.unflatten(-1, (attn.num_heads, attn.head_dim))
        key = key.unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        value = value.unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        gate = attn.to_gate(hidden_states)

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        hidden_states = None
        if image_rotary_emb is not None and self._parallel_config is None:
            hidden_states = maybe_metal_flash_rope_attention(
                query,
                key,
                value,
                image_rotary_emb,
                attn_mask=attention_mask,
                backend=self._attention_backend,
                layout="bshd",
            )

        if hidden_states is None:
            if image_rotary_emb is not None:
                query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
                key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

            enable_gqa = attn.num_heads != attn.num_kv_heads
            if enable_gqa and attention_mask is not None:
                # Equal head counts let masked attention use the efficient SDPA backend.
                repeats = attn.num_heads // attn.num_kv_heads
                key = key.repeat_interleave(repeats, dim=2)
                value = value.repeat_interleave(repeats, dim=2)
                enable_gqa = False

            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                enable_gqa=enable_gqa,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states * torch.sigmoid(gate)
        return attn.to_out[0](hidden_states)


class Krea2Attention(nn.Module, AttentionModuleMixin):
    """Self-attention with grouped-query projections, q/k RMSNorm, rotary embeddings and a sigmoid output gate."""

    _default_processor_cls = Krea2AttnProcessor
    _available_processors = [Krea2AttnProcessor]

    def __init__(
        self, hidden_size: int, num_heads: int, num_kv_heads: int | None = None, eps: float = 1e-5, processor=None
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by num_heads={num_heads}")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.head_dim = hidden_size // num_heads
        self.use_bias = False

        self.to_q = nn.Linear(hidden_size, self.head_dim * self.num_heads, bias=False)
        self.to_k = nn.Linear(hidden_size, self.head_dim * self.num_kv_heads, bias=False)
        self.to_v = nn.Linear(hidden_size, self.head_dim * self.num_kv_heads, bias=False)
        self.to_gate = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm_q = Krea2RMSNorm(self.head_dim, eps=eps)
        self.norm_k = Krea2RMSNorm(self.head_dim, eps=eps)
        self.to_out = nn.ModuleList([nn.Linear(hidden_size, hidden_size, bias=False), nn.Dropout(0.0)])

        if processor is None:
            processor = self._default_processor_cls()
        self.set_processor(processor)
        self.fused_projections = False

    @torch.no_grad()
    def fuse_projections(self) -> None:
        if self.fused_projections:
            return

        device = self.to_q.weight.device
        dtype = self.to_q.weight.dtype
        concatenated_weights = torch.cat([self.to_q.weight.data, self.to_k.weight.data, self.to_v.weight.data])
        self.to_qkv = nn.Linear(
            concatenated_weights.shape[1],
            concatenated_weights.shape[0],
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.to_qkv.weight.copy_(concatenated_weights)
        self.fused_projections = True

    @torch.no_grad()
    def unfuse_projections(self) -> None:
        if not self.fused_projections:
            return
        if hasattr(self, "to_qkv"):
            delattr(self, "to_qkv")
        self.fused_projections = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        attn_parameters = set(inspect.signature(self.processor.__call__).parameters.keys())
        unused_kwargs = [k for k in kwargs if k not in attn_parameters]
        if len(unused_kwargs) > 0:
            logger.warning(
                f"attention_kwargs {unused_kwargs} are not expected by {self.processor.__class__.__name__} and will be ignored."
            )
        kwargs = {k: w for k, w in kwargs.items() if k in attn_parameters}
        return self.processor(self, hidden_states, attention_mask, image_rotary_emb, **kwargs)


class Krea2SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(hidden_states)) * self.up(hidden_states))


class Krea2TextFusionBlock(nn.Module):
    """Pre-norm transformer block (no rotary embeddings, no time modulation) used by the text fusion stage."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int, intermediate_size: int, eps: float) -> None:
        super().__init__()
        self.norm1 = Krea2RMSNorm(dim, eps=eps)
        self.norm2 = Krea2RMSNorm(dim, eps=eps)
        self.attn = Krea2Attention(dim, num_heads, num_kv_heads, eps=eps)
        self.ff = Krea2SwiGLU(dim, intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        offload_attention: bool = False,
    ) -> torch.Tensor:
        with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
            hidden_states = hidden_states + self.attn(self.norm1(hidden_states), attention_mask=attention_mask)
        hidden_states = hidden_states + self.ff(self.norm2(hidden_states))
        return hidden_states


class Krea2TextFusion(nn.Module):
    """Fuses the stack of tapped text-encoder hidden states into a single sequence of text features.

    Two `layerwise_blocks` attend across the `num_text_layers` axis independently for every token, a linear `projector`
    collapses that axis, and two `refiner_blocks` attend across the token sequence.
    """

    def __init__(
        self,
        num_text_layers: int,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        num_layerwise_blocks: int,
        num_refiner_blocks: int,
        eps: float,
    ) -> None:
        super().__init__()
        self.layerwise_blocks = nn.ModuleList(
            [Krea2TextFusionBlock(dim, num_heads, num_kv_heads, intermediate_size, eps) for _ in range(num_layerwise_blocks)]
        )
        self.projector = nn.Linear(num_text_layers, 1, bias=False)
        self.refiner_blocks = nn.ModuleList(
            [Krea2TextFusionBlock(dim, num_heads, num_kv_heads, intermediate_size, eps) for _ in range(num_refiner_blocks)]
        )

    def forward(self, encoder_hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len, num_text_layers, dim = encoder_hidden_states.shape

        hidden_states = encoder_hidden_states.reshape(batch_size * seq_len, num_text_layers, dim)
        for block in self.layerwise_blocks:
            hidden_states = block(hidden_states.contiguous())

        hidden_states = hidden_states.reshape(batch_size, seq_len, num_text_layers, dim).permute(0, 1, 3, 2)
        hidden_states = self.projector(hidden_states).squeeze(-1)

        for block in self.refiner_blocks:
            hidden_states = block(hidden_states, attention_mask=attention_mask)

        return hidden_states


class Krea2TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, num_kv_heads: int, norm_eps: float) -> None:
        super().__init__()
        self.scale_shift_table = nn.Parameter(torch.zeros(6, hidden_size))
        self.norm1 = Krea2RMSNorm(hidden_size, eps=norm_eps)
        self.norm2 = Krea2RMSNorm(hidden_size, eps=norm_eps)
        self.attn = Krea2Attention(hidden_size, num_heads, num_kv_heads, eps=norm_eps)
        self.ff = Krea2SwiGLU(hidden_size, intermediate_size)

    def _ffn_forward(
        self,
        hidden_states: torch.Tensor,
        postscale: torch.Tensor,
        postshift: torch.Tensor,
        postgate: torch.Tensor,
    ) -> torch.Tensor:
        ff_out = self.ff((1.0 + postscale) * self.norm2(hidden_states) + postshift)
        return hidden_states + postgate * ff_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        checkpoint_ffn: bool = False,
        checkpoint_fn: Any | None = None,
        offload_attention: bool = False,
    ) -> torch.Tensor:
        # temb: (B, 1, 6 * hidden_size), shared across all blocks; each block only learns an additive table.
        modulation = temb.unflatten(-1, (6, -1)) + self.scale_shift_table
        prescale, preshift, pregate, postscale, postshift, postgate = modulation.unbind(-2)

        with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
            attn_out = self.attn(
                (1.0 + prescale) * self.norm1(hidden_states) + preshift,
                attention_mask=attention_mask,
                image_rotary_emb=image_rotary_emb,
            )
        hidden_states = hidden_states + pregate * attn_out
        if checkpoint_ffn:
            if checkpoint_fn is None:
                raise ValueError("checkpoint_fn is required when checkpoint_ffn=True")
            return checkpoint_fn(
                self._ffn_forward,
                hidden_states,
                postscale,
                postshift,
                postgate,
                use_reentrant=False,
            )
        return self._ffn_forward(hidden_states, postscale, postshift, postgate)


class Krea2TimestepEmbedding(nn.Module):
    """Sinusoidal flow-time embedding (cos-first, input scaled by 1000) followed by a two-layer MLP.

    Keeps the sequence dimension at size 1 so the per-block modulations broadcast over tokens.
    """

    def __init__(self, embed_dim: int, hidden_size: int, enable_time_sign_embed: bool = False) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.linear_1 = nn.Linear(embed_dim, hidden_size, bias=True)
        self.linear_2 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.delta_timestep_embedder: nn.Module | None = None
        self.flowmap_deltatime_type: str | None = None
        self.register_buffer("flowmap_delta_emb_gate", torch.tensor([0.25], dtype=torch.float32), persistent=False)
        self.time_sign_embed: nn.Embedding | None = None
        if enable_time_sign_embed:
            self.time_sign_embed = nn.Embedding(2, hidden_size)
            nn.init.zeros_(self.time_sign_embed.weight)

    def _embed_timestep(self, timestep: torch.Tensor, dtype: torch.dtype, embedder: nn.Module | None = None) -> torch.Tensor:
        embedder = embedder or self
        half = self.embed_dim // 2
        freqs = torch.exp(-math.log(1e4) * torch.arange(half, dtype=torch.float32, device=timestep.device) / half)
        args = (timestep.float() * 1e3)[:, None, None] * freqs
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype)
        return embedder.linear_2(F.gelu(embedder.linear_1(emb), approximate="tanh"))

    def enable_flowmap_time_conditioning(self, gate_value: float = 0.25, deltatime_type: str = "r") -> None:
        self.flowmap_deltatime_type = validate_flowmap_deltatime_type(deltatime_type, model_name="Krea 2")
        if self.delta_timestep_embedder is None:
            self.delta_timestep_embedder = clone_flowmap_embedder(self)
        set_flowmap_gate(self, gate_value)

    def forward(
        self,
        timestep: torch.Tensor,
        dtype: torch.dtype,
        timestep_sign: torch.Tensor | None = None,
        r_timestep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        temb = self._embed_timestep(timestep, dtype)
        if r_timestep is not None:
            if self.delta_timestep_embedder is None or self.flowmap_deltatime_type is None:
                raise ValueError(
                    "Krea 2 FlowMap conditioning requires `enable_flowmap_time_conditioning()` before training."
                )
            delta_timestep = prepare_flowmap_delta_timestep(
                timestep,
                r_timestep,
                self.flowmap_deltatime_type,
                model_name="Krea 2",
            )
            delta_emb = self._embed_timestep(delta_timestep, dtype, embedder=self.delta_timestep_embedder)
            temb = blend_flowmap_embeddings(temb, delta_emb, self.flowmap_delta_emb_gate)
        if timestep_sign is not None:
            if self.time_sign_embed is None:
                raise ValueError(
                    "timestep_sign was provided but the model was loaded without `enable_time_sign_embed=True`. "
                    "Enable TwinFlow (or load a TwinFlow-compatible checkpoint) to use signed-timestep conditioning."
                )
            sign_tensor = timestep_sign.to(device=temb.device)
            if sign_tensor.ndim == 0:
                sign_tensor = sign_tensor.expand(temb.shape[0])
            elif sign_tensor.ndim == 1:
                if sign_tensor.shape[0] == 1:
                    sign_tensor = sign_tensor.expand(temb.shape[0])
                elif sign_tensor.shape[0] != temb.shape[0]:
                    raise ValueError(
                        f"Krea 2 timestep_sign expected 1 or {temb.shape[0]} batch values, got {sign_tensor.shape[0]}."
                    )
            else:
                raise ValueError(f"Krea 2 timestep_sign expected scalar or 1D batch tensor, got {tuple(sign_tensor.shape)}.")
            sign_idx = (sign_tensor.view(-1) < 0).long().to(device=temb.device)
            temb = temb + self.time_sign_embed(sign_idx).to(dtype=temb.dtype, device=temb.device)[:, None, :]
        return temb


class Krea2TextProjection(nn.Module):
    """Projects the fused text features into the transformer width."""

    def __init__(self, text_dim: int, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.norm = Krea2RMSNorm(text_dim, eps=eps)
        self.linear_1 = nn.Linear(text_dim, hidden_size, bias=True)
        self.linear_2 = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.linear_1(self.norm(hidden_states))
        return self.linear_2(F.gelu(hidden_states, approximate="tanh"))


class Krea2FinalLayer(nn.Module):
    """Final adaptive RMSNorm and output projection. Kept as one module (and in `_no_split_modules`) so the learned
    modulation table, norm and projection stay co-located under device-mapped inference."""

    def __init__(self, hidden_size: int, out_channels: int, eps: float) -> None:
        super().__init__()
        self.scale_shift_table = nn.Parameter(torch.zeros(2, hidden_size))
        self.norm = Krea2RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self._parameter_lora_deltas: dict[str, torch.Tensor] = {}
        self._parameter_lora_active_adapters: list[str] = []
        self._parameter_lora_adapter_weights: dict[str, float] = {}
        self._parameter_lora_enabled = True

    def register_parameter_lora_delta(self, parameter_name: str, adapter_name: str, delta: torch.Tensor) -> None:
        if parameter_name != "scale_shift_table":
            raise ValueError(f"Krea2FinalLayer does not support parameter LoRA target `{parameter_name}`.")
        if tuple(delta.shape) != tuple(self.scale_shift_table.shape):
            raise ValueError(
                f"Krea2FinalLayer LoRA delta for `{parameter_name}` has shape {tuple(delta.shape)}, "
                f"expected {tuple(self.scale_shift_table.shape)}."
            )
        self._parameter_lora_deltas[adapter_name] = delta.detach().cpu()
        if adapter_name not in self._parameter_lora_active_adapters:
            self._parameter_lora_active_adapters.append(adapter_name)
        self._parameter_lora_adapter_weights.setdefault(adapter_name, 1.0)

    def set_parameter_lora_adapters(self, adapter_names: list[str], adapter_weights: list[float]) -> None:
        self._parameter_lora_active_adapters = [
            adapter_name for adapter_name in adapter_names if adapter_name in self._parameter_lora_deltas
        ]
        self._parameter_lora_adapter_weights = {
            adapter_name: float(weight)
            for adapter_name, weight in zip(adapter_names, adapter_weights)
            if adapter_name in self._parameter_lora_deltas
        }

    def delete_parameter_lora_adapters(self, adapter_names: list[str]) -> None:
        for adapter_name in adapter_names:
            self._parameter_lora_deltas.pop(adapter_name, None)
            self._parameter_lora_adapter_weights.pop(adapter_name, None)
        self._parameter_lora_active_adapters = [
            adapter_name for adapter_name in self._parameter_lora_active_adapters if adapter_name not in adapter_names
        ]

    def enable_parameter_lora(self, enabled: bool) -> None:
        self._parameter_lora_enabled = enabled

    def _scale_shift_table_with_parameter_lora(self) -> torch.Tensor:
        scale_shift_table = self.scale_shift_table
        if not self._parameter_lora_enabled:
            return scale_shift_table
        for adapter_name in self._parameter_lora_active_adapters:
            delta = self._parameter_lora_deltas.get(adapter_name)
            if delta is None:
                continue
            weight = self._parameter_lora_adapter_weights.get(adapter_name, 1.0)
            scale_shift_table = (
                scale_shift_table
                + delta.to(
                    device=scale_shift_table.device,
                    dtype=scale_shift_table.dtype,
                )
                * weight
            )
        return scale_shift_table

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        modulation = temb + self._scale_shift_table_with_parameter_lora()
        scale, shift = modulation.chunk(2, dim=1)
        hidden_states = (1.0 + scale) * self.norm(hidden_states) + shift
        return self.linear(hidden_states)


# Copied from diffusers.models.transformers.transformer_flux.FluxPosEmbed with FluxPosEmbed->Krea2RotaryPosEmbed
class Krea2RotaryPosEmbed(nn.Module):
    # modified from https://github.com/black-forest-labs/flux/blob/c00d7c60b085fce8058b9df845e036090873f2ce/src/flux/modules/layers.py#L11
    def __init__(self, theta: int, axes_dim: list[int]):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        n_axes = ids.shape[-1]
        cos_out = []
        sin_out = []
        pos = ids.float()
        freqs_dtype = _krea2_rope_freqs_dtype(ids.device)
        for i in range(n_axes):
            cos, sin = get_1d_rotary_pos_embed(
                self.axes_dim[i],
                pos[:, i],
                theta=self.theta,
                repeat_interleave_real=True,
                use_real=True,
                freqs_dtype=freqs_dtype,
            )
            cos_out.append(cos)
            sin_out.append(sin)
        freqs_cos = torch.cat(cos_out, dim=-1).to(ids.device)
        freqs_sin = torch.cat(sin_out, dim=-1).to(ids.device)
        return freqs_cos, freqs_sin


class Krea2Transformer2DModel(ModelMixin, ConfigMixin, AttentionMixin, PeftAdapterMixin):
    r"""
    The single-stream MMDiT flow-matching backbone used by the Krea 2 pipeline.

    Text conditioning enters as a stack of hidden states tapped from several layers of a multimodal text encoder. A
    small text-fusion transformer collapses the layer axis and refines the token sequence; the result is concatenated
    with the patchified image latents into a single `[text, image]` sequence processed by the transformer blocks. The
    timestep conditions every block through one shared modulation vector plus per-block learned tables.

    Args:
        in_channels (`int`, defaults to 64):
            Latent channel count after patchification (`vae_channels * patch_size ** 2`).
        num_layers (`int`, defaults to 28):
            Number of transformer blocks.
        attention_head_dim (`int`, defaults to 128):
            Dimension of each attention head; the total hidden size is `attention_head_dim * num_attention_heads`.
        num_attention_heads (`int`, defaults to 48):
            Number of query heads.
        num_key_value_heads (`int`, defaults to 12):
            Number of key/value heads for grouped-query attention.
        intermediate_size (`int`, defaults to 16384):
            Feed-forward hidden size of the SwiGLU MLP inside each block.
        timestep_embed_dim (`int`, defaults to 256):
            Width of the sinusoidal timestep embedding before its MLP.
        text_hidden_dim (`int`, defaults to 2560):
            Hidden size of the text encoder whose hidden states are consumed.
        num_text_layers (`int`, defaults to 12):
            Number of tapped text-encoder hidden states stacked per token.
        text_num_attention_heads (`int`, defaults to 20):
            Number of query heads in the text fusion blocks.
        text_num_key_value_heads (`int`, defaults to 20):
            Number of key/value heads in the text fusion blocks.
        text_intermediate_size (`int`, defaults to 6912):
            Feed-forward hidden size of the SwiGLU MLP inside the text fusion blocks.
        num_layerwise_text_blocks (`int`, defaults to 2):
            Number of text fusion blocks applied across the tapped-layer axis (per token).
        num_refiner_text_blocks (`int`, defaults to 2):
            Number of text fusion blocks applied across the token sequence.
        axes_dims_rope (`tuple[int, int, int]`, defaults to `(32, 48, 48)`):
            Head-dim split across the (t, h, w) rotary position axes.
        rope_theta (`float`, defaults to 1000.0):
            Base used by the rotary position embedding.
        norm_eps (`float`, defaults to 1e-5):
            Epsilon used by all RMSNorm modules.
    """

    ANYFLOW2_OUTPUT_PROJECTIONS = ("final_layer.linear",)

    _supports_gradient_checkpointing = True
    _supports_ffn_gradient_checkpointing = True
    _supports_attention_activation_offload = True
    _no_split_modules = ["Krea2TransformerBlock", "Krea2TextFusionBlock", "Krea2FinalLayer"]
    _repeated_blocks = ["Krea2TransformerBlock"]
    _keep_in_fp32_modules = ["norm", "norm1", "norm2", "norm_q", "norm_k"]
    _skip_layerwise_casting_patterns = ["time_embed", "norm"]

    @register_to_config
    def __init__(
        self,
        in_channels: int = 64,
        num_layers: int = 28,
        attention_head_dim: int = 128,
        num_attention_heads: int = 48,
        num_key_value_heads: int = 12,
        intermediate_size: int = 16384,
        timestep_embed_dim: int = 256,
        text_hidden_dim: int = 2560,
        num_text_layers: int = 12,
        text_num_attention_heads: int = 20,
        text_num_key_value_heads: int = 20,
        text_intermediate_size: int = 6912,
        num_layerwise_text_blocks: int = 2,
        num_refiner_text_blocks: int = 2,
        axes_dims_rope: tuple[int, int, int] = (32, 48, 48),
        rope_theta: float = 1000.0,
        norm_eps: float = 1e-5,
        enable_time_sign_embed: bool = False,
        musubi_blocks_to_swap: int = 0,
        musubi_block_swap_device: str = "cpu",
        gate_value: float | None = None,
        deltatime_type: str | None = None,
    ) -> None:
        super().__init__()

        hidden_size = attention_head_dim * num_attention_heads
        if sum(axes_dims_rope) != attention_head_dim:
            raise ValueError(f"sum(axes_dims_rope)={sum(axes_dims_rope)} must equal attention_head_dim={attention_head_dim}")

        self.in_channels = in_channels
        self.out_channels = in_channels
        self.hidden_size = hidden_size
        self.gradient_checkpointing = False
        self.gradient_checkpointing_backend = "torch"
        self.gradient_checkpointing_offload_attention = False
        self.gradient_checkpointing_interval = None
        self.gradient_checkpointing_segment_stride = None

        self.img_in = nn.Linear(in_channels, hidden_size, bias=True)
        self.time_embed = Krea2TimestepEmbedding(
            timestep_embed_dim, hidden_size, enable_time_sign_embed=enable_time_sign_embed
        )
        if deltatime_type is not None:
            self.enable_flowmap_time_conditioning(
                gate_value=0.25 if gate_value is None else float(gate_value),
                deltatime_type=deltatime_type,
            )
        self.time_mod_proj = nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        self.text_fusion = Krea2TextFusion(
            num_text_layers=num_text_layers,
            dim=text_hidden_dim,
            num_heads=text_num_attention_heads,
            num_kv_heads=text_num_key_value_heads,
            intermediate_size=text_intermediate_size,
            num_layerwise_blocks=num_layerwise_text_blocks,
            num_refiner_blocks=num_refiner_text_blocks,
            eps=norm_eps,
        )
        self.txt_in = Krea2TextProjection(text_hidden_dim, hidden_size, eps=norm_eps)
        self.rotary_emb = Krea2RotaryPosEmbed(theta=rope_theta, axes_dim=list(axes_dims_rope))

        self.transformer_blocks = nn.ModuleList(
            [
                Krea2TransformerBlock(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_heads=num_attention_heads,
                    num_kv_heads=num_key_value_heads,
                    norm_eps=norm_eps,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_layer = Krea2FinalLayer(hidden_size, out_channels=in_channels, eps=norm_eps)
        self._musubi_block_swap = MusubiBlockSwapManager.build(
            depth=len(self.transformer_blocks),
            blocks_to_swap=musubi_blocks_to_swap,
            swap_device=musubi_block_swap_device,
            logger=logger,
        )
        self._tread_router: TREADRouter | None = None
        self._tread_routes: list[dict[str, Any]] | None = None

    def set_gradient_checkpointing_backend(self, backend: str) -> None:
        self.gradient_checkpointing_backend = backend

    def set_gradient_checkpointing_offload_attention(self, enabled: bool) -> None:
        self.gradient_checkpointing_offload_attention = bool(enabled)

    def set_gradient_checkpointing_interval(self, interval: int) -> None:
        self.gradient_checkpointing_interval = interval

    def set_gradient_checkpointing_segment_stride(self, segment_stride: int | None) -> None:
        self.gradient_checkpointing_segment_stride = segment_stride

    def set_router(self, router: TREADRouter, routes: list[dict[str, Any]] | None = None) -> None:
        self._tread_router = router
        self._tread_routes = routes

    @staticmethod
    def _parameter_lora_weight_value(weight: Any) -> float:
        if weight is None:
            return 1.0
        if isinstance(weight, dict):
            for key in ("final_layer.scale_shift_table", "scale_shift_table", "final_layer"):
                if key in weight:
                    return float(weight[key])
            return 1.0
        return float(weight)

    @classmethod
    def _normalize_parameter_lora_adapter_weights(
        cls,
        adapter_names: list[str] | str,
        weights: float | dict | list[float] | list[dict] | list[None] | None = None,
    ) -> tuple[list[str], list[float]]:
        adapter_names = [adapter_names] if isinstance(adapter_names, str) else list(adapter_names)
        if not isinstance(weights, list):
            weights = [weights] * len(adapter_names)
        if len(adapter_names) != len(weights):
            raise ValueError(
                f"Length of adapter names {len(adapter_names)} is not equal to the length of their weights {len(weights)}."
            )
        return adapter_names, [cls._parameter_lora_weight_value(weight) for weight in weights]

    def set_adapters(
        self,
        adapter_names: list[str] | str,
        weights: float | dict | list[float] | list[dict] | list[None] | None = None,
    ):
        super().set_adapters(adapter_names, weights)
        adapter_names, weights = self._normalize_parameter_lora_adapter_weights(adapter_names, weights)
        for module in self.modules():
            set_parameter_lora_adapters = getattr(module, "set_parameter_lora_adapters", None)
            if set_parameter_lora_adapters is not None:
                set_parameter_lora_adapters(adapter_names, weights)

    def delete_adapters(self, adapter_names: list[str] | str):
        super().delete_adapters(adapter_names)
        adapter_names = [adapter_names] if isinstance(adapter_names, str) else list(adapter_names)
        for module in self.modules():
            delete_parameter_lora_adapters = getattr(module, "delete_parameter_lora_adapters", None)
            if delete_parameter_lora_adapters is not None:
                delete_parameter_lora_adapters(adapter_names)

    def enable_lora(self):
        super().enable_lora()
        for module in self.modules():
            enable_parameter_lora = getattr(module, "enable_parameter_lora", None)
            if enable_parameter_lora is not None:
                enable_parameter_lora(True)

    def disable_lora(self):
        super().disable_lora()
        for module in self.modules():
            enable_parameter_lora = getattr(module, "enable_parameter_lora", None)
            if enable_parameter_lora is not None:
                enable_parameter_lora(False)

    def enable_flowmap_time_conditioning(self, gate_value: float = 0.25, deltatime_type: str = "r") -> None:
        self.time_embed.enable_flowmap_time_conditioning(gate_value=gate_value, deltatime_type=deltatime_type)
        register_flowmap_config(self, gate_value, deltatime_type)

    def fuse_qkv_projections(self, preferred_backend: str | None = None) -> None:
        del preferred_backend
        for module in self.modules():
            if isinstance(module, Krea2Attention):
                module.fuse_projections()

    def unfuse_qkv_projections(self) -> None:
        for module in self.modules():
            if isinstance(module, Krea2Attention):
                module.unfuse_projections()

    @classmethod
    def from_single_file(
        cls,
        pretrained_model_link_or_path: str,
        *args: Any,
        filename: str | None = None,
        subfolder: str | None = None,
        revision: str | None = None,
        torch_dtype: torch.dtype | None = None,
        **kwargs: Any,
    ) -> "Krea2Transformer2DModel":
        del args, kwargs
        from simpletuner.helpers.models.krea2.quantized_loading import load_krea2_comfy_convrot_checkpoint

        return load_krea2_comfy_convrot_checkpoint(
            cls,
            pretrained_model_link_or_path,
            filename=filename,
            subfolder=subfolder,
            revision=revision,
            torch_dtype=torch_dtype,
        )

    @apply_lora_scale("attention_kwargs")
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        position_ids: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        hidden_states_buffer: dict | None = None,
        timestep_sign: torch.Tensor | None = None,
        r_timestep: torch.Tensor | None = None,
        skip_layers: list[int] | None = None,
        return_dict: bool = True,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor]:
        r"""
        Predict the flow-matching velocity for the image tokens.

        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, image_seq_len, in_channels)`):
                Packed (patchified) noisy image latents.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, text_seq_len, num_text_layers, text_hidden_dim)`):
                Stack of tapped text-encoder hidden states per token.
            timestep (`torch.Tensor` of shape `(batch_size,)`):
                Flow-matching time in `[0, 1]` (1 is pure noise, 0 is clean data).
            position_ids (`torch.Tensor` of shape `(text_seq_len + image_seq_len, 3)`):
                `(t, h, w)` rotary coordinates for the combined sequence. Text rows are all-zero; image rows hold the
                latent-grid coordinates.
            encoder_attention_mask (`torch.Tensor` of shape `(batch_size, text_seq_len)`, *optional*):
                Boolean mask marking valid text tokens. Pass `None` when every text token is valid.
            attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that, when it contains a `scale` entry, sets the LoRA scale applied to this
                transformer's adapters for the duration of the forward pass.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`~models.modeling_outputs.Transformer2DModelOutput`] instead of a plain tuple.

        Returns:
            [`~models.modeling_outputs.Transformer2DModelOutput`] or a `tuple` whose first element is the velocity
            tensor of shape `(batch_size, image_seq_len, in_channels)`.
        """
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(f"`position_ids` must have shape (sequence_length, 3), got {tuple(position_ids.shape)}.")

        batch_size, image_seq_len, _ = hidden_states.shape
        text_seq_len = encoder_hidden_states.shape[1]

        temb = self.time_embed(timestep, dtype=hidden_states.dtype, timestep_sign=timestep_sign, r_timestep=r_timestep)
        temb_mod = self.time_mod_proj(F.gelu(temb, approximate="tanh"))

        text_attention_mask = None
        attention_mask = None
        if encoder_attention_mask is not None:
            encoder_attention_mask = encoder_attention_mask.bool()
            # Key-padding masks of shape (B, 1, 1, L): padded text tokens are excluded as attention keys everywhere;
            # their own (garbage) lanes are never read back and are dropped at the output slice.
            text_attention_mask = encoder_attention_mask[:, None, None, :]
            image_mask = encoder_attention_mask.new_ones((batch_size, image_seq_len))
            attention_mask = torch.cat([encoder_attention_mask, image_mask], dim=1)[:, None, None, :]

        encoder_hidden_states = self.text_fusion(encoder_hidden_states, attention_mask=text_attention_mask)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        hidden_states = self.img_in(hidden_states)
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        image_rotary_emb = self.rotary_emb(position_ids)

        routes = self._tread_routes or []
        router = self._tread_router
        use_routing = self.training and len(routes) > 0 and torch.is_grad_enabled()
        if use_routing and router is None:
            raise ValueError("TREAD routing requested but no router has been configured. Call set_router before training.")
        if routes:
            total_layers = len(self.transformer_blocks)

            def _to_pos(idx):
                return idx if idx >= 0 else total_layers + idx

            routes = [
                {
                    **route,
                    "start_layer_idx": _to_pos(route["start_layer_idx"]),
                    "end_layer_idx": _to_pos(route["end_layer_idx"]),
                }
                for route in routes
            ]

        route_ptr = 0
        routing_now = False
        tread_mask_info = None
        saved_tokens = None
        saved_attention_mask = None
        saved_rotary_cos = None
        saved_rotary_sin = None

        skip_set = set(skip_layers) if skip_layers is not None else set()
        combined_blocks = list(self.transformer_blocks)
        musubi_manager = self._musubi_block_swap
        musubi_offload_active = False
        if musubi_manager is not None:
            musubi_offload_active = musubi_manager.activate(combined_blocks, hidden_states.device, torch.is_grad_enabled())

        use_segmented_checkpointing = (
            torch.is_grad_enabled()
            and self.gradient_checkpointing
            and self.gradient_checkpointing_interval is not None
            and self.gradient_checkpointing_interval > 1
            and not use_routing
            and not skip_set
            and hidden_states_buffer is None
            and not musubi_offload_active
        )
        segmented_checkpoint_fn = None
        if use_segmented_checkpointing:
            if self.gradient_checkpointing_backend.startswith("unsloth"):
                from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                segmented_checkpoint_fn = offloaded_checkpoint
            else:
                segmented_checkpoint_fn = simpletuner_checkpoint

            def run_segmented_block(_idx, block, hidden_states):
                return block(
                    hidden_states,
                    temb_mod,
                    image_rotary_emb,
                    attention_mask,
                    offload_attention=self.gradient_checkpointing_offload_attention,
                )

            (hidden_states,) = checkpoint_sequential_state(
                self.transformer_blocks,
                self.gradient_checkpointing_interval,
                (hidden_states,),
                run_segmented_block,
                segmented_checkpoint_fn,
                {"use_reentrant": False},
                segment_stride=self.gradient_checkpointing_segment_stride,
            )
            hidden_states = hidden_states[:, text_seq_len:]
            output = self.final_layer(hidden_states, temb)

            if not return_dict:
                return (output,)
            return Transformer2DModelOutput(sample=output)

        for idx, block in enumerate(self.transformer_blocks):
            checkpoint_this_block = (
                idx not in skip_set
                and torch.is_grad_enabled()
                and self.gradient_checkpointing
                and not self.gradient_checkpointing_backend.endswith("-ffn")
            )
            if musubi_offload_active and musubi_manager.is_managed_block(idx):
                musubi_manager.stream_in(block, hidden_states.device, checkpointed=checkpoint_this_block)

            if use_routing and route_ptr < len(routes) and idx == routes[route_ptr]["start_layer_idx"]:
                mask_ratio = routes[route_ptr]["selection_ratio"]
                force_keep = torch.zeros(
                    (batch_size, hidden_states.shape[1]),
                    dtype=torch.bool,
                    device=hidden_states.device,
                )
                force_keep[:, :text_seq_len] = True
                tread_mask_info = router.get_mask(hidden_states, mask_ratio=mask_ratio, force_keep=force_keep)
                saved_tokens = hidden_states.clone()
                saved_attention_mask = attention_mask
                saved_rotary_cos, saved_rotary_sin = image_rotary_emb
                hidden_states = router.start_route(hidden_states, tread_mask_info)
                image_rotary_emb = (
                    router.start_route(saved_rotary_cos.unsqueeze(0).expand(batch_size, -1, -1), tread_mask_info)[0],
                    router.start_route(saved_rotary_sin.unsqueeze(0).expand(batch_size, -1, -1), tread_mask_info)[0],
                )
                attention_mask = None
                routing_now = True

            if torch.is_grad_enabled() and self.gradient_checkpointing:
                if idx in skip_set:
                    block_output = hidden_states
                else:
                    if self.gradient_checkpointing_backend.endswith("-ffn"):
                        block_output = block(
                            hidden_states,
                            temb_mod,
                            image_rotary_emb,
                            attention_mask,
                            checkpoint_ffn=True,
                            checkpoint_fn=self._gradient_checkpointing_func,
                            offload_attention=self.gradient_checkpointing_offload_attention,
                        )
                    else:

                        def run_checkpointed_block(
                            checkpoint_hidden_states,
                            checkpoint_temb,
                            checkpoint_rope,
                            checkpoint_mask,
                            checkpoint_block=block,
                        ):
                            return checkpoint_block(
                                checkpoint_hidden_states,
                                checkpoint_temb,
                                checkpoint_rope,
                                checkpoint_mask,
                                offload_attention=self.gradient_checkpointing_offload_attention,
                            )

                        block_output = self._gradient_checkpointing_func(
                            run_checkpointed_block, hidden_states, temb_mod, image_rotary_emb, attention_mask
                        )
            else:
                block_output = (
                    hidden_states
                    if idx in skip_set
                    else block(
                        hidden_states,
                        temb_mod,
                        image_rotary_emb,
                        attention_mask,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                    )
                )
            hidden_states = block_output

            if routing_now and route_ptr < len(routes) and idx == routes[route_ptr]["end_layer_idx"]:
                hidden_states = router.end_route(hidden_states, tread_mask_info, original_x=saved_tokens)
                image_rotary_emb = (saved_rotary_cos, saved_rotary_sin)
                attention_mask = saved_attention_mask
                routing_now = False
                route_ptr += 1

            _store_hidden_state(hidden_states_buffer, f"layer_{idx}", hidden_states, image_tokens_start=text_seq_len)

            if musubi_offload_active and musubi_manager.is_managed_block(idx):
                musubi_manager.stream_out(block)

        hidden_states = hidden_states[:, text_seq_len:]
        output = self.final_layer(hidden_states, temb)

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)
