# Copyright 2025 Alibaba Z-Image Team and The HuggingFace Team. All rights reserved.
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

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.loaders import peft as diffusers_peft
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.attention_processor import Attention
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import RMSNorm
from diffusers.utils.torch_utils import maybe_allow_in_graph
from torch.nn.utils.rnn import pad_sequence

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
from simpletuner.helpers.training.context_parallel_tensors import (
    context_parallel_config,
    prepare_cp_attention_mask,
    shard_cp_tensor,
    unshard_cp_tensor,
)
from simpletuner.helpers.training.gradient_checkpointing_interval import checkpoint_sequential_state
from simpletuner.helpers.training.offloaded_gradient_checkpointer import activation_offload_context
from simpletuner.helpers.training.qk_clip_logging import publish_attention_max_logits
from simpletuner.helpers.training.tread import TREADRouter

ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32

logger = logging.getLogger(__name__)


def _store_hidden_state(buffer, key: str, hidden_states: torch.Tensor, image_tokens_start: int | None = None):
    if buffer is None:
        return
    if image_tokens_start is not None and hidden_states.dim() >= 3:
        buffer[key] = hidden_states[:, image_tokens_start:, ...]
    else:
        buffer[key] = hidden_states


def _zimage_prepare_attention_mask(
    attention_mask: torch.Tensor | None,
    sequence_length: int,
    parallel_config,
) -> torch.Tensor | None:
    return prepare_cp_attention_mask(
        attention_mask,
        sequence_length,
        parallel_config,
        model_name="Z-Image",
        crop="right",
    )


# Clamp NaN/Inf that can appear when running in float16. Ported from ComfyUI commit daaceac769a1355ab975758ede064317ea7514b4.
def clamp_fp16(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.float16:
        return torch.nan_to_num(x, nan=0.0, posinf=65504, neginf=-65504)
    return x


# Ensure diffusers knows how to scale adapters for this transformer type.
if "ZImageTransformer2DModel" not in diffusers_peft._SET_ADAPTER_SCALE_FN_MAPPING:
    diffusers_peft._SET_ADAPTER_SCALE_FN_MAPPING["ZImageTransformer2DModel"] = lambda model_cls, weights: weights


class TimestepEmbedder(nn.Module):
    def __init__(self, out_size, mid_size=None, frequency_embedding_size=256, enable_time_sign_embed: bool = False):
        super().__init__()
        if mid_size is None:
            mid_size = out_size
        self.time_sign_embed: Optional[nn.Embedding] = None
        if enable_time_sign_embed:
            self.time_sign_embed = nn.Embedding(2, out_size)
            nn.init.zeros_(self.time_sign_embed.weight)
        self.mlp = nn.Sequential(
            nn.Linear(
                frequency_embedding_size,
                mid_size,
                bias=True,
            ),
            nn.SiLU(),
            nn.Linear(
                mid_size,
                out_size,
                bias=True,
            ),
        )
        self.delta_mlp: Optional[nn.Module] = None
        self.flowmap_deltatime_type: Optional[str] = None
        self.register_buffer("flowmap_delta_emb_gate", torch.tensor([0.25], dtype=torch.float32), persistent=False)

        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        with torch.amp.autocast("cuda", enabled=False):
            half = dim // 2
            freqs = torch.exp(
                -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
            )
            args = t[:, None].float() * freqs[None]
            embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            if dim % 2:
                embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            return embedding

    def enable_flowmap_time_conditioning(self, gate_value: float = 0.25, deltatime_type: str = "r") -> None:
        self.flowmap_deltatime_type = validate_flowmap_deltatime_type(deltatime_type, model_name="Z-Image")
        if self.delta_mlp is None:
            self.delta_mlp = clone_flowmap_embedder(self.mlp)
        set_flowmap_gate(self, gate_value)

    def forward(
        self,
        t,
        timestep_sign: Optional[torch.Tensor] = None,
        r_timestep: Optional[torch.Tensor] = None,
    ):
        if t.ndim == 2:
            t_freq = self.timestep_embedding(t.reshape(-1), self.frequency_embedding_size)
        else:
            t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        weight_dtype = self.mlp[0].weight.dtype
        if weight_dtype.is_floating_point:
            t_freq = t_freq.to(weight_dtype)
        t_emb = self.mlp(t_freq)
        if t.ndim == 2:
            t_emb = t_emb.view(t.shape[0], t.shape[1], -1)
        if r_timestep is not None:
            if self.delta_mlp is None or self.flowmap_deltatime_type is None:
                raise ValueError(
                    "Z-Image FlowMap conditioning requires `enable_flowmap_time_conditioning()` before training."
                )
            delta_timestep = prepare_flowmap_delta_timestep(
                t,
                r_timestep,
                self.flowmap_deltatime_type,
                model_name="Z-Image",
            )
            if delta_timestep.ndim == 2:
                delta_freq = self.timestep_embedding(delta_timestep.reshape(-1), self.frequency_embedding_size)
            else:
                delta_freq = self.timestep_embedding(delta_timestep, self.frequency_embedding_size)
            if weight_dtype.is_floating_point:
                delta_freq = delta_freq.to(weight_dtype)
            delta_emb = self.delta_mlp(delta_freq)
            if delta_timestep.ndim == 2:
                delta_emb = delta_emb.view(delta_timestep.shape[0], delta_timestep.shape[1], -1)
            t_emb = blend_flowmap_embeddings(t_emb, delta_emb, self.flowmap_delta_emb_gate)
        if timestep_sign is not None:
            if self.time_sign_embed is None:
                raise ValueError(
                    "timestep_sign was provided but the model was loaded without `enable_time_sign_embed=True`. "
                    "Enable TwinFlow (or load a TwinFlow-compatible checkpoint) to use signed-timestep conditioning."
                )
            sign_tensor = timestep_sign.to(device=t_emb.device)
            if t_emb.ndim == 3:
                if sign_tensor.ndim == 0:
                    sign_tensor = sign_tensor.expand(t_emb.shape[0], t_emb.shape[1])
                elif sign_tensor.ndim == 1:
                    if sign_tensor.shape[0] == 1:
                        sign_tensor = sign_tensor.expand(t_emb.shape[0])
                    elif sign_tensor.shape[0] != t_emb.shape[0]:
                        raise ValueError(
                            f"Z-Image tokenwise timestep_sign expected 1 or {t_emb.shape[0]} batch values, got {sign_tensor.shape[0]}."
                        )
                    sign_tensor = sign_tensor[:, None].expand(-1, t_emb.shape[1])
                elif sign_tensor.ndim == 2:
                    if sign_tensor.shape != t_emb.shape[:2]:
                        raise ValueError(
                            f"Z-Image tokenwise timestep_sign expected shape {tuple(t_emb.shape[:2])}, got {tuple(sign_tensor.shape)}."
                        )
                else:
                    raise ValueError(
                        f"Z-Image timestep_sign expected scalar, 1D batch tensor, or 2D tokenwise tensor, got shape {tuple(sign_tensor.shape)}."
                    )
                sign_idx = (sign_tensor.reshape(-1) < 0).long().to(device=t_emb.device)
                sign_emb = self.time_sign_embed(sign_idx).to(dtype=t_emb.dtype, device=t_emb.device)
                t_emb = t_emb + sign_emb.view(t_emb.shape[0], t_emb.shape[1], -1)
            else:
                sign_idx = (sign_tensor.view(-1) < 0).long().to(device=t_emb.device)
                t_emb = t_emb + self.time_sign_embed(sign_idx).to(dtype=t_emb.dtype, device=t_emb.device)
        return t_emb


class ZSingleStreamAttnProcessor:
    """
    Processor for Z-Image single stream attention that adapts the existing Attention class to match the behavior of the
    original Z-ImageAttention module.
    """

    _attention_backend = None
    _parallel_config = None

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "ZSingleStreamAttnProcessor requires PyTorch 2.0. To use it, please upgrade PyTorch to version 2.0 or higher."
            )

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        # Apply Norms
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # Apply RoPE
        def apply_rotary_emb(x_in: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", enabled=False):
                x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
                freqs_cis = freqs_cis.unsqueeze(2)
                x_out = torch.view_as_real(x * freqs_cis).flatten(3)
                return x_out.type_as(x_in)  # todo

        # Cast to correct dtype
        dtype = query.dtype
        query, key = query.to(dtype), key.to(dtype)

        parallel_config = self._parallel_config if getattr(attn, "_zimage_allow_context_parallel", False) else None
        attention_mask = _zimage_prepare_attention_mask(attention_mask, hidden_states.shape[1], parallel_config)

        hidden_states = None
        if freqs_cis is not None and parallel_config is None:
            hidden_states = maybe_metal_flash_rope_attention(
                query,
                key,
                value,
                freqs_cis,
                attn_mask=attention_mask,
                is_causal=False,
                backend=self._attention_backend,
                layout="bshd",
            )

        if hidden_states is None:
            if freqs_cis is not None:
                query = apply_rotary_emb(query, freqs_cis)
                key = apply_rotary_emb(key, freqs_cis)

            # Compute joint attention
            publish_attention_max_logits(
                query,
                key,
                attention_mask,
                getattr(attn, "to_q", None) and attn.to_q.weight,
                getattr(attn, "to_k", None) and attn.to_k.weight,
            )
            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=parallel_config,
            )

        # Reshape back
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(dtype)

        output = attn.to_out[0](hidden_states)
        if len(attn.to_out) > 1:  # dropout
            output = attn.to_out[1](output)

        return output


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def _forward_silu_gating(self, x1, x3):
        return clamp_fp16(F.silu(x1) * x3)

    def forward(self, x):
        return self.w2(self._forward_silu_gating(self.w1(x), self.w3(x)))


@maybe_allow_in_graph
class ZImageTransformerBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        norm_eps: float,
        qk_norm: bool,
        modulation=True,
    ):
        super().__init__()
        self.dim = dim
        self.head_dim = dim // n_heads

        # Refactored to use diffusers Attention with custom processor
        # Original Z-Image params: dim, n_heads, n_kv_heads, qk_norm
        self.attention = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            dim_head=dim // n_heads,
            heads=n_heads,
            qk_norm="rms_norm" if qk_norm else None,
            eps=1e-5,
            bias=False,
            out_bias=False,
            processor=ZSingleStreamAttnProcessor(),
        )

        self.feed_forward = FeedForward(dim=dim, hidden_dim=int(dim / 3 * 8))
        self.layer_id = layer_id

        self.attention_norm1 = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm1 = RMSNorm(dim, eps=norm_eps)

        self.attention_norm2 = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm2 = RMSNorm(dim, eps=norm_eps)

        self.modulation = modulation
        if modulation:
            self.adaLN_modulation = nn.Sequential(
                nn.Linear(min(dim, ADALN_EMBED_DIM), 4 * dim, bias=True),
            )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        freqs_cis: torch.Tensor,
        adaln_input: Optional[torch.Tensor] = None,
        checkpoint_ffn: bool = False,
        checkpoint_fn: Any | None = None,
        offload_attention: bool = False,
    ):
        if self.modulation:
            assert adaln_input is not None
            modulation = self.adaLN_modulation(adaln_input)
            if modulation.ndim == 3:
                scale_msa, gate_msa, scale_mlp, gate_mlp = modulation.chunk(4, dim=2)
                gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
                scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
            else:
                scale_msa, gate_msa, scale_mlp, gate_mlp = modulation.unsqueeze(1).chunk(4, dim=2)
                gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
                scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

            # Attention block
            with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
                attn_out = clamp_fp16(
                    self.attention(
                        self.attention_norm1(x) * scale_msa,
                        attention_mask=attn_mask,
                        freqs_cis=freqs_cis,
                    )
                )
            x = x + gate_msa * self.attention_norm2(attn_out)

            # FFN block
            if checkpoint_ffn:
                if checkpoint_fn is None:
                    raise ValueError("checkpoint_fn is required when checkpoint_ffn=True")
                ffn_out = checkpoint_fn(self._ffn_forward_modulated, x, scale_mlp, use_reentrant=False)
            else:
                ffn_out = self._ffn_forward_modulated(x, scale_mlp)
            x = x + gate_mlp * ffn_out
        else:
            # Attention block
            with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
                attn_out = clamp_fp16(
                    self.attention(
                        self.attention_norm1(x),
                        attention_mask=attn_mask,
                        freqs_cis=freqs_cis,
                    )
                )
            x = x + self.attention_norm2(attn_out)

            # FFN block
            if checkpoint_ffn:
                if checkpoint_fn is None:
                    raise ValueError("checkpoint_fn is required when checkpoint_ffn=True")
                ffn_out = checkpoint_fn(self._ffn_forward_unmodulated, x, use_reentrant=False)
            else:
                ffn_out = self._ffn_forward_unmodulated(x)
            x = x + ffn_out

        return x

    def _ffn_forward_modulated(self, x: torch.Tensor, scale_mlp: torch.Tensor) -> torch.Tensor:
        return self.ffn_norm2(clamp_fp16(self.feed_forward(self.ffn_norm1(x) * scale_mlp)))

    def _ffn_forward_unmodulated(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn_norm2(clamp_fp16(self.feed_forward(self.ffn_norm1(x))))


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(min(hidden_size, ADALN_EMBED_DIM), hidden_size, bias=True),
        )

    def forward(self, x, c):
        scale = 1.0 + self.adaLN_modulation(c)
        if scale.ndim == 3:
            x = self.norm_final(x) * scale
        else:
            x = self.norm_final(x) * scale.unsqueeze(1)
        x = self.linear(x)
        return x


class RopeEmbedder:
    def __init__(
        self,
        theta: float = 256.0,
        axes_dims: List[int] = (16, 56, 56),
        axes_lens: List[int] = (64, 128, 128),
    ):
        self.theta = theta
        self.axes_dims = axes_dims
        self.axes_lens = axes_lens
        assert len(axes_dims) == len(axes_lens), "axes_dims and axes_lens must have the same length"
        self.freqs_cis = None

    @staticmethod
    def precompute_freqs_cis(dim: List[int], end: List[int], theta: float = 256.0):
        with torch.device("cpu"):
            freqs_cis = []
            for i, (d, e) in enumerate(zip(dim, end)):
                freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64, device="cpu") / d))
                timestep = torch.arange(e, device=freqs.device, dtype=torch.float64)
                freqs = torch.outer(timestep, freqs).float()
                freqs_cis_i = torch.polar(torch.ones_like(freqs), freqs).to(torch.complex64)  # complex64
                freqs_cis.append(freqs_cis_i)

            return freqs_cis

    def __call__(self, ids: torch.Tensor):
        assert ids.ndim == 2
        assert ids.shape[-1] == len(self.axes_dims)
        device = ids.device

        if self.freqs_cis is None:
            self.freqs_cis = self.precompute_freqs_cis(self.axes_dims, self.axes_lens, theta=self.theta)
            self.freqs_cis = [freqs_cis.to(device) for freqs_cis in self.freqs_cis]
        else:
            # Ensure freqs_cis are on the same device as ids
            if self.freqs_cis[0].device != device:
                self.freqs_cis = [freqs_cis.to(device) for freqs_cis in self.freqs_cis]

        result = []
        for i in range(len(self.axes_dims)):
            index = ids[:, i]
            result.append(self.freqs_cis[i][index])
        return torch.cat(result, dim=-1)


class ZImageTransformer2DModel(ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin):
    ANYFLOW2_OUTPUT_PROJECTIONS = ("all_final_layer.*.linear",)

    _supports_gradient_checkpointing = True
    _supports_ffn_gradient_checkpointing = True
    _supports_attention_activation_offload = True
    _no_split_modules = ["ZImageTransformerBlock"]
    _repeated_blocks = ["ZImageTransformerBlock"]
    _skip_layerwise_casting_patterns = ["t_embedder", "cap_embedder"]  # precision sensitive layers
    _cp_plan = {}
    _tread_router: Optional[TREADRouter] = None
    _tread_routes: Optional[List[Dict[str, Any]]] = None

    @register_to_config
    def __init__(
        self,
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels=16,
        dim=3840,
        n_layers=30,
        n_refiner_layers=2,
        n_heads=30,
        n_kv_heads=30,
        norm_eps=1e-5,
        qk_norm=True,
        cap_feat_dim=2560,
        rope_theta=256.0,
        t_scale=1000.0,
        axes_dims=[32, 48, 48],
        axes_lens=[1024, 512, 512],
        enable_time_sign_embed: bool = False,
        musubi_blocks_to_swap: int = 0,
        musubi_block_swap_device: str = "cpu",
        gate_value: Optional[float] = None,
        deltatime_type: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.all_patch_size = all_patch_size
        self.all_f_patch_size = all_f_patch_size
        self.dim = dim
        self.n_heads = n_heads

        self.rope_theta = rope_theta
        self.t_scale = t_scale
        self.gradient_checkpointing = False
        self.gradient_checkpointing_backend = "torch"
        self.gradient_checkpointing_offload_attention = False
        self.gradient_checkpointing_interval = None
        self.gradient_checkpointing_segment_stride = None

        assert len(all_patch_size) == len(all_f_patch_size)

        all_x_embedder = {}
        all_final_layer = {}
        for patch_idx, (patch_size, f_patch_size) in enumerate(zip(all_patch_size, all_f_patch_size)):
            x_embedder = nn.Linear(f_patch_size * patch_size * patch_size * in_channels, dim, bias=True)
            all_x_embedder[f"{patch_size}-{f_patch_size}"] = x_embedder

            final_layer = FinalLayer(dim, patch_size * patch_size * f_patch_size * self.out_channels)
            all_final_layer[f"{patch_size}-{f_patch_size}"] = final_layer

        self.all_x_embedder = nn.ModuleDict(all_x_embedder)
        self.all_final_layer = nn.ModuleDict(all_final_layer)
        self.noise_refiner = nn.ModuleList(
            [
                ZImageTransformerBlock(
                    1000 + layer_id,
                    dim,
                    n_heads,
                    n_kv_heads,
                    norm_eps,
                    qk_norm,
                    modulation=True,
                )
                for layer_id in range(n_refiner_layers)
            ]
        )
        self.context_refiner = nn.ModuleList(
            [
                ZImageTransformerBlock(
                    layer_id,
                    dim,
                    n_heads,
                    n_kv_heads,
                    norm_eps,
                    qk_norm,
                    modulation=False,
                )
                for layer_id in range(n_refiner_layers)
            ]
        )
        self.t_embedder = TimestepEmbedder(
            min(dim, ADALN_EMBED_DIM),
            mid_size=1024,
            enable_time_sign_embed=enable_time_sign_embed,
        )
        if deltatime_type is not None:
            self.enable_flowmap_time_conditioning(
                gate_value=0.25 if gate_value is None else float(gate_value),
                deltatime_type=deltatime_type,
            )
        self.cap_embedder = nn.Sequential(
            RMSNorm(cap_feat_dim, eps=norm_eps),
            nn.Linear(cap_feat_dim, dim, bias=True),
        )

        self.x_pad_token = nn.Parameter(torch.empty((1, dim)))
        self.cap_pad_token = nn.Parameter(torch.empty((1, dim)))

        self.layers = nn.ModuleList(
            [ZImageTransformerBlock(layer_id, dim, n_heads, n_kv_heads, norm_eps, qk_norm) for layer_id in range(n_layers)]
        )
        for block in self.layers:
            block.attention._zimage_allow_context_parallel = True
        head_dim = dim // n_heads
        assert head_dim == sum(axes_dims)
        self.axes_dims = axes_dims
        self.axes_lens = axes_lens

        self.rope_embedder = RopeEmbedder(theta=rope_theta, axes_dims=axes_dims, axes_lens=axes_lens)

        self._musubi_block_swap = MusubiBlockSwapManager.build(
            depth=n_layers,
            blocks_to_swap=musubi_blocks_to_swap,
            swap_device=musubi_block_swap_device,
            logger=logger,
        )

    def set_gradient_checkpointing_backend(self, backend: str):
        self.gradient_checkpointing_backend = backend

    def set_gradient_checkpointing_offload_attention(self, enabled: bool):
        self.gradient_checkpointing_offload_attention = bool(enabled)

    def set_gradient_checkpointing_interval(self, interval: int):
        self.gradient_checkpointing_interval = interval

    def set_gradient_checkpointing_segment_stride(self, segment_stride: int | None):
        self.gradient_checkpointing_segment_stride = segment_stride

    def set_router(self, router: TREADRouter, routes: List[Dict[str, Any]]):
        self._tread_router = router
        self._tread_routes = routes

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
    ) -> "ZImageTransformer2DModel":
        del args, kwargs
        from simpletuner.helpers.models.z_image.quantized_loading import load_zimage_comfy_convrot_checkpoint

        return load_zimage_comfy_convrot_checkpoint(
            cls,
            pretrained_model_link_or_path,
            filename=filename,
            subfolder=subfolder,
            revision=revision,
            torch_dtype=torch_dtype,
        )

    def enable_flowmap_time_conditioning(self, gate_value: float = 0.25, deltatime_type: str = "r") -> None:
        self.t_embedder.enable_flowmap_time_conditioning(gate_value=gate_value, deltatime_type=deltatime_type)
        register_flowmap_config(self, gate_value, deltatime_type)

    def unpatchify(self, x: List[torch.Tensor], size: List[Tuple], patch_size, f_patch_size) -> List[torch.Tensor]:
        pH = pW = patch_size
        pF = f_patch_size
        bsz = len(x)
        assert len(size) == bsz
        for i in range(bsz):
            F, H, W = size[i]
            ori_len = (F // pF) * (H // pH) * (W // pW)
            # "f h w pf ph pw c -> c (f pf) (h ph) (w pw)"
            x[i] = (
                x[i][:ori_len]
                .view(F // pF, H // pH, W // pW, pF, pH, pW, self.out_channels)
                .permute(6, 0, 3, 1, 4, 2, 5)
                .reshape(self.out_channels, F, H, W)
            )
        return x

    @staticmethod
    def create_coordinate_grid(size, start=None, device=None):
        if start is None:
            start = (0 for _ in size)

        axes = [torch.arange(x0, x0 + span, dtype=torch.int32, device=device) for x0, span in zip(start, size)]
        grids = torch.meshgrid(axes, indexing="ij")
        return torch.stack(grids, dim=-1)

    def patchify_and_embed(
        self,
        all_image: List[torch.Tensor],
        all_cap_feats: List[torch.Tensor],
        patch_size: int,
        f_patch_size: int,
    ):
        pH = pW = patch_size
        pF = f_patch_size
        device = all_image[0].device

        all_image_out = []
        all_image_size = []
        all_image_pos_ids = []
        all_image_pad_mask = []
        all_cap_pos_ids = []
        all_cap_pad_mask = []
        all_cap_feats_out = []

        for i, (image, cap_feat) in enumerate(zip(all_image, all_cap_feats)):
            ### Process Caption
            cap_ori_len = len(cap_feat)
            cap_padding_len = (-cap_ori_len) % SEQ_MULTI_OF
            # padded position ids
            cap_padded_pos_ids = self.create_coordinate_grid(
                size=(cap_ori_len + cap_padding_len, 1, 1),
                start=(1, 0, 0),
                device=device,
            ).flatten(0, 2)
            all_cap_pos_ids.append(cap_padded_pos_ids)
            # pad mask
            all_cap_pad_mask.append(
                torch.cat(
                    [
                        torch.zeros((cap_ori_len,), dtype=torch.bool, device=device),
                        torch.ones((cap_padding_len,), dtype=torch.bool, device=device),
                    ],
                    dim=0,
                )
            )
            # padded feature
            cap_padded_feat = torch.cat(
                [cap_feat, cap_feat[-1:].repeat(cap_padding_len, 1)],
                dim=0,
            )
            all_cap_feats_out.append(cap_padded_feat)

            ### Process Image
            C, F, H, W = image.size()
            all_image_size.append((F, H, W))
            F_tokens, H_tokens, W_tokens = F // pF, H // pH, W // pW

            image = image.view(C, F_tokens, pF, H_tokens, pH, W_tokens, pW)
            # "c f pf h ph w pw -> (f h w) (pf ph pw c)"
            image = image.permute(1, 3, 5, 2, 4, 6, 0).reshape(F_tokens * H_tokens * W_tokens, pF * pH * pW * C)

            image_ori_len = len(image)
            image_padding_len = (-image_ori_len) % SEQ_MULTI_OF

            image_ori_pos_ids = self.create_coordinate_grid(
                size=(F_tokens, H_tokens, W_tokens),
                start=(cap_ori_len + cap_padding_len + 1, 0, 0),
                device=device,
            ).flatten(0, 2)
            image_padding_pos_ids = (
                self.create_coordinate_grid(
                    size=(1, 1, 1),
                    start=(0, 0, 0),
                    device=device,
                )
                .flatten(0, 2)
                .repeat(image_padding_len, 1)
            )
            image_padded_pos_ids = torch.cat([image_ori_pos_ids, image_padding_pos_ids], dim=0)
            all_image_pos_ids.append(image_padded_pos_ids)
            # pad mask
            all_image_pad_mask.append(
                torch.cat(
                    [
                        torch.zeros((image_ori_len,), dtype=torch.bool, device=device),
                        torch.ones((image_padding_len,), dtype=torch.bool, device=device),
                    ],
                    dim=0,
                )
            )
            # padded feature
            image_padded_feat = torch.cat([image, image[-1:].repeat(image_padding_len, 1)], dim=0)
            all_image_out.append(image_padded_feat)

        return (
            all_image_out,
            all_cap_feats_out,
            all_image_size,
            all_image_pos_ids,
            all_cap_pos_ids,
            all_image_pad_mask,
            all_cap_pad_mask,
        )

    def forward(
        self,
        x: List[torch.Tensor],
        t,
        cap_feats: List[torch.Tensor],
        timestep_sign: Optional[torch.Tensor] = None,
        r_timestep: Optional[torch.Tensor] = None,
        patch_size=2,
        f_patch_size=1,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        skip_layers: Optional[List[int]] = None,
        force_keep_mask: Optional[torch.Tensor] = None,
        hidden_states_buffer: Optional[dict] = None,
    ):
        assert patch_size in self.all_patch_size
        assert f_patch_size in self.all_f_patch_size

        bsz = len(x)
        device = x[0].device
        t = t * self.t_scale
        if r_timestep is not None:
            r_timestep = r_timestep.to(device=t.device, dtype=t.dtype) * self.t_scale

        (
            x,
            cap_feats,
            x_size,
            x_pos_ids,
            cap_pos_ids,
            x_inner_pad_mask,
            cap_inner_pad_mask,
        ) = self.patchify_and_embed(x, cap_feats, patch_size, f_patch_size)

        # x embed & refine
        x_item_seqlens = [len(_) for _ in x]
        assert all(_ % SEQ_MULTI_OF == 0 for _ in x_item_seqlens)
        x_max_item_seqlen = max(x_item_seqlens)
        x_image_seqlens = [(F // f_patch_size) * (H // patch_size) * (W // patch_size) for (F, H, W) in x_size]

        if t.ndim == 2:
            expected_lengths = set(x_image_seqlens)
            if len(expected_lengths) != 1:
                raise ValueError("Z-Image tokenwise timesteps require a uniform image token length across the batch.")
            expected_length = expected_lengths.pop()
            if t.shape != (bsz, expected_length):
                raise ValueError(
                    f"Z-Image tokenwise timesteps expected shape ({bsz}, {expected_length}), got {tuple(t.shape)}."
                )
            adaln_input = self.t_embedder(t, timestep_sign=timestep_sign, r_timestep=r_timestep)
            padded_adaln = []
            for batch_idx, padded_len in enumerate(x_item_seqlens):
                pad_len = padded_len - x_image_seqlens[batch_idx]
                if pad_len > 0:
                    pad_tokens = adaln_input.new_zeros((pad_len, adaln_input.shape[-1]))
                    padded_adaln.append(torch.cat([adaln_input[batch_idx], pad_tokens], dim=0))
                else:
                    padded_adaln.append(adaln_input[batch_idx])
            adaln_input = torch.stack(padded_adaln, dim=0)
        else:
            adaln_input = self.t_embedder(t, timestep_sign=timestep_sign, r_timestep=r_timestep)

        x = torch.cat(x, dim=0)
        x = self.all_x_embedder[f"{patch_size}-{f_patch_size}"](x)

        # Match t_embedder output dtype to x for layerwise casting compatibility
        adaln_input = adaln_input.type_as(x)
        x[torch.cat(x_inner_pad_mask)] = self.x_pad_token
        x = list(x.split(x_item_seqlens, dim=0))
        x_freqs_cis = list(self.rope_embedder(torch.cat(x_pos_ids, dim=0)).split(x_item_seqlens, dim=0))

        x = pad_sequence(x, batch_first=True, padding_value=0.0)
        x_freqs_cis = pad_sequence(x_freqs_cis, batch_first=True, padding_value=0.0)
        x_attn_mask = torch.zeros((bsz, x_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(x_item_seqlens):
            x_attn_mask[i, :seq_len] = 1

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            if self.gradient_checkpointing_backend.startswith("unsloth"):
                from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                checkpoint_fn = offloaded_checkpoint
            else:
                checkpoint_fn = torch.utils.checkpoint.checkpoint

            for layer in self.noise_refiner:
                if self.gradient_checkpointing_backend.endswith("-ffn"):
                    x = layer(
                        x,
                        x_attn_mask,
                        x_freqs_cis,
                        adaln_input,
                        checkpoint_ffn=True,
                        checkpoint_fn=checkpoint_fn,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                    )
                else:

                    def run_noise_refiner(
                        checkpoint_x,
                        checkpoint_attn_mask,
                        checkpoint_freqs,
                        checkpoint_adaln,
                        layer_module=layer,
                    ):
                        return layer_module(
                            checkpoint_x,
                            checkpoint_attn_mask,
                            checkpoint_freqs,
                            checkpoint_adaln,
                            offload_attention=self.gradient_checkpointing_offload_attention,
                        )

                    x = checkpoint_fn(run_noise_refiner, x, x_attn_mask, x_freqs_cis, adaln_input, use_reentrant=False)
        else:
            for layer in self.noise_refiner:
                x = layer(
                    x,
                    x_attn_mask,
                    x_freqs_cis,
                    adaln_input,
                    offload_attention=self.gradient_checkpointing_offload_attention,
                )

        # cap embed & refine
        cap_item_seqlens = [len(_) for _ in cap_feats]
        assert all(_ % SEQ_MULTI_OF == 0 for _ in cap_item_seqlens)
        cap_max_item_seqlen = max(cap_item_seqlens)

        cap_feats = torch.cat(cap_feats, dim=0)
        cap_feats = self.cap_embedder(cap_feats)
        cap_feats[torch.cat(cap_inner_pad_mask)] = self.cap_pad_token
        cap_feats = list(cap_feats.split(cap_item_seqlens, dim=0))
        cap_freqs_cis = list(self.rope_embedder(torch.cat(cap_pos_ids, dim=0)).split(cap_item_seqlens, dim=0))

        cap_feats = pad_sequence(cap_feats, batch_first=True, padding_value=0.0)
        cap_freqs_cis = pad_sequence(cap_freqs_cis, batch_first=True, padding_value=0.0)
        cap_attn_mask = torch.zeros((bsz, cap_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(cap_item_seqlens):
            cap_attn_mask[i, :seq_len] = 1

        if torch.is_grad_enabled() and self.gradient_checkpointing:
            if self.gradient_checkpointing_backend.startswith("unsloth"):
                from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                checkpoint_fn = offloaded_checkpoint
            else:
                checkpoint_fn = torch.utils.checkpoint.checkpoint

            for layer in self.context_refiner:
                if self.gradient_checkpointing_backend.endswith("-ffn"):
                    cap_feats = layer(
                        cap_feats,
                        cap_attn_mask,
                        cap_freqs_cis,
                        checkpoint_ffn=True,
                        checkpoint_fn=checkpoint_fn,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                    )
                else:

                    def run_context_refiner(
                        checkpoint_cap_feats,
                        checkpoint_attn_mask,
                        checkpoint_freqs,
                        layer_module=layer,
                    ):
                        return layer_module(
                            checkpoint_cap_feats,
                            checkpoint_attn_mask,
                            checkpoint_freqs,
                            offload_attention=self.gradient_checkpointing_offload_attention,
                        )

                    cap_feats = checkpoint_fn(
                        run_context_refiner, cap_feats, cap_attn_mask, cap_freqs_cis, use_reentrant=False
                    )
        else:
            for layer in self.context_refiner:
                cap_feats = layer(
                    cap_feats,
                    cap_attn_mask,
                    cap_freqs_cis,
                    offload_attention=self.gradient_checkpointing_offload_attention,
                )

        # unified
        unified = []
        unified_freqs_cis = []
        unified_adaln_input = [] if adaln_input.ndim == 3 else None
        for i in range(bsz):
            x_len = x_item_seqlens[i]
            cap_len = cap_item_seqlens[i]
            unified.append(torch.cat([x[i][:x_len], cap_feats[i][:cap_len]]))
            unified_freqs_cis.append(torch.cat([x_freqs_cis[i][:x_len], cap_freqs_cis[i][:cap_len]]))
            if unified_adaln_input is not None:
                pooled_caption = adaln_input[i, : x_image_seqlens[i]].mean(dim=0, keepdim=True).expand(cap_len, -1)
                unified_adaln_input.append(torch.cat([adaln_input[i, :x_len], pooled_caption], dim=0))
        unified_item_seqlens = [a + b for a, b in zip(cap_item_seqlens, x_item_seqlens)]
        assert unified_item_seqlens == [len(_) for _ in unified]
        unified_max_item_seqlen = max(unified_item_seqlens)

        unified = pad_sequence(unified, batch_first=True, padding_value=0.0)
        unified_freqs_cis = pad_sequence(unified_freqs_cis, batch_first=True, padding_value=0.0)
        if unified_adaln_input is not None:
            unified_adaln_input = pad_sequence(unified_adaln_input, batch_first=True, padding_value=0.0).type_as(unified)
        unified_attn_mask = torch.zeros((bsz, unified_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(unified_item_seqlens):
            unified_attn_mask[i, :seq_len] = 1

        parallel_config = getattr(self, "_parallel_config", None)
        if context_parallel_config(parallel_config) is not None:
            unified = shard_cp_tensor(unified, parallel_config)
            unified_freqs_cis = shard_cp_tensor(unified_freqs_cis, parallel_config)
            if unified_adaln_input is not None:
                unified_adaln_input = shard_cp_tensor(unified_adaln_input, parallel_config)

        # TREAD routing (padded, similar to Flux)
        routes = self._tread_routes or []
        router = self._tread_router
        use_routing = self.training and len(routes) > 0 and torch.is_grad_enabled()
        if use_routing and router is None:
            raise ValueError("TREAD routing requested but no router has been configured. Call set_router before training.")

        if routes:
            total_layers = len(self.layers)

            def _to_pos(idx):
                return idx if idx >= 0 else total_layers + idx

            routes = [
                {
                    **r,
                    "start_layer_idx": _to_pos(r["start_layer_idx"]),
                    "end_layer_idx": _to_pos(r["end_layer_idx"]),
                }
                for r in routes
            ]

        route_ptr = 0
        routing_now = False
        tread_mask_info = None
        saved_tokens = None
        saved_freqs = None
        saved_attn = None

        def apply_layer(layer_module, h, attn_mask, freqs, layer_adaln_input):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                if self.gradient_checkpointing_backend.startswith("unsloth"):
                    from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                    checkpoint_fn = offloaded_checkpoint
                else:
                    checkpoint_fn = torch.utils.checkpoint.checkpoint

                if self.gradient_checkpointing_backend.endswith("-ffn"):
                    return layer_module(
                        h,
                        attn_mask,
                        freqs,
                        layer_adaln_input,
                        checkpoint_ffn=True,
                        checkpoint_fn=checkpoint_fn,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                    )

                def run_checkpointed_layer(checkpoint_h, checkpoint_attn_mask, checkpoint_freqs, checkpoint_adaln):
                    return layer_module(
                        checkpoint_h,
                        checkpoint_attn_mask,
                        checkpoint_freqs,
                        checkpoint_adaln,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                    )

                return checkpoint_fn(run_checkpointed_layer, h, attn_mask, freqs, layer_adaln_input, use_reentrant=False)
            return layer_module(
                h,
                attn_mask,
                freqs,
                layer_adaln_input,
                offload_attention=self.gradient_checkpointing_offload_attention,
            )

        skip_set = set(skip_layers) if skip_layers is not None else set()
        capture_idx = 0

        # Musubi block swap activation
        combined_blocks = list(self.layers)
        musubi_manager = self._musubi_block_swap
        musubi_offload_active = False
        grad_enabled = torch.is_grad_enabled()
        if musubi_manager is not None:
            musubi_offload_active = musubi_manager.activate(combined_blocks, unified.device, grad_enabled)

        use_segmented_checkpointing = (
            grad_enabled
            and self.gradient_checkpointing
            and self.gradient_checkpointing_interval is not None
            and self.gradient_checkpointing_interval > 1
            and not self.gradient_checkpointing_backend.endswith("-ffn")
            and not use_routing
            and not skip_set
            and hidden_states_buffer is None
            and not musubi_offload_active
        )
        if use_segmented_checkpointing:
            if self.gradient_checkpointing_backend.startswith("unsloth"):
                from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                segmented_checkpoint_fn = offloaded_checkpoint
            else:
                segmented_checkpoint_fn = torch.utils.checkpoint.checkpoint

            layer_adaln_input = unified_adaln_input if unified_adaln_input is not None else adaln_input

            def run_segmented_layer(_idx, layer_module, h):
                return layer_module(
                    h,
                    unified_attn_mask,
                    unified_freqs_cis,
                    layer_adaln_input,
                    offload_attention=self.gradient_checkpointing_offload_attention,
                )

            (unified,) = checkpoint_sequential_state(
                self.layers,
                self.gradient_checkpointing_interval,
                (unified,),
                run_segmented_layer,
                segmented_checkpoint_fn,
                {"use_reentrant": False},
                segment_stride=self.gradient_checkpointing_segment_stride,
            )

        for idx, layer in enumerate(self.layers):
            if use_segmented_checkpointing:
                break
            checkpoint_this_block = (
                idx not in skip_set
                and grad_enabled
                and self.gradient_checkpointing
                and not self.gradient_checkpointing_backend.endswith("-ffn")
            )
            if musubi_offload_active and musubi_manager.is_managed_block(idx):
                musubi_manager.stream_in(layer, unified.device, checkpointed=checkpoint_this_block)
            if use_routing and route_ptr < len(routes) and idx == routes[route_ptr]["start_layer_idx"]:
                mask_ratio = routes[route_ptr]["selection_ratio"]
                force_keep = torch.zeros_like(unified_attn_mask)
                for b in range(bsz):
                    cap_len = cap_item_seqlens[b]
                    force_keep[b, :cap_len] = True  # keep captions
                    force_keep[b, unified_item_seqlens[b] :] = True  # keep padding tail
                tread_mask_info = router.get_mask(unified, mask_ratio=mask_ratio, force_keep=force_keep)
                saved_tokens = unified.clone()
                saved_freqs = unified_freqs_cis.clone()
                saved_attn = unified_attn_mask.clone()
                unified = router.start_route(unified, tread_mask_info)
                unified_freqs_cis = router.start_route(unified_freqs_cis, tread_mask_info)
                unified_attn_mask = torch.ones((bsz, unified.shape[1]), dtype=torch.bool, device=unified.device)
                routing_now = True

            if idx in skip_set:
                layer_out = unified
            else:
                layer_out = apply_layer(
                    layer,
                    unified,
                    unified_attn_mask,
                    unified_freqs_cis,
                    unified_adaln_input if unified_adaln_input is not None else adaln_input,
                )
            unified = layer_out
            img_tokens = unified[:, :x_max_item_seqlen, ...]
            _store_hidden_state(hidden_states_buffer, f"layer_{capture_idx}", img_tokens, image_tokens_start=0)
            capture_idx += 1

            if routing_now and route_ptr < len(routes) and idx == routes[route_ptr]["end_layer_idx"]:
                unified = router.end_route(unified, tread_mask_info, original_x=saved_tokens)
                unified_freqs_cis = router.end_route(unified_freqs_cis, tread_mask_info, original_x=saved_freqs)
                unified_attn_mask = saved_attn
                routing_now = False
                route_ptr += 1

            if musubi_offload_active and musubi_manager.is_managed_block(idx):
                musubi_manager.stream_out(layer)

        final_adaln = unified_adaln_input if unified_adaln_input is not None else adaln_input
        unified = self.all_final_layer[f"{patch_size}-{f_patch_size}"](unified, final_adaln)
        unified = unshard_cp_tensor(unified, getattr(self, "_parallel_config", None))
        unified = list(unified.unbind(dim=0))
        x = self.unpatchify(unified, x_size, patch_size, f_patch_size)

        return x, {}
