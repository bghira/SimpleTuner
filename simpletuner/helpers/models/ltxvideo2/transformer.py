# Copyright 2025 The Lightricks team and The HuggingFace Team.
# All rights reserved.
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
from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.models._modeling_parallel import ContextParallelInput, ContextParallelOutput
from diffusers.models.attention import AttentionMixin, AttentionModuleMixin, FeedForward
from diffusers.models.attention_dispatch import (
    _HUB_KERNELS_REGISTRY,
    AttentionBackendName,
    _AttentionBackendRegistry,
    _maybe_download_kernel_for_backend,
    dispatch_attention_fn,
)
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.embeddings import PixArtAlphaCombinedTimestepSizeEmbeddings, PixArtAlphaTextProjection
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import RMSNorm
from diffusers.utils import USE_PEFT_BACKEND, BaseOutput, is_torch_version, logging, scale_lora_layers, unscale_lora_layers

from simpletuner.helpers.models.flowmap import (
    blend_flowmap_embeddings,
    clone_flowmap_embedder,
    prepare_flowmap_delta_timestep,
    register_flowmap_config,
    set_flowmap_gate,
    validate_flowmap_deltatime_type,
)
from simpletuner.helpers.models.ltxvideo2 import ltx2_rope_freqs_dtype
from simpletuner.helpers.musubi_block_swap import MusubiBlockSwapManager
from simpletuner.helpers.training.checkpointing import checkpoint as simpletuner_checkpoint
from simpletuner.helpers.training.gradient_checkpointing_interval import checkpoint_sequential_state
from simpletuner.helpers.training.grounding.gligen_layers import apply_grounding_fuser
from simpletuner.helpers.training.offloaded_gradient_checkpointer import activation_offload_context
from simpletuner.helpers.training.packed_attention_processors import run_packed_qkv_attention
from simpletuner.helpers.training.tread import TREADRouter

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


_LTX2_FLASH_ATTENTION_DTYPES = {torch.float16, torch.bfloat16}
for _float8_name in ("float8_e4m3fn", "float8_e4m3fnuz"):
    _float8_dtype = getattr(torch, _float8_name, None)
    if _float8_dtype is not None:
        _LTX2_FLASH_ATTENTION_DTYPES.add(_float8_dtype)


def _transformerengine_checkpoint_kwargs(module: nn.Module) -> Dict[str, Any]:
    context_fn = getattr(module, "_simpletuner_te_checkpoint_context_fn", None)
    if context_fn is None:
        return {}
    return {"context_fn": context_fn}


def _ltx2_attention_dispatch_dtype(
    query: torch.Tensor,
    hidden_states: torch.Tensor,
    attn: "LTX2Attention",
) -> Optional[torch.dtype]:
    if query.dtype in _LTX2_FLASH_ATTENTION_DTYPES:
        return None

    candidates = [hidden_states, getattr(getattr(attn, "to_q", None), "weight", None)]
    for candidate in candidates:
        dtype = getattr(candidate, "dtype", None)
        if dtype in _LTX2_FLASH_ATTENTION_DTYPES:
            return dtype
    return None


def _ltx2_cast_attention_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    hidden_states: torch.Tensor,
    attn: "LTX2Attention",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dispatch_dtype = _ltx2_attention_dispatch_dtype(query, hidden_states, attn)
    if dispatch_dtype is None:
        return query, key, value
    return query.to(dispatch_dtype), key.to(dispatch_dtype), value.to(dispatch_dtype)


def _ltx2_project_qkv(
    attn: "LTX2Attention",
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if getattr(attn, "fused_projections", False):
        if encoder_hidden_states is hidden_states:
            return attn.to_qkv(hidden_states).chunk(3, dim=-1)
        key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
        return attn.to_q(hidden_states), key, value

    return attn.to_q(hidden_states), attn.to_k(encoder_hidden_states), attn.to_v(encoder_hidden_states)


def _ltx2_active_attention_backend(backend: Optional[AttentionBackendName]) -> AttentionBackendName:
    if backend is not None:
        return AttentionBackendName(backend)
    backend_name, _ = _AttentionBackendRegistry.get_active_backend()
    return backend_name


def _ltx2_normalize_varlen_mask(
    attention_mask: Optional[torch.Tensor],
    batch_size: int,
    seq_len_kv: int,
) -> Optional[torch.Tensor]:
    if attention_mask is None:
        return None
    if attention_mask.dtype == torch.bool:
        keep_mask = attention_mask
    else:
        keep_mask = attention_mask >= -9000.0

    if keep_mask.ndim == 1:
        keep_mask = keep_mask.unsqueeze(0).expand(batch_size, seq_len_kv)
    elif keep_mask.ndim == 2:
        keep_mask = keep_mask.expand(batch_size, seq_len_kv)
    elif keep_mask.ndim == 3:
        keep_mask = keep_mask.any(dim=1).expand(batch_size, seq_len_kv)
    elif keep_mask.ndim == 4:
        keep_mask = keep_mask.expand(batch_size, -1, -1, seq_len_kv).any(dim=(1, 2))
    else:
        raise ValueError(f"Unsupported LTX-2 varlen attention mask shape: {tuple(attention_mask.shape)}")

    if keep_mask.shape != (batch_size, seq_len_kv):
        raise ValueError(
            f"LTX-2 varlen attention mask shape mismatch: got {tuple(keep_mask.shape)}, "
            f"expected ({batch_size}, {seq_len_kv})"
        )
    return keep_mask


def _ltx2_prompt_timesteps(timestep: torch.Tensor, batch_size: int, name: str) -> torch.Tensor:
    if timestep.ndim == 0:
        return timestep.expand(batch_size)
    if timestep.ndim == 1:
        if timestep.shape[0] == 1:
            return timestep.expand(batch_size)
        if timestep.shape[0] == batch_size:
            return timestep
        raise ValueError(f"LTX-2 expected 1 or {batch_size} {name} timesteps, got {timestep.shape[0]}.")
    if timestep.ndim == 2:
        if timestep.shape[0] == 1:
            return timestep[:, 0].expand(batch_size)
        if timestep.shape[0] == batch_size:
            return timestep[:, 0]
        raise ValueError(f"LTX-2 expected tokenwise {name} timesteps for batch size {batch_size}, got {timestep.shape[0]}.")
    raise ValueError(f"LTX-2 expected scalar, batch, or tokenwise {name} timesteps, got shape {tuple(timestep.shape)}.")


def _ltx2_flash3_varlen_hub_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scale: Optional[float],
    is_causal: bool,
) -> torch.Tensor:
    batch_size, seq_len_q, _, _ = query.shape
    _, seq_len_kv, _, _ = key.shape
    keep_mask = _ltx2_normalize_varlen_mask(attention_mask, batch_size, seq_len_kv)

    seqlens_q = torch.full((batch_size,), seq_len_q, dtype=torch.int32, device=query.device)
    if keep_mask is None:
        seqlens_k = torch.full((batch_size,), seq_len_kv, dtype=torch.int32, device=query.device)
        key_packed = key.flatten(0, 1)
        value_packed = value.flatten(0, 1)
    else:
        seqlens_k = keep_mask.sum(dim=1, dtype=torch.int32)
        if not torch.compiler.is_compiling() and torch.any(seqlens_k == 0):
            raise ValueError("LTX-2 varlen attention received a mask with no valid key/value tokens.")
        key_packed = torch.cat([key[idx, keep_mask[idx]] for idx in range(batch_size)], dim=0)
        value_packed = torch.cat([value[idx, keep_mask[idx]] for idx in range(batch_size)], dim=0)

    cu_seqlens_q = torch.zeros(batch_size + 1, dtype=torch.int32, device=query.device)
    cu_seqlens_k = torch.zeros(batch_size + 1, dtype=torch.int32, device=query.device)
    cu_seqlens_q[1:] = torch.cumsum(seqlens_q, dim=0)
    cu_seqlens_k[1:] = torch.cumsum(seqlens_k, dim=0)

    _maybe_download_kernel_for_backend(AttentionBackendName._FLASH_3_VARLEN_HUB)
    func = _HUB_KERNELS_REGISTRY[AttentionBackendName._FLASH_3_VARLEN_HUB].kernel_fn
    output = func(
        q=query.flatten(0, 1),
        k=key_packed,
        v=value_packed,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seq_len_q,
        max_seqlen_k=seq_len_kv,
        softmax_scale=scale,
        causal=is_causal,
    )
    if isinstance(output, tuple):
        output = output[0]
    return output.unflatten(0, (batch_size, seq_len_q))


_ltx2_flash3_varlen_hub_attention_eager = torch.compiler.disable(_ltx2_flash3_varlen_hub_attention)


class LTX2FlashAttentionMetadata(NamedTuple):
    indices_k: Optional[torch.Tensor]
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


class LTX2FlashAttentionMetadataSet(NamedTuple):
    video_self: LTX2FlashAttentionMetadata
    audio_self: LTX2FlashAttentionMetadata
    video_text: LTX2FlashAttentionMetadata
    audio_text: LTX2FlashAttentionMetadata
    audio_to_video: LTX2FlashAttentionMetadata
    video_to_audio: LTX2FlashAttentionMetadata


def _ltx2_prepare_flash_attention_metadata(
    attention_mask: Optional[torch.Tensor],
    batch_size: int,
    seq_len_q: int,
    seq_len_kv: int,
    device: torch.device,
) -> LTX2FlashAttentionMetadata:
    keep_mask = _ltx2_normalize_varlen_mask(attention_mask, batch_size, seq_len_kv)
    seqlens_q = torch.full((batch_size,), seq_len_q, dtype=torch.int32, device=device)
    if keep_mask is None:
        seqlens_k = torch.full((batch_size,), seq_len_kv, dtype=torch.int32, device=device)
        indices_k = None
        max_seqlen_k = seq_len_kv
    else:
        seqlens_k = keep_mask.sum(dim=1, dtype=torch.int32)
        if not torch.compiler.is_compiling() and torch.any(seqlens_k == 0):
            raise ValueError("LTX-2 varlen attention received a mask with no valid key/value tokens.")
        flat_keep_mask = keep_mask.flatten()
        valid_destinations = torch.cumsum(flat_keep_mask, dim=0, dtype=torch.int64) - 1
        invalid_destinations = (
            flat_keep_mask.sum(dtype=torch.int64) + torch.cumsum(~flat_keep_mask, dim=0, dtype=torch.int64) - 1
        )
        destinations = torch.where(flat_keep_mask, valid_destinations, invalid_destinations)
        source_indices = torch.arange(flat_keep_mask.numel(), device=device)
        indices_k = torch.empty_like(source_indices).scatter(0, destinations, source_indices)
        max_seqlen_k = seq_len_kv

    cu_seqlens_q = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    cu_seqlens_k = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    cu_seqlens_q[1:] = torch.cumsum(seqlens_q, dim=0)
    cu_seqlens_k[1:] = torch.cumsum(seqlens_k, dim=0)
    return LTX2FlashAttentionMetadata(
        indices_k=indices_k,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seq_len_q,
        max_seqlen_k=max_seqlen_k,
    )


def _ltx2_flash_varlen_hub_attention_prepared(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: LTX2FlashAttentionMetadata,
) -> torch.Tensor:
    batch_size, seq_len_q = query.shape[:2]
    if metadata.indices_k is None:
        key_packed = key.flatten(0, 1)
        value_packed = value.flatten(0, 1)
    else:
        key_packed = key.flatten(0, 1)[metadata.indices_k]
        value_packed = value.flatten(0, 1)[metadata.indices_k]
        valid_rows = torch.arange(key_packed.shape[0], device=key.device) < metadata.cu_seqlens_k[-1]
        valid_rows = valid_rows[:, None, None]
        key_packed = torch.where(valid_rows, key_packed, torch.zeros_like(key_packed))
        value_packed = torch.where(valid_rows, value_packed, torch.zeros_like(value_packed))

    func = _HUB_KERNELS_REGISTRY[AttentionBackendName.FLASH_VARLEN_HUB].kernel_fn
    if func is None:
        raise RuntimeError("The Flash Attention 2 Hub kernel was not loaded before entering the compiled block loop.")
    output = func(
        q=query.flatten(0, 1),
        k=key_packed,
        v=value_packed,
        cu_seqlens_q=metadata.cu_seqlens_q,
        cu_seqlens_k=metadata.cu_seqlens_k,
        max_seqlen_q=metadata.max_seqlen_q,
        max_seqlen_k=metadata.max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        return_attn_probs=False,
    )
    if isinstance(output, tuple):
        output = output[0]
    return output.unflatten(0, (batch_size, seq_len_q))


def _ltx2_native_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    query, key, value = (tensor.permute(0, 2, 1, 3) for tensor in (query, key, value))
    if attention_mask is not None and attention_mask.dtype == torch.bool:
        zero = torch.zeros((), dtype=query.dtype, device=query.device)
        masked = torch.full((), torch.finfo(query.dtype).min, dtype=query.dtype, device=query.device)
        attention_mask = torch.where(attention_mask, zero, masked)
    elif attention_mask is not None and attention_mask.dtype != query.dtype:
        attention_mask = attention_mask.to(query.dtype)
    if attention_mask is not None and attention_mask.shape[-2] != query.shape[-2]:
        attention_mask = attention_mask.expand(*attention_mask.shape[:-2], query.shape[-2], attention_mask.shape[-1])
    if attention_mask is not None and attention_mask.shape[-1] % 8:
        key_length = attention_mask.shape[-1]
        padding = 8 - key_length % 8
        attention_mask = torch.nn.functional.pad(attention_mask, (0, padding))[..., :key_length]
    output, _, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
        query,
        key,
        value,
        attention_mask,
        True,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
    )
    return output.permute(0, 2, 1, 3)


def _ltx2_dispatch_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    backend: Optional[AttentionBackendName],
    parallel_config,
    flash_attention_metadata: Optional[LTX2FlashAttentionMetadata] = None,
) -> torch.Tensor:
    backend_name = _ltx2_active_attention_backend(backend)
    if backend_name == AttentionBackendName._FLASH_3_VARLEN_HUB:
        attention_fn = (
            _ltx2_flash3_varlen_hub_attention_eager if torch.compiler.is_compiling() else _ltx2_flash3_varlen_hub_attention
        )
        return attention_fn(
            query=query,
            key=key,
            value=value,
            attention_mask=attention_mask,
            scale=None,
            is_causal=False,
        )
    if backend_name == AttentionBackendName.FLASH_VARLEN_HUB:
        if flash_attention_metadata is not None:
            if parallel_config is not None:
                raise ValueError("Precomputed LTX-2 Flash Attention metadata does not support context parallelism.")
            return _ltx2_flash_varlen_hub_attention_prepared(query, key, value, flash_attention_metadata)
        attention_mask = _ltx2_normalize_varlen_mask(attention_mask, key.shape[0], key.shape[1])
    if backend_name == AttentionBackendName._NATIVE_EFFICIENT and parallel_config is None:
        return _ltx2_native_efficient_attention(query, key, value, attention_mask)
    return dispatch_attention_fn(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        backend=backend,
        parallel_config=parallel_config,
    )


def _store_hidden_state(buffer, key: str, hidden_states: torch.Tensor):
    if buffer is None:
        return
    buffer[key] = hidden_states


def _ltx2_shard_cp_tensor(tensor: Optional[torch.Tensor], target_length: int, parallel_config, split_dim: int = 1):
    if tensor is None:
        return None
    context_config = getattr(parallel_config, "context_parallel_config", None)
    if context_config is None or tensor.dim() <= split_dim or tensor.shape[split_dim] == target_length:
        return tensor
    if tensor.shape[split_dim] < target_length:
        return tensor

    from diffusers.hooks.context_parallel import PartitionAnythingSharder

    sharded = PartitionAnythingSharder.shard_anything(tensor, split_dim, context_config._flattened_mesh)
    if sharded.shape[split_dim] != target_length:
        raise ValueError(
            f"LTX-2 context parallel shard length mismatch: got {sharded.shape[split_dim]}, expected {target_length}."
        )
    return sharded


def _ltx2_shard_cp_rope(rope, target_length: int, parallel_config):
    if rope is None:
        return None
    if isinstance(rope, tuple):
        return tuple(_ltx2_shard_cp_rope(item, target_length, parallel_config) for item in rope)
    split_dim = 2 if rope.dim() == 4 else 1
    return _ltx2_shard_cp_tensor(rope, target_length, parallel_config, split_dim=split_dim)


def _ltx2_prepare_attention_mask(
    attn: "LTX2Attention",
    attention_mask: torch.Tensor,
    sequence_length: int,
    batch_size: int,
    parallel_config,
) -> torch.Tensor:
    attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
    attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

    context_config = getattr(parallel_config, "context_parallel_config", None)
    if context_config is None or getattr(context_config, "ulysses_degree", 1) <= 1:
        return attention_mask

    key_length = sequence_length * context_config.ulysses_degree
    mask_length = attention_mask.shape[-1]
    if mask_length < key_length:
        raise ValueError(
            f"LTX-2 Ulysses attention mask length {mask_length} is shorter than attention key length {key_length}."
        )
    if mask_length > key_length:
        attention_mask = attention_mask[..., -key_length:]
    return attention_mask[:, :1]


def apply_interleaved_rotary_emb(x: torch.Tensor, freqs: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = freqs
    x_real, x_imag = x.unflatten(2, (-1, 2)).unbind(-1)  # [B, S, C // 2]
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(2)
    out = (x.float() * cos + x_rotated.float() * sin).to(x.dtype)
    return out


def apply_split_rotary_emb(x: torch.Tensor, freqs: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = freqs

    x_dtype = x.dtype
    needs_reshape = False
    if x.ndim != 4 and cos.ndim == 4:
        # cos is (#b, h, t, r) -> reshape x to (b, h, t, dim_per_head)
        # The cos/sin batch dim may only be broadcastable, so take batch size from x
        b = x.shape[0]
        _, h, t, _ = cos.shape
        x = x.reshape(b, t, h, -1).swapaxes(1, 2)
        needs_reshape = True

    # Split last dim (2*r) into (d=2, r)
    last = x.shape[-1]
    if last % 2 != 0:
        raise ValueError(f"Expected x.shape[-1] to be even for split rotary, got {last}.")
    r = last // 2

    # (..., 2, r)
    split_x = x.reshape(*x.shape[:-1], 2, r).float()  # Explicitly upcast to float
    first_x = split_x[..., :1, :]  # (..., 1, r)
    second_x = split_x[..., 1:, :]  # (..., 1, r)

    cos_u = cos.unsqueeze(-2)  # broadcast to (..., 1, r) against (..., 2, r)
    sin_u = sin.unsqueeze(-2)

    out = split_x * cos_u
    first_out = out[..., :1, :]
    second_out = out[..., 1:, :]

    first_out.addcmul_(-sin_u, second_x)
    second_out.addcmul_(sin_u, first_x)

    out = out.reshape(*out.shape[:-2], last)

    if needs_reshape:
        out = out.swapaxes(1, 2).reshape(b, t, -1)

    out = out.to(dtype=x_dtype)
    return out


@dataclass
class AudioVisualModelOutput(BaseOutput):
    r"""
    Holds the output of an audiovisual model which produces both visual (e.g. video) and audio outputs.

    Args:
        sample (`torch.Tensor` of shape `(batch_size, num_channels, num_frames, height, width)`):
            The hidden states output conditioned on the `encoder_hidden_states` input, representing the visual output
            of the model. This is typically a video (spatiotemporal) output.
        audio_sample (`torch.Tensor` of shape `(batch_size, TODO)`):
            The audio output of the audiovisual model.
    """

    sample: "torch.Tensor"  # noqa: F821
    audio_sample: "torch.Tensor"  # noqa: F821


class LTX2AdaLayerNormSingle(nn.Module):
    r"""
    Norm layer adaptive layer norm single (adaLN-single).

    As proposed in PixArt-Alpha (see: https://huggingface.co/papers/2310.00426; Section 2.3) and adapted by the LTX-2.0
    model. In particular, the number of modulation parameters to be calculated is now configurable.

    Parameters:
        embedding_dim (`int`): The size of each embedding vector.
        num_mod_params (`int`, *optional*, defaults to `6`):
            The number of modulation parameters which will be calculated in the first return argument. The default of 6
            is standard, but sometimes we may want to have a different (usually smaller) number of modulation
            parameters.
        use_additional_conditions (`bool`, *optional*, defaults to `False`):
            Whether to use additional conditions for normalization or not.
    """

    def __init__(self, embedding_dim: int, num_mod_params: int = 6, use_additional_conditions: bool = False):
        super().__init__()
        self.num_mod_params = num_mod_params

        self.emb = PixArtAlphaCombinedTimestepSizeEmbeddings(
            embedding_dim, size_emb_dim=embedding_dim // 3, use_additional_conditions=use_additional_conditions
        )

        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, self.num_mod_params * embedding_dim, bias=True)

    def forward(
        self,
        timestep: torch.Tensor,
        added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
        batch_size: Optional[int] = None,
        hidden_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # No modulation happening here.
        added_cond_kwargs = added_cond_kwargs or {"resolution": None, "aspect_ratio": None}
        embedded_timestep = self.emb(timestep, **added_cond_kwargs, batch_size=batch_size, hidden_dtype=hidden_dtype)
        return self.linear(self.silu(embedded_timestep)), embedded_timestep


class LTX2AudioVideoAttnProcessor:
    r"""
    Processor for implementing attention (SDPA is used by default if you're using PyTorch 2.0) for the LTX-2.0 model.
    Compared to the LTX-1.0 model, we allow the RoPE embeddings for the queries and keys to be separate so that we can
    support audio-to-video (a2v) and video-to-audio (v2a) cross attention.
    """

    _attention_backend = None
    _packed_attention_backend = None
    _parallel_config = None

    def __init__(self):
        if is_torch_version("<", "2.0"):
            raise ValueError(
                "LTX attention processors require a minimum PyTorch version of 2.0. Please upgrade your PyTorch installation."
            )

    @staticmethod
    def _flatten_attention_output(hidden_states: torch.Tensor, batch_size: int, attn: "LTX2Attention") -> torch.Tensor:
        if hidden_states.ndim == 4:
            return hidden_states.flatten(2, 3)
        if hidden_states.ndim == 3 and hidden_states.shape[-2:] == (attn.heads, attn.head_dim):
            return hidden_states.unflatten(0, (batch_size, -1)).flatten(2, 3)
        if hidden_states.ndim == 3 and hidden_states.shape[-1] == attn.inner_dim:
            return hidden_states
        raise ValueError(f"Expected attention output compatible with {attn.inner_dim=}, got {tuple(hidden_states.shape)}")

    def __call__(
        self,
        attn: "LTX2Attention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        query_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        key_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask_prepared: bool = False,
        flash_attention_metadata: Optional[LTX2FlashAttentionMetadata] = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        is_self_attention = encoder_hidden_states is None

        if attention_mask is not None and not attention_mask_prepared:
            mask_parallel_config = self._parallel_config if is_self_attention else None
            attention_mask = _ltx2_prepare_attention_mask(
                attn, attention_mask, sequence_length, batch_size, mask_parallel_config
            )

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        if attn.to_gate_logits is not None:
            gate_logits = attn.to_gate_logits(hidden_states)

        query, key, value = _ltx2_project_qkv(attn, hidden_states, encoder_hidden_states)

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if query_rotary_emb is not None:
            if attn.rope_type == "interleaved":
                query = apply_interleaved_rotary_emb(query, query_rotary_emb)
                key = apply_interleaved_rotary_emb(key, key_rotary_emb if key_rotary_emb is not None else query_rotary_emb)
            elif attn.rope_type == "split":
                query = apply_split_rotary_emb(query, query_rotary_emb)
                key = apply_split_rotary_emb(key, key_rotary_emb if key_rotary_emb is not None else query_rotary_emb)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))
        query, key, value = _ltx2_cast_attention_inputs(query, key, value, hidden_states, attn)

        if self._packed_attention_backend is not None and encoder_hidden_states is hidden_states:
            hidden_states = run_packed_qkv_attention(
                query,
                key,
                value,
                attention_mask,
                self._packed_attention_backend,
            )
        else:
            hidden_states = _ltx2_dispatch_attention(
                query,
                key,
                value,
                attention_mask=attention_mask,
                backend=self._attention_backend,
                parallel_config=self._parallel_config if is_self_attention else None,
                flash_attention_metadata=flash_attention_metadata,
            )
        hidden_states = self._flatten_attention_output(hidden_states, batch_size, attn)
        hidden_states = hidden_states.to(query.dtype)

        if attn.to_gate_logits is not None:
            hidden_states = hidden_states.unflatten(2, (attn.heads, -1))
            gates = 2.0 * torch.sigmoid(gate_logits)
            hidden_states = hidden_states * gates.unsqueeze(-1)
            hidden_states = hidden_states.flatten(2, 3)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


class LTX2PerturbedAttnProcessor(LTX2AudioVideoAttnProcessor):
    _attention_backend = None
    _packed_attention_backend = None
    _parallel_config = None

    def __init__(self):
        if is_torch_version("<", "2.0"):
            raise ValueError(
                "LTX attention processors require a minimum PyTorch version of 2.0. Please upgrade your PyTorch installation."
            )

    def __call__(
        self,
        attn: "LTX2Attention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        query_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        key_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        perturbation_mask: Optional[torch.Tensor] = None,
        all_perturbed: Optional[bool] = None,
        attention_mask_prepared: bool = False,
        flash_attention_metadata: Optional[LTX2FlashAttentionMetadata] = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        is_self_attention = encoder_hidden_states is None

        if attention_mask is not None and not attention_mask_prepared:
            mask_parallel_config = self._parallel_config if is_self_attention else None
            attention_mask = _ltx2_prepare_attention_mask(
                attn, attention_mask, sequence_length, batch_size, mask_parallel_config
            )

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        if attn.to_gate_logits is not None:
            gate_logits = attn.to_gate_logits(hidden_states)

        query, key, value = _ltx2_project_qkv(attn, hidden_states, encoder_hidden_states)
        if all_perturbed is None:
            all_perturbed = torch.all(perturbation_mask == 0) if perturbation_mask is not None else False

        if all_perturbed:
            hidden_states = value
        else:
            query = attn.norm_q(query)
            key = attn.norm_k(key)

            if query_rotary_emb is not None:
                if attn.rope_type == "interleaved":
                    query = apply_interleaved_rotary_emb(query, query_rotary_emb)
                    key = apply_interleaved_rotary_emb(
                        key, key_rotary_emb if key_rotary_emb is not None else query_rotary_emb
                    )
                elif attn.rope_type == "split":
                    query = apply_split_rotary_emb(query, query_rotary_emb)
                    key = apply_split_rotary_emb(key, key_rotary_emb if key_rotary_emb is not None else query_rotary_emb)

            query = query.unflatten(2, (attn.heads, -1))
            key = key.unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))
            query, key, value = _ltx2_cast_attention_inputs(query, key, value, hidden_states, attn)

            if self._packed_attention_backend is not None and encoder_hidden_states is hidden_states:
                hidden_states = run_packed_qkv_attention(
                    query,
                    key,
                    value,
                    attention_mask,
                    self._packed_attention_backend,
                )
            else:
                hidden_states = _ltx2_dispatch_attention(
                    query,
                    key,
                    value,
                    attention_mask=attention_mask,
                    backend=self._attention_backend,
                    parallel_config=self._parallel_config if is_self_attention else None,
                    flash_attention_metadata=flash_attention_metadata,
                )
            hidden_states = self._flatten_attention_output(hidden_states, batch_size, attn)
            hidden_states = hidden_states.to(query.dtype)

            if perturbation_mask is not None:
                value = value.flatten(2, 3)
                hidden_states = torch.lerp(value, hidden_states, perturbation_mask)

        if attn.to_gate_logits is not None:
            hidden_states = hidden_states.unflatten(2, (attn.heads, -1))
            gates = 2.0 * torch.sigmoid(gate_logits)
            hidden_states = hidden_states * gates.unsqueeze(-1)
            hidden_states = hidden_states.flatten(2, 3)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


class LTX2Attention(torch.nn.Module, AttentionModuleMixin):
    r"""
    Attention class for all LTX-2.0 attention layers. Compared to LTX-1.0, this supports specifying the query and key
    RoPE embeddings separately for audio-to-video (a2v) and video-to-audio (v2a) cross-attention.
    """

    _default_processor_cls = LTX2AudioVideoAttnProcessor
    _available_processors = [LTX2AudioVideoAttnProcessor, LTX2PerturbedAttnProcessor]

    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        kv_heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        bias: bool = True,
        cross_attention_dim: Optional[int] = None,
        out_bias: bool = True,
        qk_norm: str = "rms_norm_across_heads",
        norm_eps: float = 1e-6,
        norm_elementwise_affine: bool = True,
        rope_type: str = "interleaved",
        apply_gated_attention: bool = False,
        processor=None,
    ):
        super().__init__()
        if qk_norm != "rms_norm_across_heads":
            raise NotImplementedError("Only 'rms_norm_across_heads' is supported as a valid value for `qk_norm`.")

        self.head_dim = dim_head
        self.inner_dim = dim_head * heads
        self.inner_kv_dim = self.inner_dim if kv_heads is None else dim_head * kv_heads
        self.query_dim = query_dim
        self.cross_attention_dim = cross_attention_dim if cross_attention_dim is not None else query_dim
        self.use_bias = bias
        self.dropout = dropout
        self.out_dim = query_dim
        self.heads = heads
        self.rope_type = rope_type

        self.norm_q = torch.nn.RMSNorm(dim_head * heads, eps=norm_eps, elementwise_affine=norm_elementwise_affine)
        self.norm_k = torch.nn.RMSNorm(dim_head * kv_heads, eps=norm_eps, elementwise_affine=norm_elementwise_affine)
        self.to_q = torch.nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_k = torch.nn.Linear(self.cross_attention_dim, self.inner_kv_dim, bias=bias)
        self.to_v = torch.nn.Linear(self.cross_attention_dim, self.inner_kv_dim, bias=bias)
        self.to_out = torch.nn.ModuleList([])
        self.to_out.append(torch.nn.Linear(self.inner_dim, self.out_dim, bias=out_bias))
        self.to_out.append(torch.nn.Dropout(dropout))

        if apply_gated_attention:
            self.to_gate_logits = torch.nn.Linear(query_dim, heads, bias=True)
        else:
            self.to_gate_logits = None

        if processor is None:
            processor = self._default_processor_cls()
        self.set_processor(processor)
        self.fused_projections = False

    @torch.no_grad()
    def fuse_projections(self):
        if getattr(self, "fused_projections", False):
            return

        device = self.to_q.weight.device
        dtype = self.to_q.weight.dtype
        if self.cross_attention_dim == self.query_dim:
            concatenated_weights = torch.cat([self.to_q.weight.data, self.to_k.weight.data, self.to_v.weight.data])
            self.to_qkv = nn.Linear(
                concatenated_weights.shape[1],
                concatenated_weights.shape[0],
                bias=self.use_bias,
                device=device,
                dtype=dtype,
            )
            self.to_qkv.weight.copy_(concatenated_weights)
            if self.use_bias:
                self.to_qkv.bias.copy_(torch.cat([self.to_q.bias.data, self.to_k.bias.data, self.to_v.bias.data]))
        else:
            concatenated_weights = torch.cat([self.to_k.weight.data, self.to_v.weight.data])
            self.to_kv = nn.Linear(
                concatenated_weights.shape[1],
                concatenated_weights.shape[0],
                bias=self.use_bias,
                device=device,
                dtype=dtype,
            )
            self.to_kv.weight.copy_(concatenated_weights)
            if self.use_bias:
                self.to_kv.bias.copy_(torch.cat([self.to_k.bias.data, self.to_v.bias.data]))

        self.fused_projections = True

    @torch.no_grad()
    def unfuse_projections(self):
        if not getattr(self, "fused_projections", False):
            return
        if hasattr(self, "to_qkv"):
            delattr(self, "to_qkv")
        if hasattr(self, "to_kv"):
            delattr(self, "to_kv")
        self.fused_projections = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        query_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        key_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        attn_parameters = set(inspect.signature(self.processor.__call__).parameters.keys())
        unused_kwargs = [k for k, _ in kwargs.items() if k not in attn_parameters]
        if len(unused_kwargs) > 0:
            logger.warning(
                f"attention_kwargs {unused_kwargs} are not expected by {self.processor.__class__.__name__} and will be ignored."
            )
        kwargs = {k: w for k, w in kwargs.items() if k in attn_parameters}
        processor_call = self.processor.__call__
        if (
            torch.compiler.is_compiling()
            and _ltx2_active_attention_backend(getattr(self.processor, "_attention_backend", None))
            == AttentionBackendName._FLASH_3_VARLEN_HUB
        ):
            processor_call = torch.compiler.disable(processor_call)
        hidden_states = processor_call(
            self, hidden_states, encoder_hidden_states, attention_mask, query_rotary_emb, key_rotary_emb, **kwargs
        )
        return hidden_states


class LTX2VideoTransformerBlock(nn.Module):
    r"""
    Transformer block used in [LTX-2.0](https://huggingface.co/Lightricks/LTX-Video).

    Args:
        dim (`int`):
            The number of channels in the input and output.
        num_attention_heads (`int`):
            The number of heads to use for multi-head attention.
        attention_head_dim (`int`):
            The number of channels in each head.
        qk_norm (`str`, defaults to `"rms_norm"`):
            The normalization layer to use.
        activation_fn (`str`, defaults to `"gelu-approximate"`):
            Activation function to use in feed-forward.
        eps (`float`, defaults to `1e-6`):
            Epsilon value for normalization layers.
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        cross_attention_dim: int,
        audio_dim: int,
        audio_num_attention_heads: int,
        audio_attention_head_dim,
        audio_cross_attention_dim: int,
        video_gated_attn: bool = False,
        video_cross_attn_adaln: bool = False,
        audio_gated_attn: bool = False,
        audio_cross_attn_adaln: bool = False,
        qk_norm: str = "rms_norm_across_heads",
        activation_fn: str = "gelu-approximate",
        attention_bias: bool = True,
        attention_out_bias: bool = True,
        eps: float = 1e-6,
        elementwise_affine: bool = False,
        rope_type: str = "interleaved",
        perturbed_attn: bool = False,
        ff_bias: bool = True,
        audio_ff_bias: bool = True,
    ):
        super().__init__()

        self.perturbed_attn = perturbed_attn
        attn_processor_cls = LTX2PerturbedAttnProcessor if perturbed_attn else LTX2AudioVideoAttnProcessor

        # 1. Self-Attention (video and audio)
        self.norm1 = RMSNorm(dim, eps=eps, elementwise_affine=elementwise_affine)
        self.attn1 = LTX2Attention(
            query_dim=dim,
            heads=num_attention_heads,
            kv_heads=num_attention_heads,
            dim_head=attention_head_dim,
            bias=attention_bias,
            cross_attention_dim=None,
            out_bias=attention_out_bias,
            qk_norm=qk_norm,
            rope_type=rope_type,
            apply_gated_attention=video_gated_attn,
            processor=attn_processor_cls(),
        )

        self.audio_norm1 = RMSNorm(audio_dim, eps=eps, elementwise_affine=elementwise_affine)
        self.audio_attn1 = LTX2Attention(
            query_dim=audio_dim,
            heads=audio_num_attention_heads,
            kv_heads=audio_num_attention_heads,
            dim_head=audio_attention_head_dim,
            bias=attention_bias,
            cross_attention_dim=None,
            out_bias=attention_out_bias,
            qk_norm=qk_norm,
            rope_type=rope_type,
            apply_gated_attention=audio_gated_attn,
            processor=attn_processor_cls(),
        )

        # 2. Prompt Cross-Attention
        self.norm2 = RMSNorm(dim, eps=eps, elementwise_affine=elementwise_affine)
        self.attn2 = LTX2Attention(
            query_dim=dim,
            cross_attention_dim=cross_attention_dim,
            heads=num_attention_heads,
            kv_heads=num_attention_heads,
            dim_head=attention_head_dim,
            bias=attention_bias,
            out_bias=attention_out_bias,
            qk_norm=qk_norm,
            rope_type=rope_type,
            apply_gated_attention=video_gated_attn,
            processor=attn_processor_cls(),
        )

        self.audio_norm2 = RMSNorm(audio_dim, eps=eps, elementwise_affine=elementwise_affine)
        self.audio_attn2 = LTX2Attention(
            query_dim=audio_dim,
            cross_attention_dim=audio_cross_attention_dim,
            heads=audio_num_attention_heads,
            kv_heads=audio_num_attention_heads,
            dim_head=audio_attention_head_dim,
            bias=attention_bias,
            out_bias=attention_out_bias,
            qk_norm=qk_norm,
            rope_type=rope_type,
            apply_gated_attention=audio_gated_attn,
            processor=attn_processor_cls(),
        )

        # 3. Audio-to-Video (a2v) and Video-to-Audio (v2a) Cross-Attention
        # Audio-to-Video (a2v) Attention --> Q: Video; K,V: Audio
        self.audio_to_video_norm = RMSNorm(dim, eps=eps, elementwise_affine=elementwise_affine)
        self.audio_to_video_attn = LTX2Attention(
            query_dim=dim,
            cross_attention_dim=audio_dim,
            heads=audio_num_attention_heads,
            kv_heads=audio_num_attention_heads,
            dim_head=audio_attention_head_dim,
            bias=attention_bias,
            out_bias=attention_out_bias,
            qk_norm=qk_norm,
            rope_type=rope_type,
            apply_gated_attention=video_gated_attn,
            processor=attn_processor_cls(),
        )

        # Video-to-Audio (v2a) Attention --> Q: Audio; K,V: Video
        self.video_to_audio_norm = RMSNorm(audio_dim, eps=eps, elementwise_affine=elementwise_affine)
        self.video_to_audio_attn = LTX2Attention(
            query_dim=audio_dim,
            cross_attention_dim=dim,
            heads=audio_num_attention_heads,
            kv_heads=audio_num_attention_heads,
            dim_head=audio_attention_head_dim,
            bias=attention_bias,
            out_bias=attention_out_bias,
            qk_norm=qk_norm,
            rope_type=rope_type,
            apply_gated_attention=audio_gated_attn,
            processor=attn_processor_cls(),
        )

        # 4. Feedforward layers
        self.norm3 = RMSNorm(dim, eps=eps, elementwise_affine=elementwise_affine)
        self.ff = FeedForward(dim, activation_fn=activation_fn, bias=ff_bias)

        self.audio_norm3 = RMSNorm(audio_dim, eps=eps, elementwise_affine=elementwise_affine)
        self.audio_ff = FeedForward(audio_dim, activation_fn=activation_fn, bias=audio_ff_bias)

        # 5. Per-Layer Modulation Parameters
        self.video_cross_attn_adaln = video_cross_attn_adaln
        self.audio_cross_attn_adaln = audio_cross_attn_adaln
        video_mod_param_num = 9 if self.video_cross_attn_adaln else 6
        audio_mod_param_num = 9 if self.audio_cross_attn_adaln else 6
        self.scale_shift_table = nn.Parameter(torch.randn(video_mod_param_num, dim) / dim**0.5)
        self.audio_scale_shift_table = nn.Parameter(torch.randn(audio_mod_param_num, audio_dim) / audio_dim**0.5)

        self.cross_attn_adaln = video_cross_attn_adaln or audio_cross_attn_adaln
        if self.cross_attn_adaln:
            self.prompt_scale_shift_table = nn.Parameter(torch.randn(2, dim))
            self.audio_prompt_scale_shift_table = nn.Parameter(torch.randn(2, audio_dim))

        # Per-layer a2v, v2a Cross-Attention mod params
        self.video_a2v_cross_attn_scale_shift_table = nn.Parameter(torch.randn(5, dim))
        self.audio_a2v_cross_attn_scale_shift_table = nn.Parameter(torch.randn(5, audio_dim))

    @staticmethod
    def get_mod_params(scale_shift_table: torch.Tensor, temb: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, ...]:
        num_ada_params = scale_shift_table.shape[0]
        ada_values = scale_shift_table[None, None].to(temb.device) + temb.reshape(
            batch_size, temb.shape[1], num_ada_params, -1
        )
        return ada_values.unbind(dim=2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        audio_encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        temb_audio: torch.Tensor,
        temb_ca_scale_shift: torch.Tensor,
        temb_ca_audio_scale_shift: torch.Tensor,
        temb_ca_gate: torch.Tensor,
        temb_ca_audio_gate: torch.Tensor,
        temb_prompt: Optional[torch.Tensor] = None,
        temb_prompt_audio: Optional[torch.Tensor] = None,
        video_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        audio_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        ca_video_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        ca_audio_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        audio_encoder_attention_mask: Optional[torch.Tensor] = None,
        self_attention_mask: Optional[torch.Tensor] = None,
        audio_self_attention_mask: Optional[torch.Tensor] = None,
        a2v_cross_attention_mask: Optional[torch.Tensor] = None,
        v2a_cross_attention_mask: Optional[torch.Tensor] = None,
        use_a2v_cross_attention: bool = True,
        use_v2a_cross_attention: bool = True,
        perturbation_mask: Optional[torch.Tensor] = None,
        all_perturbed: Optional[bool] = None,
        audio_only: bool = False,
        checkpoint_ffn: bool = False,
        checkpoint_fn: Any | None = None,
        offload_attention: bool = False,
        stg_skip_self_attn: bool = False,
        attention_masks_prepared: bool = False,
        flash_attention_metadata: Optional[LTX2FlashAttentionMetadataSet] = None,
    ) -> torch.Tensor:
        batch_size = audio_hidden_states.size(0)
        video_batch_size = hidden_states.size(0)
        if batch_size != video_batch_size:
            raise ValueError(
                f"Batch size mismatch: audio_hidden_states has batch {batch_size}, "
                f"hidden_states has batch {video_batch_size}. "
                f"audio shape: {audio_hidden_states.shape}, video shape: {hidden_states.shape}"
            )
        if stg_skip_self_attn and not self.perturbed_attn:
            raise ValueError("STG self-attention skipping requires a transformer loaded with perturbed attention support.")

        if audio_only:
            norm_audio_hidden_states = self.audio_norm1(audio_hidden_states)
            audio_ada_params = self.get_mod_params(self.audio_scale_shift_table, temb_audio, batch_size)
            audio_shift_msa, audio_scale_msa, audio_gate_msa, audio_shift_mlp, audio_scale_mlp, audio_gate_mlp = (
                audio_ada_params[:6]
            )
            if self.audio_cross_attn_adaln:
                audio_shift_text_q, audio_scale_text_q, audio_gate_text_q = audio_ada_params[6:9]
            if self.cross_attn_adaln:
                audio_shift_text_kv, audio_scale_text_kv = self.get_mod_params(
                    self.audio_prompt_scale_shift_table, temb_prompt_audio, batch_size
                )
            norm_audio_hidden_states = norm_audio_hidden_states * (1 + audio_scale_msa) + audio_shift_msa

            audio_self_attn_args = {
                "hidden_states": norm_audio_hidden_states,
                "encoder_hidden_states": None,
                "query_rotary_emb": audio_rotary_emb,
                "attention_mask": audio_self_attention_mask,
                "attention_mask_prepared": attention_masks_prepared,
                "flash_attention_metadata": (
                    flash_attention_metadata.audio_self if flash_attention_metadata is not None else None
                ),
            }
            if self.perturbed_attn:
                audio_self_attn_args["perturbation_mask"] = perturbation_mask
                audio_self_attn_args["all_perturbed"] = True if stg_skip_self_attn else all_perturbed
            with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
                attn_audio_hidden_states = self.audio_attn1(**audio_self_attn_args)
            audio_hidden_states = audio_hidden_states + attn_audio_hidden_states * audio_gate_msa

            norm_audio_hidden_states = self.audio_norm2(audio_hidden_states)
            if self.audio_cross_attn_adaln:
                norm_audio_hidden_states = norm_audio_hidden_states * (1 + audio_scale_text_q) + audio_shift_text_q
            if self.cross_attn_adaln:
                audio_encoder_hidden_states = audio_encoder_hidden_states * (1 + audio_scale_text_kv) + audio_shift_text_kv
            with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
                attn_audio_hidden_states = self.audio_attn2(
                    norm_audio_hidden_states,
                    encoder_hidden_states=audio_encoder_hidden_states,
                    query_rotary_emb=None,
                    attention_mask=audio_encoder_attention_mask,
                    attention_mask_prepared=attention_masks_prepared,
                    flash_attention_metadata=(
                        flash_attention_metadata.audio_text if flash_attention_metadata is not None else None
                    ),
                )
            if self.audio_cross_attn_adaln:
                attn_audio_hidden_states = attn_audio_hidden_states * audio_gate_text_q
            audio_hidden_states = audio_hidden_states + attn_audio_hidden_states

            norm_audio_hidden_states = self.audio_norm3(audio_hidden_states) * (1 + audio_scale_mlp) + audio_shift_mlp
            if checkpoint_ffn:
                if checkpoint_fn is None:
                    raise ValueError("checkpoint_fn is required when checkpoint_ffn=True")
                audio_ff_output = checkpoint_fn(self.audio_ff, norm_audio_hidden_states, use_reentrant=False)
            else:
                audio_ff_output = self.audio_ff(norm_audio_hidden_states)
            audio_hidden_states = audio_hidden_states + audio_ff_output * audio_gate_mlp

            return hidden_states, audio_hidden_states

        # 1. Video and Audio Self-Attention
        video_ada_params = self.get_mod_params(self.scale_shift_table, temb, batch_size)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = video_ada_params[:6]
        if self.video_cross_attn_adaln:
            shift_text_q, scale_text_q, gate_text_q = video_ada_params[6:9]

        norm_hidden_states = self.norm1(hidden_states)
        norm_hidden_states = norm_hidden_states * (1 + scale_msa) + shift_msa

        video_self_attn_args = {
            "hidden_states": norm_hidden_states,
            "encoder_hidden_states": None,
            "query_rotary_emb": video_rotary_emb,
            "attention_mask": self_attention_mask,
            "attention_mask_prepared": attention_masks_prepared,
            "flash_attention_metadata": (
                flash_attention_metadata.video_self if flash_attention_metadata is not None else None
            ),
        }
        if self.perturbed_attn:
            video_self_attn_args["perturbation_mask"] = perturbation_mask
            video_self_attn_args["all_perturbed"] = True if stg_skip_self_attn else all_perturbed
        with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
            attn_hidden_states = self.attn1(**video_self_attn_args)
        hidden_states = hidden_states + attn_hidden_states * gate_msa

        norm_audio_hidden_states = self.audio_norm1(audio_hidden_states)
        audio_ada_params = self.get_mod_params(self.audio_scale_shift_table, temb_audio, batch_size)
        audio_shift_msa, audio_scale_msa, audio_gate_msa, audio_shift_mlp, audio_scale_mlp, audio_gate_mlp = (
            audio_ada_params[:6]
        )
        if self.audio_cross_attn_adaln:
            audio_shift_text_q, audio_scale_text_q, audio_gate_text_q = audio_ada_params[6:9]
        norm_audio_hidden_states = norm_audio_hidden_states * (1 + audio_scale_msa) + audio_shift_msa

        audio_self_attn_args = {
            "hidden_states": norm_audio_hidden_states,
            "encoder_hidden_states": None,
            "query_rotary_emb": audio_rotary_emb,
            "attention_mask": audio_self_attention_mask,
            "attention_mask_prepared": attention_masks_prepared,
            "flash_attention_metadata": (
                flash_attention_metadata.audio_self if flash_attention_metadata is not None else None
            ),
        }
        if self.perturbed_attn:
            audio_self_attn_args["perturbation_mask"] = perturbation_mask
            audio_self_attn_args["all_perturbed"] = True if stg_skip_self_attn else all_perturbed
        with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
            attn_audio_hidden_states = self.audio_attn1(**audio_self_attn_args)
        audio_hidden_states = audio_hidden_states + attn_audio_hidden_states * audio_gate_msa

        # 2. Video and Audio Cross-Attention with the text embeddings
        if self.cross_attn_adaln:
            shift_text_kv, scale_text_kv = self.get_mod_params(self.prompt_scale_shift_table, temb_prompt, batch_size)
            audio_shift_text_kv, audio_scale_text_kv = self.get_mod_params(
                self.audio_prompt_scale_shift_table, temb_prompt_audio, batch_size
            )

        norm_hidden_states = self.norm2(hidden_states)
        if self.video_cross_attn_adaln:
            norm_hidden_states = norm_hidden_states * (1 + scale_text_q) + shift_text_q
        if self.cross_attn_adaln:
            encoder_hidden_states = encoder_hidden_states * (1 + scale_text_kv) + shift_text_kv
        with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
            attn_hidden_states = self.attn2(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                query_rotary_emb=None,
                attention_mask=encoder_attention_mask,
                attention_mask_prepared=attention_masks_prepared,
                flash_attention_metadata=(
                    flash_attention_metadata.video_text if flash_attention_metadata is not None else None
                ),
            )
        if self.video_cross_attn_adaln:
            attn_hidden_states = attn_hidden_states * gate_text_q
        hidden_states = hidden_states + attn_hidden_states

        norm_audio_hidden_states = self.audio_norm2(audio_hidden_states)
        if self.audio_cross_attn_adaln:
            norm_audio_hidden_states = norm_audio_hidden_states * (1 + audio_scale_text_q) + audio_shift_text_q
        if self.cross_attn_adaln:
            audio_encoder_hidden_states = audio_encoder_hidden_states * (1 + audio_scale_text_kv) + audio_shift_text_kv
        with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
            attn_audio_hidden_states = self.audio_attn2(
                norm_audio_hidden_states,
                encoder_hidden_states=audio_encoder_hidden_states,
                query_rotary_emb=None,
                attention_mask=audio_encoder_attention_mask,
                attention_mask_prepared=attention_masks_prepared,
                flash_attention_metadata=(
                    flash_attention_metadata.audio_text if flash_attention_metadata is not None else None
                ),
            )
        if self.audio_cross_attn_adaln:
            attn_audio_hidden_states = attn_audio_hidden_states * audio_gate_text_q
        audio_hidden_states = audio_hidden_states + attn_audio_hidden_states

        # 3. Audio-to-Video (a2v) and Video-to-Audio (v2a) Cross-Attention
        if use_a2v_cross_attention or use_v2a_cross_attention:
            norm_hidden_states = self.audio_to_video_norm(hidden_states)
            norm_audio_hidden_states = self.video_to_audio_norm(audio_hidden_states)

            video_per_layer_ca_scale_shift = self.video_a2v_cross_attn_scale_shift_table[:4, :]
            video_per_layer_ca_gate = self.video_a2v_cross_attn_scale_shift_table[4:, :]
            video_ca_ada_params = self.get_mod_params(video_per_layer_ca_scale_shift, temb_ca_scale_shift, batch_size)
            video_ca_gate_param = self.get_mod_params(video_per_layer_ca_gate, temb_ca_gate, batch_size)
            video_a2v_ca_scale, video_a2v_ca_shift, video_v2a_ca_scale, video_v2a_ca_shift = video_ca_ada_params
            a2v_gate = video_ca_gate_param[0].squeeze(2)

            audio_per_layer_ca_scale_shift = self.audio_a2v_cross_attn_scale_shift_table[:4, :]
            audio_per_layer_ca_gate = self.audio_a2v_cross_attn_scale_shift_table[4:, :]
            audio_ca_ada_params = self.get_mod_params(audio_per_layer_ca_scale_shift, temb_ca_audio_scale_shift, batch_size)
            audio_ca_gate_param = self.get_mod_params(audio_per_layer_ca_gate, temb_ca_audio_gate, batch_size)
            audio_a2v_ca_scale, audio_a2v_ca_shift, audio_v2a_ca_scale, audio_v2a_ca_shift = audio_ca_ada_params
            v2a_gate = audio_ca_gate_param[0].squeeze(2)

            if use_a2v_cross_attention:
                mod_norm_hidden_states = norm_hidden_states * (
                    1 + video_a2v_ca_scale.squeeze(2)
                ) + video_a2v_ca_shift.squeeze(2)
                mod_norm_audio_hidden_states = norm_audio_hidden_states * (
                    1 + audio_a2v_ca_scale.squeeze(2)
                ) + audio_a2v_ca_shift.squeeze(2)

                with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
                    a2v_attn_hidden_states = self.audio_to_video_attn(
                        mod_norm_hidden_states,
                        encoder_hidden_states=mod_norm_audio_hidden_states,
                        query_rotary_emb=ca_video_rotary_emb,
                        key_rotary_emb=ca_audio_rotary_emb,
                        attention_mask=a2v_cross_attention_mask,
                        attention_mask_prepared=attention_masks_prepared,
                        flash_attention_metadata=(
                            flash_attention_metadata.audio_to_video if flash_attention_metadata is not None else None
                        ),
                    )
                hidden_states = hidden_states + a2v_gate * a2v_attn_hidden_states

            if use_v2a_cross_attention:
                mod_norm_hidden_states = norm_hidden_states * (
                    1 + video_v2a_ca_scale.squeeze(2)
                ) + video_v2a_ca_shift.squeeze(2)
                mod_norm_audio_hidden_states = norm_audio_hidden_states * (
                    1 + audio_v2a_ca_scale.squeeze(2)
                ) + audio_v2a_ca_shift.squeeze(2)

                with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
                    v2a_attn_hidden_states = self.video_to_audio_attn(
                        mod_norm_audio_hidden_states,
                        encoder_hidden_states=mod_norm_hidden_states,
                        query_rotary_emb=ca_audio_rotary_emb,
                        key_rotary_emb=ca_video_rotary_emb,
                        attention_mask=v2a_cross_attention_mask,
                        attention_mask_prepared=attention_masks_prepared,
                        flash_attention_metadata=(
                            flash_attention_metadata.video_to_audio if flash_attention_metadata is not None else None
                        ),
                    )
                audio_hidden_states = audio_hidden_states + v2a_gate * v2a_attn_hidden_states

        # 4. Feedforward
        norm_hidden_states = self.norm3(hidden_states) * (1 + scale_mlp) + shift_mlp
        if checkpoint_ffn:
            if checkpoint_fn is None:
                raise ValueError("checkpoint_fn is required when checkpoint_ffn=True")
            ff_output = checkpoint_fn(self.ff, norm_hidden_states, use_reentrant=False)
        else:
            ff_output = self.ff(norm_hidden_states)
        hidden_states = hidden_states + ff_output * gate_mlp

        norm_audio_hidden_states = self.audio_norm3(audio_hidden_states) * (1 + audio_scale_mlp) + audio_shift_mlp
        if checkpoint_ffn:
            audio_ff_output = checkpoint_fn(self.audio_ff, norm_audio_hidden_states, use_reentrant=False)
        else:
            audio_ff_output = self.audio_ff(norm_audio_hidden_states)
        audio_hidden_states = audio_hidden_states + audio_ff_output * audio_gate_mlp

        return hidden_states, audio_hidden_states


class LTX2AudioVideoRotaryPosEmbed(nn.Module):
    """
    Video and audio rotary positional embeddings (RoPE) for the LTX-2.0 model.

    Args:
        causal_offset (`int`, *optional*, defaults to `1`):
            Offset in the temporal axis for causal VAE modeling. This is typically 1 (for causal modeling where the VAE
            treats the very first frame differently), but could also be 0 (for non-causal modeling).
    """

    def __init__(
        self,
        dim: int,
        patch_size: int = 1,
        patch_size_t: int = 1,
        base_num_frames: int = 20,
        base_height: int = 2048,
        base_width: int = 2048,
        sampling_rate: int = 16000,
        hop_length: int = 160,
        scale_factors: Tuple[int, ...] = (8, 32, 32),
        theta: float = 10000.0,
        causal_offset: int = 1,
        modality: str = "video",
        double_precision: bool = True,
        rope_type: str = "interleaved",
        num_attention_heads: int = 32,
    ) -> None:
        super().__init__()

        self.dim = dim
        self.patch_size = patch_size
        self.patch_size_t = patch_size_t

        if rope_type not in ["interleaved", "split"]:
            raise ValueError(f"{rope_type=} not supported. Choose between 'interleaved' and 'split'.")
        self.rope_type = rope_type

        self.base_num_frames = base_num_frames
        self.num_attention_heads = num_attention_heads

        # Video-specific
        self.base_height = base_height
        self.base_width = base_width

        # Audio-specific
        self.sampling_rate = sampling_rate
        self.hop_length = hop_length
        self.audio_latents_per_second = float(sampling_rate) / float(hop_length) / float(scale_factors[0])

        self.scale_factors = scale_factors
        self.theta = theta
        self.causal_offset = causal_offset

        self.modality = modality
        if self.modality not in ["video", "audio"]:
            raise ValueError(f"Modality {modality} is not supported. Supported modalities are `video` and `audio`.")
        self.double_precision = double_precision

    def prepare_video_coords(
        self,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
        device: torch.device,
        fps: float = 25.0,
    ) -> torch.Tensor:
        """
        Create per-dimension bounds [inclusive start, exclusive end) for each patch with respect to the original pixel
        space video grid (num_frames, height, width). This will ultimately have shape (batch_size, 3, num_patches, 2)
        where
            - axis 1 (size 3) enumerates (frame, height, width) dimensions (e.g. idx 0 corresponds to frames)
            - axis 3 (size 2) stores `[start, end)` indices within each dimension

        Args:
            batch_size (`int`):
                Batch size of the video latents.
            num_frames (`int`):
                Number of latent frames in the video latents.
            height (`int`):
                Latent height of the video latents.
            width (`int`):
                Latent width of the video latents.
            device (`torch.device`):
                Device on which to create the video grid.

        Returns:
            `torch.Tensor`:
                Per-dimension patch boundaries tensor of shape [batch_size, 3, num_patches, 2].
        """

        # 1. Generate grid coordinates for each spatiotemporal dimension (frames, height, width)
        # Always compute rope in fp32
        grid_f = torch.arange(start=0, end=num_frames, step=self.patch_size_t, dtype=torch.float32, device=device)
        grid_h = torch.arange(start=0, end=height, step=self.patch_size, dtype=torch.float32, device=device)
        grid_w = torch.arange(start=0, end=width, step=self.patch_size, dtype=torch.float32, device=device)
        # indexing='ij' ensures that the dimensions are kept in order as (frames, height, width)
        grid = torch.meshgrid(grid_f, grid_h, grid_w, indexing="ij")
        grid = torch.stack(grid, dim=0)  # [3, N_F, N_H, N_W], where e.g. N_F is the number of temporal patches

        # 2. Get the patch boundaries with respect to the latent video grid
        patch_size = (self.patch_size_t, self.patch_size, self.patch_size)
        patch_size_delta = torch.tensor(patch_size, dtype=grid.dtype, device=grid.device)
        patch_ends = grid + patch_size_delta.view(3, 1, 1, 1)

        # Combine the start (grid) and end (patch_ends) coordinates along new trailing dimension
        latent_coords = torch.stack([grid, patch_ends], dim=-1)  # [3, N_F, N_H, N_W, 2]
        # Reshape to (batch_size, 3, num_patches, 2)
        latent_coords = latent_coords.flatten(1, 3)
        latent_coords = latent_coords.unsqueeze(0).repeat(batch_size, 1, 1, 1)

        # 3. Calculate the pixel space patch boundaries from the latent boundaries.
        scale_tensor = torch.tensor(self.scale_factors, device=latent_coords.device)
        # Broadcast the VAE scale factors such that they are compatible with latent_coords's shape
        broadcast_shape = [1] * latent_coords.ndim
        broadcast_shape[1] = -1  # This is the (frame, height, width) dim
        # Apply per-axis scaling to convert latent coordinates to pixel space coordinates
        pixel_coords = latent_coords * scale_tensor.view(*broadcast_shape)

        # As the VAE temporal stride for the first frame is 1 instead of self.vae_scale_factors[0], we need to shift
        # and clamp to keep the first-frame timestamps causal and non-negative.
        pixel_coords[:, 0, ...] = (pixel_coords[:, 0, ...] + self.causal_offset - self.scale_factors[0]).clamp(min=0)

        # Scale the temporal coordinates by the video FPS
        pixel_coords[:, 0, ...] = pixel_coords[:, 0, ...] / fps

        return pixel_coords

    def prepare_audio_coords(
        self,
        batch_size: int,
        num_frames: int,
        device: torch.device,
        shift: int = 0,
    ) -> torch.Tensor:
        """
        Create per-dimension bounds [inclusive start, exclusive end) of start and end timestamps for each latent frame.
        This will ultimately have shape (batch_size, 3, num_patches, 2) where
            - axis 1 (size 1) represents the temporal dimension
            - axis 3 (size 2) stores `[start, end)` indices within each dimension

        Args:
            batch_size (`int`):
                Batch size of the audio latents.
            num_frames (`int`):
                Number of latent frames in the audio latents.
            device (`torch.device`):
                Device on which to create the audio grid.
            shift (`int`, *optional*, defaults to `0`):
                Offset on the latent indices. Different shift values correspond to different overlapping windows with
                respect to the same underlying latent grid.

        Returns:
            `torch.Tensor`:
                Per-dimension patch boundaries tensor of shape [batch_size, 1, num_patches, 2].
        """

        # 1. Generate coordinates in the frame (time) dimension.
        # Always compute rope in fp32
        grid_f = torch.arange(
            start=shift, end=num_frames + shift, step=self.patch_size_t, dtype=torch.float32, device=device
        )

        # 2. Calculate start timstamps in seconds with respect to the original spectrogram grid
        audio_scale_factor = self.scale_factors[0]
        # Scale back to mel spectrogram space
        grid_start_mel = grid_f * audio_scale_factor
        # Handle first frame causal offset, ensuring non-negative timestamps
        grid_start_mel = (grid_start_mel + self.causal_offset - audio_scale_factor).clip(min=0)
        # Convert mel bins back into seconds
        grid_start_s = grid_start_mel * self.hop_length / self.sampling_rate

        # 3. Calculate start timstamps in seconds with respect to the original spectrogram grid
        grid_end_mel = (grid_f + self.patch_size_t) * audio_scale_factor
        grid_end_mel = (grid_end_mel + self.causal_offset - audio_scale_factor).clip(min=0)
        grid_end_s = grid_end_mel * self.hop_length / self.sampling_rate

        audio_coords = torch.stack([grid_start_s, grid_end_s], dim=-1)  # [num_patches, 2]
        audio_coords = audio_coords.unsqueeze(0).expand(batch_size, -1, -1)  # [batch_size, num_patches, 2]
        audio_coords = audio_coords.unsqueeze(1)  # [batch_size, 1, num_patches, 2]
        return audio_coords

    def prepare_coords(self, *args, **kwargs):
        if self.modality == "video":
            return self.prepare_video_coords(*args, **kwargs)
        elif self.modality == "audio":
            return self.prepare_audio_coords(*args, **kwargs)

    def forward(
        self,
        coords: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        num_frames: Optional[int] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        fps: float = 25.0,
        shift: int = 0,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if coords is not None:
            device = device or coords.device
        else:
            device = device or "cpu"
            if batch_size is None:
                batch_size = 1

        # 1. Calculate the coordinate grid with respect to data space for the given modality (video, audio).
        if coords is None and self.modality == "video":
            coords = self.prepare_video_coords(
                batch_size,
                num_frames,
                height,
                width,
                device=device,
                fps=fps,
            )
        elif coords is None and self.modality == "audio":
            coords = self.prepare_audio_coords(
                batch_size,
                num_frames,
                device=device,
                shift=shift,
            )
        # Number of spatiotemporal dimensions (3 for video, 1 (temporal) for audio and cross attn)
        num_pos_dims = coords.shape[1]

        # 2. If the coords are patch boundaries [start, end), use the midpoint of these boundaries as the patch
        # position index
        if coords.ndim == 4:
            coords_start, coords_end = coords.chunk(2, dim=-1)
            coords = (coords_start + coords_end) / 2.0
            coords = coords.squeeze(-1)  # [B, num_pos_dims, num_patches]

        # 3. Get coordinates as a fraction of the base data shape
        if self.modality == "video":
            max_positions = (self.base_num_frames, self.base_height, self.base_width)
        elif self.modality == "audio":
            max_positions = (self.base_num_frames,)
        # [B, num_pos_dims, num_patches] --> [B, num_patches, num_pos_dims]
        grid = torch.stack([coords[:, i] / max_positions[i] for i in range(num_pos_dims)], dim=-1).to(device)
        # Number of spatiotemporal dimensions (3 for video, 1 for audio and cross attn) times 2 for cos, sin
        num_rope_elems = num_pos_dims * 2

        # 4. Create a 1D grid of frequencies for RoPE
        freqs_dtype = ltx2_rope_freqs_dtype(self.double_precision, device)
        pow_indices = torch.pow(
            self.theta,
            torch.linspace(start=0.0, end=1.0, steps=self.dim // num_rope_elems, dtype=freqs_dtype, device=device),
        )
        freqs = (pow_indices * torch.pi / 2.0).to(dtype=torch.float32)

        # 5. Tensor-vector outer product between pos ids tensor of shape (B, 3, num_patches) and freqs vector of shape
        # (self.dim // num_elems,)
        freqs = (grid.unsqueeze(-1) * 2 - 1) * freqs  # [B, num_patches, num_pos_dims, self.dim // num_elems]
        freqs = freqs.transpose(-1, -2).flatten(2)  # [B, num_patches, self.dim // 2]

        # 6. Get real, interleaved (cos, sin) frequencies, padded to self.dim
        # TODO: consider implementing this as a utility and reuse in `connectors.py`.
        # src/diffusers/pipelines/ltx2/connectors.py
        if self.rope_type == "interleaved":
            cos_freqs = freqs.cos().repeat_interleave(2, dim=-1)
            sin_freqs = freqs.sin().repeat_interleave(2, dim=-1)

            if self.dim % num_rope_elems != 0:
                cos_padding = torch.ones_like(cos_freqs[:, :, : self.dim % num_rope_elems])
                sin_padding = torch.zeros_like(cos_freqs[:, :, : self.dim % num_rope_elems])
                cos_freqs = torch.cat([cos_padding, cos_freqs], dim=-1)
                sin_freqs = torch.cat([sin_padding, sin_freqs], dim=-1)

        elif self.rope_type == "split":
            expected_freqs = self.dim // 2
            current_freqs = freqs.shape[-1]
            pad_size = expected_freqs - current_freqs
            cos_freq = freqs.cos()
            sin_freq = freqs.sin()

            if pad_size != 0:
                cos_padding = torch.ones_like(cos_freq[:, :, :pad_size])
                sin_padding = torch.zeros_like(sin_freq[:, :, :pad_size])

                cos_freq = torch.concatenate([cos_padding, cos_freq], axis=-1)
                sin_freq = torch.concatenate([sin_padding, sin_freq], axis=-1)

            # Reshape freqs to be compatible with multi-head attention
            b = cos_freq.shape[0]
            t = cos_freq.shape[1]

            cos_freq = cos_freq.reshape(b, t, self.num_attention_heads, -1)
            sin_freq = sin_freq.reshape(b, t, self.num_attention_heads, -1)

            cos_freqs = torch.swapaxes(cos_freq, 1, 2)  # (B,H,T,D//2)
            sin_freqs = torch.swapaxes(sin_freq, 1, 2)  # (B,H,T,D//2)

        return cos_freqs, sin_freqs


class LTX2VideoTransformer3DModel(
    ModelMixin, ConfigMixin, AttentionMixin, FromOriginalModelMixin, PeftAdapterMixin, CacheMixin
):
    r"""
    A Transformer model for video-like data used in [LTX](https://huggingface.co/Lightricks/LTX-Video).

    Args:
        in_channels (`int`, defaults to `128`):
            The number of channels in the input.
        out_channels (`int`, defaults to `128`):
            The number of channels in the output.
        patch_size (`int`, defaults to `1`):
            The size of the spatial patches to use in the patch embedding layer.
        patch_size_t (`int`, defaults to `1`):
            The size of the tmeporal patches to use in the patch embedding layer.
        num_attention_heads (`int`, defaults to `32`):
            The number of heads to use for multi-head attention.
        attention_head_dim (`int`, defaults to `64`):
            The number of channels in each head.
        cross_attention_dim (`int`, defaults to `2048 `):
            The number of channels for cross attention heads.
        num_layers (`int`, defaults to `28`):
            The number of layers of Transformer blocks to use.
        activation_fn (`str`, defaults to `"gelu-approximate"`):
            Activation function to use in feed-forward.
        qk_norm (`str`, defaults to `"rms_norm_across_heads"`):
            The normalization layer to use.
    """

    ANYFLOW2_OUTPUT_PROJECTIONS = ("proj_out",)

    _tread_router: Optional[TREADRouter] = None
    _tread_routes: Optional[List[Dict[str, Any]]] = None
    _supports_gradient_checkpointing = True
    _supports_ffn_gradient_checkpointing = True
    _supports_attention_activation_offload = True
    _skip_layerwise_casting_patterns = ["norm"]
    _repeated_blocks = ["LTX2VideoTransformerBlock"]
    _cp_plan = {
        "": {
            "hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
            "audio_hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        },
        "rope": {
            0: ContextParallelInput(split_dim=2, expected_dims=4, split_output=True),
            1: ContextParallelInput(split_dim=2, expected_dims=4, split_output=True),
        },
        "audio_rope": {
            0: ContextParallelInput(split_dim=2, expected_dims=4, split_output=True),
            1: ContextParallelInput(split_dim=2, expected_dims=4, split_output=True),
        },
        "proj_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
        "audio_proj_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
    }

    @register_to_config
    def __init__(
        self,
        in_channels: int = 128,  # Video Arguments
        out_channels: Optional[int] = 128,
        patch_size: int = 1,
        patch_size_t: int = 1,
        num_attention_heads: int = 32,
        attention_head_dim: int = 128,
        cross_attention_dim: int = 4096,
        vae_scale_factors: Tuple[int, int, int] = (8, 32, 32),
        pos_embed_max_pos: int = 20,
        base_height: int = 2048,
        base_width: int = 2048,
        gated_attn: bool = False,
        cross_attn_mod: bool = False,
        audio_in_channels: int = 128,  # Audio Arguments
        audio_out_channels: Optional[int] = 128,
        audio_patch_size: int = 1,
        audio_patch_size_t: int = 1,
        audio_num_attention_heads: int = 32,
        audio_attention_head_dim: int = 64,
        audio_cross_attention_dim: int = 2048,
        audio_scale_factor: int = 4,
        audio_pos_embed_max_pos: int = 20,
        audio_sampling_rate: int = 16000,
        audio_hop_length: int = 160,
        audio_gated_attn: bool = False,
        audio_cross_attn_mod: bool = False,
        num_layers: int = 48,  # Shared arguments
        activation_fn: str = "gelu-approximate",
        qk_norm: str = "rms_norm_across_heads",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-6,
        caption_channels: int = 3840,
        attention_bias: bool = True,
        attention_out_bias: bool = True,
        rope_theta: float = 10000.0,
        rope_double_precision: bool = True,
        causal_offset: int = 1,
        timestep_scale_multiplier: int = 1000,
        cross_attn_timestep_scale_multiplier: int = 1000,
        rope_type: str = "interleaved",
        use_prompt_embeddings: bool = True,
        perturbed_attn: bool = False,
        ff_bias: bool = True,
        audio_ff_bias: bool = True,
        use_prompt_adaln_single: bool = True,
        use_keyframes_abs_pos_embedding: bool = False,
        musubi_blocks_to_swap: int = 0,
        musubi_block_swap_device: str = "cpu",
        enable_time_sign_embed: bool = False,
        gate_value: Optional[float] = None,
        deltatime_type: Optional[str] = None,
    ) -> None:
        super().__init__()

        out_channels = out_channels or in_channels
        audio_out_channels = audio_out_channels or audio_in_channels
        inner_dim = num_attention_heads * attention_head_dim
        audio_inner_dim = audio_num_attention_heads * audio_attention_head_dim

        # 1. Patchification input projections
        self.proj_in = nn.Linear(in_channels, inner_dim)
        self.audio_proj_in = nn.Linear(audio_in_channels, audio_inner_dim)
        if use_keyframes_abs_pos_embedding:
            self.keyframes_abs_pos_embedding = nn.Parameter(torch.zeros(1, inner_dim))
        else:
            self.keyframes_abs_pos_embedding = None

        # 2. Prompt embeddings
        if use_prompt_embeddings:
            self.caption_projection = PixArtAlphaTextProjection(in_features=caption_channels, hidden_size=inner_dim)
            self.audio_caption_projection = PixArtAlphaTextProjection(
                in_features=caption_channels, hidden_size=audio_inner_dim
            )

        # 3. Timestep Modulation Params and Embedding
        self.prompt_modulation = cross_attn_mod or audio_cross_attn_mod
        # 3.1. Global Timestep Modulation Parameters (except for cross-attention) and timestep + size embedding
        # time_embed and audio_time_embed calculate both the timestep embedding and (global) modulation parameters
        video_time_emb_mod_params = 9 if cross_attn_mod else 6
        audio_time_emb_mod_params = 9 if audio_cross_attn_mod else 6
        self.time_embed = LTX2AdaLayerNormSingle(
            inner_dim, num_mod_params=video_time_emb_mod_params, use_additional_conditions=False
        )
        self.audio_time_embed = LTX2AdaLayerNormSingle(
            audio_inner_dim, num_mod_params=audio_time_emb_mod_params, use_additional_conditions=False
        )
        self.delta_timestep_embedder: Optional[nn.Module] = None
        self.audio_delta_timestep_embedder: Optional[nn.Module] = None
        self.flowmap_deltatime_type: Optional[str] = None
        self.register_buffer("flowmap_delta_emb_gate", torch.tensor([0.25], dtype=torch.float32), persistent=False)
        if deltatime_type is not None:
            self.enable_flowmap_time_conditioning(
                gate_value=0.25 if gate_value is None else float(gate_value),
                deltatime_type=deltatime_type,
            )

        # 3.2. Global Cross Attention Modulation Parameters
        # Used in the audio-to-video and video-to-audio cross attention layers as a global set of modulation params,
        # which are then further modified by per-block modulaton params in each transformer block.
        # There are 2 sets of scale/shift parameters for each modality, 1 each for audio-to-video (a2v) and
        # video-to-audio (v2a) cross attention
        self.av_cross_attn_video_scale_shift = LTX2AdaLayerNormSingle(
            inner_dim, num_mod_params=4, use_additional_conditions=False
        )
        self.av_cross_attn_audio_scale_shift = LTX2AdaLayerNormSingle(
            audio_inner_dim, num_mod_params=4, use_additional_conditions=False
        )
        # Gate param for audio-to-video (a2v) cross attn (where the video is the queries (Q) and the audio is the keys
        # and values (KV))
        self.av_cross_attn_video_a2v_gate = LTX2AdaLayerNormSingle(
            inner_dim, num_mod_params=1, use_additional_conditions=False
        )
        # Gate param for video-to-audio (v2a) cross attn (where the audio is the queries (Q) and the video is the keys
        # and values (KV))
        self.av_cross_attn_audio_v2a_gate = LTX2AdaLayerNormSingle(
            audio_inner_dim, num_mod_params=1, use_additional_conditions=False
        )

        # 3.3. Output Layer Scale/Shift Modulation parameters
        self.scale_shift_table = nn.Parameter(torch.randn(2, inner_dim) / inner_dim**0.5)
        self.audio_scale_shift_table = nn.Parameter(torch.randn(2, audio_inner_dim) / audio_inner_dim**0.5)

        # 3.4. Prompt Scale/Shift Modulation parameters (LTX-2.3)
        if self.prompt_modulation and use_prompt_adaln_single:
            self.prompt_adaln = LTX2AdaLayerNormSingle(inner_dim, num_mod_params=2, use_additional_conditions=False)
            self.audio_prompt_adaln = LTX2AdaLayerNormSingle(
                audio_inner_dim, num_mod_params=2, use_additional_conditions=False
            )
        else:
            self.prompt_adaln = None
            self.audio_prompt_adaln = None

        # 4. Rotary Positional Embeddings (RoPE)
        # Self-Attention
        self.rope = LTX2AudioVideoRotaryPosEmbed(
            dim=inner_dim,
            patch_size=patch_size,
            patch_size_t=patch_size_t,
            base_num_frames=pos_embed_max_pos,
            base_height=base_height,
            base_width=base_width,
            scale_factors=vae_scale_factors,
            theta=rope_theta,
            causal_offset=causal_offset,
            modality="video",
            double_precision=rope_double_precision,
            rope_type=rope_type,
            num_attention_heads=num_attention_heads,
        )
        self.audio_rope = LTX2AudioVideoRotaryPosEmbed(
            dim=audio_inner_dim,
            patch_size=audio_patch_size,
            patch_size_t=audio_patch_size_t,
            base_num_frames=audio_pos_embed_max_pos,
            sampling_rate=audio_sampling_rate,
            hop_length=audio_hop_length,
            scale_factors=[audio_scale_factor],
            theta=rope_theta,
            causal_offset=causal_offset,
            modality="audio",
            double_precision=rope_double_precision,
            rope_type=rope_type,
            num_attention_heads=audio_num_attention_heads,
        )

        # Audio-to-Video, Video-to-Audio Cross-Attention
        cross_attn_pos_embed_max_pos = max(pos_embed_max_pos, audio_pos_embed_max_pos)
        self.cross_attn_rope = LTX2AudioVideoRotaryPosEmbed(
            dim=audio_cross_attention_dim,
            patch_size=patch_size,
            patch_size_t=patch_size_t,
            base_num_frames=cross_attn_pos_embed_max_pos,
            base_height=base_height,
            base_width=base_width,
            theta=rope_theta,
            causal_offset=causal_offset,
            modality="video",
            double_precision=rope_double_precision,
            rope_type=rope_type,
            num_attention_heads=num_attention_heads,
        )
        self.cross_attn_audio_rope = LTX2AudioVideoRotaryPosEmbed(
            dim=audio_cross_attention_dim,
            patch_size=audio_patch_size,
            patch_size_t=audio_patch_size_t,
            base_num_frames=cross_attn_pos_embed_max_pos,
            sampling_rate=audio_sampling_rate,
            hop_length=audio_hop_length,
            theta=rope_theta,
            causal_offset=causal_offset,
            modality="audio",
            double_precision=rope_double_precision,
            rope_type=rope_type,
            num_attention_heads=audio_num_attention_heads,
        )

        # 5. Transformer Blocks
        self.transformer_blocks = nn.ModuleList(
            [
                LTX2VideoTransformerBlock(
                    dim=inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    cross_attention_dim=cross_attention_dim,
                    audio_dim=audio_inner_dim,
                    audio_num_attention_heads=audio_num_attention_heads,
                    audio_attention_head_dim=audio_attention_head_dim,
                    audio_cross_attention_dim=audio_cross_attention_dim,
                    video_gated_attn=gated_attn,
                    video_cross_attn_adaln=cross_attn_mod,
                    audio_gated_attn=audio_gated_attn,
                    audio_cross_attn_adaln=audio_cross_attn_mod,
                    qk_norm=qk_norm,
                    activation_fn=activation_fn,
                    attention_bias=attention_bias,
                    attention_out_bias=attention_out_bias,
                    eps=norm_eps,
                    elementwise_affine=norm_elementwise_affine,
                    rope_type=rope_type,
                    perturbed_attn=perturbed_attn,
                    ff_bias=ff_bias,
                    audio_ff_bias=audio_ff_bias,
                )
                for _ in range(num_layers)
            ]
        )

        # 6. Output layers
        self.norm_out = nn.LayerNorm(inner_dim, eps=1e-6, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim, out_channels)

        self.audio_norm_out = nn.LayerNorm(audio_inner_dim, eps=1e-6, elementwise_affine=False)
        self.audio_proj_out = nn.Linear(audio_inner_dim, audio_out_channels)

        self.gradient_checkpointing = False
        self.gradient_checkpointing_backend = "torch"
        self.gradient_checkpointing_offload_attention = False
        self.gradient_checkpointing_interval = None
        self.gradient_checkpointing_segment_stride = None
        self.time_sign_embed: Optional[nn.Embedding] = None
        self.audio_time_sign_embed: Optional[nn.Embedding] = None
        if enable_time_sign_embed:
            self.time_sign_embed = nn.Embedding(2, inner_dim)
            self.audio_time_sign_embed = nn.Embedding(2, audio_inner_dim)
            nn.init.zeros_(self.time_sign_embed.weight)
            nn.init.zeros_(self.audio_time_sign_embed.weight)

        # TREAD and Musubi support
        self._tread_router: Optional[TREADRouter] = None
        self._tread_routes: Optional[List[Dict[str, Any]]] = None
        self._musubi_block_swap = MusubiBlockSwapManager.build(
            depth=num_layers,
            blocks_to_swap=musubi_blocks_to_swap,
            swap_device=musubi_block_swap_device,
            logger=logger,
        )

    def fuse_qkv_projections(self, preferred_backend: Optional[str] = None):
        for module in self.modules():
            if isinstance(module, LTX2Attention):
                module.fuse_projections()
            processor = getattr(module, "processor", None)
            if processor is not None and hasattr(processor, "_packed_attention_backend"):
                processor._packed_attention_backend = preferred_backend

    def unfuse_qkv_projections(self):
        for module in self.modules():
            if isinstance(module, LTX2Attention):
                module.unfuse_projections()
            processor = getattr(module, "processor", None)
            if processor is not None and hasattr(processor, "_packed_attention_backend"):
                processor._packed_attention_backend = None

    def set_gradient_checkpointing_backend(self, backend: str):
        self.gradient_checkpointing_backend = backend

    def set_gradient_checkpointing_offload_attention(self, enabled: bool):
        self.gradient_checkpointing_offload_attention = bool(enabled)

    def set_gradient_checkpointing_interval(self, interval: int):
        self.gradient_checkpointing_interval = interval

    def set_gradient_checkpointing_segment_stride(self, segment_stride: int | None):
        self.gradient_checkpointing_segment_stride = segment_stride

    def set_router(self, router: TREADRouter, routes: Optional[List[Dict[str, Any]]] = None):
        """Attach a TREAD router and route definitions."""
        self._tread_router = router
        self._tread_routes = routes

    def enable_flowmap_time_conditioning(self, gate_value: float = 0.25, deltatime_type: str = "r") -> None:
        self.flowmap_deltatime_type = validate_flowmap_deltatime_type(deltatime_type, model_name="LTXVideo2")
        if self.delta_timestep_embedder is None:
            self.delta_timestep_embedder = clone_flowmap_embedder(self.time_embed.emb.timestep_embedder)
        if self.audio_delta_timestep_embedder is None:
            self.audio_delta_timestep_embedder = clone_flowmap_embedder(self.audio_time_embed.emb.timestep_embedder)
        set_flowmap_gate(self, gate_value)
        register_flowmap_config(self, gate_value, deltatime_type)

    def _prepare_flowmap_time_embedding(
        self,
        embedding_module: LTX2AdaLayerNormSingle,
        delta_timestep_embedder: Optional[nn.Module],
        timestep: torch.Tensor,
        *,
        batch_size: int,
        hidden_dtype: torch.dtype,
        r_timestep: Optional[torch.Tensor],
        model_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if r_timestep is None:
            return embedding_module(
                timestep.flatten(),
                batch_size=batch_size,
                hidden_dtype=hidden_dtype,
            )
        if delta_timestep_embedder is None or self.flowmap_deltatime_type is None:
            raise ValueError(
                f"{model_name} FlowMap conditioning requires `enable_flowmap_time_conditioning()` before training."
            )

        emb = embedding_module.emb
        timestep_flat = timestep.flatten()
        timesteps_proj = emb.time_proj(timestep_flat)
        embedded_timestep = emb.timestep_embedder(timesteps_proj.to(dtype=hidden_dtype))
        delta_timestep = prepare_flowmap_delta_timestep(
            timestep,
            r_timestep,
            self.flowmap_deltatime_type,
            model_name=model_name,
        )
        delta_proj = emb.time_proj(delta_timestep.flatten())
        delta_emb = delta_timestep_embedder(delta_proj.to(dtype=hidden_dtype))
        embedded_timestep = blend_flowmap_embeddings(
            embedded_timestep,
            delta_emb,
            self.flowmap_delta_emb_gate,
        )
        return embedding_module.linear(embedding_module.silu(embedded_timestep)), embedded_timestep

    @staticmethod
    def _route_rope(rope, info, keep_len: int):
        if rope is None:
            return None

        def _route_one(r: torch.Tensor) -> torch.Tensor:
            if r.dim() == 2:
                r = r.unsqueeze(0).expand(info.ids_shuffle.shape[0], -1, -1)
            if r.dim() == 3:
                gather_idx = info.ids_shuffle.unsqueeze(-1).expand_as(r)
                routed = torch.take_along_dim(r, gather_idx, dim=1)
                return routed[:, :keep_len, :]
            if r.dim() == 4:
                gather_idx = info.ids_shuffle[:, None, :, None].expand(r.shape[0], r.shape[1], r.shape[2], r.shape[3])
                routed = torch.take_along_dim(r, gather_idx, dim=2)
                return routed[:, :, :keep_len, :]
            raise ValueError(f"Unexpected rotary embedding shape for routing: {r.shape}")

        if isinstance(rope, tuple):
            return tuple(_route_one(r) for r in rope)
        return _route_one(rope)

    @staticmethod
    def _rope_to_dtype(rope, dtype: torch.dtype):
        if rope is None:
            return None
        if isinstance(rope, tuple):
            return tuple(r.to(dtype=dtype) for r in rope)
        return rope.to(dtype=dtype)

    def _tokens_per_latent_frame(self, height: int, width: int) -> int:
        patch_size = int(self.config.patch_size)
        return max((height // patch_size) * (width // patch_size), 1)

    def _keyframes_abs_pos_mask(
        self,
        video_coords: torch.Tensor,
        *,
        hidden_sequence_length: int,
        height: int,
        width: int,
        generated_keyframes: Optional[Dict[str, Any]],
    ) -> torch.Tensor:
        if video_coords.ndim != 4 or video_coords.shape[1] < 1 or video_coords.shape[-1] < 1:
            raise ValueError(f"Expected video_coords with shape [batch, dims, tokens, 2], got {tuple(video_coords.shape)}.")
        mask = video_coords[:, 0, :, 0] == 0
        if mask.shape[1] != hidden_sequence_length:
            raise ValueError(
                f"Keyframe position mask length {mask.shape[1]} does not match video token length "
                f"{hidden_sequence_length}."
            )

        if generated_keyframes is not None:
            tokens_per_frame = self._tokens_per_latent_frame(height, width)
            recorded_tokens_per_frame = int(generated_keyframes["tokens_per_frame"])
            if recorded_tokens_per_frame != tokens_per_frame:
                raise ValueError(
                    f"The generated keyframes were recorded at {recorded_tokens_per_frame} tokens per latent frame, "
                    f"but this latent has {tokens_per_frame}."
                )
            first_token = int(generated_keyframes["first_latent_frame"]) * tokens_per_frame
            num_slot_tokens = int(generated_keyframes["num_keyframes"]) * tokens_per_frame
            end_token = first_token + num_slot_tokens
            if first_token < 0 or end_token > hidden_sequence_length:
                raise ValueError(
                    f"Generated keyframe token span [{first_token}, {end_token}) is outside the "
                    f"{hidden_sequence_length}-token video sequence."
                )
            mask[:, first_token:end_token] = True
        return mask

    def _apply_keyframes_abs_pos_embedding(
        self,
        hidden_states: torch.Tensor,
        video_coords: Optional[torch.Tensor],
        *,
        height: Optional[int],
        width: Optional[int],
        generated_keyframes: Optional[Dict[str, Any]],
    ) -> torch.Tensor:
        if self.keyframes_abs_pos_embedding is None:
            return hidden_states
        if video_coords is None or height is None or width is None:
            raise ValueError("LTX-2 keyframe absolute-position embeddings require video_coords, height, and width.")
        mask = self._keyframes_abs_pos_mask(
            video_coords,
            hidden_sequence_length=hidden_states.shape[1],
            height=height,
            width=width,
            generated_keyframes=generated_keyframes,
        )
        embedding = self.keyframes_abs_pos_embedding.to(device=hidden_states.device, dtype=hidden_states.dtype)
        return hidden_states + mask.unsqueeze(-1).to(hidden_states.dtype) * embedding

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        audio_encoder_hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        r_timestep: Optional[torch.Tensor] = None,
        audio_timestep: Optional[torch.LongTensor] = None,
        sigma: Optional[torch.Tensor] = None,
        audio_sigma: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        audio_encoder_attention_mask: Optional[torch.Tensor] = None,
        self_attention_mask: Optional[torch.Tensor] = None,
        audio_self_attention_mask: Optional[torch.Tensor] = None,
        a2v_cross_attention_mask: Optional[torch.Tensor] = None,
        v2a_cross_attention_mask: Optional[torch.Tensor] = None,
        num_frames: Optional[int] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        fps: float = 25.0,
        audio_num_frames: Optional[int] = None,
        video_coords: Optional[torch.Tensor] = None,
        audio_coords: Optional[torch.Tensor] = None,
        audio_only: bool = False,
        use_cross_timestep: bool = False,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        force_keep_mask: Optional[torch.Tensor] = None,
        generated_keyframes: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
        output_hidden_states: bool = False,
        hidden_state_layer: Optional[int] = None,
        hidden_states_buffer: Optional[dict] = None,
        timestep_sign: Optional[torch.Tensor] = None,
        grounding_kwargs: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """
        Forward pass for LTX-2.0 audiovisual video transformer.

        Args:
            hidden_states (`torch.Tensor`):
                Input patchified video latents of shape (batch_size, num_video_tokens, in_channels).
            audio_hidden_states (`torch.Tensor`):
                Input patchified audio latents of shape (batch_size, num_audio_tokens, audio_in_channels).
            encoder_hidden_states (`torch.Tensor`):
                Input text embeddings of shape TODO.
            TODO for the rest.

        Returns:
            `AudioVisualModelOutput` or `tuple`:
                If `return_dict` is `True`, returns a structured output of type `AudioVisualModelOutput`, otherwise a
                `tuple` is returned where the first element is the denoised video latent patch sequence and the second
                element is the denoised audio latent patch sequence.
        """
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
            stg_self_attn_blocks = tuple(attention_kwargs.pop("stg_self_attn_blocks", ()))
            use_a2v_cross_attention = bool(attention_kwargs.pop("a2v_cross_attn", True))
            use_v2a_cross_attention = bool(attention_kwargs.pop("v2a_cross_attn", True))
            generated_keyframes = attention_kwargs.pop("generated_keyframes", generated_keyframes)
        else:
            lora_scale = 1.0
            stg_self_attn_blocks = ()
            use_a2v_cross_attention = True
            use_v2a_cross_attention = True

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logger.warning("Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective.")

        if audio_only:
            if output_hidden_states:
                raise ValueError("Audio-only mode does not support output_hidden_states.")
            if force_keep_mask is not None:
                raise ValueError("Audio-only mode does not support force_keep_mask.")

            if audio_encoder_attention_mask is not None and audio_encoder_attention_mask.ndim == 2:
                audio_encoder_attention_mask = (1 - audio_encoder_attention_mask.to(audio_hidden_states.dtype)) * -10000.0
                audio_encoder_attention_mask = audio_encoder_attention_mask.unsqueeze(1)

            batch_size = audio_hidden_states.size(0)
            if audio_coords is None:
                audio_coords = self.audio_rope.prepare_audio_coords(batch_size, audio_num_frames, audio_hidden_states.device)
            audio_rotary_emb = self.audio_rope(audio_coords, device=audio_hidden_states.device)

            audio_hidden_states = self.audio_proj_in(audio_hidden_states)
            audio_base_timestep = audio_timestep if audio_timestep is not None else timestep
            temb_audio, audio_embedded_timestep = self._prepare_flowmap_time_embedding(
                self.audio_time_embed,
                self.audio_delta_timestep_embedder,
                audio_base_timestep,
                batch_size=batch_size,
                hidden_dtype=audio_hidden_states.dtype,
                r_timestep=r_timestep,
                model_name="LTXVideo2 audio",
            )
            temb_audio = temb_audio.view(batch_size, -1, temb_audio.size(-1))
            audio_embedded_timestep = audio_embedded_timestep.view(batch_size, -1, audio_embedded_timestep.size(-1))
            if timestep_sign is not None:
                if self.audio_time_sign_embed is None:
                    raise ValueError(
                        "timestep_sign was provided but the model was loaded without `enable_time_sign_embed=True`. "
                        "Enable TwinFlow (or load a TwinFlow-compatible checkpoint) to use signed-timestep conditioning."
                    )
                sign_idx = (timestep_sign.view(-1) < 0).long().to(device=audio_hidden_states.device)
                audio_sign_emb = self.audio_time_sign_embed(sign_idx).to(
                    dtype=audio_embedded_timestep.dtype, device=audio_hidden_states.device
                )
                audio_sign_emb = audio_sign_emb.view(batch_size, 1, -1).expand_as(audio_embedded_timestep)
                audio_embedded_timestep = audio_embedded_timestep + audio_sign_emb

            temb_prompt_audio = None
            if self.prompt_modulation:
                audio_sigma = audio_sigma if audio_sigma is not None else sigma
                if audio_sigma is None:
                    audio_sigma = audio_timestep if audio_timestep is not None else timestep
                if self.audio_prompt_adaln is not None:
                    temb_prompt_audio, _ = self.audio_prompt_adaln(
                        _ltx2_prompt_timesteps(audio_sigma, batch_size, "audio prompt"),
                        batch_size=batch_size,
                        hidden_dtype=audio_hidden_states.dtype,
                    )
                else:
                    temb_prompt_audio = audio_hidden_states.new_zeros(batch_size, 1, 2 * audio_hidden_states.shape[-1])
                temb_prompt_audio = temb_prompt_audio.view(batch_size, -1, temb_prompt_audio.size(-1))

            if self.config.use_prompt_embeddings:
                audio_encoder_hidden_states = self.audio_caption_projection(audio_encoder_hidden_states)
                audio_encoder_hidden_states = audio_encoder_hidden_states.view(batch_size, -1, audio_hidden_states.size(-1))

            grad_enabled = torch.is_grad_enabled()
            musubi_manager = self._musubi_block_swap
            musubi_offload_active = False
            if musubi_manager is not None:
                musubi_offload_active = musubi_manager.activate(self.transformer_blocks, hidden_states.device, grad_enabled)

            for block_idx, block in enumerate(self.transformer_blocks):
                checkpoint_this_block = torch.is_grad_enabled() and self.gradient_checkpointing
                if musubi_offload_active and musubi_manager.is_managed_block(block_idx):
                    musubi_manager.stream_in(block, hidden_states.device, checkpointed=checkpoint_this_block)

                if checkpoint_this_block:
                    checkpoint_kwargs = {"use_reentrant": False, **_transformerengine_checkpoint_kwargs(block)}
                    hidden_states, audio_hidden_states = simpletuner_checkpoint(
                        block,
                        hidden_states,
                        audio_hidden_states,
                        audio_encoder_hidden_states,
                        audio_encoder_hidden_states,
                        temb_audio,
                        temb_audio,
                        temb_audio,
                        temb_audio,
                        temb_audio,
                        temb_audio,
                        None,
                        temb_prompt_audio,
                        None,
                        audio_rotary_emb,
                        None,
                        None,
                        None,
                        audio_encoder_attention_mask,
                        None,
                        audio_self_attention_mask,
                        None,
                        None,
                        True,
                        True,
                        None,
                        None,
                        True,
                        stg_skip_self_attn=block_idx in stg_self_attn_blocks,
                        **checkpoint_kwargs,
                    )
                else:
                    hidden_states, audio_hidden_states = block(
                        hidden_states=hidden_states,
                        audio_hidden_states=audio_hidden_states,
                        encoder_hidden_states=audio_encoder_hidden_states,
                        audio_encoder_hidden_states=audio_encoder_hidden_states,
                        temb=temb_audio,
                        temb_audio=temb_audio,
                        temb_ca_scale_shift=temb_audio,
                        temb_ca_audio_scale_shift=temb_audio,
                        temb_ca_gate=temb_audio,
                        temb_ca_audio_gate=temb_audio,
                        temb_prompt=None,
                        temb_prompt_audio=temb_prompt_audio,
                        video_rotary_emb=None,
                        audio_rotary_emb=audio_rotary_emb,
                        ca_video_rotary_emb=None,
                        ca_audio_rotary_emb=None,
                        encoder_attention_mask=None,
                        audio_encoder_attention_mask=audio_encoder_attention_mask,
                        audio_self_attention_mask=audio_self_attention_mask,
                        use_a2v_cross_attention=True,
                        use_v2a_cross_attention=True,
                        audio_only=True,
                        stg_skip_self_attn=block_idx in stg_self_attn_blocks,
                    )

                if musubi_offload_active and musubi_manager.is_managed_block(block_idx):
                    musubi_manager.stream_out(block)

            audio_scale_shift_values = (
                self.audio_scale_shift_table[None, None].to(audio_embedded_timestep.device)
                + audio_embedded_timestep[:, :, None]
            )
            audio_shift, audio_scale = audio_scale_shift_values[:, :, 0], audio_scale_shift_values[:, :, 1]

            audio_hidden_states = self.audio_norm_out(audio_hidden_states)
            audio_hidden_states = audio_hidden_states * (1 + audio_scale) + audio_shift
            audio_output = self.audio_proj_out(audio_hidden_states)
            output = hidden_states.new_zeros(hidden_states.shape[0], hidden_states.shape[1], self.proj_out.out_features)

            if USE_PEFT_BACKEND:
                unscale_lora_layers(self, lora_scale)

            if not return_dict:
                return (output, audio_output)
            return AudioVisualModelOutput(sample=output, audio_sample=audio_output)

        # Determine timestep for audio.
        audio_timestep_uses_video_timestep = audio_timestep is None
        audio_timestep = audio_timestep if audio_timestep is not None else timestep
        audio_sigma = audio_sigma if audio_sigma is not None else sigma

        # convert encoder_attention_mask to a bias the same way we do for attention_mask
        if encoder_attention_mask is not None and encoder_attention_mask.ndim == 2:
            encoder_attention_mask = (1 - encoder_attention_mask.to(hidden_states.dtype)) * -10000.0
            encoder_attention_mask = encoder_attention_mask.unsqueeze(1)

        if audio_encoder_attention_mask is not None and audio_encoder_attention_mask.ndim == 2:
            audio_encoder_attention_mask = (1 - audio_encoder_attention_mask.to(audio_hidden_states.dtype)) * -10000.0
            audio_encoder_attention_mask = audio_encoder_attention_mask.unsqueeze(1)

        batch_size = hidden_states.size(0)
        post_patch_num_frames = None
        post_patch_height = None
        post_patch_width = None
        expected_tokens = None
        if num_frames is not None and height is not None and width is not None:
            post_patch_num_frames = num_frames // self.config.patch_size_t
            post_patch_height = height // self.config.patch_size
            post_patch_width = width // self.config.patch_size
            expected_tokens = post_patch_num_frames * post_patch_height * post_patch_width
        elif output_hidden_states:
            raise ValueError("CREPA hidden-state capture requires num_frames, height, and width inputs.")

        # 1. Prepare RoPE positional embeddings
        if video_coords is None:
            video_coords = self.rope.prepare_video_coords(
                batch_size, num_frames, height, width, hidden_states.device, fps=fps
            )
        if audio_coords is None:
            audio_coords = self.audio_rope.prepare_audio_coords(batch_size, audio_num_frames, audio_hidden_states.device)

        video_rotary_emb = self._rope_to_dtype(
            self.rope(video_coords, fps=fps, device=hidden_states.device), hidden_states.dtype
        )
        audio_rotary_emb = self._rope_to_dtype(
            self.audio_rope(audio_coords, device=audio_hidden_states.device), audio_hidden_states.dtype
        )

        video_cross_attn_rotary_emb = self._rope_to_dtype(
            self.cross_attn_rope(video_coords[:, 0:1, :], device=hidden_states.device), hidden_states.dtype
        )
        audio_cross_attn_rotary_emb = self._rope_to_dtype(
            self.cross_attn_audio_rope(audio_coords[:, 0:1, :], device=audio_hidden_states.device),
            audio_hidden_states.dtype,
        )

        # 2. Patchify input projections
        hidden_states = self.proj_in(hidden_states)
        hidden_states = self._apply_keyframes_abs_pos_embedding(
            hidden_states,
            video_coords,
            height=height,
            width=width,
            generated_keyframes=generated_keyframes,
        )
        audio_hidden_states = self.audio_proj_in(audio_hidden_states)

        # 3. Prepare timestep embeddings and modulation parameters
        timestep_cross_attn_gate_scale_factor = (
            self.config.cross_attn_timestep_scale_multiplier / self.config.timestep_scale_multiplier
        )

        # 3.1. Prepare global modality (video and audio) timestep embedding and modulation parameters
        # temb is used in the transformer blocks (as expected), while embedded_timestep is used for the output layer
        # modulation with scale_shift_table (and similarly for audio)
        temb, embedded_timestep = self._prepare_flowmap_time_embedding(
            self.time_embed,
            self.delta_timestep_embedder,
            timestep,
            batch_size=batch_size,
            hidden_dtype=hidden_states.dtype,
            r_timestep=r_timestep,
            model_name="LTXVideo2",
        )
        temb = temb.view(batch_size, -1, temb.size(-1))
        embedded_timestep = embedded_timestep.view(batch_size, -1, embedded_timestep.size(-1))

        temb_audio, audio_embedded_timestep = self._prepare_flowmap_time_embedding(
            self.audio_time_embed,
            self.audio_delta_timestep_embedder,
            audio_timestep,
            batch_size=batch_size,
            hidden_dtype=audio_hidden_states.dtype,
            r_timestep=r_timestep if audio_timestep_uses_video_timestep else None,
            model_name="LTXVideo2 audio",
        )
        temb_audio = temb_audio.view(batch_size, -1, temb_audio.size(-1))
        audio_embedded_timestep = audio_embedded_timestep.view(batch_size, -1, audio_embedded_timestep.size(-1))
        if self.prompt_modulation:
            if sigma is None:
                sigma = timestep
            if audio_sigma is None:
                audio_sigma = sigma
            if self.prompt_adaln is not None:
                temb_prompt, _ = self.prompt_adaln(
                    _ltx2_prompt_timesteps(sigma, batch_size, "video prompt"),
                    batch_size=batch_size,
                    hidden_dtype=hidden_states.dtype,
                )
            else:
                temb_prompt = hidden_states.new_zeros(batch_size, 1, 2 * hidden_states.shape[-1])
            if self.audio_prompt_adaln is not None:
                temb_prompt_audio, _ = self.audio_prompt_adaln(
                    _ltx2_prompt_timesteps(audio_sigma, batch_size, "audio prompt"),
                    batch_size=batch_size,
                    hidden_dtype=audio_hidden_states.dtype,
                )
            else:
                temb_prompt_audio = audio_hidden_states.new_zeros(batch_size, 1, 2 * audio_hidden_states.shape[-1])
            temb_prompt = temb_prompt.view(batch_size, -1, temb_prompt.size(-1))
            temb_prompt_audio = temb_prompt_audio.view(batch_size, -1, temb_prompt_audio.size(-1))
        else:
            temb_prompt = temb_prompt_audio = None
        if timestep_sign is not None:
            if self.time_sign_embed is None or self.audio_time_sign_embed is None:
                raise ValueError(
                    "timestep_sign was provided but the model was loaded without `enable_time_sign_embed=True`. "
                    "Enable TwinFlow (or load a TwinFlow-compatible checkpoint) to use signed-timestep conditioning."
                )
            sign_idx = (timestep_sign.view(-1) < 0).long().to(device=hidden_states.device)
            sign_emb = self.time_sign_embed(sign_idx).to(dtype=embedded_timestep.dtype, device=hidden_states.device)
            sign_emb = sign_emb.view(batch_size, 1, -1).expand_as(embedded_timestep)
            embedded_timestep = embedded_timestep + sign_emb

            audio_sign_emb = self.audio_time_sign_embed(sign_idx).to(
                dtype=audio_embedded_timestep.dtype, device=audio_hidden_states.device
            )
            audio_sign_emb = audio_sign_emb.view(batch_size, 1, -1).expand_as(audio_embedded_timestep)
            audio_embedded_timestep = audio_embedded_timestep + audio_sign_emb

        # 3.2. Prepare global modality cross attention modulation parameters
        video_ca_timestep = audio_sigma.flatten() if use_cross_timestep and audio_sigma is not None else timestep.flatten()
        video_cross_attn_scale_shift, _ = self.av_cross_attn_video_scale_shift(
            video_ca_timestep,
            batch_size=batch_size,
            hidden_dtype=hidden_states.dtype,
        )
        video_cross_attn_a2v_gate, _ = self.av_cross_attn_video_a2v_gate(
            video_ca_timestep * timestep_cross_attn_gate_scale_factor,
            batch_size=batch_size,
            hidden_dtype=hidden_states.dtype,
        )
        video_cross_attn_scale_shift = video_cross_attn_scale_shift.view(
            batch_size, -1, video_cross_attn_scale_shift.shape[-1]
        )
        video_cross_attn_a2v_gate = video_cross_attn_a2v_gate.view(batch_size, -1, video_cross_attn_a2v_gate.shape[-1])

        audio_ca_timestep = sigma.flatten() if use_cross_timestep and sigma is not None else audio_timestep.flatten()
        audio_cross_attn_scale_shift, _ = self.av_cross_attn_audio_scale_shift(
            audio_ca_timestep,
            batch_size=batch_size,
            hidden_dtype=audio_hidden_states.dtype,
        )
        audio_cross_attn_v2a_gate, _ = self.av_cross_attn_audio_v2a_gate(
            audio_ca_timestep * timestep_cross_attn_gate_scale_factor,
            batch_size=batch_size,
            hidden_dtype=audio_hidden_states.dtype,
        )
        audio_cross_attn_scale_shift = audio_cross_attn_scale_shift.view(
            batch_size, -1, audio_cross_attn_scale_shift.shape[-1]
        )
        audio_cross_attn_v2a_gate = audio_cross_attn_v2a_gate.view(batch_size, -1, audio_cross_attn_v2a_gate.shape[-1])

        # 4. Prepare prompt embeddings
        if self.config.use_prompt_embeddings:
            encoder_hidden_states = self.caption_projection(encoder_hidden_states)
            encoder_hidden_states = encoder_hidden_states.view(batch_size, -1, hidden_states.size(-1))

            audio_encoder_hidden_states = self.audio_caption_projection(audio_encoder_hidden_states)
            audio_encoder_hidden_states = audio_encoder_hidden_states.view(batch_size, -1, audio_hidden_states.size(-1))

        routes = self._tread_routes or []
        router = self._tread_router
        use_routing = self.training and len(routes) > 0 and torch.is_grad_enabled()
        route_ptr = 0
        routing_now = False
        tread_mask_info = None
        saved_tokens = None
        current_video_rotary_emb = video_rotary_emb
        current_ca_video_rotary_emb = video_cross_attn_rotary_emb

        parallel_config = getattr(self, "_parallel_config", None)
        if getattr(parallel_config, "context_parallel_config", None) is not None:
            video_sequence_length = hidden_states.shape[1]
            audio_sequence_length = audio_hidden_states.shape[1]
            temb = _ltx2_shard_cp_tensor(temb, video_sequence_length, parallel_config)
            embedded_timestep = _ltx2_shard_cp_tensor(embedded_timestep, video_sequence_length, parallel_config)
            temb_prompt = _ltx2_shard_cp_tensor(temb_prompt, video_sequence_length, parallel_config)
            video_cross_attn_scale_shift = _ltx2_shard_cp_tensor(
                video_cross_attn_scale_shift, video_sequence_length, parallel_config
            )
            video_cross_attn_a2v_gate = _ltx2_shard_cp_tensor(
                video_cross_attn_a2v_gate, video_sequence_length, parallel_config
            )
            current_video_rotary_emb = _ltx2_shard_cp_rope(current_video_rotary_emb, video_sequence_length, parallel_config)
            current_ca_video_rotary_emb = _ltx2_shard_cp_rope(
                current_ca_video_rotary_emb, video_sequence_length, parallel_config
            )

            temb_audio = _ltx2_shard_cp_tensor(temb_audio, audio_sequence_length, parallel_config)
            audio_embedded_timestep = _ltx2_shard_cp_tensor(audio_embedded_timestep, audio_sequence_length, parallel_config)
            audio_cross_attn_scale_shift = _ltx2_shard_cp_tensor(
                audio_cross_attn_scale_shift, audio_sequence_length, parallel_config
            )
            audio_cross_attn_v2a_gate = _ltx2_shard_cp_tensor(
                audio_cross_attn_v2a_gate, audio_sequence_length, parallel_config
            )
            audio_rotary_emb = _ltx2_shard_cp_rope(audio_rotary_emb, audio_sequence_length, parallel_config)
            audio_cross_attn_rotary_emb = _ltx2_shard_cp_rope(
                audio_cross_attn_rotary_emb, audio_sequence_length, parallel_config
            )

        if routes:
            total_layers = len(self.transformer_blocks)

            def _to_pos(idx: int) -> int:
                return idx if idx >= 0 else total_layers + idx

            routes = [
                {
                    **r,
                    "start_layer_idx": _to_pos(r["start_layer_idx"]),
                    "end_layer_idx": _to_pos(r["end_layer_idx"]),
                }
                for r in routes
            ]

        if use_routing and router is None:
            raise ValueError("TREAD routing requested but no router has been configured. Call set_router before training.")

        if use_routing and force_keep_mask is not None:
            if force_keep_mask.dim() > 2:
                force_keep_mask = force_keep_mask.view(force_keep_mask.shape[0], -1)
            expected = expected_tokens or hidden_states.shape[1]
            if force_keep_mask.numel() == force_keep_mask.shape[0] * expected and force_keep_mask.shape[1] != expected:
                force_keep_mask = force_keep_mask.view(force_keep_mask.shape[0], expected)
            if force_keep_mask.shape[1] != expected:
                raise ValueError(
                    f"force_keep_mask has sequence length {force_keep_mask.shape[1]}, expected {expected} tokens."
                )
            force_keep_mask = force_keep_mask.to(device=hidden_states.device, dtype=torch.bool)

        attention_masks_prepared = not use_routing
        flash_attention_metadata = None
        if attention_masks_prepared:
            first_block = self.transformer_blocks[0]

            def prepare_mask(attn, mask, sequence_length, parallel_config=None):
                if mask is None:
                    return None
                return _ltx2_prepare_attention_mask(attn, mask, sequence_length, batch_size, parallel_config)

            self_attention_mask = prepare_mask(
                first_block.attn1,
                self_attention_mask,
                hidden_states.shape[1],
                getattr(first_block.attn1.processor, "_parallel_config", None),
            )
            audio_self_attention_mask = prepare_mask(
                first_block.audio_attn1,
                audio_self_attention_mask,
                audio_hidden_states.shape[1],
                getattr(first_block.audio_attn1.processor, "_parallel_config", None),
            )
            encoder_attention_mask = prepare_mask(
                first_block.attn2,
                encoder_attention_mask,
                encoder_hidden_states.shape[1],
            )
            audio_encoder_attention_mask = prepare_mask(
                first_block.audio_attn2,
                audio_encoder_attention_mask,
                audio_encoder_hidden_states.shape[1],
            )
            a2v_cross_attention_mask = prepare_mask(
                first_block.audio_to_video_attn,
                a2v_cross_attention_mask,
                audio_hidden_states.shape[1],
            )
            v2a_cross_attention_mask = prepare_mask(
                first_block.video_to_audio_attn,
                v2a_cross_attention_mask,
                hidden_states.shape[1],
            )

            attention_processors = (
                first_block.attn1.processor,
                first_block.audio_attn1.processor,
                first_block.attn2.processor,
                first_block.audio_attn2.processor,
                first_block.audio_to_video_attn.processor,
                first_block.video_to_audio_attn.processor,
            )
            use_prepared_flash_attention = all(
                _ltx2_active_attention_backend(getattr(processor, "_attention_backend", None))
                == AttentionBackendName.FLASH_VARLEN_HUB
                for processor in attention_processors
            ) and all(getattr(processor, "_parallel_config", None) is None for processor in attention_processors)
            if use_prepared_flash_attention:
                if not torch.compiler.is_compiling():
                    _maybe_download_kernel_for_backend(AttentionBackendName.FLASH_VARLEN_HUB)

                def prepare_flash_metadata(mask, seq_len_q, seq_len_kv):
                    return _ltx2_prepare_flash_attention_metadata(
                        mask,
                        batch_size,
                        seq_len_q,
                        seq_len_kv,
                        hidden_states.device,
                    )

                video_sequence_length = hidden_states.shape[1]
                audio_sequence_length = audio_hidden_states.shape[1]
                flash_attention_metadata = LTX2FlashAttentionMetadataSet(
                    video_self=prepare_flash_metadata(self_attention_mask, video_sequence_length, video_sequence_length),
                    audio_self=prepare_flash_metadata(
                        audio_self_attention_mask, audio_sequence_length, audio_sequence_length
                    ),
                    video_text=prepare_flash_metadata(
                        encoder_attention_mask, video_sequence_length, encoder_hidden_states.shape[1]
                    ),
                    audio_text=prepare_flash_metadata(
                        audio_encoder_attention_mask, audio_sequence_length, audio_encoder_hidden_states.shape[1]
                    ),
                    audio_to_video=prepare_flash_metadata(
                        a2v_cross_attention_mask, video_sequence_length, audio_sequence_length
                    ),
                    video_to_audio=prepare_flash_metadata(
                        v2a_cross_attention_mask, audio_sequence_length, video_sequence_length
                    ),
                )

        # GLIGEN grounding (allow tunneling through attention kwargs for pipeline inference)
        if grounding_kwargs is None:
            grounding_kwargs = (attention_kwargs or {}).get("_grounding_kwargs")
        grounding_objs = None
        if hasattr(self, "position_net") and grounding_kwargs is not None:
            grounding_objs = self.position_net(**grounding_kwargs)

        # 5. Run transformer blocks
        grad_enabled = torch.is_grad_enabled()
        musubi_manager = self._musubi_block_swap
        musubi_offload_active = False
        if musubi_manager is not None:
            musubi_offload_active = musubi_manager.activate(self.transformer_blocks, hidden_states.device, grad_enabled)

        use_segmented_checkpointing = (
            grad_enabled
            and self.gradient_checkpointing
            and self.gradient_checkpointing_interval is not None
            and self.gradient_checkpointing_interval > 1
            and not self.gradient_checkpointing_backend.endswith("-ffn")
            and not use_routing
            and not musubi_offload_active
            and grounding_objs is None
            and hidden_states_buffer is None
            and not output_hidden_states
        )
        segmented_checkpoint_fn = None
        segmented_checkpoint_kwargs = {"use_reentrant": False}
        if use_segmented_checkpointing:
            if self.gradient_checkpointing_backend.startswith("unsloth"):
                from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                segmented_checkpoint_fn = offloaded_checkpoint
            else:
                segmented_checkpoint_fn = simpletuner_checkpoint

        captured_frame_hidden: Optional[torch.Tensor] = None
        block_loop = self.transformer_blocks
        for block_idx, block in enumerate(block_loop):
            if use_segmented_checkpointing:
                if block_idx != 0:
                    continue

                def run_segmented_block(
                    _idx,
                    block,
                    hidden_states,
                    audio_hidden_states,
                ):
                    return block(
                        hidden_states,
                        audio_hidden_states,
                        encoder_hidden_states,
                        audio_encoder_hidden_states,
                        temb,
                        temb_audio,
                        video_cross_attn_scale_shift,
                        audio_cross_attn_scale_shift,
                        video_cross_attn_a2v_gate,
                        audio_cross_attn_v2a_gate,
                        temb_prompt,
                        temb_prompt_audio,
                        video_rotary_emb,
                        audio_rotary_emb,
                        video_cross_attn_rotary_emb,
                        audio_cross_attn_rotary_emb,
                        encoder_attention_mask,
                        audio_encoder_attention_mask,
                        self_attention_mask,
                        audio_self_attention_mask,
                        a2v_cross_attention_mask,
                        v2a_cross_attention_mask,
                        use_a2v_cross_attention,
                        use_v2a_cross_attention,
                        None,
                        None,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                        stg_skip_self_attn=_idx in stg_self_attn_blocks,
                        attention_masks_prepared=attention_masks_prepared,
                        flash_attention_metadata=flash_attention_metadata,
                    )

                hidden_states, audio_hidden_states = checkpoint_sequential_state(
                    self.transformer_blocks,
                    self.gradient_checkpointing_interval,
                    (hidden_states, audio_hidden_states),
                    run_segmented_block,
                    segmented_checkpoint_fn,
                    segmented_checkpoint_kwargs,
                    segment_stride=self.gradient_checkpointing_segment_stride,
                )
                continue

            if use_routing and route_ptr < len(routes) and block_idx == routes[route_ptr]["start_layer_idx"]:
                mask_ratio = routes[route_ptr]["selection_ratio"]
                tread_mask_info = router.get_mask(
                    hidden_states,
                    mask_ratio=mask_ratio,
                    force_keep=force_keep_mask,
                )
                saved_tokens = hidden_states.clone()
                hidden_states = router.start_route(hidden_states, tread_mask_info)
                current_video_rotary_emb = self._route_rope(
                    video_rotary_emb, tread_mask_info, keep_len=hidden_states.size(1)
                )
                current_ca_video_rotary_emb = self._route_rope(
                    video_cross_attn_rotary_emb, tread_mask_info, keep_len=hidden_states.size(1)
                )
                routing_now = True

            checkpoint_this_block = torch.is_grad_enabled() and self.gradient_checkpointing
            if musubi_offload_active and musubi_manager.is_managed_block(block_idx):
                musubi_manager.stream_in(
                    block,
                    hidden_states.device,
                    checkpointed=checkpoint_this_block and not self.gradient_checkpointing_backend.endswith("-ffn"),
                )

            if checkpoint_this_block:
                if self.gradient_checkpointing_backend.startswith("unsloth"):
                    from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                    checkpoint_fn = offloaded_checkpoint
                else:
                    checkpoint_fn = simpletuner_checkpoint

                def _checkpoint_block(
                    hidden_states,
                    audio_hidden_states,
                    encoder_hidden_states,
                    audio_encoder_hidden_states,
                    temb,
                    temb_audio,
                    video_cross_attn_scale_shift,
                    audio_cross_attn_scale_shift,
                    video_cross_attn_a2v_gate,
                    audio_cross_attn_v2a_gate,
                    temb_prompt,
                    temb_prompt_audio,
                    current_video_rotary_emb,
                    audio_rotary_emb,
                    current_ca_video_rotary_emb,
                    audio_cross_attn_rotary_emb,
                    *,
                    block=block,
                    stg_skip_self_attn=block_idx in stg_self_attn_blocks,
                ):
                    return block(
                        hidden_states,
                        audio_hidden_states,
                        encoder_hidden_states,
                        audio_encoder_hidden_states,
                        temb,
                        temb_audio,
                        video_cross_attn_scale_shift,
                        audio_cross_attn_scale_shift,
                        video_cross_attn_a2v_gate,
                        audio_cross_attn_v2a_gate,
                        temb_prompt,
                        temb_prompt_audio,
                        current_video_rotary_emb,
                        audio_rotary_emb,
                        current_ca_video_rotary_emb,
                        audio_cross_attn_rotary_emb,
                        encoder_attention_mask,
                        audio_encoder_attention_mask,
                        self_attention_mask,
                        audio_self_attention_mask,
                        a2v_cross_attention_mask,
                        v2a_cross_attention_mask,
                        use_a2v_cross_attention,
                        use_v2a_cross_attention,
                        None,
                        None,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                        stg_skip_self_attn=stg_skip_self_attn,
                        attention_masks_prepared=attention_masks_prepared,
                        flash_attention_metadata=flash_attention_metadata,
                    )

                if self.gradient_checkpointing_backend.endswith("-ffn"):
                    hidden_states, audio_hidden_states = block(
                        hidden_states=hidden_states,
                        audio_hidden_states=audio_hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        audio_encoder_hidden_states=audio_encoder_hidden_states,
                        temb=temb,
                        temb_audio=temb_audio,
                        temb_ca_scale_shift=video_cross_attn_scale_shift,
                        temb_ca_audio_scale_shift=audio_cross_attn_scale_shift,
                        temb_ca_gate=video_cross_attn_a2v_gate,
                        temb_ca_audio_gate=audio_cross_attn_v2a_gate,
                        temb_prompt=temb_prompt,
                        temb_prompt_audio=temb_prompt_audio,
                        video_rotary_emb=current_video_rotary_emb,
                        audio_rotary_emb=audio_rotary_emb,
                        ca_video_rotary_emb=current_ca_video_rotary_emb,
                        ca_audio_rotary_emb=audio_cross_attn_rotary_emb,
                        encoder_attention_mask=encoder_attention_mask,
                        audio_encoder_attention_mask=audio_encoder_attention_mask,
                        self_attention_mask=self_attention_mask,
                        audio_self_attention_mask=audio_self_attention_mask,
                        a2v_cross_attention_mask=a2v_cross_attention_mask,
                        v2a_cross_attention_mask=v2a_cross_attention_mask,
                        use_a2v_cross_attention=use_a2v_cross_attention,
                        use_v2a_cross_attention=use_v2a_cross_attention,
                        checkpoint_ffn=True,
                        checkpoint_fn=checkpoint_fn,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                        stg_skip_self_attn=block_idx in stg_self_attn_blocks,
                        attention_masks_prepared=attention_masks_prepared,
                        flash_attention_metadata=flash_attention_metadata,
                    )
                else:
                    checkpoint_kwargs = {"use_reentrant": False}
                    if checkpoint_fn is simpletuner_checkpoint:
                        checkpoint_kwargs.update(_transformerengine_checkpoint_kwargs(block))

                    hidden_states, audio_hidden_states = checkpoint_fn(
                        _checkpoint_block,
                        hidden_states,
                        audio_hidden_states,
                        encoder_hidden_states,
                        audio_encoder_hidden_states,
                        temb,
                        temb_audio,
                        video_cross_attn_scale_shift,
                        audio_cross_attn_scale_shift,
                        video_cross_attn_a2v_gate,
                        audio_cross_attn_v2a_gate,
                        temb_prompt,
                        temb_prompt_audio,
                        current_video_rotary_emb,
                        audio_rotary_emb,
                        current_ca_video_rotary_emb,
                        audio_cross_attn_rotary_emb,
                        **checkpoint_kwargs,
                    )
            else:
                hidden_states, audio_hidden_states = block(
                    hidden_states=hidden_states,
                    audio_hidden_states=audio_hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    audio_encoder_hidden_states=audio_encoder_hidden_states,
                    temb=temb,
                    temb_audio=temb_audio,
                    temb_ca_scale_shift=video_cross_attn_scale_shift,
                    temb_ca_audio_scale_shift=audio_cross_attn_scale_shift,
                    temb_ca_gate=video_cross_attn_a2v_gate,
                    temb_ca_audio_gate=audio_cross_attn_v2a_gate,
                    temb_prompt=temb_prompt,
                    temb_prompt_audio=temb_prompt_audio,
                    video_rotary_emb=current_video_rotary_emb,
                    audio_rotary_emb=audio_rotary_emb,
                    ca_video_rotary_emb=current_ca_video_rotary_emb,
                    ca_audio_rotary_emb=audio_cross_attn_rotary_emb,
                    encoder_attention_mask=encoder_attention_mask,
                    audio_encoder_attention_mask=audio_encoder_attention_mask,
                    self_attention_mask=self_attention_mask,
                    audio_self_attention_mask=audio_self_attention_mask,
                    a2v_cross_attention_mask=a2v_cross_attention_mask,
                    v2a_cross_attention_mask=v2a_cross_attention_mask,
                    use_a2v_cross_attention=use_a2v_cross_attention,
                    use_v2a_cross_attention=use_v2a_cross_attention,
                    offload_attention=self.gradient_checkpointing_offload_attention,
                    stg_skip_self_attn=block_idx in stg_self_attn_blocks,
                    attention_masks_prepared=attention_masks_prepared,
                    flash_attention_metadata=flash_attention_metadata,
                )

            if grounding_objs is not None and hasattr(block, "fuser"):
                hidden_states = apply_grounding_fuser(
                    block.fuser,
                    hidden_states,
                    grounding_objs,
                    tokens_per_frame=post_patch_height * post_patch_width,
                    num_frames=post_patch_num_frames,
                )

            if routing_now and block_idx == routes[route_ptr]["end_layer_idx"]:
                hidden_states = router.end_route(
                    hidden_states,
                    tread_mask_info,
                    original_x=saved_tokens,
                )
                routing_now = False
                route_ptr += 1
                current_video_rotary_emb = video_rotary_emb
                current_ca_video_rotary_emb = video_cross_attn_rotary_emb

            if (
                output_hidden_states
                and not routing_now
                and expected_tokens is not None
                and hidden_states.shape[1] == expected_tokens
                and (hidden_state_layer is None or block_idx == hidden_state_layer)
            ):
                captured_frame_hidden = hidden_states.reshape(
                    batch_size,
                    post_patch_num_frames,
                    post_patch_height * post_patch_width,
                    -1,
                )
                if hidden_state_layer is not None and block_idx == hidden_state_layer:
                    output_hidden_states = False

            if (
                hidden_states_buffer is not None
                and expected_tokens is not None
                and hidden_states.shape[1] == expected_tokens
            ):
                tokens_view = hidden_states.reshape(
                    batch_size,
                    post_patch_num_frames,
                    post_patch_height * post_patch_width,
                    -1,
                )
                _store_hidden_state(hidden_states_buffer, f"layer_{block_idx}", tokens_view)

            if musubi_offload_active and musubi_manager.is_managed_block(block_idx):
                musubi_manager.stream_out(block)

        # 6. Output layers (including unpatchification)
        scale_shift_values = self.scale_shift_table[None, None].to(embedded_timestep.device) + embedded_timestep[:, :, None]
        shift, scale = scale_shift_values[:, :, 0], scale_shift_values[:, :, 1]

        hidden_states = self.norm_out(hidden_states)
        hidden_states = hidden_states * (1 + scale) + shift
        output = self.proj_out(hidden_states)

        audio_scale_shift_values = (
            self.audio_scale_shift_table[None, None].to(audio_embedded_timestep.device) + audio_embedded_timestep[:, :, None]
        )
        audio_shift, audio_scale = audio_scale_shift_values[:, :, 0], audio_scale_shift_values[:, :, 1]

        audio_hidden_states = self.audio_norm_out(audio_hidden_states)
        audio_hidden_states = audio_hidden_states * (1 + audio_scale) + audio_shift
        audio_output = self.audio_proj_out(audio_hidden_states)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            if captured_frame_hidden is None:
                return (output, audio_output)
            return (output, audio_output, captured_frame_hidden)
        result = AudioVisualModelOutput(sample=output, audio_sample=audio_output)
        if captured_frame_hidden is not None:
            result.crepa_hidden_states = captured_frame_hidden
        return result
