# Copyright 2024 Stability AI, The HuggingFace Team, The InstantX Team, and Terminus Research Group and 2025 bghira. All rights reserved.
#
# Originally licensed under the Apache License, Version 2.0 (the "License");
# Updated to "Affero GENERAL PUBLIC LICENSE Version 3, 19 November 2007" via extensive updates to attn_mask usage.

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import FluxTransformer2DModel as OriginalFluxTransformer2DModel
from diffusers.configuration_utils import ConfigMixin
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.models._modeling_parallel import ContextParallelInput, ContextParallelOutput
from diffusers.models.attention import FeedForward
from diffusers.models.attention_processor import Attention, AttentionProcessor
from diffusers.models.embeddings import CombinedTimestepGuidanceTextProjEmbeddings, CombinedTimestepTextProjEmbeddings
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import AdaLayerNormContinuous, AdaLayerNormZero, AdaLayerNormZeroSingle
from diffusers.models.transformers.transformer_flux import FluxPosEmbed
from diffusers.utils import USE_PEFT_BACKEND, is_torch_version, logging, scale_lora_layers, unscale_lora_layers
from diffusers.utils.torch_utils import maybe_allow_in_graph

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

is_flash_attn_available = False
try:
    from flash_attn_interface import flash_attn_func

    is_flash_attn_available = True
except:
    pass

from simpletuner.helpers.models.flowmap import (
    blend_flowmap_embeddings,
    clone_flowmap_embedder,
    flowmap_timestep_embedding,
    prepare_flowmap_delta_timestep,
    register_flowmap_config,
    set_flowmap_gate,
    validate_flowmap_deltatime_type,
)
from simpletuner.helpers.models.flux.attention import FluxAttnProcessor3_0, FluxSingleAttnProcessor3_0
from simpletuner.helpers.musubi_block_swap import MusubiBlockSwapManager
from simpletuner.helpers.training.attention_backend import maybe_metal_flash_rope_attention
from simpletuner.helpers.training.checkpointing import checkpoint as simpletuner_checkpoint
from simpletuner.helpers.training.gradient_checkpointing_interval import checkpoint_sequential_state
from simpletuner.helpers.training.grounding.gligen_layers import apply_grounding_fuser
from simpletuner.helpers.training.offloaded_gradient_checkpointer import activation_offload_context
from simpletuner.helpers.training.qk_clip_logging import publish_attention_max_logits
from simpletuner.helpers.training.tread import TREADRouter
from simpletuner.helpers.utils.patching import CallableDict, MutableModuleList, PatchableModule


def _store_hidden_state(buffer, key: str, hidden_states: torch.Tensor, image_tokens_start: int | None = None):
    if buffer is None:
        return
    if image_tokens_start is not None and hidden_states.dim() >= 3:
        buffer[key] = hidden_states[:, image_tokens_start:, ...]
    else:
        buffer[key] = hidden_states


def _transformerengine_checkpoint_kwargs(module: nn.Module) -> Dict[str, Any]:
    context_fn = getattr(module, "_simpletuner_te_checkpoint_context_fn", None)
    if context_fn is None:
        return {}
    return {"context_fn": context_fn}


def _apply_rotary_emb_anyshape(x, freqs_cis, use_real=True, use_real_unbind_dim=-1):
    """
    Same API as the original, but also works when `freqs_cis` is
    batched (cos, sin) each (B, S, D).
    """
    cos, sin = freqs_cis
    if cos.ndim == 3:  # (B, S, D)  ← new case
        cos = cos[:, None]  # (B, 1, S, D)
        sin = sin[:, None]
    else:  # (S, D)     ← old case
        cos = cos[None, None]  # (1, 1, S, D)
        sin = sin[None, None]

    cos, sin = cos.to(x.device), sin.to(x.device)

    if use_real:
        if use_real_unbind_dim == -1:
            x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
            x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
        elif use_real_unbind_dim == -2:
            x_real, x_imag = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)
            x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        else:
            raise ValueError(f"`use_real_unbind_dim={use_real_unbind_dim}` but should be -1 or -2.")

        return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)
    else:
        x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.to(x_rotated.device)
        freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)
        if freqs_cis.shape[-1] != x_rotated.shape[-1]:
            freqs_cis = freqs_cis[..., : x_rotated.shape[-1]]
        x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)
        return x_out.type_as(x)


class FluxAttnProcessor2_0:
    """Attention processor used typically in processing the SD3-like self-attention projections."""

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention") or not callable(F.scaled_dot_product_attention):
            raise ImportError("FluxAttnProcessor2_0 requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
    ) -> torch.FloatTensor:
        batch_size, _, _ = hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape

        # `sample` projections.
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # the attention in FluxSingleTransformerBlock does not use `encoder_hidden_states`
        if encoder_hidden_states is not None:
            # `context` projections.
            encoder_hidden_states_query_proj = attn.add_q_proj(encoder_hidden_states)
            encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
            encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)

            encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)
            encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)
            encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)

            if attn.norm_added_q is not None:
                encoder_hidden_states_query_proj = attn.norm_added_q(encoder_hidden_states_query_proj)
            if attn.norm_added_k is not None:
                encoder_hidden_states_key_proj = attn.norm_added_k(encoder_hidden_states_key_proj)

            # attention
            query = torch.cat([encoder_hidden_states_query_proj, query], dim=2)
            key = torch.cat([encoder_hidden_states_key_proj, key], dim=2)
            value = torch.cat([encoder_hidden_states_value_proj, value], dim=2)

        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_mask = (attention_mask > 0).bool()
            attention_mask = attention_mask.to(device=hidden_states.device, dtype=hidden_states.dtype)

        hidden_states = None
        if image_rotary_emb is not None:
            hidden_states = maybe_metal_flash_rope_attention(
                query,
                key,
                value,
                image_rotary_emb,
                attn_mask=attention_mask,
                is_causal=False,
                layout="bhsd",
            )

        if hidden_states is None:
            if image_rotary_emb is not None:
                query = _apply_rotary_emb_anyshape(query, image_rotary_emb)
                key = _apply_rotary_emb_anyshape(key, image_rotary_emb)

            publish_attention_max_logits(
                query,
                key,
                attention_mask,
                getattr(attn, "to_q", None) and attn.to_q.weight,
                getattr(attn, "to_k", None) and attn.to_k.weight,
            )

            hidden_states = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=0.0,
                is_causal=False,
                attn_mask=attention_mask,
            )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = (
                hidden_states[:, : encoder_hidden_states.shape[1]],
                hidden_states[:, encoder_hidden_states.shape[1] :],
            )

            # linear proj
            hidden_states = attn.to_out[0](hidden_states)
            # dropout
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

            return hidden_states, encoder_hidden_states
        return hidden_states


def expand_flux_attention_mask(
    hidden_states: torch.Tensor,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Expand a mask so that the image is included.
    """
    bsz = attn_mask.shape[0]
    assert bsz == hidden_states.shape[0]
    residual_seq_len = hidden_states.shape[1]
    mask_seq_len = attn_mask.shape[1]

    expanded_mask = torch.ones(bsz, residual_seq_len)
    expanded_mask[:, :mask_seq_len] = attn_mask

    return expanded_mask


def _flux_tokenwise_conditioning(
    conditioning_module,
    timestep: torch.Tensor,
    pooled_projections: torch.Tensor,
    guidance: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if timestep.ndim != 2:
        if guidance is None:
            return conditioning_module(timestep, pooled_projections)
        return conditioning_module(timestep, guidance, pooled_projections)

    batch_size, sequence_length = timestep.shape
    flat_timestep = timestep.reshape(-1)
    repeated_pooled = (
        pooled_projections[:, None, :].expand(-1, sequence_length, -1).reshape(-1, pooled_projections.shape[-1])
    )

    if guidance is None:
        conditioning = conditioning_module(flat_timestep, repeated_pooled)
    else:
        if not torch.is_tensor(guidance):
            guidance = torch.tensor(guidance, device=timestep.device, dtype=timestep.dtype)
        else:
            guidance = guidance.to(device=timestep.device, dtype=timestep.dtype)
        if guidance.ndim == 0:
            guidance = guidance.expand(batch_size, sequence_length)
        elif guidance.ndim == 1:
            if guidance.shape[0] == 1:
                guidance = guidance.expand(batch_size)
            elif guidance.shape[0] != batch_size:
                raise ValueError(
                    f"Flux tokenwise guidance expected 1 or {batch_size} batch values, got {guidance.shape[0]}."
                )
            guidance = guidance[:, None].expand(-1, sequence_length)
        elif guidance.ndim == 2:
            if guidance.shape[1] != sequence_length:
                raise ValueError(
                    f"Flux tokenwise guidance expected sequence length {sequence_length}, got {guidance.shape[1]}."
                )
            if guidance.shape[0] == 1:
                guidance = guidance.expand(batch_size, -1)
            elif guidance.shape[0] != batch_size:
                raise ValueError(f"Flux tokenwise guidance expected batch size {batch_size}, got {guidance.shape[0]}.")
        else:
            raise ValueError(
                f"Flux guidance expected scalar, 1D batch tensor, or 2D tokenwise tensor, got shape {tuple(guidance.shape)}."
            )
        conditioning = conditioning_module(flat_timestep, guidance.reshape(-1), repeated_pooled)

    return conditioning.view(batch_size, sequence_length, -1)


def _flux_tokenwise_flowmap_conditioning(
    conditioning_module,
    delta_timestep_embedder: Optional[nn.Module],
    timestep: torch.Tensor,
    pooled_projections: torch.Tensor,
    r_timestep: torch.Tensor,
    deltatime_type: Optional[str],
    gate: torch.Tensor,
    guidance: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if delta_timestep_embedder is None or deltatime_type is None:
        raise ValueError("Flux FlowMap conditioning requires `enable_flowmap_time_conditioning()` before training.")

    delta_timestep = prepare_flowmap_delta_timestep(
        timestep,
        r_timestep,
        deltatime_type,
        model_name="Flux",
    )

    def embed_time(time_values: torch.Tensor) -> torch.Tensor:
        return flowmap_timestep_embedding(
            time_proj=conditioning_module.time_proj,
            timestep_embedder=conditioning_module.timestep_embedder,
            timestep=time_values,
            dtype=pooled_projections.dtype,
        )

    def embed_delta_time(time_values: torch.Tensor) -> torch.Tensor:
        return flowmap_timestep_embedding(
            time_proj=conditioning_module.time_proj,
            timestep_embedder=delta_timestep_embedder,
            timestep=time_values,
            dtype=pooled_projections.dtype,
        )

    if timestep.ndim != 2:
        conditioning = blend_flowmap_embeddings(embed_time(timestep), embed_delta_time(delta_timestep), gate)
        if guidance is not None:
            guidance_proj = conditioning_module.time_proj(guidance)
            conditioning = conditioning + conditioning_module.guidance_embedder(
                guidance_proj.to(dtype=pooled_projections.dtype)
            )
        return conditioning + conditioning_module.text_embedder(pooled_projections)

    batch_size, sequence_length = timestep.shape
    repeated_pooled = (
        pooled_projections[:, None, :].expand(-1, sequence_length, -1).reshape(-1, pooled_projections.shape[-1])
    )
    flat_timestep = timestep.reshape(-1)
    flat_delta_timestep = delta_timestep.reshape(-1)

    conditioning = blend_flowmap_embeddings(embed_time(flat_timestep), embed_delta_time(flat_delta_timestep), gate)
    if guidance is not None:
        if not torch.is_tensor(guidance):
            guidance = torch.tensor(guidance, device=timestep.device, dtype=timestep.dtype)
        else:
            guidance = guidance.to(device=timestep.device, dtype=timestep.dtype)
        if guidance.ndim == 0:
            guidance = guidance.expand(batch_size, sequence_length)
        elif guidance.ndim == 1:
            if guidance.shape[0] == 1:
                guidance = guidance.expand(batch_size)
            elif guidance.shape[0] != batch_size:
                raise ValueError(
                    f"Flux tokenwise guidance expected 1 or {batch_size} batch values, got {guidance.shape[0]}."
                )
            guidance = guidance[:, None].expand(-1, sequence_length)
        elif guidance.ndim == 2:
            if guidance.shape[1] != sequence_length:
                raise ValueError(
                    f"Flux tokenwise guidance expected sequence length {sequence_length}, got {guidance.shape[1]}."
                )
            if guidance.shape[0] == 1:
                guidance = guidance.expand(batch_size, -1)
            elif guidance.shape[0] != batch_size:
                raise ValueError(f"Flux tokenwise guidance expected batch size {batch_size}, got {guidance.shape[0]}.")
        else:
            raise ValueError(
                f"Flux guidance expected scalar, 1D batch tensor, or 2D tokenwise tensor, got shape {tuple(guidance.shape)}."
            )

        guidance_proj = conditioning_module.time_proj(guidance.reshape(-1))
        conditioning = conditioning + conditioning_module.guidance_embedder(guidance_proj.to(dtype=pooled_projections.dtype))

    conditioning = conditioning + conditioning_module.text_embedder(repeated_pooled)
    return conditioning.view(batch_size, sequence_length, -1)


def _flux_apply_ada_layer_norm_zero_single(norm, hidden_states: torch.Tensor, emb: torch.Tensor):
    if emb.ndim == 2:
        return norm(hidden_states, emb=emb)

    modulation = norm.linear(norm.silu(emb))
    shift_msa, scale_msa, gate_msa = modulation.chunk(3, dim=-1)
    hidden_states = norm.norm(hidden_states) * (1 + scale_msa) + shift_msa
    return hidden_states, gate_msa


def _flux_apply_ada_layer_norm_zero(norm, hidden_states: torch.Tensor, emb: torch.Tensor):
    if emb.ndim == 2:
        return norm(hidden_states, emb=emb)

    modulation = norm.linear(norm.silu(emb))
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=-1)
    hidden_states = norm.norm(hidden_states) * (1 + scale_msa) + shift_msa
    return hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp


def _flux_apply_ada_layer_norm_continuous(norm, hidden_states: torch.Tensor, conditioning_embedding: torch.Tensor):
    if conditioning_embedding.ndim == 2:
        return norm(hidden_states, conditioning_embedding)

    emb = norm.linear(norm.silu(conditioning_embedding).to(hidden_states.dtype))
    scale, shift = torch.chunk(emb, 2, dim=-1)
    return norm.norm(hidden_states) * (1 + scale) + shift


@maybe_allow_in_graph
class FluxSingleTransformerBlock(PatchableModule):
    r"""
    A Transformer block following the MMDiT architecture, introduced in Stable Diffusion 3.

    Reference: https://arxiv.org/abs/2403.03206

    Parameters:
        dim (`int`): The number of channels in the input and output.
        num_attention_heads (`int`): The number of heads to use for multi-head attention.
        attention_head_dim (`int`): The number of channels in each head.
        context_pre_only (`bool`): Boolean to determine if we should add some blocks associated with the
            processing of `context` conditions.
    """

    def __init__(self, dim, num_attention_heads, attention_head_dim, mlp_ratio=4.0):
        super().__init__()
        self.mlp_hidden_dim = int(dim * mlp_ratio)

        self.norm = AdaLayerNormZeroSingle(dim)
        self.proj_mlp = nn.Linear(dim, self.mlp_hidden_dim)
        self.act_mlp = nn.GELU(approximate="tanh")
        self.proj_out = nn.Linear(dim + self.mlp_hidden_dim, dim)

        processor = FluxAttnProcessor2_0()
        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            bias=True,
            processor=processor,
            qk_norm="rms_norm",
            eps=1e-6,
            pre_only=True,
        )

    def _ffn_forward(
        self,
        residual: torch.Tensor,
        norm_hidden_states: torch.Tensor,
        attn_output: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        mlp_hidden_states = self.act_mlp(self.proj_mlp(norm_hidden_states))
        hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=2)
        if gate.ndim == 2:
            gate = gate.unsqueeze(1)
        hidden_states = gate * self.proj_out(hidden_states)
        hidden_states = residual + hidden_states

        hidden_states = torch.nan_to_num(hidden_states, nan=0.0, posinf=65504, neginf=-65504)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return hidden_states

    def forward(
        self,
        hidden_states: torch.FloatTensor,
        temb: torch.FloatTensor,
        image_rotary_emb=None,
        attention_mask: Optional[torch.Tensor] = None,
        checkpoint_ffn: bool = False,
        checkpoint_fn: Any | None = None,
        offload_attention: bool = False,
    ):
        residual = hidden_states
        norm_hidden_states, gate = _flux_apply_ada_layer_norm_zero_single(self.norm, hidden_states, temb)

        if attention_mask is not None:
            attention_mask = expand_flux_attention_mask(
                hidden_states,
                attention_mask,
            )

        with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
            attn_output = self.attn(
                hidden_states=norm_hidden_states,
                image_rotary_emb=image_rotary_emb,
                attention_mask=attention_mask,
            )

        if checkpoint_ffn:
            if checkpoint_fn is None:
                raise ValueError("checkpoint_fn is required when checkpoint_ffn=True")
            return checkpoint_fn(
                self._ffn_forward,
                residual,
                norm_hidden_states,
                attn_output,
                gate,
                use_reentrant=False,
            )
        return self._ffn_forward(residual, norm_hidden_states, attn_output, gate)


@maybe_allow_in_graph
class FluxTransformerBlock(PatchableModule):
    r"""
    A Transformer block following the MMDiT architecture, introduced in Stable Diffusion 3.

    Reference: https://arxiv.org/abs/2403.03206

    Parameters:
        dim (`int`): The number of channels in the input and output.
        num_attention_heads (`int`): The number of heads to use for multi-head attention.
        attention_head_dim (`int`): The number of channels in each head.
        context_pre_only (`bool`): Boolean to determine if we should add some blocks associated with the
            processing of `context` conditions.
    """

    def __init__(self, dim, num_attention_heads, attention_head_dim, qk_norm="rms_norm", eps=1e-6):
        super().__init__()

        self.norm1 = AdaLayerNormZero(dim)

        self.norm1_context = AdaLayerNormZero(dim)

        if hasattr(F, "scaled_dot_product_attention"):
            processor = FluxAttnProcessor2_0()
        else:
            raise ValueError("The current PyTorch version does not support the `scaled_dot_product_attention` function.")
        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=False,
            bias=True,
            processor=processor,
            qk_norm=qk_norm,
            eps=eps,
        )

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")

        self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff_context = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")

        # let chunk size default to None
        self._chunk_size = None
        self._chunk_dim = 0

    def _ffn_forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        c_shift_mlp: torch.Tensor,
        c_scale_mlp: torch.Tensor,
        c_gate_mlp: torch.Tensor,
        ip_attn_output: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        norm_hidden_states = self.norm2(hidden_states)
        if scale_mlp.ndim == 2:
            norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        else:
            norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp

        ff_output = self.ff(norm_hidden_states)
        if gate_mlp.ndim == 2:
            gate_mlp = gate_mlp.unsqueeze(1)
        ff_output = gate_mlp * ff_output

        hidden_states = hidden_states + ff_output
        if ip_attn_output is not None:
            hidden_states = hidden_states + ip_attn_output

        norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
        if c_scale_mlp.ndim == 2:
            norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
        else:
            norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp) + c_shift_mlp

        context_ff_output = self.ff_context(norm_encoder_hidden_states)
        if c_gate_mlp.ndim == 2:
            c_gate_mlp = c_gate_mlp.unsqueeze(1)
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp * context_ff_output

        encoder_hidden_states = torch.nan_to_num(encoder_hidden_states, nan=0.0, posinf=65504, neginf=-65504)
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

        return encoder_hidden_states, hidden_states

    def forward(
        self,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor,
        temb: torch.FloatTensor,
        context_temb: Optional[torch.FloatTensor] = None,
        image_rotary_emb=None,
        attention_mask: Optional[torch.Tensor] = None,
        checkpoint_ffn: bool = False,
        checkpoint_fn: Any | None = None,
        offload_attention: bool = False,
    ):
        if context_temb is None:
            context_temb = temb
        norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = _flux_apply_ada_layer_norm_zero(
            self.norm1, hidden_states, temb
        )

        norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = _flux_apply_ada_layer_norm_zero(
            self.norm1_context, encoder_hidden_states, context_temb
        )

        if attention_mask is not None:
            attention_mask = expand_flux_attention_mask(
                torch.cat([encoder_hidden_states, hidden_states], dim=1),
                attention_mask,
            )

        # Attention.
        with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
            attention_outputs = self.attn(
                hidden_states=norm_hidden_states,
                encoder_hidden_states=norm_encoder_hidden_states,
                image_rotary_emb=image_rotary_emb,
                attention_mask=attention_mask,
            )
        ip_attn_output = None
        if len(attention_outputs) == 2:
            attn_output, context_attn_output = attention_outputs
        elif len(attention_outputs) == 3:
            attn_output, context_attn_output, ip_attn_output = attention_outputs

        # Process attention outputs for the `hidden_states`.
        if gate_msa.ndim == 2:
            gate_msa = gate_msa.unsqueeze(1)
        attn_output = gate_msa * attn_output
        hidden_states = hidden_states + attn_output

        # Process attention outputs for the `encoder_hidden_states`.
        if c_gate_msa.ndim == 2:
            c_gate_msa = c_gate_msa.unsqueeze(1)
        context_attn_output = c_gate_msa * context_attn_output
        encoder_hidden_states = encoder_hidden_states + context_attn_output

        if checkpoint_ffn:
            if checkpoint_fn is None:
                raise ValueError("checkpoint_fn is required when checkpoint_ffn=True")
            return checkpoint_fn(
                self._ffn_forward,
                hidden_states,
                encoder_hidden_states,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                c_shift_mlp,
                c_scale_mlp,
                c_gate_mlp,
                ip_attn_output,
                use_reentrant=False,
            )
        return self._ffn_forward(
            hidden_states,
            encoder_hidden_states,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            c_shift_mlp,
            c_scale_mlp,
            c_gate_mlp,
            ip_attn_output,
        )


class FluxTransformer2DModel(PatchableModule, ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin):
    """
    The Transformer model introduced in Flux.

    Reference: https://blackforestlabs.ai/announcing-black-forest-labs/

    Parameters:
        patch_size (`int`): Patch size to turn the input data into small patches.
        in_channels (`int`, *optional*, defaults to 16): The number of channels in the input.
        num_layers (`int`, *optional*, defaults to 18): The number of layers of MMDiT blocks to use.
        num_single_layers (`int`, *optional*, defaults to 18): The number of layers of single DiT blocks to use.
        attention_head_dim (`int`, *optional*, defaults to 64): The number of channels in each head.
        num_attention_heads (`int`, *optional*, defaults to 18): The number of heads to use for multi-head attention.
        joint_attention_dim (`int`, *optional*): The number of `encoder_hidden_states` dimensions to use.
        pooled_projection_dim (`int`): Number of dimensions to use when projecting the `pooled_projections`.
        guidance_embeds (`bool`, defaults to False): Whether to use guidance embeddings.
    """

    ANYFLOW2_OUTPUT_PROJECTIONS = ("proj_out",)

    _supports_gradient_checkpointing = True
    _supports_ffn_gradient_checkpointing = True
    _supports_attention_activation_offload = True
    # Hint FSDP auto wrap policy to shard per transformer block.
    _no_split_modules = ["FluxTransformerBlock", "FluxSingleTransformerBlock"]
    _cp_plan = {
        "": {
            "hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
            "encoder_hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
            "img_ids": ContextParallelInput(split_dim=0, expected_dims=2, split_output=False),
            "txt_ids": ContextParallelInput(split_dim=0, expected_dims=2, split_output=False),
        },
        "proj_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
    }
    _tread_router: Optional[TREADRouter] = None
    _tread_routes: Optional[List[Dict[str, Any]]] = None

    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        num_layers: int = 19,
        num_single_layers: int = 38,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 4096,
        pooled_projection_dim: int = 768,
        guidance_embeds: bool = False,
        axes_dims_rope: Tuple[int] = (16, 56, 56),
        musubi_blocks_to_swap: int = 0,
        musubi_block_swap_device: str = "cpu",
        enable_time_sign_embed: bool = False,
        gate_value: Optional[float] = None,
        deltatime_type: Optional[str] = None,
    ):
        super().__init__()
        self.register_to_config(
            patch_size=patch_size,
            in_channels=in_channels,
            num_layers=num_layers,
            num_single_layers=num_single_layers,
            attention_head_dim=attention_head_dim,
            num_attention_heads=num_attention_heads,
            joint_attention_dim=joint_attention_dim,
            pooled_projection_dim=pooled_projection_dim,
            guidance_embeds=guidance_embeds,
            axes_dims_rope=axes_dims_rope,
            musubi_blocks_to_swap=musubi_blocks_to_swap,
            musubi_block_swap_device=musubi_block_swap_device,
            enable_time_sign_embed=enable_time_sign_embed,
            gate_value=gate_value,
            deltatime_type=deltatime_type,
        )
        self.out_channels = in_channels
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim

        self.pos_embed = FluxPosEmbed(theta=10000, axes_dim=axes_dims_rope)
        text_time_guidance_cls = (
            CombinedTimestepGuidanceTextProjEmbeddings if guidance_embeds else CombinedTimestepTextProjEmbeddings
        )
        self.time_text_embed = text_time_guidance_cls(
            embedding_dim=self.inner_dim,
            pooled_projection_dim=self.config.pooled_projection_dim,
        )
        self.delta_timestep_embedder: Optional[nn.Module] = None
        self.flowmap_deltatime_type: Optional[str] = None
        self.register_buffer("flowmap_delta_emb_gate", torch.tensor([0.25], dtype=torch.float32), persistent=False)
        if deltatime_type is not None:
            self.enable_flowmap_time_conditioning(
                gate_value=0.25 if gate_value is None else float(gate_value),
                deltatime_type=deltatime_type,
            )
        # Signed-time embedding for TwinFlow adversarial branch; row 0 = positive/zero, row 1 = negative.
        self.time_sign_embed: Optional[nn.Embedding] = None
        if enable_time_sign_embed:
            self.time_sign_embed = nn.Embedding(2, self.inner_dim)
            nn.init.zeros_(self.time_sign_embed.weight)

        self.context_embedder = nn.Linear(self.config.joint_attention_dim, self.inner_dim)
        self.x_embedder = torch.nn.Linear(self.config.in_channels, self.inner_dim)

        self.transformer_blocks = MutableModuleList(
            [
                FluxTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=self.config.num_attention_heads,
                    attention_head_dim=self.config.attention_head_dim,
                )
                for i in range(self.config.num_layers)
            ]
        )

        self.single_transformer_blocks = MutableModuleList(
            [
                FluxSingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=self.config.num_attention_heads,
                    attention_head_dim=self.config.attention_head_dim,
                )
                for i in range(self.config.num_single_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=True)

        self.gradient_checkpointing = False
        # optional interval for gradient checkpointing
        self.gradient_checkpointing_interval = None
        self.gradient_checkpointing_segment_stride = None
        self.gradient_checkpointing_backend = "torch"
        self.gradient_checkpointing_offload_attention = False
        total_layers = num_layers + num_single_layers
        self._musubi_block_swap = MusubiBlockSwapManager.build(
            depth=total_layers,
            blocks_to_swap=musubi_blocks_to_swap,
            swap_device=musubi_block_swap_device,
            logger=logger,
        )

    def set_gradient_checkpointing_interval(self, value: int):
        self.gradient_checkpointing_interval = value

    def set_gradient_checkpointing_segment_stride(self, segment_stride: int | None):
        self.gradient_checkpointing_segment_stride = segment_stride

    def set_gradient_checkpointing_backend(self, backend: str):
        self.gradient_checkpointing_backend = backend

    def set_gradient_checkpointing_offload_attention(self, enabled: bool):
        self.gradient_checkpointing_offload_attention = bool(enabled)

    def set_router(self, router: TREADRouter, routes: List[Dict[str, Any]]):
        self._tread_router = router
        self._tread_routes = routes

    def enable_flowmap_time_conditioning(self, gate_value: float = 0.25, deltatime_type: str = "r") -> None:
        self.flowmap_deltatime_type = validate_flowmap_deltatime_type(deltatime_type, model_name="Flux")
        if self.delta_timestep_embedder is None:
            self.delta_timestep_embedder = clone_flowmap_embedder(self.time_text_embed.timestep_embedder)
        set_flowmap_gate(self, gate_value)
        register_flowmap_config(self, gate_value, deltatime_type)

    @property
    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.attn_processors
    def attn_processors(self) -> Dict[str, AttentionProcessor]:
        r"""
        Returns:
            `dict` of attention processors: A dictionary containing all attention processors used in the model with
            indexed by its weight name.
        """
        processors = {}

        def fn_recursive_add_processors(
            name: str,
            module: torch.nn.Module,
            processors: Dict[str, AttentionProcessor],
        ):
            if hasattr(module, "get_processor"):
                processors[f"{name}.processor"] = module.get_processor()

            for sub_name, child in module.named_children():
                fn_recursive_add_processors(f"{name}.{sub_name}", child, processors)

            return processors

        for name, module in self.named_children():
            fn_recursive_add_processors(name, module, processors)

        return CallableDict(processors)

    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.set_attn_processor
    def set_attn_processor(self, processor: Union[AttentionProcessor, Dict[str, AttentionProcessor]]):
        r"""
        Sets the attention processor to use to compute attention.

        Parameters:
            processor (`dict` of `AttentionProcessor` or only `AttentionProcessor`):
                The instantiated processor class or a dictionary of processor classes that will be set as the processor
                for **all** `Attention` layers.

                If `processor` is a dict, the key needs to define the path to the corresponding cross attention
                processor. This is strongly recommended when setting trainable attention processors.

        """
        count = len(self.attn_processors.keys())

        if isinstance(processor, dict) and len(processor) != count:
            raise ValueError(
                f"A dict of processors was passed, but the number of processors {len(processor)} does not match the"
                f" number of attention layers: {count}. Please make sure to pass {count} processor classes."
            )

        def fn_recursive_attn_processor(name: str, module: torch.nn.Module, processor):
            if hasattr(module, "set_processor"):
                if not isinstance(processor, dict):
                    module.set_processor(processor)
                else:
                    module.set_processor(processor.pop(f"{name}.processor"))

            for sub_name, child in module.named_children():
                fn_recursive_attn_processor(f"{name}.{sub_name}", child, processor)

        for name, module in self.named_children():
            fn_recursive_attn_processor(name, module, processor)

    @staticmethod
    def _route_rope(rope, info, keep_len: int, batch: int):
        """
        Apply the router's (ids_shuffle ➜ slice) transform to a rotary
        embedding.

        `rope` can be either
        • a tensor  of shape (S, D)                – single‑matrix form
        • a tuple   (cos, sin) each (S, D)         – Diffusers / SD form

        Returns
        -------
        If `rope` is a tensor  ➜  (B, keep_len, D) tensor
        If `rope` is a tuple   ➜  tuple of two tensors, each (B, keep_len, D)
        """

        def _route_one(r: torch.Tensor) -> torch.Tensor:
            rB = r.unsqueeze(0).expand(batch, -1, -1)  # (B, S, D)
            shuf = torch.take_along_dim(rB, info.ids_shuffle.unsqueeze(-1).expand_as(rB), dim=1)
            return shuf[:, :keep_len, :]  # (B, keep, D)

        if isinstance(rope, tuple):
            return tuple(_route_one(r) for r in rope)
        else:
            return _route_one(rope)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        pooled_projections: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor = None,
        timestep_sign: Optional[torch.Tensor] = None,
        r_timestep: Optional[torch.Tensor] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        controlnet_block_samples=None,
        controlnet_single_block_samples=None,
        return_dict: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
        controlnet_blocks_repeat: bool = False,
        force_keep_mask=None,
        hidden_states_buffer: Optional[dict] = None,
        grounding_kwargs: dict | None = None,
    ) -> Union[torch.FloatTensor, Transformer2DModelOutput]:
        """
        The [`FluxTransformer2DModel`] forward method.

        Args:
            hidden_states (`torch.FloatTensor` of shape `(batch size, channel, height, width)`):
                Input `hidden_states`.
            encoder_hidden_states (`torch.FloatTensor` of shape `(batch size, sequence_len, embed_dims)`):
                Conditional embeddings (embeddings computed from the input conditions such as prompts) to use.
            pooled_projections (`torch.FloatTensor` of shape `(batch_size, projection_dim)`): Embeddings projected
                from the embeddings of input conditions.
            timestep ( `torch.LongTensor`):
                Used to indicate denoising step.
            block_controlnet_hidden_states: (`list` of `torch.Tensor`):
                A list of tensors that if specified are added to the residuals of transformer blocks.
            joint_attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.transformer_2d.Transformer2DModelOutput`] instead of a plain
                tuple.

        Returns:
            If `return_dict` is True, an [`~models.transformer_2d.Transformer2DModelOutput`] is returned, otherwise a
            `tuple` where the first element is the sample tensor.
        """
        if joint_attention_kwargs is not None:
            joint_attention_kwargs = joint_attention_kwargs.copy()
            lora_scale = joint_attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # scale lora layers
            scale_lora_layers(self, lora_scale)
        else:
            if joint_attention_kwargs is not None and joint_attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
                )
        hidden_states = self.x_embedder(hidden_states)

        timestep = timestep.to(device=hidden_states.device, dtype=torch.float32) * 1000
        if r_timestep is not None:
            r_timestep = r_timestep.to(device=hidden_states.device, dtype=torch.float32) * 1000
        if guidance is not None:
            guidance = guidance.to(device=hidden_states.device, dtype=torch.float32) * 1000
        else:
            guidance = None
        sign_emb = None
        if timestep_sign is not None:
            if self.time_sign_embed is None:
                raise ValueError(
                    "timestep_sign was provided but the model was loaded without `enable_time_sign_embed=True`. "
                    "Enable TwinFlow (or load a TwinFlow-compatible checkpoint) to use signed-timestep conditioning."
                )
            sign_tensor = timestep_sign.to(device=hidden_states.device)
            if timestep.ndim == 2:
                if sign_tensor.ndim == 0:
                    sign_tensor = sign_tensor.expand(timestep.shape[0], timestep.shape[1])
                elif sign_tensor.ndim == 1:
                    if sign_tensor.shape[0] == 1:
                        sign_tensor = sign_tensor.expand(timestep.shape[0])
                    elif sign_tensor.shape[0] != timestep.shape[0]:
                        raise ValueError(
                            f"Flux tokenwise timestep_sign expected 1 or {timestep.shape[0]} batch values, got {sign_tensor.shape[0]}."
                        )
                    sign_tensor = sign_tensor[:, None].expand(-1, timestep.shape[1])
                elif sign_tensor.ndim == 2:
                    if sign_tensor.shape[1] != timestep.shape[1]:
                        raise ValueError(
                            f"Flux tokenwise timestep_sign expected sequence length {timestep.shape[1]}, got {sign_tensor.shape[1]}."
                        )
                    if sign_tensor.shape[0] == 1:
                        sign_tensor = sign_tensor.expand(timestep.shape[0], -1)
                    elif sign_tensor.shape[0] != timestep.shape[0]:
                        raise ValueError(
                            f"Flux tokenwise timestep_sign expected batch size {timestep.shape[0]}, got {sign_tensor.shape[0]}."
                        )
                else:
                    raise ValueError(
                        f"Flux timestep_sign expected scalar, 1D batch tensor, or 2D tokenwise tensor, got shape {tuple(sign_tensor.shape)}."
                    )
            sign_idx = (sign_tensor.reshape(-1) < 0).long().to(device=hidden_states.device)
            sign_emb = self.time_sign_embed(sign_idx)

        if r_timestep is None:
            temb = _flux_tokenwise_conditioning(self.time_text_embed, timestep, pooled_projections, guidance)
        else:
            temb = _flux_tokenwise_flowmap_conditioning(
                self.time_text_embed,
                self.delta_timestep_embedder,
                timestep,
                pooled_projections,
                r_timestep,
                self.flowmap_deltatime_type,
                self.flowmap_delta_emb_gate,
                guidance,
            )
        if sign_emb is not None:
            if temb.ndim == 3:
                sign_emb = sign_emb.view(temb.shape[0], temb.shape[1], -1)
            temb = temb + sign_emb.to(device=hidden_states.device, dtype=temb.dtype)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        txt_len = encoder_hidden_states.shape[1]
        num_img_tokens = hidden_states.shape[1]
        if force_keep_mask is not None and force_keep_mask.shape[-1] == txt_len + num_img_tokens:
            force_keep_mask = force_keep_mask[:, txt_len:]

        if timestep.ndim == 2:
            if timestep.shape[1] != num_img_tokens:
                raise ValueError(
                    f"Flux expected tokenwise timesteps with sequence length {num_img_tokens}, got {timestep.shape[1]}."
                )
            temb_img = temb
            temb_txt = temb.mean(dim=1)
            temb_single = torch.cat(
                [
                    temb_txt.unsqueeze(1).expand(-1, txt_len, -1),
                    temb_img,
                ],
                dim=1,
            )
        else:
            temb_img = temb
            temb_txt = temb
            temb_single = temb

        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            img_ids = img_ids[0]

        ids = torch.cat((txt_ids, img_ids), dim=0)

        image_rotary_emb = self.pos_embed(ids)

        # IP adapter
        if joint_attention_kwargs is not None and "ip_adapter_image_embeds" in joint_attention_kwargs:
            ip_adapter_image_embeds = joint_attention_kwargs.pop("ip_adapter_image_embeds")
            ip_hidden_states = self.encoder_hid_proj(ip_adapter_image_embeds)
            joint_attention_kwargs.update({"ip_hidden_states": ip_hidden_states})

        # TREAD related
        routes = self._tread_routes or []
        router = self._tread_router
        use_routing = self.training and len(routes) > 0 and torch.is_grad_enabled()  # enable only while training
        route_ptr = 0  # which entry in `routes` we’re on
        routing_now = False  # are we inside a route?
        tread_mask_info = None
        saved_tokens = None  # copy of full‑seq image tokens
        global_idx = getattr(self, "_diffusion_blocks_active_global_start", 0)
        current_rope = image_rotary_emb
        current_temb_img = temb_img
        combined_blocks = list(self.transformer_blocks) + list(self.single_transformer_blocks)
        musubi_manager = self._musubi_block_swap
        musubi_offload_active = False
        grad_enabled = torch.is_grad_enabled()
        if musubi_manager is not None:
            musubi_offload_active = musubi_manager.activate(combined_blocks, hidden_states.device, grad_enabled)

        # TREAD: handle negative route index.
        if routes:
            total_layers = len(self.transformer_blocks) + len(self.single_transformer_blocks)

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

        # GLIGEN grounding (allow tunneling through attention kwargs for pipeline inference)
        if grounding_kwargs is None:
            grounding_kwargs = (joint_attention_kwargs or {}).get("_grounding_kwargs")
        grounding_objs = None
        if hasattr(self, "position_net") and grounding_kwargs is not None:
            grounding_objs = self.position_net(**grounding_kwargs)

        segment_size = self.gradient_checkpointing_interval
        has_te_checkpoint_context = any(
            getattr(block, "_simpletuner_te_checkpoint_context_fn", None) is not None for block in combined_blocks
        )
        use_segmented_checkpointing = (
            self.training
            and self.gradient_checkpointing
            and segment_size is not None
            and segment_size > 1
            and not self.gradient_checkpointing_backend.endswith("-ffn")
            and not use_routing
            and not musubi_offload_active
            and not has_te_checkpoint_context
            and grounding_objs is None
            and hidden_states_buffer is None
        )
        segmented_checkpoint_fn = None
        segmented_checkpoint_kwargs: Dict[str, Any] = {}
        if use_segmented_checkpointing:
            if self.gradient_checkpointing_backend.startswith("unsloth"):
                from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                segmented_checkpoint_fn = offloaded_checkpoint
            else:
                segmented_checkpoint_fn = simpletuner_checkpoint
            segmented_checkpoint_kwargs = {"use_reentrant": False}

        capture_idx = 0
        for index_block, block in enumerate(self.transformer_blocks):
            run_gap_eagerly = False
            if use_segmented_checkpointing and controlnet_block_samples is None:
                segment_stride = self.gradient_checkpointing_segment_stride or segment_size
                segment_offset = index_block % segment_stride
                if segment_offset < segment_size and segment_offset != 0:
                    continue
                if segment_offset >= segment_size:
                    run_gap_eagerly = True
                else:
                    segment_blocks = list(self.transformer_blocks[index_block : index_block + segment_size])

                    def run_double_block(
                        _relative_index,
                        segment_block,
                        segment_hidden_states,
                        segment_encoder_hidden_states,
                    ):
                        next_encoder_hidden_states, next_hidden_states = segment_block(
                            hidden_states=segment_hidden_states,
                            encoder_hidden_states=segment_encoder_hidden_states,
                            temb=temb_img,
                            context_temb=temb_txt,
                            image_rotary_emb=image_rotary_emb,
                            attention_mask=attention_mask,
                            offload_attention=self.gradient_checkpointing_offload_attention,
                        )
                        return next_hidden_states, next_encoder_hidden_states

                    hidden_states, encoder_hidden_states = checkpoint_sequential_state(
                        segment_blocks,
                        len(segment_blocks),
                        (hidden_states, encoder_hidden_states),
                        run_double_block,
                        segmented_checkpoint_fn,
                        segmented_checkpoint_kwargs,
                    )
                    global_idx += len(segment_blocks)
                    capture_idx += len(segment_blocks)
                    continue

            checkpoint_this_block = (
                self.training
                and self.gradient_checkpointing
                and not run_gap_eagerly
                and (self.gradient_checkpointing_interval is None or index_block % self.gradient_checkpointing_interval == 0)
            )
            if musubi_offload_active and musubi_manager.is_managed_block(global_idx):
                musubi_manager.stream_in(
                    block,
                    hidden_states.device,
                    checkpointed=checkpoint_this_block and not self.gradient_checkpointing_backend.endswith("-ffn"),
                )
            # TREAD: START a route?
            if use_routing and route_ptr < len(routes) and global_idx == routes[route_ptr]["start_layer_idx"]:
                mask_ratio = routes[route_ptr]["selection_ratio"]
                tread_mask_info = router.get_mask(
                    hidden_states,
                    mask_ratio=mask_ratio,
                    force_keep=force_keep_mask,
                )
                saved_tokens = hidden_states.clone()
                hidden_states = router.start_route(hidden_states, tread_mask_info)
                routing_now = True
                if temb_img.ndim == 3:
                    current_temb_img = router.start_route(temb_img, tread_mask_info)

                # --- build RoPE with    [ text | routed‑image ]    rows -------------
                # 1. text part:  (B, txt_len, D) – identical for all samples
                text_rope_b = tuple(r[:txt_len].unsqueeze(0).expand(hidden_states.size(0), -1, -1) for r in image_rotary_emb)

                # 2. image part: apply the same shuffle+slice as the tokens
                image_only_rope = tuple(r[txt_len:] for r in image_rotary_emb)
                img_rope_r = self._route_rope(
                    image_only_rope,
                    tread_mask_info,
                    keep_len=hidden_states.size(1),  # S_keep
                    batch=hidden_states.size(0),
                )

                # concatenate text + image rope
                current_rope = tuple(torch.cat([tr, ir], dim=1) for tr, ir in zip(text_rope_b, img_rope_r))
            if checkpoint_this_block:
                checkpoint_ffn = self.gradient_checkpointing_backend.endswith("-ffn")

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs, offload_attention=self.gradient_checkpointing_offload_attention)

                    return custom_forward

                if self.gradient_checkpointing_backend.startswith("unsloth"):
                    from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                    checkpoint_fn = offloaded_checkpoint
                    ckpt_kwargs: Dict[str, Any] = {}
                else:
                    checkpoint_fn = simpletuner_checkpoint
                    ckpt_kwargs = _transformerengine_checkpoint_kwargs(block)

                if checkpoint_ffn:
                    encoder_hidden_states, hidden_states = block(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb=current_temb_img,
                        context_temb=temb_txt,
                        image_rotary_emb=current_rope,
                        attention_mask=attention_mask,
                        checkpoint_ffn=True,
                        checkpoint_fn=checkpoint_fn,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                    )
                else:
                    if is_torch_version(">=", "1.11.0"):
                        ckpt_kwargs["use_reentrant"] = False
                    encoder_hidden_states, hidden_states = checkpoint_fn(
                        create_custom_forward(block),
                        hidden_states,
                        encoder_hidden_states,
                        current_temb_img,
                        temb_txt,
                        current_rope,
                        attention_mask,
                        **ckpt_kwargs,
                    )

            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=current_temb_img,
                    context_temb=temb_txt,
                    image_rotary_emb=current_rope,
                    attention_mask=attention_mask,
                    offload_attention=self.gradient_checkpointing_offload_attention,
                )

            if grounding_objs is not None and hasattr(block, "fuser"):
                hidden_states = apply_grounding_fuser(block.fuser, hidden_states, grounding_objs)

            # controlnet residual
            if controlnet_block_samples is not None:
                interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
                interval_control = int(np.ceil(interval_control))
                # For Xlabs ControlNet.
                if controlnet_blocks_repeat:
                    hidden_states = hidden_states + controlnet_block_samples[index_block % len(controlnet_block_samples)]
                else:
                    hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]

            # TREAD: END the current route?
            if routing_now and global_idx == routes[route_ptr]["end_layer_idx"]:
                hidden_states = router.end_route(
                    hidden_states,
                    tread_mask_info,
                    original_x=saved_tokens,
                )
                routing_now = False
                route_ptr += 1
                current_rope = image_rotary_emb
                current_temb_img = temb_img

            if musubi_offload_active and musubi_manager.is_managed_block(global_idx):
                musubi_manager.stream_out(block)
            _store_hidden_state(hidden_states_buffer, f"layer_{capture_idx}", hidden_states)
            capture_idx += 1
            global_idx += 1  # advance global layer counter

        # Flux places the text tokens in front of the image tokens in the
        # sequence.
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        txt_len = encoder_hidden_states.shape[1]

        current_temb_single = temb_single
        if routing_now and temb_single.ndim == 3:
            current_temb_single = torch.cat((temb_single[:, :txt_len], current_temb_img), dim=1)

        for index_block, block in enumerate(self.single_transformer_blocks):
            run_gap_eagerly = False
            if use_segmented_checkpointing and controlnet_single_block_samples is None:
                segment_stride = self.gradient_checkpointing_segment_stride or segment_size
                segment_offset = index_block % segment_stride
                if segment_offset < segment_size and segment_offset != 0:
                    continue
                if segment_offset >= segment_size:
                    run_gap_eagerly = True
                else:
                    segment_blocks = list(self.single_transformer_blocks[index_block : index_block + segment_size])

                    def run_single_block(_relative_index, segment_block, segment_hidden_states):
                        return segment_block(
                            hidden_states=segment_hidden_states,
                            temb=temb_single,
                            image_rotary_emb=image_rotary_emb,
                            attention_mask=attention_mask,
                            offload_attention=self.gradient_checkpointing_offload_attention,
                        )

                    (hidden_states,) = checkpoint_sequential_state(
                        segment_blocks,
                        len(segment_blocks),
                        (hidden_states,),
                        run_single_block,
                        segmented_checkpoint_fn,
                        segmented_checkpoint_kwargs,
                    )
                    global_idx += len(segment_blocks)
                    capture_idx += len(segment_blocks)
                    continue

            checkpoint_this_block = (
                self.training
                and self.gradient_checkpointing
                and not run_gap_eagerly
                and (self.gradient_checkpointing_interval is None or index_block % self.gradient_checkpointing_interval == 0)
            )
            if musubi_offload_active and musubi_manager.is_managed_block(global_idx):
                musubi_manager.stream_in(
                    block,
                    hidden_states.device,
                    checkpointed=checkpoint_this_block and not self.gradient_checkpointing_backend.endswith("-ffn"),
                )
            # TREAD: START? (operate on *image* tokens only)
            if use_routing and route_ptr < len(routes) and global_idx == routes[route_ptr]["start_layer_idx"]:
                mask_ratio = routes[route_ptr]["selection_ratio"]

                text_tok = hidden_states[:, :txt_len, :]
                img_tok = hidden_states[:, txt_len:, :]

                tread_mask_info = router.get_mask(img_tok, mask_ratio=mask_ratio, force_keep=force_keep_mask)
                saved_tokens = img_tok.clone()
                img_tok = router.start_route(img_tok, tread_mask_info)

                hidden_states = torch.cat([text_tok, img_tok], dim=1)
                routing_now = True
                if temb_single.ndim == 3:
                    routed_temb = router.start_route(temb_img, tread_mask_info)
                    current_temb_single = torch.cat((temb_single[:, :txt_len], routed_temb), dim=1)

                # shrink the attention_mask, if one is provided
                if attention_mask is not None:
                    pad = torch.zeros(
                        attention_mask.size(0),
                        img_tok.size(1),
                        device=attention_mask.device,
                        dtype=attention_mask.dtype,
                    )
                    attention_mask = torch.cat([attention_mask[:, :txt_len], pad], dim=1)

                # Handle shrinking RoPE
                text_rope_b = tuple(r[:txt_len].unsqueeze(0).expand(img_tok.size(0), -1, -1) for r in image_rotary_emb)
                img_rope_r = self._route_rope(
                    tuple(r[txt_len:] for r in image_rotary_emb),
                    tread_mask_info,
                    keep_len=img_tok.size(1),
                    batch=img_tok.size(0),
                )
                current_rope = tuple(torch.cat([tr, ir], dim=1) for tr, ir in zip(text_rope_b, img_rope_r))

            if checkpoint_this_block:
                checkpoint_ffn = self.gradient_checkpointing_backend.endswith("-ffn")

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs, offload_attention=self.gradient_checkpointing_offload_attention)

                    return custom_forward

                if self.gradient_checkpointing_backend.startswith("unsloth"):
                    from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                    checkpoint_fn = offloaded_checkpoint
                    ckpt_kwargs: Dict[str, Any] = {}
                else:
                    checkpoint_fn = simpletuner_checkpoint
                    ckpt_kwargs = _transformerengine_checkpoint_kwargs(block)

                if checkpoint_ffn:
                    hidden_states = block(
                        hidden_states=hidden_states,
                        temb=current_temb_single,
                        image_rotary_emb=current_rope,
                        attention_mask=attention_mask,
                        checkpoint_ffn=True,
                        checkpoint_fn=checkpoint_fn,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                    )
                else:
                    if is_torch_version(">=", "1.11.0"):
                        ckpt_kwargs["use_reentrant"] = False
                    hidden_states = checkpoint_fn(
                        create_custom_forward(block),
                        hidden_states,
                        current_temb_single,
                        current_rope,
                        attention_mask,
                        **ckpt_kwargs,
                    )

            else:
                hidden_states = block(
                    hidden_states=hidden_states,
                    temb=current_temb_single,
                    image_rotary_emb=current_rope,
                    attention_mask=attention_mask,
                    offload_attention=self.gradient_checkpointing_offload_attention,
                )

            if grounding_objs is not None and hasattr(block, "fuser"):
                hidden_states = apply_grounding_fuser(block.fuser, hidden_states, grounding_objs, txt_len=txt_len)

            # controlnet residual
            if controlnet_single_block_samples is not None:
                interval_control = len(self.single_transformer_blocks) / len(controlnet_single_block_samples)
                interval_control = int(np.ceil(interval_control))
                hidden_states[:, encoder_hidden_states.shape[1] :, ...] = (
                    hidden_states[:, encoder_hidden_states.shape[1] :, ...]
                    + controlnet_single_block_samples[index_block // interval_control]
                )

            # TREAD: END current route?
            if routing_now and global_idx == routes[route_ptr]["end_layer_idx"]:
                text_tok = hidden_states[:, :txt_len, :]
                img_tok_r = hidden_states[:, txt_len:, :]

                img_tok = router.end_route(
                    img_tok_r,
                    tread_mask_info,
                    original_x=saved_tokens,
                )
                hidden_states = torch.cat([text_tok, img_tok], dim=1)

                routing_now = False
                route_ptr += 1

                if attention_mask is not None:
                    pad = torch.zeros(
                        attention_mask.size(0),
                        img_tok.size(1),
                        device=attention_mask.device,
                        dtype=attention_mask.dtype,
                    )
                    attention_mask = torch.cat([attention_mask[:, :txt_len], pad], dim=1)

                current_rope = image_rotary_emb
                current_temb_single = temb_single

            if musubi_offload_active and musubi_manager.is_managed_block(global_idx):
                musubi_manager.stream_out(block)
            _store_hidden_state(hidden_states_buffer, f"layer_{capture_idx}", hidden_states, image_tokens_start=txt_len)
            capture_idx += 1
            global_idx += 1

        hidden_states = hidden_states[:, encoder_hidden_states.shape[1] :, ...]

        hidden_states = _flux_apply_ada_layer_norm_continuous(self.norm_out, hidden_states, temb_img)
        output = self.proj_out(hidden_states)

        if USE_PEFT_BACKEND:
            # unscale lora layers
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)


if __name__ == "__main__":
    dtype = torch.bfloat16
    bsz = 2
    img = torch.rand((bsz, 16, 64, 64)).to("cuda", dtype=dtype)
    timestep = torch.tensor([0.5, 0.5]).to("cuda", dtype=torch.float32)
    pooled = torch.rand(bsz, 768).to("cuda", dtype=dtype)
    text = torch.rand((bsz, 512, 4096)).to("cuda", dtype=dtype)
    attn_mask = torch.tensor([[1.0] * 384 + [0.0] * 128] * bsz).to("cuda", dtype=dtype)  # Last 128 positions are masked

    def _pack_latents(latents, batch_size, num_channels_latents, height, width):
        latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)

        return latents

    def _prepare_latent_image_ids(batch_size, height, width, device="cuda", dtype=dtype):
        latent_image_ids = torch.zeros(height // 2, width // 2, 3)
        latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height // 2)[:, None]
        latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width // 2)[None, :]

        latent_image_id_height, latent_image_id_width, latent_image_id_channels = latent_image_ids.shape

        latent_image_ids = latent_image_ids[None, :].repeat(batch_size, 1, 1, 1)
        latent_image_ids = latent_image_ids.reshape(
            batch_size,
            latent_image_id_height * latent_image_id_width,
            latent_image_id_channels,
        )

        return latent_image_ids.to(device=device, dtype=dtype)

    txt_ids = torch.zeros(bsz, text.shape[1], 3).to(device="cuda", dtype=dtype)

    vae_scale_factor = 16
    height = 2 * (int(512) // vae_scale_factor)
    width = 2 * (int(512) // vae_scale_factor)
    img_ids = _prepare_latent_image_ids(bsz, height, width)
    img = _pack_latents(img, img.shape[0], 16, height, width)

    # Gotta go fast
    transformer = FluxTransformer2DModel.from_config(
        {
            "attention_head_dim": 128,
            "guidance_embeds": True,
            "in_channels": 64,
            "joint_attention_dim": 4096,
            "num_attention_heads": 24,
            "num_layers": 4,
            "num_single_layers": 8,
            "patch_size": 1,
            "pooled_projection_dim": 768,
        }
    ).to("cuda", dtype=dtype)

    guidance = torch.tensor([2.0], device="cuda")
    guidance = guidance.expand(bsz)

    with torch.no_grad():
        no_mask = transformer(
            img,
            encoder_hidden_states=text,
            pooled_projections=pooled,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=guidance,
        )
        mask = transformer(
            img,
            encoder_hidden_states=text,
            pooled_projections=pooled,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=guidance,
            attention_mask=attn_mask,
        )

    assert torch.allclose(no_mask.sample, mask.sample) is False
    # attention masking test passed - outputs differ as expected

    # Test TREAD
    # ------------------------------------------------------------------
    # 0. dummy inputs (same as before)
    # ------------------------------------------------------------------
    dtype = torch.bfloat16
    bsz = 2
    img = torch.rand((bsz, 16, 64, 64), device="cuda", dtype=dtype)
    timestep = torch.tensor([0.5, 0.5], device="cuda")
    pooled = torch.rand(bsz, 768, device="cuda", dtype=dtype)
    text = torch.rand((bsz, 512, 4096), device="cuda", dtype=dtype)

    attn_mask = torch.tensor([[1.0] * 384 + [0.0] * 128] * bsz, device="cuda", dtype=dtype)

    # helpers -----------------------------------------------------------------
    def _pack_latents(latents, batch, C, H, W):
        latents = latents.view(batch, C, H // 2, 2, W // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        return latents.reshape(batch, (H // 2) * (W // 2), C * 4)

    def _latent_ids(batch, H, W):
        ids = torch.zeros(H // 2, W // 2, 3)
        ids[..., 1] += torch.arange(H // 2)[:, None]
        ids[..., 2] += torch.arange(W // 2)[None, :]
        ids = ids.unsqueeze(0).repeat(batch, 1, 1, 1)
        return ids.reshape(batch, -1, 3).to("cuda", dtype=dtype)

    txt_ids = torch.zeros(bsz, text.size(1), 3, device="cuda", dtype=dtype)
    scale = 16
    H = 2 * (512 // scale)
    W = 2 * (512 // scale)
    img_ids = _latent_ids(bsz, H, W)
    img = _pack_latents(img, bsz, 16, H, W)

    # ------------------------------------------------------------------
    # 1. build model & simple routing schedule
    # ------------------------------------------------------------------
    transformer = FluxTransformer2DModel.from_config(
        dict(
            attention_head_dim=128,
            guidance_embeds=True,
            in_channels=64,
            joint_attention_dim=4096,
            num_attention_heads=24,
            num_layers=4,
            num_single_layers=8,
            patch_size=1,
            pooled_projection_dim=768,
        )
    ).to("cuda", dtype=dtype)

    # route keeps 50 % of tokens between global layers 2 and 5
    routes = [dict(selection_ratio=0.5, start_layer_idx=2, end_layer_idx=5)]
    transformer.set_router(
        TREADRouter(device="cuda"),
        routes,
    )

    transformer.train()  # routing only works in train mode
    guidance = torch.full((bsz,), 2.0, device="cuda")

    # ------------------------------------------------------------------
    # 2. single debug step
    # ------------------------------------------------------------------
    try:
        out = transformer(
            img,
            encoder_hidden_states=text,
            pooled_projections=pooled,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=guidance,
            attention_mask=attn_mask,
        )
        loss = out.sample.mean()
        loss.backward()

        # forward & backward passed
        pass

    except Exception as e:
        import traceback

        # crash during step
        traceback.print_exc()
