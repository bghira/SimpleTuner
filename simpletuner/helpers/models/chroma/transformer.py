# Copyright 2025 Black Forest Labs, The HuggingFace Team and loadstone-rock.
# Licensed under the Apache License, Version 2.0 (the "License").

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin
from diffusers.loaders import FluxTransformer2DLoadersMixin, FromOriginalModelMixin, PeftAdapterMixin
from diffusers.models._modeling_parallel import ContextParallelInput, ContextParallelOutput
from diffusers.models.attention import AttentionMixin, FeedForward
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.embeddings import PixArtAlphaTextProjection, Timesteps, get_timestep_embedding
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import CombinedTimestepLabelEmbeddings, FP32LayerNorm, RMSNorm
from diffusers.models.transformers.transformer_flux import FluxAttention, FluxAttnProcessor, FluxPosEmbed
from diffusers.utils import USE_PEFT_BACKEND, deprecate, logging, scale_lora_layers, unscale_lora_layers
from diffusers.utils.import_utils import is_torch_npu_available
from diffusers.utils.torch_utils import maybe_allow_in_graph

from simpletuner.helpers.models.flowmap import (
    blend_flowmap_embeddings,
    clone_flowmap_embedder,
    prepare_flowmap_delta_timestep,
    register_flowmap_config,
    set_flowmap_gate,
    validate_flowmap_deltatime_type,
)
from simpletuner.helpers.models.flux.attention import FluxFusedFlashAttnProcessor3
from simpletuner.helpers.musubi_block_swap import MusubiBlockSwapManager
from simpletuner.helpers.training.attention_backend import AttentionBackendController
from simpletuner.helpers.training.gradient_checkpointing_interval import should_checkpoint_block
from simpletuner.helpers.training.grounding.gligen_layers import apply_grounding_fuser
from simpletuner.helpers.training.offloaded_gradient_checkpointer import activation_offload_context
from simpletuner.helpers.training.qk_clip_logging import publish_attention_max_logits
from simpletuner.helpers.training.tread import TREADRouter

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def _store_hidden_state(buffer, key: str, hidden_states: torch.Tensor, image_tokens_start: int | None = None):
    if buffer is None:
        return
    if image_tokens_start is not None and hidden_states.dim() >= 3:
        buffer[key] = hidden_states[:, image_tokens_start:, ...]
    else:
        buffer[key] = hidden_states


def adjust_rotary_embedding_dim(
    rotary_emb: Tuple[torch.Tensor, torch.Tensor],
    target_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ensure rotary embedding tensors match the expected head dimension."""
    if target_dim <= 0:
        return rotary_emb
    cos, sin = rotary_emb
    current_dim = cos.shape[-1]
    if current_dim == target_dim:
        return cos, sin
    if current_dim > target_dim:
        return cos[..., :target_dim], sin[..., :target_dim]

    pad = target_dim - current_dim
    pad_shape = cos.shape[:-1] + (pad,)
    cos_padded = torch.cat([cos, cos.new_zeros(pad_shape)], dim=-1)
    sin_padded = torch.cat([sin, sin.new_zeros(pad_shape)], dim=-1)
    return cos_padded, sin_padded


def _chroma_tokenwise_time_conditioning(
    conditioning_module,
    timestep: torch.Tensor,
) -> torch.Tensor:
    if timestep.ndim != 2:
        return conditioning_module(timestep)

    batch_size, sequence_length = timestep.shape
    conditioning = conditioning_module(timestep.reshape(-1))
    return conditioning.view(batch_size, sequence_length, *conditioning.shape[1:])


def _chroma_prepare_sign_indices(
    timestep_sign: torch.Tensor,
    timestep: torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    sign_tensor = timestep_sign.to(device=device)
    batch_size = timestep.shape[0]

    if timestep.ndim == 1:
        if sign_tensor.ndim == 0:
            return (sign_tensor < 0).long().expand(batch_size)
        if sign_tensor.ndim == 1:
            if sign_tensor.shape[0] == 1:
                return (sign_tensor < 0).long().expand(batch_size)
            if sign_tensor.shape[0] == batch_size:
                return (sign_tensor < 0).long()
            raise ValueError(f"Chroma timestep_sign expected 1 or {batch_size} batch values, got {sign_tensor.shape[0]}.")
        raise ValueError(
            f"Chroma timestep_sign expected a scalar or 1D batch tensor for scalar timesteps, got shape {tuple(sign_tensor.shape)}."
        )

    sequence_length = timestep.shape[1]
    if sign_tensor.ndim == 0:
        return (sign_tensor < 0).long().expand(batch_size, sequence_length)
    if sign_tensor.ndim == 1:
        if sign_tensor.shape[0] == 1:
            return (sign_tensor < 0).long().expand(batch_size, sequence_length)
        if sign_tensor.shape[0] == batch_size:
            return (sign_tensor < 0).long()[:, None].expand(-1, sequence_length)
        raise ValueError(
            f"Chroma tokenwise timestep_sign expected 1 or {batch_size} batch values, got {sign_tensor.shape[0]}."
        )
    if sign_tensor.ndim == 2:
        if sign_tensor.shape[1] != sequence_length:
            raise ValueError(
                f"Chroma tokenwise timestep_sign expected sequence length {sequence_length}, got {sign_tensor.shape[1]}."
            )
        if sign_tensor.shape[0] == 1:
            return (sign_tensor < 0).long().expand(batch_size, -1)
        if sign_tensor.shape[0] == batch_size:
            return (sign_tensor < 0).long()
        raise ValueError(f"Chroma tokenwise timestep_sign expected batch size {batch_size}, got {sign_tensor.shape[0]}.")
    raise ValueError(
        f"Chroma timestep_sign expected scalar, 1D batch tensor, or 2D tokenwise tensor, got shape {tuple(sign_tensor.shape)}."
    )


class ChromaAdaLayerNormZeroPruned(nn.Module):
    r"""
    Norm layer adaptive layer norm zero (adaLN-Zero).

    Parameters:
        embedding_dim (`int`): The size of each embedding vector.
        num_embeddings (`int`): The size of the embeddings dictionary.
    """

    def __init__(self, embedding_dim: int, num_embeddings: Optional[int] = None, norm_type="layer_norm", bias=True):
        super().__init__()
        if num_embeddings is not None:
            self.emb = CombinedTimestepLabelEmbeddings(num_embeddings, embedding_dim)
        else:
            self.emb = None

        if norm_type == "layer_norm":
            self.norm = nn.LayerNorm(embedding_dim, elementwise_affine=False, eps=1e-6)
        elif norm_type == "fp32_layer_norm":
            self.norm = FP32LayerNorm(embedding_dim, elementwise_affine=False, bias=False)
        else:
            raise ValueError(
                f"Unsupported `norm_type` ({norm_type}) provided. Supported ones are: 'layer_norm', 'fp32_layer_norm'."
            )

    def forward(
        self,
        x: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.LongTensor] = None,
        hidden_dtype: Optional[torch.dtype] = None,
        emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.emb is not None:
            emb = self.emb(timestep, class_labels, hidden_dtype=hidden_dtype)
        if emb.ndim == 4:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb.chunk(6, dim=2)
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            shift_mlp = shift_mlp.squeeze(2)
            scale_mlp = scale_mlp.squeeze(2)
            gate_mlp = gate_mlp.squeeze(2)
            x = self.norm(x) * (1 + scale_msa) + shift_msa
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb.flatten(1, 2).chunk(6, dim=1)
            x = self.norm(x) * (1 + scale_msa[:, None]) + shift_msa[:, None]
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class ChromaAdaLayerNormZeroSinglePruned(nn.Module):
    r"""
    Norm layer adaptive layer norm zero (adaLN-Zero).

    Parameters:
        embedding_dim (`int`): The size of each embedding vector.
        num_embeddings (`int`): The size of the embeddings dictionary.
    """

    def __init__(self, embedding_dim: int, norm_type="layer_norm", bias=True):
        super().__init__()

        if norm_type == "layer_norm":
            self.norm = nn.LayerNorm(embedding_dim, elementwise_affine=False, eps=1e-6)
        else:
            raise ValueError(
                f"Unsupported `norm_type` ({norm_type}) provided. Supported ones are: 'layer_norm', 'fp32_layer_norm'."
            )

    def forward(
        self,
        x: torch.Tensor,
        emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if emb.ndim == 4:
            shift_msa, scale_msa, gate_msa = emb.chunk(3, dim=2)
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            x = self.norm(x) * (1 + scale_msa) + shift_msa
        else:
            shift_msa, scale_msa, gate_msa = emb.flatten(1, 2).chunk(3, dim=1)
            x = self.norm(x) * (1 + scale_msa[:, None]) + shift_msa[:, None]
        return x, gate_msa


class ChromaAdaLayerNormContinuousPruned(nn.Module):
    r"""
    Adaptive normalization layer with a norm layer (layer_norm or rms_norm).

    Args:
        embedding_dim (`int`): Embedding dimension to use during projection.
        conditioning_embedding_dim (`int`): Dimension of the input condition.
        elementwise_affine (`bool`, defaults to `True`):
            Boolean flag to denote if affine transformation should be applied.
        eps (`float`, defaults to 1e-5): Epsilon factor.
        bias (`bias`, defaults to `True`): Boolean flag to denote if bias should be use.
        norm_type (`str`, defaults to `"layer_norm"`):
            Normalization layer to use. Values supported: "layer_norm", "rms_norm".
    """

    def __init__(
        self,
        embedding_dim: int,
        conditioning_embedding_dim: int,
        elementwise_affine=True,
        eps=1e-5,
        bias=True,
        norm_type="layer_norm",
    ):
        super().__init__()
        if norm_type == "layer_norm":
            self.norm = nn.LayerNorm(embedding_dim, eps, elementwise_affine, bias)
        elif norm_type == "rms_norm":
            self.norm = RMSNorm(embedding_dim, eps, elementwise_affine)
        else:
            raise ValueError(f"unknown norm_type {norm_type}")

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if emb.ndim == 4:
            shift, scale = torch.chunk(emb.to(x.dtype), 2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
            x = self.norm(x) * (1 + scale) + shift
        else:
            shift, scale = torch.chunk(emb.flatten(1, 2).to(x.dtype), 2, dim=1)
            x = self.norm(x) * (1 + scale)[:, None, :] + shift[:, None, :]
        return x


class ChromaCombinedTimestepTextProjEmbeddings(nn.Module):
    def __init__(self, num_channels: int, out_dim: int):
        super().__init__()

        self.time_proj = Timesteps(num_channels=num_channels, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.guidance_proj = Timesteps(num_channels=num_channels, flip_sin_to_cos=True, downscale_freq_shift=0)

        self.register_buffer(
            "mod_proj",
            get_timestep_embedding(
                torch.arange(out_dim) * 1000, 2 * num_channels, flip_sin_to_cos=True, downscale_freq_shift=0
            ),
            persistent=False,
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        mod_index_length = self.mod_proj.shape[0]
        if timestep.ndim == 0:
            timestep = timestep[None]

        flat_timestep = timestep.reshape(-1)
        timesteps_proj = self.time_proj(flat_timestep).to(dtype=timestep.dtype)
        guidance_proj = self.guidance_proj(torch.zeros_like(flat_timestep)).to(dtype=timestep.dtype, device=timestep.device)

        mod_proj = self.mod_proj.to(dtype=timesteps_proj.dtype, device=timesteps_proj.device).unsqueeze(0)
        mod_proj = mod_proj.expand(flat_timestep.shape[0], -1, -1)
        timestep_guidance = torch.cat([timesteps_proj, guidance_proj], dim=1).unsqueeze(1).expand(-1, mod_index_length, -1)
        input_vec = torch.cat([timestep_guidance, mod_proj], dim=-1).to(timestep.dtype)

        if timestep.ndim == 2:
            return input_vec.view(timestep.shape[0], timestep.shape[1], mod_index_length, -1)
        return input_vec


class ChromaApproximator(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, n_layers: int = 5):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim, bias=True)
        self.layers = nn.ModuleList(
            [PixArtAlphaTextProjection(hidden_dim, hidden_dim, act_fn="silu") for _ in range(n_layers)]
        )
        self.norms = nn.ModuleList([nn.RMSNorm(hidden_dim) for _ in range(n_layers)])
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = self.in_proj(x)

        for layer, norms in zip(self.layers, self.norms):
            x = x + layer(norms(x))

        return self.out_proj(x)


@maybe_allow_in_graph
class ChromaSingleTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.mlp_hidden_dim = int(dim * mlp_ratio)
        self.norm = ChromaAdaLayerNormZeroSinglePruned(dim)
        self.proj_mlp = nn.Linear(dim, self.mlp_hidden_dim)
        self.act_mlp = nn.GELU(approximate="tanh")
        self.proj_out = nn.Linear(dim + self.mlp_hidden_dim, dim)

        if is_torch_npu_available():
            from diffusers.models.attention_processor import FluxAttnProcessor2_0_NPU

            deprecation_message = (
                "Defaulting to FluxAttnProcessor2_0_NPU for NPU devices will be removed. Attention processors "
                "should be set explicitly using the `set_attn_processor` method."
            )
            deprecate("npu_processor", "0.34.0", deprecation_message)
            processor = FluxAttnProcessor2_0_NPU()
        else:
            processor = FluxAttnProcessor()

        self.attn = FluxAttention(
            query_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            bias=True,
            processor=processor,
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
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return hidden_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        checkpoint_ffn: bool = False,
        checkpoint_fn: Any | None = None,
        offload_attention: bool = False,
    ) -> torch.Tensor:
        residual = hidden_states
        norm_hidden_states, gate = self.norm(hidden_states, emb=temb)
        joint_attention_kwargs = joint_attention_kwargs or {}

        if attention_mask is not None:
            attention_mask = attention_mask[:, None, None, :] * attention_mask[:, None, :, None]

        # Roughly mirror FluxAttention internals to expose per-head max logits for QK-Clip.
        try:
            q_module = getattr(self.attn, "to_q", None)
            k_module = getattr(self.attn, "to_k", None)
            q_param = q_module.weight if q_module is not None else None
            k_param = k_module.weight if k_module is not None else None
            if AttentionBackendController.lookup_param_name(q_param) or AttentionBackendController.lookup_param_name(
                k_param
            ):
                q_proj = self.attn.to_q(norm_hidden_states)
                k_proj = self.attn.to_k(norm_hidden_states)
                if getattr(self.attn, "norm_q", None) is not None:
                    q_proj = self.attn.norm_q(q_proj)
                if getattr(self.attn, "norm_k", None) is not None:
                    k_proj = self.attn.norm_k(k_proj)
                head_dim = q_proj.shape[-1] // self.attn.heads
                q_proj = q_proj.view(q_proj.shape[0], q_proj.shape[1], self.attn.heads, head_dim).transpose(1, 2)
                k_proj = k_proj.view(k_proj.shape[0], k_proj.shape[1], self.attn.heads, head_dim).transpose(1, 2)
                publish_attention_max_logits(
                    q_proj,
                    k_proj,
                    attention_mask,
                    q_param,
                    k_param,
                )
        except Exception:
            logger.debug("ChromaFluxSingleTransformerBlock failed to publish QK-Clip logits.", exc_info=True)

        with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
            attn_output = self.attn(
                hidden_states=norm_hidden_states,
                image_rotary_emb=image_rotary_emb,
                attention_mask=attention_mask,
                **joint_attention_kwargs,
            )
        publish_attention_max_logits(
            getattr(self.attn, "last_query", None) if hasattr(self.attn, "last_query") else None,
            getattr(self.attn, "last_key", None) if hasattr(self.attn, "last_key") else None,
            attention_mask,
            getattr(self.attn, "to_q", None) and self.attn.to_q.weight,
            getattr(self.attn, "to_k", None) and self.attn.to_k.weight,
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
            )
        return self._ffn_forward(residual, norm_hidden_states, attn_output, gate)


@maybe_allow_in_graph
class ChromaTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm: str = "rms_norm",
        eps: float = 1e-6,
    ):
        super().__init__()
        self.norm1 = ChromaAdaLayerNormZeroPruned(dim)
        self.norm1_context = ChromaAdaLayerNormZeroPruned(dim)

        self.attn = FluxAttention(
            query_dim=dim,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=False,
            bias=True,
            processor=FluxAttnProcessor(),
            eps=eps,
        )

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")

        self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff_context = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")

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
        ip_attn_output: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_hidden_states = self.norm2(hidden_states)
        if scale_mlp.ndim == 2:
            norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        else:
            norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp

        ff_output = self.ff(norm_hidden_states)
        if gate_mlp.ndim == 2:
            gate_mlp = gate_mlp.unsqueeze(1)
        hidden_states = hidden_states + gate_mlp * ff_output
        if ip_attn_output is not None:
            hidden_states = hidden_states + ip_attn_output

        norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
        norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]

        context_ff_output = self.ff_context(norm_encoder_hidden_states)
        if c_gate_mlp.ndim == 2:
            c_gate_mlp = c_gate_mlp.unsqueeze(1)
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp * context_ff_output
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

        return encoder_hidden_states, hidden_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        image_temb: torch.Tensor,
        text_temb: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        checkpoint_ffn: bool = False,
        checkpoint_fn: Any | None = None,
        offload_attention: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden_states, emb=image_temb)

        norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_context(
            encoder_hidden_states, emb=text_temb
        )
        joint_attention_kwargs = joint_attention_kwargs or {}
        if attention_mask is not None:
            attention_mask = attention_mask[:, None, None, :] * attention_mask[:, None, :, None]

        try:
            q_module = getattr(self.attn, "to_q", None)
            k_module = getattr(self.attn, "to_k", None)
            q_param = q_module.weight if q_module is not None else None
            k_param = k_module.weight if k_module is not None else None
            if AttentionBackendController.lookup_param_name(q_param) or AttentionBackendController.lookup_param_name(
                k_param
            ):
                q_proj = self.attn.to_q(norm_hidden_states)
                k_proj = self.attn.to_k(norm_encoder_hidden_states)
                if getattr(self.attn, "norm_q", None) is not None:
                    q_proj = self.attn.norm_q(q_proj)
                if getattr(self.attn, "norm_k", None) is not None:
                    k_proj = self.attn.norm_k(k_proj)
                head_dim = q_proj.shape[-1] // self.attn.heads
                q_proj = q_proj.view(q_proj.shape[0], q_proj.shape[1], self.attn.heads, head_dim).transpose(1, 2)
                k_proj = k_proj.view(k_proj.shape[0], k_proj.shape[1], self.attn.heads, head_dim).transpose(1, 2)
                publish_attention_max_logits(
                    q_proj,
                    k_proj,
                    attention_mask,
                    q_param,
                    k_param,
                )
        except Exception:
            logger.debug("ChromaTransformerBlock failed to publish QK-Clip logits.", exc_info=True)

        with activation_offload_context(offload_attention, label=f"{self.__class__.__qualname__}:attention"):
            attention_outputs = self.attn(
                hidden_states=norm_hidden_states,
                encoder_hidden_states=norm_encoder_hidden_states,
                image_rotary_emb=image_rotary_emb,
                attention_mask=attention_mask,
                **joint_attention_kwargs,
            )

        ip_attn_output = None
        if len(attention_outputs) == 2:
            attn_output, context_attn_output = attention_outputs
        elif len(attention_outputs) == 3:
            attn_output, context_attn_output, ip_attn_output = attention_outputs

        if gate_msa.ndim == 2:
            gate_msa = gate_msa.unsqueeze(1)
        attn_output = gate_msa * attn_output
        hidden_states = hidden_states + attn_output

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


class ChromaTransformer2DModel(
    ModelMixin,
    ConfigMixin,
    PeftAdapterMixin,
    FromOriginalModelMixin,
    FluxTransformer2DLoadersMixin,
    CacheMixin,
    AttentionMixin,
):
    """
    The Transformer model introduced in Flux, modified for Chroma.
    """

    ANYFLOW2_OUTPUT_PROJECTIONS = ("proj_out",)

    _supports_gradient_checkpointing = True
    _supports_ffn_gradient_checkpointing = True
    _supports_attention_activation_offload = True
    _no_split_modules = ["ChromaTransformerBlock", "ChromaSingleTransformerBlock"]
    _repeated_blocks = ["ChromaTransformerBlock", "ChromaSingleTransformerBlock"]
    _skip_layerwise_casting_patterns = ["pos_embed", "norm"]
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
        out_channels: Optional[int] = None,
        num_layers: int = 19,
        num_single_layers: int = 38,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 4096,
        axes_dims_rope: Tuple[int, ...] = (16, 56, 56),
        approximator_num_channels: int = 64,
        approximator_hidden_dim: int = 5120,
        approximator_layers: int = 5,
        enable_time_sign_embed: bool = False,
        musubi_blocks_to_swap: int = 0,
        musubi_block_swap_device: str = "cpu",
        gate_value: Optional[float] = None,
        deltatime_type: Optional[str] = None,
    ):
        super().__init__()
        effective_out_channels = out_channels or in_channels
        self.register_to_config(
            patch_size=patch_size,
            in_channels=in_channels,
            out_channels=effective_out_channels,
            num_layers=num_layers,
            num_single_layers=num_single_layers,
            attention_head_dim=attention_head_dim,
            num_attention_heads=num_attention_heads,
            joint_attention_dim=joint_attention_dim,
            axes_dims_rope=axes_dims_rope,
            approximator_num_channels=approximator_num_channels,
            approximator_hidden_dim=approximator_hidden_dim,
            approximator_layers=approximator_layers,
            enable_time_sign_embed=enable_time_sign_embed,
            musubi_blocks_to_swap=musubi_blocks_to_swap,
            musubi_block_swap_device=musubi_block_swap_device,
            gate_value=gate_value,
            deltatime_type=deltatime_type,
        )
        self.out_channels = effective_out_channels
        self.inner_dim = num_attention_heads * attention_head_dim

        self.pos_embed = FluxPosEmbed(theta=10000, axes_dim=axes_dims_rope)

        self.time_text_embed = ChromaCombinedTimestepTextProjEmbeddings(
            num_channels=approximator_num_channels // 4,
            out_dim=3 * num_single_layers + 2 * 6 * num_layers + 2,
        )
        # Signed-time embedding for TwinFlow-style negative time handling.
        self.time_sign_embed: Optional[nn.Embedding] = None
        if enable_time_sign_embed:
            self.time_sign_embed = nn.Embedding(2, self.inner_dim)
            nn.init.zeros_(self.time_sign_embed.weight)
        self.distilled_guidance_layer = ChromaApproximator(
            in_dim=approximator_num_channels,
            out_dim=self.inner_dim,
            hidden_dim=approximator_hidden_dim,
            n_layers=approximator_layers,
        )
        self.delta_distilled_guidance_layer: Optional[nn.Module] = None
        self.flowmap_deltatime_type: Optional[str] = None
        self.register_buffer("flowmap_delta_emb_gate", torch.tensor([0.25], dtype=torch.float32), persistent=False)
        if deltatime_type is not None:
            self.enable_flowmap_time_conditioning(
                gate_value=0.25 if gate_value is None else float(gate_value),
                deltatime_type=deltatime_type,
            )

        self.context_embedder = nn.Linear(joint_attention_dim, self.inner_dim)
        self.x_embedder = nn.Linear(in_channels, self.inner_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                ChromaTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                )
                for _ in range(num_layers)
            ]
        )

        self.single_transformer_blocks = nn.ModuleList(
            [
                ChromaSingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                )
                for _ in range(num_single_layers)
            ]
        )

        self.norm_out = ChromaAdaLayerNormContinuousPruned(
            self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6
        )
        self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=True)

        self.gradient_checkpointing = False
        self.gradient_checkpointing_interval = None
        self.gradient_checkpointing_segment_stride = None
        self.gradient_checkpointing_offload_attention = False
        self.gradient_checkpointing_backend = "torch"

        total_layers = num_layers + num_single_layers
        self._musubi_block_swap = MusubiBlockSwapManager.build(
            depth=total_layers,
            blocks_to_swap=musubi_blocks_to_swap,
            swap_device=musubi_block_swap_device,
            logger=logger,
        )

    def fuse_qkv_projections(self, preferred_backend: Optional[str] = None):
        processor = FluxFusedFlashAttnProcessor3(preferred_backend=preferred_backend)
        for module in self.modules():
            if isinstance(module, FluxAttention):
                module.fuse_projections()
                module.set_processor(processor)

    def unfuse_qkv_projections(self):
        for module in self.modules():
            if isinstance(module, FluxAttention):
                module.unfuse_projections()
                module.set_processor(FluxAttnProcessor())

    def set_gradient_checkpointing_interval(self, interval: int):
        """
        Sets how often gradient checkpointing should be applied when enabled.
        """
        self.gradient_checkpointing_interval = interval

    def set_gradient_checkpointing_segment_stride(self, segment_stride: int | None):
        self.gradient_checkpointing_segment_stride = segment_stride

    def set_gradient_checkpointing_offload_attention(self, enabled: bool):
        self.gradient_checkpointing_offload_attention = bool(enabled)

    def set_gradient_checkpointing_backend(self, backend: str):
        self.gradient_checkpointing_backend = backend

    def set_router(self, router: TREADRouter, routes: List[Dict[str, Any]]):
        self._tread_router = router
        self._tread_routes = routes

    def enable_flowmap_time_conditioning(self, gate_value: float = 0.25, deltatime_type: str = "r") -> None:
        self.flowmap_deltatime_type = validate_flowmap_deltatime_type(deltatime_type, model_name="Chroma")
        if self.delta_distilled_guidance_layer is None:
            self.delta_distilled_guidance_layer = clone_flowmap_embedder(self.distilled_guidance_layer)
        set_flowmap_gate(self, gate_value)
        register_flowmap_config(self, gate_value, deltatime_type)

    @staticmethod
    def _route_rope(rope, info, keep_len: int, batch: int):
        """
        Apply the router's shuffle and slice to rotary embeddings.

        Accepts either a tensor of shape (S, D) or a tuple (cos, sin).
        Returns a batched tensor (B, keep_len, D) or tuple of tensors.
        """

        def _route_one(r: torch.Tensor) -> torch.Tensor:
            rB = r.unsqueeze(0).expand(batch, -1, -1)
            shuf = torch.take_along_dim(rB, info.ids_shuffle.unsqueeze(-1).expand_as(rB), dim=1)
            return shuf[:, :keep_len, :]

        if isinstance(rope, tuple):
            return tuple(_route_one(r) for r in rope)
        return _route_one(rope)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        timestep_sign: Optional[torch.Tensor] = None,
        r_timestep: Optional[torch.Tensor] = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        controlnet_block_samples=None,
        controlnet_single_block_samples=None,
        return_dict: bool = True,
        controlnet_blocks_repeat: bool = False,
        force_keep_mask: Optional[torch.Tensor] = None,
        hidden_states_buffer: Optional[dict] = None,
        skip_layers: Optional[List[int]] = None,
        grounding_kwargs: dict | None = None,
    ) -> Union[torch.Tensor, Transformer2DModelOutput]:
        if joint_attention_kwargs is not None:
            joint_attention_kwargs = joint_attention_kwargs.copy()
            lora_scale = joint_attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            scale_lora_layers(self, lora_scale)
        else:
            if joint_attention_kwargs is not None and joint_attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
                )

        hidden_states = self.x_embedder(hidden_states)

        timestep = timestep.to(hidden_states.dtype) * 1000
        if timestep.ndim == 2 and timestep.shape[1] != hidden_states.shape[1]:
            raise ValueError(
                f"Chroma expected tokenwise timesteps with sequence length {hidden_states.shape[1]}, got {timestep.shape[1]}."
            )

        input_vec = _chroma_tokenwise_time_conditioning(self.time_text_embed, timestep)
        pooled_temb = self.distilled_guidance_layer(input_vec)
        if r_timestep is not None:
            if self.delta_distilled_guidance_layer is None or self.flowmap_deltatime_type is None:
                raise ValueError(
                    "Chroma FlowMap conditioning requires `enable_flowmap_time_conditioning()` before training."
                )
            r_timestep = r_timestep.to(device=timestep.device, dtype=timestep.dtype) * 1000
            delta_timestep = prepare_flowmap_delta_timestep(
                timestep,
                r_timestep,
                self.flowmap_deltatime_type,
                model_name="Chroma",
            )
            delta_input_vec = _chroma_tokenwise_time_conditioning(self.time_text_embed, delta_timestep)
            delta_pooled_temb = self.delta_distilled_guidance_layer(delta_input_vec)
            pooled_temb = blend_flowmap_embeddings(pooled_temb, delta_pooled_temb, self.flowmap_delta_emb_gate)
        if timestep_sign is not None:
            if self.time_sign_embed is None:
                raise ValueError(
                    "timestep_sign was provided but the model was loaded without `enable_time_sign_embed=True`. "
                    "Enable TwinFlow (or load a TwinFlow-compatible checkpoint) to use signed-timestep conditioning."
                )
            sign_idx = _chroma_prepare_sign_indices(timestep_sign, timestep, device=hidden_states.device)
            sign_embed = self.time_sign_embed(sign_idx).to(dtype=pooled_temb.dtype, device=hidden_states.device)
            if pooled_temb.ndim == 4:
                pooled_temb = pooled_temb + sign_embed.unsqueeze(2)
            else:
                pooled_temb = pooled_temb + sign_embed.unsqueeze(1)

        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        if pooled_temb.ndim == 4:
            pooled_text_temb = pooled_temb.mean(dim=1)
        else:
            pooled_text_temb = pooled_temb

        if txt_ids.ndim == 3:
            logger.warning(
                "Passing `txt_ids` 3d torch.Tensor is deprecated."
                "Please remove the batch dimension and pass it as a 2d torch Tensor"
            )
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            logger.warning(
                "Passing `img_ids` 3d torch.Tensor is deprecated."
                "Please remove the batch dimension and pass it as a 2d torch Tensor"
            )
            img_ids = img_ids[0]

        ids = torch.cat((txt_ids, img_ids), dim=0)
        image_rotary_emb = self.pos_embed(ids)
        target_rotary_dim = getattr(self.config, "attention_head_dim", None)
        if target_rotary_dim is not None:
            image_rotary_emb = adjust_rotary_embedding_dim(image_rotary_emb, int(target_rotary_dim))

        if joint_attention_kwargs is not None and "ip_adapter_image_embeds" in joint_attention_kwargs:
            ip_adapter_image_embeds = joint_attention_kwargs.pop("ip_adapter_image_embeds")
            ip_hidden_states = self.encoder_hid_proj(ip_adapter_image_embeds)
            joint_attention_kwargs.update({"ip_hidden_states": ip_hidden_states})

        txt_len = encoder_hidden_states.shape[1]
        skip_layers_set = set(skip_layers) if skip_layers is not None else None

        routes = self._tread_routes or []
        router = self._tread_router
        use_routing = self.training and len(routes) > 0 and torch.is_grad_enabled()
        route_ptr = 0
        routing_now = False
        tread_mask_info = None
        saved_tokens = None
        global_idx = getattr(self, "_diffusion_blocks_active_global_start", 0)
        current_rope = image_rotary_emb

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

        # Musubi block swap activation
        combined_blocks = list(self.transformer_blocks) + list(self.single_transformer_blocks)
        musubi_manager = self._musubi_block_swap
        musubi_offload_active = False
        grad_enabled = torch.is_grad_enabled()
        if musubi_manager is not None:
            musubi_offload_active = musubi_manager.activate(combined_blocks, hidden_states.device, grad_enabled)

        # GLIGEN grounding (allow tunneling through attention kwargs for pipeline inference)
        if grounding_kwargs is None:
            grounding_kwargs = (joint_attention_kwargs or {}).get("_grounding_kwargs")
        grounding_objs = None
        if hasattr(self, "position_net") and grounding_kwargs is not None:
            grounding_objs = self.position_net(**grounding_kwargs)

        for index_block, block in enumerate(self.transformer_blocks):
            actual_index = global_idx
            img_offset = 3 * len(self.single_transformer_blocks)
            txt_offset = img_offset + 6 * len(self.transformer_blocks)
            img_modulation = img_offset + 6 * index_block
            text_modulation = txt_offset + 6 * index_block
            if pooled_temb.ndim == 4:
                image_temb = pooled_temb[:, :, img_modulation : img_modulation + 6]
                text_temb = pooled_text_temb[:, text_modulation : text_modulation + 6]
            else:
                image_temb = pooled_temb[:, img_modulation : img_modulation + 6]
                text_temb = pooled_text_temb[:, text_modulation : text_modulation + 6]

            if use_routing and route_ptr < len(routes) and global_idx == routes[route_ptr]["start_layer_idx"]:
                mask_ratio = routes[route_ptr]["selection_ratio"]
                mask_for_stage = force_keep_mask
                if mask_for_stage is not None and mask_for_stage.shape[1] != hidden_states.shape[1]:
                    mask_for_stage = mask_for_stage[:, -hidden_states.shape[1] :]
                tread_mask_info = router.get_mask(
                    hidden_states,
                    mask_ratio=mask_ratio,
                    force_keep=mask_for_stage,
                )
                saved_tokens = hidden_states.clone()
                hidden_states = router.start_route(hidden_states, tread_mask_info)
                routing_now = True

                text_rope_b = tuple(r[:txt_len].unsqueeze(0).expand(hidden_states.size(0), -1, -1) for r in image_rotary_emb)
                image_only_rope = tuple(r[txt_len:] for r in image_rotary_emb)
                img_rope_r = self._route_rope(
                    image_only_rope,
                    tread_mask_info,
                    keep_len=hidden_states.size(1),
                    batch=hidden_states.size(0),
                )
                current_rope = tuple(torch.cat([tr, ir], dim=1) for tr, ir in zip(text_rope_b, img_rope_r))

            if skip_layers_set is not None and actual_index in skip_layers_set:
                if controlnet_block_samples is not None:
                    interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
                    interval_control = int(np.ceil(interval_control))
                    if controlnet_blocks_repeat:
                        hidden_states = hidden_states + controlnet_block_samples[index_block % len(controlnet_block_samples)]
                    else:
                        hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]

                if routing_now and route_ptr < len(routes) and actual_index == routes[route_ptr]["end_layer_idx"]:
                    hidden_states = router.end_route(
                        hidden_states,
                        tread_mask_info,
                        original_x=saved_tokens,
                    )
                    routing_now = False
                    route_ptr += 1
                    current_rope = image_rotary_emb

                global_idx += 1
                continue

            use_checkpoint = (
                torch.is_grad_enabled()
                and self.gradient_checkpointing
                and should_checkpoint_block(
                    index_block,
                    self.gradient_checkpointing,
                    self.gradient_checkpointing_interval,
                    self.gradient_checkpointing_segment_stride,
                )
            )

            if musubi_offload_active and musubi_manager.is_managed_block(global_idx):
                musubi_manager.stream_in(
                    block,
                    hidden_states.device,
                    checkpointed=use_checkpoint and not self.gradient_checkpointing_backend.endswith("-ffn"),
                )

            if use_checkpoint:
                if self.gradient_checkpointing_backend.startswith("unsloth"):
                    from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                    checkpoint_fn = offloaded_checkpoint
                else:
                    checkpoint_fn = self._gradient_checkpointing_func

                if self.gradient_checkpointing_backend.endswith("-ffn"):
                    encoder_hidden_states, hidden_states = block(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        image_temb=image_temb,
                        text_temb=text_temb,
                        image_rotary_emb=current_rope,
                        attention_mask=attention_mask,
                        joint_attention_kwargs=joint_attention_kwargs,
                        checkpoint_ffn=True,
                        checkpoint_fn=checkpoint_fn,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                    )
                else:

                    def run_checkpointed_block(
                        checkpoint_hidden_states,
                        checkpoint_encoder_hidden_states,
                        checkpoint_image_temb,
                        checkpoint_text_temb,
                        checkpoint_rope,
                        checkpoint_attention_mask,
                        checkpoint_block=block,
                    ):
                        return checkpoint_block(
                            hidden_states=checkpoint_hidden_states,
                            encoder_hidden_states=checkpoint_encoder_hidden_states,
                            image_temb=checkpoint_image_temb,
                            text_temb=checkpoint_text_temb,
                            image_rotary_emb=checkpoint_rope,
                            attention_mask=checkpoint_attention_mask,
                            joint_attention_kwargs=joint_attention_kwargs,
                            offload_attention=self.gradient_checkpointing_offload_attention,
                        )

                    encoder_hidden_states, hidden_states = checkpoint_fn(
                        run_checkpointed_block,
                        hidden_states,
                        encoder_hidden_states,
                        image_temb,
                        text_temb,
                        current_rope,
                        attention_mask,
                    )

            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    image_temb=image_temb,
                    text_temb=text_temb,
                    image_rotary_emb=current_rope,
                    attention_mask=attention_mask,
                    joint_attention_kwargs=joint_attention_kwargs,
                    offload_attention=self.gradient_checkpointing_offload_attention,
                )

            if grounding_objs is not None and hasattr(block, "fuser"):
                hidden_states = apply_grounding_fuser(block.fuser, hidden_states, grounding_objs)

            if controlnet_block_samples is not None:
                interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
                interval_control = int(np.ceil(interval_control))
                if controlnet_blocks_repeat:
                    hidden_states = hidden_states + controlnet_block_samples[index_block % len(controlnet_block_samples)]
                else:
                    hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]

            if routing_now and route_ptr < len(routes) and global_idx == routes[route_ptr]["end_layer_idx"]:
                hidden_states = router.end_route(
                    hidden_states,
                    tread_mask_info,
                    original_x=saved_tokens,
                )
                routing_now = False
                route_ptr += 1
                current_rope = image_rotary_emb

            if musubi_offload_active and musubi_manager.is_managed_block(global_idx):
                musubi_manager.stream_out(block)
            _store_hidden_state(hidden_states_buffer, f"layer_{global_idx}", hidden_states)
            global_idx += 1

        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        txt_len = encoder_hidden_states.shape[1]

        for index_block, block in enumerate(self.single_transformer_blocks):
            actual_index = global_idx
            start_idx = 3 * index_block
            if pooled_temb.ndim == 4:
                image_temb = pooled_temb[:, :, start_idx : start_idx + 3]
                text_temb = pooled_text_temb[:, start_idx : start_idx + 3]
                temb = torch.cat(
                    (
                        text_temb[:, None].expand(-1, txt_len, -1, -1),
                        image_temb,
                    ),
                    dim=1,
                )
            else:
                temb = pooled_temb[:, start_idx : start_idx + 3]

            if use_routing and route_ptr < len(routes) and global_idx == routes[route_ptr]["start_layer_idx"]:
                mask_ratio = routes[route_ptr]["selection_ratio"]

                text_tok = hidden_states[:, :txt_len, :]
                img_tok = hidden_states[:, txt_len:, :]

                fkm = None
                if force_keep_mask is not None:
                    if force_keep_mask.shape[1] == img_tok.shape[1]:
                        fkm = force_keep_mask
                    elif force_keep_mask.shape[1] == txt_len + img_tok.shape[1]:
                        fkm = force_keep_mask[:, txt_len:]
                    else:
                        fkm = force_keep_mask[:, -img_tok.shape[1] :]
                tread_mask_info = router.get_mask(
                    img_tok,
                    mask_ratio=mask_ratio,
                    force_keep=fkm,
                )
                saved_tokens = img_tok.clone()
                img_tok = router.start_route(img_tok, tread_mask_info)

                hidden_states = torch.cat([text_tok, img_tok], dim=1)
                routing_now = True

                if attention_mask is not None:
                    pad = torch.zeros(
                        attention_mask.size(0),
                        img_tok.size(1),
                        device=attention_mask.device,
                        dtype=attention_mask.dtype,
                    )
                    attention_mask = torch.cat([attention_mask[:, :txt_len], pad], dim=1)

                text_rope_b = tuple(r[:txt_len].unsqueeze(0).expand(img_tok.size(0), -1, -1) for r in image_rotary_emb)
                img_rope_r = self._route_rope(
                    tuple(r[txt_len:] for r in image_rotary_emb),
                    tread_mask_info,
                    keep_len=img_tok.size(1),
                    batch=img_tok.size(0),
                )
                current_rope = tuple(torch.cat([tr, ir], dim=1) for tr, ir in zip(text_rope_b, img_rope_r))

            if skip_layers_set is not None and actual_index in skip_layers_set:
                if controlnet_single_block_samples is not None:
                    interval_control = len(self.single_transformer_blocks) / len(controlnet_single_block_samples)
                    interval_control = int(np.ceil(interval_control))
                    hidden_states[:, encoder_hidden_states.shape[1] :, ...] = (
                        hidden_states[:, encoder_hidden_states.shape[1] :, ...]
                        + controlnet_single_block_samples[index_block // interval_control]
                    )

                if routing_now and route_ptr < len(routes) and actual_index == routes[route_ptr]["end_layer_idx"]:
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

                global_idx += 1
                continue

            use_checkpoint = (
                torch.is_grad_enabled()
                and self.gradient_checkpointing
                and should_checkpoint_block(
                    index_block,
                    self.gradient_checkpointing,
                    self.gradient_checkpointing_interval,
                    self.gradient_checkpointing_segment_stride,
                )
            )

            if musubi_offload_active and musubi_manager.is_managed_block(global_idx):
                musubi_manager.stream_in(
                    block,
                    hidden_states.device,
                    checkpointed=use_checkpoint and not self.gradient_checkpointing_backend.endswith("-ffn"),
                )

            if use_checkpoint:
                if self.gradient_checkpointing_backend.startswith("unsloth"):
                    from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                    checkpoint_fn = offloaded_checkpoint
                else:
                    checkpoint_fn = self._gradient_checkpointing_func

                if self.gradient_checkpointing_backend.endswith("-ffn"):
                    hidden_states = block(
                        hidden_states=hidden_states,
                        temb=temb,
                        image_rotary_emb=current_rope,
                        attention_mask=attention_mask,
                        joint_attention_kwargs=joint_attention_kwargs,
                        checkpoint_ffn=True,
                        checkpoint_fn=checkpoint_fn,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                    )
                else:

                    def run_checkpointed_block(
                        checkpoint_hidden_states,
                        checkpoint_temb,
                        checkpoint_rope,
                        checkpoint_block=block,
                    ):
                        return checkpoint_block(
                            hidden_states=checkpoint_hidden_states,
                            temb=checkpoint_temb,
                            image_rotary_emb=checkpoint_rope,
                            attention_mask=attention_mask,
                            joint_attention_kwargs=joint_attention_kwargs,
                            offload_attention=self.gradient_checkpointing_offload_attention,
                        )

                    hidden_states = checkpoint_fn(
                        run_checkpointed_block,
                        hidden_states,
                        temb,
                        current_rope,
                    )

            else:
                hidden_states = block(
                    hidden_states=hidden_states,
                    temb=temb,
                    image_rotary_emb=current_rope,
                    attention_mask=attention_mask,
                    joint_attention_kwargs=joint_attention_kwargs,
                    offload_attention=self.gradient_checkpointing_offload_attention,
                )

            if grounding_objs is not None and hasattr(block, "fuser"):
                hidden_states = apply_grounding_fuser(block.fuser, hidden_states, grounding_objs, txt_len=txt_len)

            if controlnet_single_block_samples is not None:
                interval_control = len(self.single_transformer_blocks) / len(controlnet_single_block_samples)
                interval_control = int(np.ceil(interval_control))
                hidden_states[:, encoder_hidden_states.shape[1] :, ...] = (
                    hidden_states[:, encoder_hidden_states.shape[1] :, ...]
                    + controlnet_single_block_samples[index_block // interval_control]
                )

            if routing_now and route_ptr < len(routes) and global_idx == routes[route_ptr]["end_layer_idx"]:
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

            if musubi_offload_active and musubi_manager.is_managed_block(global_idx):
                musubi_manager.stream_out(block)
            _store_hidden_state(hidden_states_buffer, f"layer_{global_idx}", hidden_states, image_tokens_start=txt_len)
            global_idx += 1

        hidden_states = hidden_states[:, encoder_hidden_states.shape[1] :, ...]

        if pooled_temb.ndim == 4:
            temb = pooled_temb[:, :, -2:]
        else:
            temb = pooled_temb[:, -2:]
        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)

        if USE_PEFT_BACKEND:
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)
