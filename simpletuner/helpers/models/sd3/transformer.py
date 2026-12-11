# Copyright 2024 Stability AI, The HuggingFace Team and The InstantX Team and 2025 bghira. All rights reserved.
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


from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.models._modeling_parallel import ContextParallelInput, ContextParallelOutput
from diffusers.models.attention import JointTransformerBlock, _chunked_feed_forward
from diffusers.models.attention_processor import Attention, AttentionProcessor
from diffusers.models.embeddings import CombinedTimestepTextProjEmbeddings, PatchEmbed
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import AdaLayerNormContinuous
from diffusers.utils import USE_PEFT_BACKEND, is_torch_version, logging, scale_lora_layers, unscale_lora_layers

from simpletuner.helpers.models.flowmap import (
    blend_flowmap_embeddings,
    clone_flowmap_embedder,
    flowmap_timestep_embedding,
    prepare_flowmap_delta_timestep,
    register_flowmap_config,
    set_flowmap_gate,
    validate_flowmap_deltatime_type,
)
from simpletuner.helpers.musubi_block_swap import MusubiBlockSwapManager
from simpletuner.helpers.training.checkpointing import checkpoint as simpletuner_checkpoint
from simpletuner.helpers.training.gradient_checkpointing_interval import checkpoint_sequential_state, should_checkpoint_block
from simpletuner.helpers.training.grounding.gligen_layers import apply_grounding_fuser
from simpletuner.helpers.training.offloaded_gradient_checkpointer import activation_offload_context
from simpletuner.helpers.training.packed_attention_processors import PackedJointAttnProcessor2_0
from simpletuner.helpers.training.tread import TREADRouter
from simpletuner.helpers.utils.patching import CallableDict, MutableModuleList, PatchableModule

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def _store_hidden_state(buffer, key: str, hidden_states: torch.Tensor, image_tokens_start: int | None = None):
    if buffer is None:
        return
    if image_tokens_start is not None and hidden_states.dim() >= 3:
        buffer[key] = hidden_states[:, image_tokens_start:, ...]
    else:
        buffer[key] = hidden_states


def _sd3_tokenwise_conditioning(
    conditioning_module: CombinedTimestepTextProjEmbeddings,
    timestep: torch.Tensor,
    pooled_projections: torch.Tensor,
) -> torch.Tensor:
    if timestep.ndim != 2:
        return conditioning_module(timestep, pooled_projections)

    batch_size, sequence_length = timestep.shape
    flat_timestep = timestep.reshape(-1)
    repeated_pooled = (
        pooled_projections[:, None, :].expand(-1, sequence_length, -1).reshape(-1, pooled_projections.shape[-1])
    )
    conditioning = conditioning_module(flat_timestep, repeated_pooled)
    return conditioning.view(batch_size, sequence_length, -1)


def _sd3_tokenwise_flowmap_conditioning(
    conditioning_module: CombinedTimestepTextProjEmbeddings,
    delta_timestep_embedder: Optional[nn.Module],
    timestep: torch.Tensor,
    pooled_projections: torch.Tensor,
    r_timestep: torch.Tensor,
    deltatime_type: Optional[str],
    gate: torch.Tensor,
) -> torch.Tensor:
    if delta_timestep_embedder is None or deltatime_type is None:
        raise ValueError("SD3 FlowMap conditioning requires `enable_flowmap_time_conditioning()` before training.")

    delta_timestep = prepare_flowmap_delta_timestep(
        timestep,
        r_timestep,
        deltatime_type,
        model_name="SD3",
    )

    def embed_time(time_values: torch.Tensor, timestep_embedder: nn.Module) -> torch.Tensor:
        return flowmap_timestep_embedding(
            time_proj=conditioning_module.time_proj,
            timestep_embedder=timestep_embedder,
            timestep=time_values,
            dtype=pooled_projections.dtype,
        )

    if timestep.ndim != 2:
        timestep_emb = embed_time(timestep, conditioning_module.timestep_embedder)
        delta_emb = embed_time(delta_timestep, delta_timestep_embedder)
        return blend_flowmap_embeddings(timestep_emb, delta_emb, gate) + conditioning_module.text_embedder(
            pooled_projections
        )

    batch_size, sequence_length = timestep.shape
    flat_timestep = timestep.reshape(-1)
    flat_delta_timestep = delta_timestep.reshape(-1)
    repeated_pooled = (
        pooled_projections[:, None, :].expand(-1, sequence_length, -1).reshape(-1, pooled_projections.shape[-1])
    )
    timestep_emb = embed_time(flat_timestep, conditioning_module.timestep_embedder)
    delta_emb = embed_time(flat_delta_timestep, delta_timestep_embedder)
    conditioning = blend_flowmap_embeddings(timestep_emb, delta_emb, gate) + conditioning_module.text_embedder(
        repeated_pooled
    )
    return conditioning.view(batch_size, sequence_length, -1)


def _sd3_apply_ada_layer_norm_zero(norm, hidden_states: torch.Tensor, emb: torch.Tensor):
    if emb.ndim == 2:
        return norm(hidden_states, emb=emb)

    modulation = norm.linear(norm.silu(emb))
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=-1)
    hidden_states = norm.norm(hidden_states) * (1 + scale_msa) + shift_msa
    return hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp


def _sd3_apply_ada_layer_norm_continuous(norm, hidden_states: torch.Tensor, conditioning_embedding: torch.Tensor):
    if conditioning_embedding.ndim == 2:
        return norm(hidden_states, conditioning_embedding)

    emb = norm.linear(norm.silu(conditioning_embedding).to(hidden_states.dtype))
    scale, shift = torch.chunk(emb, 2, dim=-1)
    return norm.norm(hidden_states) * (1 + scale) + shift


def _sd3_apply_joint_transformer_block(
    block: JointTransformerBlock,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb_hidden: torch.Tensor,
    temb_context: torch.Tensor,
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    offload_attention: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    joint_attention_kwargs = joint_attention_kwargs or {}
    if block.use_dual_attention:
        (
            norm_hidden_states,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            norm_hidden_states2,
            gate_msa2,
        ) = block.norm1(hidden_states, emb=temb_hidden)
    else:
        norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = _sd3_apply_ada_layer_norm_zero(
            block.norm1, hidden_states, temb_hidden
        )

    if block.context_pre_only:
        norm_encoder_hidden_states = block.norm1_context(encoder_hidden_states, temb_context)
    else:
        (
            norm_encoder_hidden_states,
            c_gate_msa,
            c_shift_mlp,
            c_scale_mlp,
            c_gate_mlp,
        ) = _sd3_apply_ada_layer_norm_zero(block.norm1_context, encoder_hidden_states, temb_context)

    with activation_offload_context(offload_attention, label=f"{block.__class__.__qualname__}:attention"):
        attn_output, context_attn_output = block.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            **joint_attention_kwargs,
        )

    if gate_msa.ndim == 2:
        gate_msa = gate_msa.unsqueeze(1)
    attn_output = gate_msa * attn_output
    hidden_states = hidden_states + attn_output

    if block.use_dual_attention:
        with activation_offload_context(offload_attention, label=f"{block.__class__.__qualname__}:dual_attention"):
            attn_output2 = block.attn2(hidden_states=norm_hidden_states2, **joint_attention_kwargs)
        if gate_msa2.ndim == 2:
            gate_msa2 = gate_msa2.unsqueeze(1)
        attn_output2 = gate_msa2 * attn_output2
        hidden_states = hidden_states + attn_output2

    norm_hidden_states = block.norm2(hidden_states)
    if scale_mlp.ndim == 2:
        norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
    else:
        norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp
    if block._chunk_size is not None:
        ff_output = _chunked_feed_forward(block.ff, norm_hidden_states, block._chunk_dim, block._chunk_size)
    else:
        ff_output = block.ff(norm_hidden_states)
    if gate_mlp.ndim == 2:
        gate_mlp = gate_mlp.unsqueeze(1)
    ff_output = gate_mlp * ff_output
    hidden_states = hidden_states + ff_output

    if block.context_pre_only:
        encoder_hidden_states = None
    else:
        if c_gate_msa.ndim == 2:
            c_gate_msa = c_gate_msa.unsqueeze(1)
        context_attn_output = c_gate_msa * context_attn_output
        encoder_hidden_states = encoder_hidden_states + context_attn_output

        norm_encoder_hidden_states = block.norm2_context(encoder_hidden_states)
        if c_scale_mlp.ndim == 2:
            norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
        else:
            norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp) + c_shift_mlp
        if block._chunk_size is not None:
            context_ff_output = _chunked_feed_forward(
                block.ff_context,
                norm_encoder_hidden_states,
                block._chunk_dim,
                block._chunk_size,
            )
        else:
            context_ff_output = block.ff_context(norm_encoder_hidden_states)
        if c_gate_mlp.ndim == 2:
            c_gate_mlp = c_gate_mlp.unsqueeze(1)
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp * context_ff_output

    return encoder_hidden_states, hidden_states


class SD3Transformer2DModel(PatchableModule, ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin):
    """
    The Transformer model introduced in Stable Diffusion 3.

    Reference: https://arxiv.org/abs/2403.03206

    Parameters:
        sample_size (`int`): The width of the latent images. This is fixed during training since
            it is used to learn a number of position embeddings.
        patch_size (`int`): Patch size to turn the input data into small patches.
        in_channels (`int`, *optional*, defaults to 16): The number of channels in the input.
        num_layers (`int`, *optional*, defaults to 18): The number of layers of Transformer blocks to use.
        attention_head_dim (`int`, *optional*, defaults to 64): The number of channels in each head.
        num_attention_heads (`int`, *optional*, defaults to 18): The number of heads to use for multi-head attention.
        cross_attention_dim (`int`, *optional*): The number of `encoder_hidden_states` dimensions to use.
        caption_projection_dim (`int`): Number of dimensions to use when projecting the `encoder_hidden_states`.
        pooled_projection_dim (`int`): Number of dimensions to use when projecting the `pooled_projections`.
        out_channels (`int`, defaults to 16): Number of output channels.

    """

    ANYFLOW2_OUTPUT_PROJECTIONS = ("proj_out",)

    _no_split_modules = [
        "JointTransformerBlock",
        "PatchEmbed",
    ]
    _supports_gradient_checkpointing = True
    _supports_attention_activation_offload = True
    _fsdp_exclude_auto_wrap_modules = ["PatchEmbed"]
    _cp_plan = {
        "": {
            "hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
            "encoder_hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        },
        "proj_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
    }
    _tread_router: Optional[TREADRouter] = None
    _tread_routes: Optional[List[Dict[str, Any]]] = None

    def __init__(
        self,
        sample_size: int = 128,
        patch_size: int = 2,
        in_channels: int = 16,
        num_layers: int = 18,
        attention_head_dim: int = 64,
        num_attention_heads: int = 18,
        joint_attention_dim: int = 4096,
        caption_projection_dim: int = 1152,
        pooled_projection_dim: int = 2048,
        out_channels: int = 16,
        pos_embed_max_size: int = 96,
        dual_attention_layers: Tuple[int, ...] = (),  # () for sd3.0; (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) for sd3.5
        qk_norm: Optional[str] = None,
        enable_time_sign_embed: bool = False,
        musubi_blocks_to_swap: int = 0,
        musubi_block_swap_device: str = "cpu",
        gate_value: Optional[float] = None,
        deltatime_type: Optional[str] = None,
    ):
        super().__init__()
        default_out_channels = in_channels
        effective_out_channels = out_channels if out_channels is not None else default_out_channels
        self.register_to_config(
            sample_size=sample_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_layers=num_layers,
            attention_head_dim=attention_head_dim,
            num_attention_heads=num_attention_heads,
            joint_attention_dim=joint_attention_dim,
            caption_projection_dim=caption_projection_dim,
            pooled_projection_dim=pooled_projection_dim,
            out_channels=effective_out_channels,
            pos_embed_max_size=pos_embed_max_size,
            dual_attention_layers=dual_attention_layers,
            qk_norm=qk_norm,
            enable_time_sign_embed=enable_time_sign_embed,
            musubi_blocks_to_swap=musubi_blocks_to_swap,
            musubi_block_swap_device=musubi_block_swap_device,
            gate_value=gate_value,
            deltatime_type=deltatime_type,
        )
        self.out_channels = effective_out_channels
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim

        self.pos_embed = PatchEmbed(
            height=self.config.sample_size,
            width=self.config.sample_size,
            patch_size=self.config.patch_size,
            in_channels=self.config.in_channels,
            embed_dim=self.inner_dim,
            pos_embed_max_size=pos_embed_max_size,  # hard-code for now.
        )
        self.time_text_embed = CombinedTimestepTextProjEmbeddings(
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
        self.context_embedder = nn.Linear(self.config.joint_attention_dim, self.config.caption_projection_dim)

        # `attention_head_dim` is doubled to account for the mixing.
        # It needs to crafted when we get the actual checkpoints.
        self.transformer_blocks = MutableModuleList(
            [
                JointTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=self.config.num_attention_heads,
                    attention_head_dim=self.config.attention_head_dim,
                    context_pre_only=i == num_layers - 1,
                    qk_norm=qk_norm,
                    use_dual_attention=True if i in dual_attention_layers else False,
                )
                for i in range(self.config.num_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=True)

        self.gradient_checkpointing = False
        self.gradient_checkpointing_interval = None
        self.gradient_checkpointing_segment_stride = None
        self.gradient_checkpointing_backend = "torch"
        self.gradient_checkpointing_offload_attention = False

        self._musubi_block_swap = MusubiBlockSwapManager.build(
            depth=num_layers,
            blocks_to_swap=musubi_blocks_to_swap,
            swap_device=musubi_block_swap_device,
            logger=logger,
        )

    def set_gradient_checkpointing_interval(self, interval: int):
        self.gradient_checkpointing_interval = interval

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
        self.flowmap_deltatime_type = validate_flowmap_deltatime_type(deltatime_type, model_name="SD3")
        if self.delta_timestep_embedder is None:
            self.delta_timestep_embedder = clone_flowmap_embedder(self.time_text_embed.timestep_embedder)
        set_flowmap_gate(self, gate_value)
        register_flowmap_config(self, gate_value, deltatime_type)

    # Copied from diffusers.models.unets.unet_3d_condition.UNet3DConditionModel.enable_forward_chunking
    def enable_forward_chunking(self, chunk_size: Optional[int] = None, dim: int = 0) -> None:
        """
        Sets the attention processor to use [feed forward
        chunking](https://huggingface.co/blog/reformer#2-chunked-feed-forward-layers).

        Parameters:
            chunk_size (`int`, *optional*):
                The chunk size of the feed-forward layers. If not specified, will run feed-forward layer individually
                over each tensor of dim=`dim`.
            dim (`int`, *optional*, defaults to `0`):
                The dimension over which the feed-forward computation should be chunked. Choose between dim=0 (batch)
                or dim=1 (sequence length).
        """
        if dim not in [0, 1]:
            raise ValueError(f"Make sure to set `dim` to either 0 or 1, not {dim}")

        # By default chunk size is 1
        chunk_size = chunk_size or 1

        def fn_recursive_feed_forward(module: torch.nn.Module, chunk_size: int, dim: int):
            if hasattr(module, "set_chunk_feed_forward"):
                module.set_chunk_feed_forward(chunk_size=chunk_size, dim=dim)

            for child in module.children():
                fn_recursive_feed_forward(child, chunk_size, dim)

        for module in self.children():
            fn_recursive_feed_forward(module, chunk_size, dim)

    # Copied from diffusers.models.unets.unet_3d_condition.UNet3DConditionModel.disable_forward_chunking
    def disable_forward_chunking(self):
        def fn_recursive_feed_forward(module: torch.nn.Module, chunk_size: int, dim: int):
            if hasattr(module, "set_chunk_feed_forward"):
                module.set_chunk_feed_forward(chunk_size=chunk_size, dim=dim)

            for child in module.children():
                fn_recursive_feed_forward(child, chunk_size, dim)

        for module in self.children():
            fn_recursive_feed_forward(module, None, 0)

    @property
    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.attn_processors
    def attn_processors(self) -> Dict[str, AttentionProcessor]:
        r"""
        Returns:
            `dict` of attention processors: A dictionary containing all attention processors used in the model with
            indexed by its weight name.
        """
        # set recursively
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

    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.fuse_qkv_projections with FusedAttnProcessor2_0->FusedJointAttnProcessor2_0
    def fuse_qkv_projections(self, preferred_backend: Optional[str] = None):
        """
        Enables fused QKV projections. For self-attention modules, all projection matrices (i.e., query, key, value)
        are fused. For cross-attention modules, key and value projection matrices are fused.

        <Tip warning={true}>

        This API is 🧪 experimental.

        </Tip>
        """
        self.original_attn_processors = None

        for _, attn_processor in self.attn_processors.items():
            if "Added" in str(attn_processor.__class__.__name__):
                raise ValueError("`fuse_qkv_projections()` is not supported for models having added KV projections.")

        self.original_attn_processors = self.attn_processors

        for module in self.modules():
            if isinstance(module, Attention):
                module.fuse_projections(fuse=True)

        self.set_attn_processor(PackedJointAttnProcessor2_0(preferred_backend=preferred_backend))

    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.unfuse_qkv_projections
    def unfuse_qkv_projections(self):
        """Disables the fused QKV projection if enabled.

        <Tip warning={true}>

        This API is 🧪 experimental.

        </Tip>

        """
        if self.original_attn_processors is not None:
            self.set_attn_processor(self.original_attn_processors)
        for module in self.modules():
            if isinstance(module, Attention):
                module.unfuse_projections()

    def forward(
        self,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None,
        pooled_projections: torch.FloatTensor = None,
        timestep: torch.LongTensor = None,
        timestep_sign: Optional[torch.Tensor] = None,
        r_timestep: Optional[torch.Tensor] = None,
        block_controlnet_hidden_states: List = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
        skip_layers: Optional[List[int]] = None,
        force_keep_mask: Optional[torch.Tensor] = None,
        hidden_states_buffer: Optional[dict] = None,
        grounding_kwargs: dict | None = None,
    ) -> Union[torch.FloatTensor, Transformer2DModelOutput]:
        """
        The [`SD3Transformer2DModel`] forward method.

        Args:
            hidden_states (`torch.FloatTensor` of shape `(batch size, channel, height, width)`):
                Input `hidden_states`.
            encoder_hidden_states (`torch.FloatTensor` of shape `(batch size, sequence_len, embed_dims)`):
                Conditional embeddings (embeddings computed from the input conditions such as prompts) to use.
            pooled_projections (`torch.FloatTensor` of shape `(batch_size, projection_dim)`): Embeddings projected
                from the embeddings of input conditions.
            timestep (`torch.LongTensor`):
                Used to indicate denoising step.
            block_controlnet_hidden_states (`list` of `torch.Tensor`):
                A list of tensors that if specified are added to the residuals of transformer blocks.
            joint_attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.transformer_2d.Transformer2DModelOutput`] instead of a plain
                tuple.
            skip_layers (`list` of `int`, *optional*):
                A list of layer indices to skip during the forward pass.
            force_keep_mask (`torch.Tensor`, *optional*):
                A mask tensor for TREAD routing indicating which tokens to force keep.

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
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if joint_attention_kwargs is not None and joint_attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
                )

        height, width = hidden_states.shape[-2:]

        hidden_states = self.pos_embed(hidden_states)  # takes care of adding positional embeddings too.
        token_count = hidden_states.shape[1]
        if timestep.ndim == 2 and timestep.shape[1] != token_count:
            raise ValueError(f"SD3 tokenwise timesteps expected sequence length {token_count}, got {timestep.shape[1]}.")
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
                            f"SD3 tokenwise timestep_sign expected 1 or {timestep.shape[0]} batch values, got {sign_tensor.shape[0]}."
                        )
                    sign_tensor = sign_tensor[:, None].expand(-1, timestep.shape[1])
                elif sign_tensor.ndim == 2:
                    if sign_tensor.shape[1] != timestep.shape[1]:
                        raise ValueError(
                            f"SD3 tokenwise timestep_sign expected sequence length {timestep.shape[1]}, got {sign_tensor.shape[1]}."
                        )
                    if sign_tensor.shape[0] == 1:
                        sign_tensor = sign_tensor.expand(timestep.shape[0], -1)
                    elif sign_tensor.shape[0] != timestep.shape[0]:
                        raise ValueError(
                            f"SD3 tokenwise timestep_sign expected batch size {timestep.shape[0]}, got {sign_tensor.shape[0]}."
                        )
                else:
                    raise ValueError(
                        f"SD3 timestep_sign expected scalar, 1D batch tensor, or 2D tokenwise tensor, got shape {tuple(sign_tensor.shape)}."
                    )
            sign_idx = (sign_tensor.reshape(-1) < 0).long().to(device=hidden_states.device)
            sign_emb = self.time_sign_embed(sign_idx)
            if timestep.ndim == 2:
                sign_emb = sign_emb.view(timestep.shape[0], timestep.shape[1], -1)

        if r_timestep is None:
            temb = _sd3_tokenwise_conditioning(self.time_text_embed, timestep, pooled_projections)
        else:
            temb = _sd3_tokenwise_flowmap_conditioning(
                self.time_text_embed,
                self.delta_timestep_embedder,
                timestep,
                pooled_projections,
                r_timestep,
                self.flowmap_deltatime_type,
                self.flowmap_delta_emb_gate,
            )
        if sign_emb is not None:
            temb = temb + sign_emb.to(device=hidden_states.device, dtype=temb.dtype)
        if temb.ndim == 3:
            temb_hidden = temb
            temb_context = temb.mean(dim=1)
        else:
            temb_hidden = temb
            temb_context = temb
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)

        # TREAD initialization
        routes = self._tread_routes or []
        router = self._tread_router
        use_routing = self.training and len(routes) > 0 and torch.is_grad_enabled()
        route_ptr = 0
        routing_now = False
        tread_mask_info = None
        saved_tokens = None
        global_idx = getattr(self, "_diffusion_blocks_active_global_start", 0)

        # Handle negative route indices
        if routes:
            total_layers = len(self.transformer_blocks)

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
        combined_blocks = list(self.transformer_blocks)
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

        segment_size = self.gradient_checkpointing_interval
        use_segmented_checkpointing = (
            self.training
            and self.gradient_checkpointing
            and segment_size is not None
            and segment_size > 1
            and not self.gradient_checkpointing_backend.endswith("-ffn")
            and not use_routing
            and not musubi_offload_active
            and skip_layers is None
            and block_controlnet_hidden_states is None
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
            segmented_checkpoint_kwargs = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}

            def run_segment_block(
                _relative_index,
                segment_block,
                segment_encoder_hidden_states,
                segment_hidden_states,
            ):
                return _sd3_apply_joint_transformer_block(
                    segment_block,
                    segment_hidden_states,
                    segment_encoder_hidden_states,
                    temb_hidden,
                    temb_context,
                    joint_attention_kwargs=joint_attention_kwargs,
                    offload_attention=self.gradient_checkpointing_offload_attention,
                )

            encoder_hidden_states, hidden_states = checkpoint_sequential_state(
                self.transformer_blocks,
                segment_size,
                (encoder_hidden_states, hidden_states),
                run_segment_block,
                segmented_checkpoint_fn,
                segmented_checkpoint_kwargs,
                segment_stride=self.gradient_checkpointing_segment_stride,
            )
        else:
            capture_idx = 0
            for index_block, block in enumerate(self.transformer_blocks):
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

                # Skip specified layers
                if skip_layers is not None and index_block in skip_layers:
                    if block_controlnet_hidden_states is not None and block.context_pre_only is False:
                        interval_control = len(self.transformer_blocks) // len(block_controlnet_hidden_states)
                        hidden_states = hidden_states + block_controlnet_hidden_states[index_block // interval_control]
                    continue

                checkpoint_this_block = (
                    self.training
                    and self.gradient_checkpointing
                    and should_checkpoint_block(
                        index_block,
                        True,
                        self.gradient_checkpointing_interval,
                        self.gradient_checkpointing_segment_stride,
                    )
                )
                if musubi_offload_active and musubi_manager.is_managed_block(index_block):
                    musubi_manager.stream_in(block, hidden_states.device, checkpointed=checkpoint_this_block)

                if checkpoint_this_block:

                    def custom_forward(*inputs, checkpoint_block=block, attention_kwargs=joint_attention_kwargs):
                        return _sd3_apply_joint_transformer_block(
                            checkpoint_block,
                            inputs[0],
                            inputs[1],
                            inputs[2],
                            inputs[3],
                            joint_attention_kwargs=attention_kwargs,
                            offload_attention=self.gradient_checkpointing_offload_attention,
                        )

                    if self.gradient_checkpointing_backend.startswith("unsloth"):
                        from simpletuner.helpers.training.offloaded_gradient_checkpointer import offloaded_checkpoint

                        checkpoint_fn = offloaded_checkpoint
                    else:
                        checkpoint_fn = simpletuner_checkpoint

                    ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                    encoder_hidden_states, hidden_states = checkpoint_fn(
                        custom_forward,
                        hidden_states,
                        encoder_hidden_states,
                        temb_hidden,
                        temb_context,
                        **ckpt_kwargs,
                    )
                else:
                    encoder_hidden_states, hidden_states = _sd3_apply_joint_transformer_block(
                        block,
                        hidden_states,
                        encoder_hidden_states,
                        temb_hidden,
                        temb_context,
                        joint_attention_kwargs=joint_attention_kwargs,
                        offload_attention=self.gradient_checkpointing_offload_attention,
                    )

                if grounding_objs is not None and hasattr(block, "fuser"):
                    hidden_states = apply_grounding_fuser(block.fuser, hidden_states, grounding_objs)

                # controlnet residual
                if block_controlnet_hidden_states is not None and block.context_pre_only is False:
                    interval_control = len(self.transformer_blocks) // len(block_controlnet_hidden_states)
                    hidden_states = hidden_states + block_controlnet_hidden_states[index_block // interval_control]

                # TREAD: END the current route?
                if routing_now and global_idx == routes[route_ptr]["end_layer_idx"]:
                    hidden_states = router.end_route(
                        hidden_states,
                        tread_mask_info,
                        original_x=saved_tokens,
                    )
                    routing_now = False
                    route_ptr += 1

                if musubi_offload_active and musubi_manager.is_managed_block(index_block):
                    musubi_manager.stream_out(block)
                _store_hidden_state(hidden_states_buffer, f"layer_{capture_idx}", hidden_states)
                capture_idx += 1
                global_idx += 1

        hidden_states = _sd3_apply_ada_layer_norm_continuous(self.norm_out, hidden_states, temb_hidden)
        hidden_states = self.proj_out(hidden_states)

        # unpatchify
        patch_size = self.config.patch_size
        height = height // patch_size
        width = width // patch_size

        hidden_states = hidden_states.reshape(
            shape=(
                hidden_states.shape[0],
                height,
                width,
                patch_size,
                patch_size,
                self.out_channels,
            )
        )
        hidden_states = torch.einsum("nhwpqc->nchpwq", hidden_states)
        output = hidden_states.reshape(
            shape=(
                hidden_states.shape[0],
                self.out_channels,
                height * patch_size,
                width * patch_size,
            )
        )

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)
