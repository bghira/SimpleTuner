import logging
from functools import partial, wraps
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import Kandinsky6Transformer3DModel
from diffusers.models.attention import FeedForward
from diffusers.models.transformers.transformer_kandinsky6 import (
    Kandinsky6Attention,
    Kandinsky6Modulation,
    Kandinsky6TransformerOutput,
)
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import nn

from simpletuner.helpers.models.convrot import _decode_comfy_quant, _wrap_convrot_linear
from simpletuner.helpers.models.flowmap import (
    blend_flowmap_embeddings,
    clone_flowmap_embedder,
    flowmap_timestep_embedding,
    prepare_flowmap_delta_timestep,
    register_flowmap_gate_buffer,
    set_flowmap_gate,
    validate_flowmap_deltatime_type,
)
from simpletuner.helpers.musubi_block_swap import MusubiBlockSwapManager
from simpletuner.helpers.training.gradient_checkpointing_interval import (
    get_checkpoint_backend_base,
    get_checkpoint_backend_scope,
    should_checkpoint_block,
)
from simpletuner.helpers.training.offloaded_gradient_checkpointer import activation_offload_context, offloaded_checkpoint

logger = logging.getLogger(__name__)


class _OffloadableAttention(Kandinsky6Attention):
    _offload_label = None

    @wraps(Kandinsky6Attention.forward)
    def forward(self, *args, **kwargs):
        if self._offload_label is None or not torch.is_grad_enabled():
            return super().forward(*args, **kwargs)
        with activation_offload_context(label=self._offload_label):
            return super().forward(*args, **kwargs)


class _CheckpointableFeedForward(FeedForward):
    _checkpoint_fn = None

    @wraps(FeedForward.forward)
    def forward(self, hidden_states, *args, **kwargs):
        if self._checkpoint_fn is not None and torch.is_grad_enabled():
            return self._checkpoint_fn(super().forward, hidden_states, *args, **kwargs)
        return super().forward(hidden_states, *args, **kwargs)


class _SelfFlowModulation(Kandinsky6Modulation):
    _use_tokenwise_time = False

    def forward(self, timestep):
        if isinstance(timestep, tuple):
            token_time, clip_time = timestep
            timestep = token_time if self._use_tokenwise_time else clip_time
        return super().forward(timestep)


def _run_fused_block(block, video, audio, video_text, audio_text, video_time, audio_time, video_rope, audio_rope, mask):
    return block(video, audio, video_text, audio_text, (video_time, audio_time), video_rope, audio_rope, mask)


def _run_self_flow_fused_block(
    block, video, audio, video_text, audio_text, token_time, clip_time, audio_time, video_rope, audio_rope, mask
):
    return _run_fused_block(
        block, video, audio, video_text, audio_text, (token_time, clip_time), audio_time, video_rope, audio_rope, mask
    )


class Kandinsky6Transformer(Kandinsky6Transformer3DModel):
    ANYFLOW2_OUTPUT_PROJECTIONS = ("out_layer.out_layer",)

    _supports_attention_activation_offload = True
    _supports_ffn_gradient_checkpointing = True
    _musubi_block_swap = None
    _tread_router = None
    _tread_routes = ()
    gradient_checkpointing_backend = "torch"
    gradient_checkpointing_offload_attention = False
    gradient_checkpointing_interval = None
    gradient_checkpointing_segment_stride = None

    def configure_block_swap(self, blocks_to_swap, swap_device):
        self._musubi_block_swap = MusubiBlockSwapManager.build(
            len(self.visual_transformer_blocks), blocks_to_swap, swap_device, logger
        )

    def enable_self_flow(self):
        for block in self.visual_transformer_blocks:
            # Cross-modal gates act on the other stream, whose sequence length may differ.
            block.va_modulation.__class__ = _SelfFlowModulation
            block.av_modulation.__class__ = _SelfFlowModulation
            modulation = block.video_dec_block.visual_modulation
            modulation.__class__ = _SelfFlowModulation
            modulation._use_tokenwise_time = True

    def set_gradient_checkpointing_interval(self, interval):
        self.gradient_checkpointing_interval = interval
        self._configure_ffn_checkpoints()

    def set_gradient_checkpointing_segment_stride(self, stride):
        self.gradient_checkpointing_segment_stride = stride
        self._configure_ffn_checkpoints()

    def set_gradient_checkpointing_backend(self, backend):
        was_ffn = get_checkpoint_backend_scope(self.gradient_checkpointing_backend) == "ffn"
        self.gradient_checkpointing_backend = backend
        if was_ffn:
            for module in self.modules():
                if isinstance(module, _CheckpointableFeedForward):
                    module._checkpoint_fn = None
        self._configure_ffn_checkpoints()

    def set_gradient_checkpointing_offload_attention(self, enabled):
        if enabled == self.gradient_checkpointing_offload_attention:
            return
        for name, module in self.named_modules():
            if isinstance(module, _OffloadableAttention) or (enabled and type(module) is Kandinsky6Attention):
                # Keep the native modules in place so parameter names, processors, and adapters do not change.
                module.__class__ = _OffloadableAttention if enabled else Kandinsky6Attention
                module._offload_label = name if enabled else None
        self.gradient_checkpointing_offload_attention = enabled

    def _set_gradient_checkpointing(self, enable=True, **kwargs):
        super()._set_gradient_checkpointing(enable=enable, **kwargs)
        self._configure_ffn_checkpoints()

    def _checkpoint_function(self):
        if get_checkpoint_backend_base(self.gradient_checkpointing_backend) == "unsloth":
            return partial(offloaded_checkpoint, use_reentrant=False)
        return self._gradient_checkpointing_func

    def _block_selected_for_checkpointing(self, index):
        return should_checkpoint_block(
            index,
            self.gradient_checkpointing,
            self.gradient_checkpointing_interval,
            self.gradient_checkpointing_segment_stride,
        )

    def _configure_ffn_checkpoints(self):
        if get_checkpoint_backend_scope(self.gradient_checkpointing_backend) != "ffn":
            return
        checkpoint_fn = self._checkpoint_function()

        def configure(module, index):
            selected = self._block_selected_for_checkpointing(index)
            if selected or isinstance(module, _CheckpointableFeedForward):
                module.__class__ = _CheckpointableFeedForward
                module._checkpoint_fn = checkpoint_fn if selected else None

        for blocks in (self.video_text_transformer_blocks, self.audio_text_transformer_blocks):
            for index in range(len(blocks)):
                configure(blocks[index].feed_forward, index)
        offset = len(self.video_text_transformer_blocks)
        for index in range(len(self.visual_transformer_blocks)):
            block = self.visual_transformer_blocks[index]
            configure(block.video_dec_block.feed_forward, offset + index)
            configure(block.audio_dec_block.feed_forward, offset + index)

    def set_router(self, router, routes):
        count = len(self.visual_transformer_blocks)
        normalized = []
        for route in routes:
            start, end = (int(route[key]) for key in ("start_layer_idx", "end_layer_idx"))
            start = start + count if start < 0 else start
            end = end + count if end < 0 else end
            ratio = float(route["selection_ratio"])
            if not (0 <= start <= end < count and 0 <= ratio < 1):
                raise ValueError(f"Invalid Kandinsky 6 TREAD route: {route}")
            normalized.append({"start_layer_idx": start, "end_layer_idx": end, "selection_ratio": ratio})
        normalized.sort(key=lambda route: route["start_layer_idx"])
        if any(left["end_layer_idx"] >= right["start_layer_idx"] for left, right in zip(normalized, normalized[1:])):
            raise ValueError("Kandinsky 6 TREAD routes must not overlap.")
        self._tread_router, self._tread_routes = router, tuple(normalized)

    def enable_flowmap_time_conditioning(self, gate_value=0.25, deltatime_type="r"):
        self.flowmap_deltatime_type = validate_flowmap_deltatime_type(deltatime_type, model_name="Kandinsky 6")
        if not hasattr(self, "delta_time_embed"):
            self.delta_time_embed = clone_flowmap_embedder(self.video_time_embeddings)
            register_flowmap_gate_buffer(self, gate_value)
        set_flowmap_gate(self, gate_value)

    def enable_time_sign_conditioning(self):
        if not hasattr(self, "time_sign_embedding"):
            weight = self.video_time_embeddings.timestep_embedder.linear_2.weight
            self.time_sign_embedding = nn.Embedding(2, weight.shape[0], device=weight.device, dtype=weight.dtype)
            nn.init.zeros_(self.time_sign_embedding.weight)

    def _video_time(self, timestep, timestep_sign, r_timestep):
        embedder = self.video_time_embeddings
        time = flowmap_timestep_embedding(
            time_proj=embedder.time_proj,
            timestep_embedder=embedder.timestep_embedder,
            timestep=timestep,
            dtype=embedder.timestep_embedder.linear_1.weight.dtype,
        )
        if r_timestep is not None:
            delta = prepare_flowmap_delta_timestep(
                timestep, r_timestep, self.flowmap_deltatime_type, model_name="Kandinsky 6"
            )
            time = blend_flowmap_embeddings(time, self.delta_time_embed(delta), self.flowmap_delta_emb_gate)
        if hasattr(self, "time_sign_embedding"):
            sign = (
                torch.zeros_like(timestep, dtype=torch.long)
                if timestep_sign is None
                else (timestep_sign.reshape(timestep.shape) < 0).long()
            )
            time = time + self.time_sign_embedding(sign).to(time.dtype)
        return time

    def _checkpoint_block(self, index):
        return (
            torch.is_grad_enabled()
            and get_checkpoint_backend_scope(self.gradient_checkpointing_backend) == "layer"
            and self._block_selected_for_checkpointing(index)
        )

    def _encode_text(self, stream, states, time, mask):
        pos = torch.arange(states.shape[1], device=states.device)
        rope = getattr(self, f"{stream}_text_rope_embeddings")(pos)
        embedder = getattr(self, f"{stream}_text_embeddings")
        states = embedder(states.to(dtype=embedder.in_layer.weight.dtype))
        for index, block in enumerate(getattr(self, f"{stream}_text_transformer_blocks")):
            args = (states, time, rope, mask)
            states = self._checkpoint_function()(block, *args) if self._checkpoint_block(index) else block(*args)
        return states

    def apply_internal_guidance(self, video, hidden_states, regularizer, scale, forward_kwargs):
        channels = self.config.in_visual_dim
        source = video[..., -channels:]
        guided = regularizer.guided_prediction(source.permute(0, 4, 1, 2, 3), hidden_states, self.config, scale)
        correction = guided.permute(0, 2, 3, 4, 1) - source
        roles = forward_kwargs.get("visual_token_type_ids")
        if roles is not None:
            correction = correction.masked_fill(roles[:, :, None, None, None] != 0, 0)
        # Guide the source velocity while preserving offsets between PiFlow policy nodes.
        grid = video.unflatten(-1, (-1, channels))
        return (grid + correction.unsqueeze(-2)).flatten(-2)

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        pooled_projections,
        timestep,
        audio_hidden_states=None,
        visual_rope_pos=None,
        encoder_attention_mask=None,
        visual_token_type_ids=None,
        return_dict=True,
        *,
        r_timestep=None,
        timestep_sign=None,
        hidden_states_buffer=None,
        capture_video_frames=None,
        force_keep_mask=None,
        text_timestep=None,
        audio_timestep=None,
    ):
        # Keep the Diffusers parameter layout and fused blocks. Only the block loop needs training hooks.
        video_pool = self.video_pooled_text_embeddings
        pooled_time = video_pool(pooled_projections.to(dtype=video_pool.in_layer.weight.dtype))
        video_time = self._video_time(timestep, timestep_sign, r_timestep)
        if timestep.ndim == 2:
            video_time = video_time + pooled_time[:, None]
            text_time = self._video_time(text_timestep, None, None) + pooled_time
        else:
            video_time = video_time + pooled_time
            text_time = video_time
        video_text = self._encode_text("video", encoder_hidden_states, text_time, encoder_attention_mask)
        audio = audio_rope = audio_text = audio_time = None
        if audio_hidden_states is not None:
            audio = self.audio_embeddings(audio_hidden_states.to(dtype=self.audio_embeddings.in_layer.weight.dtype))
            audio_rope = self.audio_rope_embeddings(torch.arange(audio.shape[1], device=audio.device))
            audio_pool = self.audio_pooled_text_embeddings
            audio_time = self.audio_time_embeddings(timestep if audio_timestep is None else audio_timestep) + audio_pool(
                pooled_projections.to(dtype=audio_pool.in_layer.weight.dtype)
            )
            audio_text = self._encode_text("audio", encoder_hidden_states, audio_time, encoder_attention_mask)

        # AnyFlow and TwinFlow build their teacher latents in FP32 before the backbone projection.
        video = self.visual_embeddings(hidden_states.to(dtype=self.visual_embeddings.in_layer.weight.dtype))
        if visual_token_type_ids is not None:
            video = video + self.visual_token_type_embeddings(visual_token_type_ids)[:, :, None, None, :]
        frames, height, width = video.shape[1:4]
        if visual_rope_pos is None:
            visual_rope_pos = tuple(torch.arange(size, device=video.device) for size in (frames, height, width))
        rope = self.visual_rope_embeddings(visual_rope_pos, self.scale_factor).flatten(0, 2)
        video = video.flatten(1, 3)
        device = video.device
        blocks = self.visual_transformer_blocks
        swap = self._musubi_block_swap
        grad_enabled = torch.is_grad_enabled()
        swapping = swap is not None and swap.activate(blocks, device, grad_enabled)
        router = self._tread_router
        routes = self._tread_routes if self.training and grad_enabled else ()
        starts = {route["start_layer_idx"]: route["selection_ratio"] for route in routes}
        ends = {route["end_layer_idx"] for route in routes}
        route_mask = saved = None
        routed_rope = rope
        routed_time = video_time
        split_time = timestep.ndim == 2 and audio is not None
        for index, block in enumerate(blocks):
            if index in starts:
                saved = video
                # The shared router can round very short sequences down to zero tokens.
                ratio = min(starts[index], 1.0 - 1.0 / video.shape[1])
                route_mask = router.get_mask(video, ratio, force_keep=force_keep_mask)
                video = router.start_route(video, route_mask)
                routed_rope = rope[route_mask.ids_keep]
                if timestep.ndim == 2:
                    routed_time = router.start_route(video_time, route_mask)
            checkpoint = self._checkpoint_block(index + len(self.video_text_transformer_blocks))
            managed = swapping and swap.is_managed_block(index)
            if managed:
                # An intervening EMA teacher pass must not reset the student's replay state.
                swap.stream_in(block, device, checkpointed=checkpoint if grad_enabled else None)
            if split_time:
                # Keep both tensors as checkpoint inputs so either can be offloaded.
                step = partial(_run_self_flow_fused_block, block)
                args = (
                    video,
                    audio,
                    video_text,
                    audio_text,
                    routed_time,
                    text_time,
                    audio_time,
                    routed_rope,
                    audio_rope,
                    encoder_attention_mask,
                )
            else:
                step = partial(_run_fused_block, block)
                args = (
                    video,
                    audio,
                    video_text,
                    audio_text,
                    routed_time,
                    audio_time,
                    routed_rope,
                    audio_rope,
                    encoder_attention_mask,
                )
            if checkpoint:
                video, audio = self._checkpoint_function()(step, *args)
            else:
                video, audio = step(*args)
            if managed:
                swap.stream_out(block)
            if index in ends:
                video = router.end_route(video, route_mask, original_x=saved)
                route_mask = saved = None
                routed_rope, routed_time = rope, video_time
            if hidden_states_buffer is not None:
                layers = getattr(hidden_states_buffer, "capture_layers", None)
                if layers is None or index in layers:
                    tokens = video if route_mask is None else router.end_route(video, route_mask, original_x=saved)
                    tokens = tokens.unflatten(1, (frames, height * width))
                    hidden_states_buffer[f"layer_{index}"] = tokens[:, :capture_video_frames]

        if timestep.ndim == 2:
            pt, ph, pw = self.patch_size
            batch = video.shape[0]
            # The stock head accepts one time per input sample. Treat each patch as a sample.
            patches = self.out_layer(video.flatten(0, 1)[:, None, None, None], video_time.flatten(0, 1))
            video = patches.reshape(batch, frames, height, width, pt, ph, pw, -1)
            video = video.permute(0, 1, 4, 2, 5, 3, 6, 7).flatten(1, 2).flatten(2, 3).flatten(3, 4)
        else:
            video = self.out_layer(video.unflatten(1, (frames, height, width)), video_time)
        audio = self.audio_out_layer(audio, audio_time) if audio is not None else None
        if not return_dict:
            return (video,) if audio is None else (video, audio)
        return Kandinsky6TransformerOutput(sample=video, audio_sample=audio)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *,
        subfolder="transformer",
        revision=None,
        torch_dtype=torch.bfloat16,
        variant=None,
        use_safetensors=True,
        **kwargs,
    ):
        config = cls.load_config(pretrained_model_name_or_path, subfolder=subfolder, revision=revision)
        quantization = config.pop("quantization_config", None)
        if quantization is None:
            return super().from_pretrained(
                pretrained_model_name_or_path,
                subfolder=subfolder,
                revision=revision,
                torch_dtype=torch_dtype,
                variant=variant,
                use_safetensors=use_safetensors,
                **kwargs,
            )
        if quantization.get("quant_method") != "comfy" or not config.pop("is_multimodal", False):
            raise ValueError("Expected the Kandinsky 6 multimodal ConvRot transformer config.")
        if variant is not None or not use_safetensors:
            raise ValueError("Kandinsky 6 ConvRot expects the unsharded transformer safetensors without a variant.")
        filename = "diffusion_pytorch_model.safetensors"
        local_path = Path(pretrained_model_name_or_path)
        if local_path.is_dir():
            path = local_path / (subfolder or "") / filename
        else:
            path = hf_hub_download(pretrained_model_name_or_path, filename, subfolder=subfolder, revision=revision)
        with init_empty_weights(include_buffers=False):
            model = cls.from_config(config).requires_grad_(False)
        load_convrot_weights(model, path, torch_dtype)
        model.quantization_method = "kandinsky6_comfy_convrot_sdnq"
        return model.eval()


def load_convrot_weights(model, path, dtype):
    expected = model.state_dict()
    dense_weights = {}
    quantized_keys = set()
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        sidecars = {key for key in keys if key.endswith((".weight_scale", ".comfy_quant"))}
        weight_keys = keys - sidecars
        if weight_keys != expected.keys():
            missing = sorted(expected.keys() - weight_keys)
            unexpected = sorted(weight_keys - expected.keys())
            raise ValueError(
                f"Kandinsky 6 transformer keys do not match. Missing: {missing[:5]}, unexpected: {unexpected[:5]}"
            )
        for key in sorted(weight_keys):
            tensor = checkpoint.get_tensor(key)
            if tensor.shape != expected[key].shape:
                raise ValueError(f"Kandinsky 6 tensor {key} has shape {tensor.shape}, expected {expected[key].shape}")
            if tensor.dtype != torch.int8:
                dense_weights[key] = tensor if "time_embeddings." in key or "modulation" in key else tensor.to(dtype)
                continue
            module_name, separator, parameter = key.rpartition(".")
            scale_key, metadata_key = f"{key}_scale", f"{module_name}.comfy_quant"
            if not separator or parameter != "weight" or not {scale_key, metadata_key} <= sidecars:
                raise ValueError(f"Kandinsky 6 INT8 tensor {key} is missing its ConvRot scale or metadata.")
            metadata = _decode_comfy_quant(checkpoint.get_tensor(metadata_key))
            group_size = metadata.get("convrot_groupsize")
            if metadata.get("format") != "int8_tensorwise" or metadata.get("convrot") is not True or group_size != 256:
                raise ValueError(f"Unsupported Kandinsky 6 INT8 ConvRot metadata for {key}: {metadata}")
            scale = checkpoint.get_tensor(scale_key)
            if tensor.ndim != 2 or tensor.shape[1] % group_size or scale.shape != (tensor.shape[0], 1):
                raise ValueError(f"Kandinsky 6 ConvRot tensor {key} requires 256-wide groups and one scale per row.")
            _wrap_convrot_linear(model, module_name, tensor, scale, result_dtype=dtype, hadamard_group_size=group_size)
            quantized_keys.add(key)
            sidecars.difference_update((scale_key, metadata_key))
        if not quantized_keys or sidecars:
            raise ValueError(f"Invalid Kandinsky 6 ConvRot checkpoint. Unused sidecars: {sorted(sidecars)[:5]}")
        missing, unexpected = model.load_state_dict(dense_weights, strict=False, assign=True)
        if set(missing) != quantized_keys or unexpected:
            raise RuntimeError("Kandinsky 6 ConvRot loader did not assign every transformer weight.")
