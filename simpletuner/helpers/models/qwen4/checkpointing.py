"""Checkpoint Qwen4 decoder layers without changing their adapter paths."""

from copy import copy
from functools import partial

import torch
from torch import nn

from simpletuner.helpers.training.gradient_checkpointing_interval import (
    checkpoint_sequential_state,
    get_checkpoint_backend_scope,
    get_checkpoint_function,
    should_checkpoint_block,
)


def _checkpoint(backend, forward, *args, **kwargs):
    return get_checkpoint_function(backend)(forward, *args, use_reentrant=False, **kwargs)


def _checkpointed_forward(module, forward, *args, **kwargs):
    if module.gradient_checkpointing and module.training and torch.is_grad_enabled():
        return module._gradient_checkpointing_func(forward, *args, **kwargs)
    return forward(*args, **kwargs)


def _layer_compile_settings(layer, kwargs):
    from .kernels import supports_layer_kernels

    # Keep GDN rounding and the BF16 reduction before the PLE gate's signed square root.
    if kwargs.get("backend", "inductor") != "inductor":
        return kwargs
    modules = (layer.ple, getattr(layer, "linear_attn", None))
    if not any(module is not None and supports_layer_kernels(module.conv1d.weight) for module in modules):
        return kwargs
    from torch._inductor import list_mode_options

    mode = list_mode_options(kwargs.get("mode") or "default", dynamic=kwargs.get("dynamic"))
    options = {**mode, "emulate_precision_casts": True, **(kwargs.get("options") or {})}
    return {**kwargs, "mode": None, "options": options}


def compile_decoder_layers(layers, **kwargs):
    # Keep RNG replay and block swap hooks outside the compiled decoder.
    # Each attention/PLE variant needs its own budget as sequence lengths change.
    kwargs.setdefault("isolate_recompiles", True)
    from .experts import packed_compile_options, select_region
    from .memory import _PackedExperts

    regions = {}
    for layer in layers:
        experts = getattr(getattr(layer, "mlp", None), "experts", None)
        options = packed_compile_options(experts, kwargs) if isinstance(experts, _PackedExperts) else None
        settings = _layer_compile_settings(layer, kwargs)
        kind = layer.layer_type, layer.ple is not None, options is not None, settings is not kwargs
        if kind not in regions:
            forward = type(layer).forward.__wrapped__
            region = torch.compile(forward, **settings)
            if options is not None:
                settings = {**kwargs, "mode": None, "options": options, "dynamic": False}
                region = partial(select_region, region, torch.compile(forward, **settings))
            regions[kind] = region
        layer.forward = partial(_checkpointed_forward, layer, partial(regions[kind], layer))


class _DecoderSegments(nn.Module):
    def __init__(self, layers, interval, stride, checkpoint):
        super().__init__()
        self.layers = layers
        self.interval = interval
        self.stride = stride
        self.checkpoint = checkpoint

    def forward(self, hidden_states, **kwargs):
        def run_layer(index, layer, states):
            return layer(states, **kwargs)

        (hidden_states,) = checkpoint_sequential_state(
            self.layers, self.interval, hidden_states, run_layer, self.checkpoint, segment_stride=self.stride
        )
        return hidden_states


def _segmented_forward(decoder, segments, *args, **kwargs):
    if not decoder.gradient_checkpointing or not decoder.training or not torch.is_grad_enabled():
        return type(decoder).forward(decoder, *args, **kwargs)
    # Transformers prepares the masks, multimodal positions and n-gram IDs once for the whole stack.
    # Give its loop one execution group without changing registered layers or adapter paths.
    view = copy(decoder)
    view._modules = {**decoder._modules, "layers": segments}
    return type(decoder).forward(view, *args, **kwargs)


class Qwen4Checkpointing:
    _supports_ffn_gradient_checkpointing = True
    _musubi_block_swap = None
    gradient_checkpointing_interval = None
    gradient_checkpointing_segment_stride = None
    gradient_checkpointing_backend = "torch"

    def set_gradient_checkpointing_interval(self, interval):
        self.gradient_checkpointing_interval = interval

    def set_gradient_checkpointing_segment_stride(self, stride):
        self.gradient_checkpointing_segment_stride = stride

    def set_gradient_checkpointing_backend(self, backend):
        self.gradient_checkpointing_backend = backend

    def compile_repeated_blocks(self, **kwargs):
        layers = self.model.language_model.layers
        if get_checkpoint_backend_scope(self.gradient_checkpointing_backend) == "ffn":
            for layer in layers:
                attention = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
                attention.compile(**kwargs)
                layer.mlp.forward = torch.compile(layer.mlp.forward, **kwargs)
        else:
            compile_decoder_layers(layers, **kwargs)
        if self._musubi_block_swap is not None:
            self._musubi_block_swap.compiled_blocks = True

    def enable_gradient_checkpointing(self):
        decoder = self.model.language_model
        decoder.gradient_checkpointing = True
        checkpoint = partial(_checkpoint, self.gradient_checkpointing_backend)
        interval = self.gradient_checkpointing_interval
        stride = self.gradient_checkpointing_segment_stride
        ffn_only = get_checkpoint_backend_scope(self.gradient_checkpointing_backend) == "ffn"
        # Musubi restores weights on the layer's backward hook. Replaying a group
        # would evict them again before checkpoint metadata validation.
        if not ffn_only and interval is not None and interval > 1 and self._musubi_block_swap is None:
            segments = _DecoderSegments(decoder.layers, interval, stride, checkpoint)
            decoder.forward = partial(_segmented_forward, decoder, nn.ModuleList([segments]))
            return

        for index, layer in enumerate(decoder.layers):
            target = layer.mlp if ffn_only else layer
            if ffn_only and not hasattr(target, "gradient_checkpointing"):
                target.forward = partial(_checkpointed_forward, target, target.forward)
            target.gradient_checkpointing = should_checkpoint_block(index, True, interval, stride)
            target._gradient_checkpointing_func = checkpoint

    def disable_gradient_checkpointing(self):
        self.model.language_model.activation_checkpointing_disable()
