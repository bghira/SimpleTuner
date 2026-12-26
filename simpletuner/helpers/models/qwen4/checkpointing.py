"""Checkpoint Qwen4 decoder layers without changing their adapter paths."""

from copy import copy
from functools import partial

import torch
from torch import nn

from simpletuner.helpers.training.gradient_checkpointing_interval import (
    checkpoint_sequential_state,
    get_checkpoint_backend_base,
    get_checkpoint_backend_scope,
    get_checkpoint_function,
    should_checkpoint_block,
)

from .activations import Qwen4Activations, budgeted_forward, offload_intermediates


def _checkpoint(backend, forward, *args, **kwargs):
    return get_checkpoint_function(backend)(forward, *args, use_reentrant=False, **kwargs)


def _clone_outputs(result):
    if isinstance(result, torch.Tensor):
        return result.clone()
    if isinstance(result, tuple):
        return tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in result)
    return result


def _checkpointed_forward(module, forward, *args, clone_output=False, **kwargs):
    if module.gradient_checkpointing and module.training and torch.is_grad_enabled():
        out = module._gradient_checkpointing_func(forward, *args, **kwargs)
    else:
        out = forward(*args, **kwargs)
    return _clone_outputs(out) if clone_output else out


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


_CUDA_WOQ_PATCHED = False


def _disable_cuda_woq_int8pack_mm():
    """Avoid PyTorch 2.15 Inductor rewriting CUDA W8A16 matmuls to slow at::_weight_int8pack_mm."""
    global _CUDA_WOQ_PATCHED
    if _CUDA_WOQ_PATCHED:
        return
    try:
        import torch._inductor.fx_passes.quantization as qpass
    except ImportError:
        return
    orig = getattr(qpass, "_is_valid_woq_optimization_pattern", None)
    if orig is None:
        return

    def _cpu_only_woq():
        inner = orig()

        def fn(match):
            if not inner(match):
                return False
            x = match.kwargs.get("x")
            if x is not None and hasattr(x, "meta") and "val" in x.meta:
                return x.meta["val"].device.type != "cuda"
            return True

        return fn

    qpass._is_valid_woq_optimization_pattern = _cpu_only_woq
    _CUDA_WOQ_PATCHED = True


def compile_decoder_layers(layers, *, activations=Qwen4Activations(), **kwargs):
    # Keep RNG replay and block swap hooks outside the compiled decoder.
    # Each attention/PLE variant needs its own budget as sequence lengths change.
    kwargs.setdefault("isolate_recompiles", True)
    if kwargs.get("backend", "inductor") == "inductor":
        _disable_cuda_woq_int8pack_mm()
    from .experts import packed_compile_options, select_region
    from .memory import _PackedExperts

    budgeted = activations.budget_indices(layers)
    regions = {}
    for index, layer in enumerate(layers):
        experts = getattr(getattr(layer, "mlp", None), "experts", None)
        options = packed_compile_options(experts, kwargs) if isinstance(experts, _PackedExperts) else None
        settings = _layer_compile_settings(layer, kwargs)
        kind = layer.layer_type, layer.ple is not None, options is not None, settings is not kwargs, index in budgeted
        if kind not in regions:
            forward = type(layer).forward.__wrapped__
            if index in budgeted:
                forward = partial(budgeted_forward, forward, activations.budget)
            region = torch.compile(forward, **settings)
            if options is not None:
                settings = {**kwargs, "mode": None, "options": options, "dynamic": False}
                region = partial(select_region, region, torch.compile(forward, **settings))
            regions[kind] = region
        clone_output = settings.get("mode") == "reduce-overhead" or bool(
            (settings.get("options") or {}).get("triton.cudagraphs")
        )
        layer.forward = partial(_checkpointed_forward, layer, partial(regions[kind], layer), clone_output=clone_output)


class _DecoderSegments(nn.Module):
    def __init__(self, layers, interval, stride, checkpoint, offload_prefix):
        super().__init__()
        self.layers = layers
        self.interval = interval
        self.stride = stride
        self.checkpoint = checkpoint
        self.offload_prefix = offload_prefix

    def forward(self, hidden_states, **kwargs):
        def run_layer(index, layer, states):
            return layer(states, **kwargs)

        def segment_options(start):
            return {"offload_label": f"{self.offload_prefix}.segment.{start}"}

        (hidden_states,) = checkpoint_sequential_state(
            self.layers,
            self.interval,
            hidden_states,
            run_layer,
            self.checkpoint,
            checkpoint_kwargs=segment_options if self.offload_prefix else None,
            segment_stride=self.stride,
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
    activations = Qwen4Activations()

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
            compile_decoder_layers(layers, activations=self.activations, **kwargs)
            for index in range(self.activations.offload_layers):
                # Trainer preparation can compile before enabling checkpoints. Use the configured
                # schedule so the offload hook never replaces a checkpoint's saved-tensor hooks.
                if should_checkpoint_block(
                    index,
                    self.activations.checkpointing,
                    self.gradient_checkpointing_interval,
                    self.gradient_checkpointing_segment_stride,
                ):
                    continue
                layer = layers[index]
                label = f"qwen4.{id(self)}.intermediate.{index}"
                layer.forward = partial(offload_intermediates, layer, layer.forward, self.model.language_model.config, label)
        if self._musubi_block_swap is not None:
            self._musubi_block_swap.compiled_blocks = True

    def enable_gradient_checkpointing(self):
        decoder = self.model.language_model
        decoder.gradient_checkpointing = True
        checkpoint = partial(_checkpoint, self.gradient_checkpointing_backend)
        interval = self.gradient_checkpointing_interval
        stride = self.gradient_checkpointing_segment_stride
        ffn_only = get_checkpoint_backend_scope(self.gradient_checkpointing_backend) == "ffn"
        offload = get_checkpoint_backend_base(self.gradient_checkpointing_backend) == "unsloth"
        prefix = f"qwen4.{id(self)}" if offload else None
        # Musubi restores weights on the layer's backward hook. Replaying a group
        # would evict them again before checkpoint metadata validation.
        if not ffn_only and interval is not None and interval > 1 and self._musubi_block_swap is None:
            segments = _DecoderSegments(decoder.layers, interval, stride, checkpoint, prefix)
            decoder.forward = partial(_segmented_forward, decoder, nn.ModuleList([segments]))
            return

        retained = self.activations.retained_indices(decoder.layers)
        for index, layer in enumerate(decoder.layers):
            target = layer.mlp if ffn_only else layer
            if ffn_only and not hasattr(target, "gradient_checkpointing"):
                target.forward = partial(_checkpointed_forward, target, target.forward)
            target.gradient_checkpointing = index not in retained and should_checkpoint_block(index, True, interval, stride)
            target._gradient_checkpointing_func = checkpoint
            if offload:
                scope = "ffn" if ffn_only else "layer"
                target._gradient_checkpointing_func = partial(checkpoint, offload_label=f"{prefix}.{scope}.{index}")

    def disable_gradient_checkpointing(self):
        self.model.language_model.activation_checkpointing_disable()
