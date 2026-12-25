"""Select local Qwen4 kernels for the active device and attention backend."""

from functools import cache, partial

import torch


@cache
def metal_enabled():
    return (
        torch.backends.mps.is_available()
        and hasattr(torch.mps, "compile_shader")
        and torch.backends.mps.get_name().startswith("Apple M3")
    )


def use_metal(x):
    return x.is_mps and not torch.compiler.is_compiling() and metal_enabled()


def metal_contiguous(x, alignment=4):
    """Pack for vector loads, including contiguous slices with an unaligned element offset."""
    if x.storage_offset() % alignment:
        return x.clone(memory_format=torch.contiguous_format)
    return x.contiguous()


def kohaku_enabled():
    from simpletuner.helpers.training import kohaku_fa_cute as cute

    sdpa = torch.nn.functional.scaled_dot_product_attention
    return sdpa is cute.scaled_dot_product_attention or sdpa is cute.automatic_scaled_dot_product_attention


@torch.compiler.assume_constant_result
def _supported_device(device):
    return torch.version.hip is None and torch.cuda.get_device_capability(device) in ((8, 9), (9, 0))


def supports_layer_kernels(weight):
    return weight.is_cuda and weight.dtype == torch.bfloat16 and kohaku_enabled() and _supported_device(weight.device)


def layer_kernels(x, weight):
    if (
        weight.device == x.device
        and x.dtype in (torch.bfloat16, torch.float32)
        and x.numel()
        and supports_layer_kernels(weight)
    ):
        from simpletuner.helpers.training.kohaku_fa_cute import qwen4

        return qwen4
    return None


def metal_conv_kernel(x, weight):
    if use_metal(x):
        from . import metal_conv

        if metal_conv.supports_causal_conv1d_silu(x, weight):
            return metal_conv
    return None


def _short_conv(module, hidden_states, cache, **kwargs):
    if module.training and cache is None:
        weight = module.conv1d.weight.squeeze(1)
        kernels = layer_kernels(hidden_states, weight) or metal_conv_kernel(hidden_states, weight)
        if kernels is not None:
            return kernels.causal_conv1d_silu(hidden_states, weight, dilation=3)
    return type(module)._short_conv(module, hidden_states, cache, **kwargs)


def _ple_norm(module, x):
    # Inductor fuses the native RMS calculation with the gate and residual.
    if module.training and not torch.compiler.is_compiling():
        kernels = layer_kernels(x, module.weight)
        if kernels is not None:
            return kernels.ple_rms_norm(x, module.weight)
    return type(module).forward(module, x)


def install_ple_kernels(layers):
    for layer in layers:
        ple = layer.ple
        if ple is None:
            continue
        conv = ple.conv1d
        if conv.kernel_size == (4,) and conv.dilation == (3,) and conv.bias is None:
            ple._short_conv = partial(_short_conv, ple)
        for norm in (ple.norm_key, ple.norm_query, ple.norm_conv):
            if norm.group_size == 2048 and norm.eps == 1e-6:
                norm.forward = partial(_ple_norm, norm)
