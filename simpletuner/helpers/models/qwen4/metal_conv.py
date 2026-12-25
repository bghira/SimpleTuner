"""Four-tap depthwise causal convolution for Qwen4 delta and PLE layers."""

from functools import cache

import torch
from torch.autograd.function import once_differentiable

from .kernels import metal_contiguous

_SOURCE = """
#include <metal_stdlib>
using namespace metal;

inline float4 window(device const TYPE *x, uint t, long stride, uint dilation) {
    return float4(t >= 3 * dilation ? float(x[-3 * stride]) : 0,
                  t >= 2 * dilation ? float(x[-2 * stride]) : 0,
                  t >= dilation ? float(x[-stride]) : 0, float(x[0]));
}

kernel void causal(
    device const TYPE *x, device const TYPE4 *weight, device TYPE *out, device TYPE *pre,
    constant uint &length, constant uint &channels, constant uint &dilation, constant uint &reverse, constant uint &save,
    uint3 pos [[thread_position_in_grid]]
) {
    ulong i = (ulong(pos.z) * length + pos.y) * channels + pos.x;
    uint t = reverse ? length - 1 - pos.y : pos.y;
    long stride = long(channels) * dilation;
    float4 taps = window(x + i, t, reverse ? -stride : stride, dilation);
    float a = float(TYPE(dot(taps, float4(weight[pos.x]))));
    if (reverse) {
        out[i] = TYPE(a);
    } else {
        if (save) pre[i] = TYPE(a);
        out[i] = TYPE(a / (1 + exp(-a)));
    }
}

kernel void weight_grad(
    device const TYPE *x, device const TYPE *dy, device TYPE4 *dw,
    constant uint &length, constant uint &channels, constant uint &dilation, constant uint &batch,
    uint c [[thread_position_in_grid]]
) {
    float4 grad(0);
    ulong i = c;
    for (uint b = 0; b < batch; ++b) {
        for (uint t = 0; t < length; ++t, i += channels) {
            grad += window(x + i, t, long(channels) * dilation, dilation) * float(dy[i]);
        }
    }
    dw[c] = TYPE4(grad);
}
"""


@cache
def _library(dtype):
    scalar = {torch.bfloat16: "bfloat", torch.float32: "float"}[dtype]
    return torch.mps.compile_shader(_SOURCE.replace("TYPE", scalar))


def _convolve(x, weight, pre, dilation, reverse):
    batch, length, channels = x.shape
    out = torch.empty_like(x)
    _library(x.dtype).causal(
        x,
        weight,
        out,
        pre if pre is not None else out,
        length,
        channels,
        dilation,
        int(reverse),
        int(pre is not None),
        threads=(channels, length, batch),
        group_size=(min(256, channels), 1, 1),
    )
    return out


class _CausalConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, dilation):
        pre = torch.empty_like(x) if any(ctx.needs_input_grad) else None
        out = _convolve(x, weight, pre, dilation, False)
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, weight, pre)
        ctx.dilation = dilation
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, pre = ctx.saved_tensors
        dy = torch.ops.aten.silu_backward(grad, pre).contiguous()
        dx = _convolve(dy, weight, pre, ctx.dilation, True) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:
            batch, length, channels = x.shape
            dw = torch.empty_like(weight)
            _library(x.dtype).weight_grad(x, dy, dw, length, channels, ctx.dilation, batch, threads=channels)
        return dx, dw, None


def supports_causal_conv1d_silu(x, weight):
    return (
        x.is_mps
        and x.device == weight.device
        and x.dtype == weight.dtype
        and x.dtype in (torch.bfloat16, torch.float32)
        and x.ndim == 3
        and x.numel() > 0
        and weight.shape == (x.shape[-1], 4)
        and (not torch.is_autocast_enabled("mps") or torch.get_autocast_dtype("mps") == x.dtype)
    )


def causal_conv1d_silu(x, weight, dilation=1):
    if dilation not in (1, 3) or not supports_causal_conv1d_silu(x, weight):
        raise ValueError(
            "Metal causal convolution requires matching FP32 or BF16 channels with four taps and dilation 1 or 3."
        )
    return _CausalConv.apply(metal_contiguous(x), metal_contiguous(weight), dilation)
