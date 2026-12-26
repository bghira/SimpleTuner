"""Four-tap depthwise causal convolution for Qwen4 delta and PLE layers."""

from functools import cache

import torch
from torch.autograd.function import once_differentiable

from .kernels import metal_contiguous, metal_is_m5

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


# Apple M5 kernels: 4-channel vectorized causal conv and time-parallel weight_grad.
_SOURCE_M5 = """
#include <metal_stdlib>
using namespace metal;

kernel void causal_vec4(
    device const TYPE4 *x [[buffer(0)]], device const TYPE4 *weight [[buffer(1)]],
    device TYPE4 *out [[buffer(2)]], device TYPE4 *pre [[buffer(3)]],
    constant uint &length [[buffer(4)]], constant uint &channels4 [[buffer(5)]],
    constant uint &dilation [[buffer(6)]], constant uint &reverse [[buffer(7)]], constant uint &save [[buffer(8)]],
    uint3 pos [[thread_position_in_grid]]
) {
    uint c4 = pos.x;
    if (c4 >= channels4) return;
    ulong i = (ulong(pos.z) * length + pos.y) * channels4 + c4;
    uint t = reverse ? length - 1 - pos.y : pos.y;
    long stride = long(channels4) * dilation;
    long s = reverse ? -stride : stride;
    float4 x0 = float4(x[i]);
    float4 x1 = t >= dilation     ? float4(x[i - s])     : float4(0);
    float4 x2 = t >= 2 * dilation ? float4(x[i - 2 * s]) : float4(0);
    float4 x3 = t >= 3 * dilation ? float4(x[i - 3 * s]) : float4(0);
    float4 w0 = float4(weight[c4 * 4 + 0]);
    float4 w1 = float4(weight[c4 * 4 + 1]);
    float4 w2 = float4(weight[c4 * 4 + 2]);
    float4 w3 = float4(weight[c4 * 4 + 3]);
    float4 a = float4(TYPE4(float4(
        x3.x * w0.x + x2.x * w0.y + x1.x * w0.z + x0.x * w0.w,
        x3.y * w1.x + x2.y * w1.y + x1.y * w1.z + x0.y * w1.w,
        x3.z * w2.x + x2.z * w2.y + x1.z * w2.z + x0.z * w2.w,
        x3.w * w3.x + x2.w * w3.y + x1.w * w3.z + x0.w * w3.w
    )));
    if (reverse) {
        out[i] = TYPE4(a);
    } else {
        if (save) pre[i] = TYPE4(a);
        out[i] = TYPE4(a / (1.0f + exp(-a)));
    }
}

kernel void weight_grad_m5(
    device const TYPE *x [[buffer(0)]], device const TYPE *dy [[buffer(1)]], device TYPE4 *dw [[buffer(2)]],
    constant uint &length [[buffer(3)]], constant uint &channels [[buffer(4)]],
    constant uint &dilation [[buffer(5)]], constant uint &batch [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]]
) {
    uint c = tgid.x * 32 + lid.x;
    if (c >= channels) return;
    uint ty = lid.y;
    long stride = long(channels) * dilation;
    float4 acc(0);
    for (uint b = 0; b < batch; ++b) {
        ulong base = ulong(b) * length * channels + c;
        for (uint t = ty; t < length; t += 8) {
            ulong i = base + ulong(t) * channels;
            float4 taps = float4(
                t >= 3 * dilation ? float(x[i - 3 * stride]) : 0.0f,
                t >= 2 * dilation ? float(x[i - 2 * stride]) : 0.0f,
                t >= dilation     ? float(x[i - stride])     : 0.0f,
                float(x[i])
            );
            acc += taps * float(dy[i]);
        }
    }
    threadgroup float4 partial[8][32];
    partial[ty][lid.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0) {
        float4 tot = partial[0][lid.x];
        #pragma clang loop unroll(full)
        for (uint k = 1; k < 8; ++k) tot += partial[k][lid.x];
        dw[c] = TYPE4(tot);
    }
}
"""


@cache
def _library(dtype):
    scalar = {torch.bfloat16: "bfloat", torch.float32: "float"}[dtype]
    return torch.mps.compile_shader(_SOURCE.replace("TYPE", scalar))


@cache
def _library_m5(dtype):
    scalar = {torch.bfloat16: "bfloat", torch.float32: "float"}[dtype]
    return torch.mps.compile_shader(_SOURCE_M5.replace("TYPE", scalar))


def _convolve(x, weight, pre, dilation, reverse):
    batch, length, channels = x.shape
    out = torch.empty_like(x)
    if metal_is_m5() and channels % 4 == 0:
        channels4 = channels // 4
        _library_m5(x.dtype).causal_vec4(
            x,
            weight,
            out,
            pre if pre is not None else out,
            length,
            channels4,
            dilation,
            int(reverse),
            int(pre is not None),
            threads=(channels4, length, batch),
            group_size=(min(256, channels4), 1, 1),
        )
        return out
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
        dy = metal_contiguous(torch.ops.aten.silu_backward(grad, pre))
        dx = _convolve(dy, weight, pre, ctx.dilation, True) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:
            batch, length, channels = x.shape
            dw = torch.empty_like(weight)
            if metal_is_m5():
                _library_m5(x.dtype).weight_grad_m5(
                    x,
                    dy,
                    dw,
                    length,
                    channels,
                    ctx.dilation,
                    batch,
                    threads=((channels + 31) // 32 * 32, 8),
                    group_size=(32, 8),
                )
            else:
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
