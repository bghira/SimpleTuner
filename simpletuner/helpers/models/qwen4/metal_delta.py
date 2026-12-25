"""FP32 recurrent gated delta rule for Qwen4's 128-wide heads on Apple M3."""

from functools import cache

import torch
from torch.autograd.function import once_differentiable

from .kernels import metal_contiguous

# A SIMD group holds four columns of the recurrent state. Each lane owns four
# rows, so projecting a vector onto the state requires one SIMD reduction.
_SOURCE = """
#include <metal_stdlib>
using namespace metal;

inline float4x4 outer(float4 a, float4 b) {
    return float4x4(a * b.x, a * b.y, a * b.z, a * b.w);
}

kernel void recurrent(
    device const float4 *q, device const float4 *k, device const float4 *v,
    device const float *g, device const float *beta, device float4 *out, device float4 *read, device float4 *pred,
    constant uint &save, constant uint &length, constant uint &heads, constant uint &group,
    uint3 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint col = pos.x / 32;
    ulong i = ulong(pos.z) * length * heads + pos.y, j = i / group;
    float4x4 state(0);
    for (uint t = 0; t < length; ++t, i += heads, j += heads / group) {
        ulong index = i * 32 + col;
        float4 key = k[j * 32 + lane], query = q[j * 32 + lane];
        state *= exp(g[i]);
        float4 prior = simd_sum(state * query);
        float4 prediction = simd_sum(state * key);
        float4 write = (v[index] - prediction) * beta[i];
        state += outer(write, key);
        float4 y = prior + simd_sum(dot(query, key)) * write;
        if (lane == 0) {
            out[index] = y;
            if (save) {
                read[index] = prior;
                pred[index] = prediction;
            }
        }
    }
}

kernel void adjoint(
    device const float4 *q, device const float4 *k, device const float4 *v,
    device const float *g, device const float *beta, device const float4 *read,
    device const float4 *pred, device const float4 *grad, device float4 *dv, device float2 *coeff,
    constant uint &length, constant uint &heads, constant uint &group,
    uint3 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint col = pos.x / 32;
    ulong i = ((ulong(pos.z) + 1) * length - 1) * heads + pos.y, j = i / group;
    float4x4 state(0);
    float dg = 0;
    for (uint t = 0; t < length; ++t, i -= heads, j -= heads / group) {
        ulong index = i * 32 + col;
        float4 key = k[j * 32 + lane], query = q[j * 32 + lane];
        float4 future = simd_sum(state * key);
        state += outer(grad[index], query);
        float4 dr = future + simd_sum(dot(query, key)) * grad[index];
        float4 dx = dr * beta[i];
        state = (state - outer(dx, key)) * exp(g[i]);
        if (lane == 0) {
            // Accumulate <dy, y> - <dv, v> in reverse. Cancel the same-token write
            // analytically so strong decay does not subtract nearly equal projections.
            float4 error = v[index] - pred[index];
            dg -= dot(future, beta[i] * error);
            dg += dot(grad[index], read[index]) - dot(dx, pred[index]);
            dv[index] = dx;
            coeff[index] = float2(t + 1 == length ? 0 : dg, dot(dr, error));
        }
    }
}

// Replay the state and its adjoint transposed to project along the value axis.
// This avoids saving a 128 x 128 matrix per token and head.
kernel void query_key_grad(
    device const float4 *q, device const float4 *k, device const float4 *v, device const float *g, device const float *beta,
    device const float4 *pred, device const float4 *grad, device const float4 *dv,
    device float4 *dq, device float4 *dk, constant uint &length, constant uint &heads, constant uint &group,
    uint3 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint col = pos.x / 32;
    ulong i = ulong(pos.z) * length * heads + pos.y, j = i / group;
    float4x4 state(0);
    for (uint t = 0; t < length; ++t, i += heads, j += heads / group) {
        ulong index = i * 32 + lane;
        state *= exp(g[i]);
        float4 d_read = simd_sum(state * dv[index]);
        state += outer(k[j * 32 + col] * beta[i], v[index] - pred[index]);
        float4 d_query = simd_sum(state * grad[index]);
        if (lane == 0) {
            dq[i * 32 + col] = d_query;
            dk[i * 32 + col] = -d_read;
        }
    }
    state = float4x4(0);
    for (uint t = 0; t < length; ++t) {
        i -= heads;
        j -= heads / group;
        ulong index = i * 32 + lane;
        state += outer(q[j * 32 + col], grad[index]);
        float4 d_write = simd_sum(state * (v[index] - pred[index])) * beta[i];
        state = (state - outer(k[j * 32 + col], dv[index])) * exp(g[i]);
        if (lane == 0) dk[i * 32 + col] += d_write;
    }
}
"""


@cache
def _library():
    return torch.mps.compile_shader(_SOURCE)


def _launch(kernel, q, k, *args, heads):
    batch, length, key_heads, _ = q.shape
    kernel(q, k, *args, length, heads, heads // key_heads, threads=(1024, heads, batch), group_size=(64, 1, 1))


class _MetalDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta):
        out = torch.empty_like(v)
        save = any(ctx.needs_input_grad)
        read, pred = (torch.empty_like(v), torch.empty_like(v)) if save else (out, out)
        _launch(_library().recurrent, q, k, v, g, beta, out, read, pred, int(save), heads=v.shape[2])
        if save:
            ctx.save_for_backward(q, k, v, g, beta, read, pred)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, g, beta, read, pred = ctx.saved_tensors
        heads = v.shape[2]
        grad = metal_contiguous(grad)
        dq, dk, dv = (torch.empty_like(v) for _ in range(3))
        coeff = v.new_empty((*g.shape, 32, 2))
        _launch(_library().adjoint, q, k, v, g, beta, read, pred, grad, dv, coeff, heads=heads)
        _launch(_library().query_key_grad, q, k, v, g, beta, pred, grad, dv, dq, dk, heads=heads)
        group = heads // q.shape[2]
        if group > 1:
            dq, dk = (x.unflatten(2, (-1, group)).sum(3) for x in (dq, dk))
        dg, dbeta = coeff.sum(-2).unbind(-1)
        return dq, dk, dv, dg, dbeta


def recurrent_delta(q, k, v, g, beta):
    if not (
        q.ndim == k.ndim == v.ndim == 4
        and q.shape == k.shape
        and q.shape[:2] == v.shape[:2]
        and q.shape[-1] == v.shape[-1] == 128
        and q.numel() > 0
        and v.numel() > 0
        and v.shape[2] % q.shape[2] == 0
        and g.shape == beta.shape == v.shape[:3]
    ):
        raise ValueError("Metal gated delta requires 128-wide grouped heads with one decay and rate per value head.")
    return _MetalDelta.apply(*(metal_contiguous(x.float()) for x in (q, k, v, g, beta))).to(v.dtype)
