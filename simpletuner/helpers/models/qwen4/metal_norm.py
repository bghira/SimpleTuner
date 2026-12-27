"""Fused grouped RMSNorm for frozen Qwen4 hyper-connection and PLE weights."""

from functools import cache, partial

import torch
from torch.autograd.function import once_differentiable
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm

from .kernels import metal_is_m5, use_metal

_SOURCE = """
#include <metal_stdlib>
using namespace metal;

kernel void rms_norm(
    device const bfloat* x, device const bfloat* weight, device const bfloat* dy, device bfloat* out,
    constant uint& streams, uint index [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // Match the FP32 reduction order of PyTorch's 2048-wide inner sum.
    uint row = index / 32;
    ulong start = ulong(row) * 2048 + lane * 8;
    uint w = (row % streams) * 2048 + lane * 8;
    float2 partials[8] = {};
    for (uint i = 0; i < 2048; i += 256) {
        for (uint j = 0; j < 8; j++) {
            float v = float(x[start + i + j]);
            partials[j].x += v * v;
            if (BACKWARD) {
                float grad = float(dy[start + i + j]) * (1.0f + float(weight[w + i + j]));
                partials[j].y += v * grad;
            }
        }
    }
    float2 sum = partials[0];
    for (uint j = 1; j < 8; j++) sum += partials[j];
    float2 mean = simd_sum(sum) / 2048.0f;
    float inv = 1.0f / precise::sqrt(mean.x + 1e-6f);
    float coeff = mean.y * inv * inv;
    for (uint i = 0; i < 2048; i += 256) {
        for (uint j = 0; j < 8; j++) {
            ulong pos = start + i + j;
            float v = float(x[pos]);
            float scale = 1.0f + float(weight[w + i + j]);
            out[pos] = bfloat(BACKWARD ? (float(dy[pos]) * scale - coeff * v) * inv : (v * inv) * scale);
        }
    }
}
"""


@cache
def _shader(backward):
    return torch.mps.compile_shader(_SOURCE.replace("BACKWARD", "true" if backward else "false"))


def _run(x, weight, grad=None):
    out = torch.empty_like(x)
    _shader(grad is not None).rms_norm(
        x,
        weight,
        x if grad is None else grad.contiguous(),
        out,
        weight.numel() // 2048,
        threads=x.numel() // 2048 * 32,
        group_size=128,
    )
    return out


class _FrozenRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return _run(x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        return _run(x, weight, grad), None


def _grouped_norm(module, x):
    weight = module.weight
    min_rows = 64 if metal_is_m5() else 512
    if (
        use_metal(x)
        and x.dtype == weight.dtype == torch.bfloat16
        and x.device == weight.device
        and not weight.requires_grad
        # Smaller reductions split rows across multiple SIMD groups in PyTorch.
        and x.numel() >= min_rows * 2048
        and x.shape[-1] == weight.numel()
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        return _FrozenRMSNorm.apply(x, weight)
    return type(module).forward(module, x)


def install_grouped_norms(decoder):
    for norm in decoder.modules():
        if isinstance(norm, Qwen4MoeTextRMSNorm) and norm.group_size == 2048 and norm.eps == 1e-6:
            norm.forward = partial(_grouped_norm, norm)
