"""Frozen BF16 Qwen4 experts on Apple M3. Keep the gate and router reductions in PyTorch."""

from functools import cache

import torch
from torch.autograd.function import once_differentiable

from .kernels import metal_contiguous


def supports(x, ids, weights, gate_up, down):
    # Native grouped_mm uses a faster small-row kernel at 32 routes or fewer.
    # Rows times the hidden dimension must fit the shader's uint element offsets.
    return (
        x.ndim == 2
        and x.shape[1] == 2048
        and 32 < ids.numel() <= 2**21
        and ids.shape == weights.shape == (x.shape[0], 8)
        and ids.dtype == torch.long
        and ids.device == weights.device == x.device
        and weights.dtype == torch.bfloat16
        and gate_up.ndim == 3
        and 8 <= gate_up.shape[0] <= 256
        and gate_up.shape[1:] == (1024, 2048)
        and down.shape == (gate_up.shape[0], 2048, 512)
        and all(type(w) is torch.nn.Parameter and not w.requires_grad for w in (gate_up, down))
        and all(
            t.device == x.device and t.dtype == torch.bfloat16 and t.is_contiguous() and t.storage_offset() % 2 == 0
            for t in (x, gate_up, down)
        )
    )


_METAL = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
template <uint K, uint N, bool backward>
kernel void project(device const bfloat* x, device const bfloat* w, device const long* order,
                    device const int* ends, device bfloat* y, constant uint& experts,
                    uint2 id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // Pad each expert's address range with 15 virtual rows to give each its own 16-row tiles.
    uint expert = 0;
    #pragma clang loop unroll(full)
    for (uint stride = 128; stride; stride >>= 1) {
        uint next = expert + stride;
        if (next < experts && (ends[next - 1] + 15 * next) / 16 <= id.y) expert = next;
    }
    uint start = expert ? ends[expert - 1] : 0;
    uint end = ends[expert];
    uint first = start + (id.y - (start + 15 * expert) / 16) * 16;
    if (first >= end) return;

    // One SIMD group computes 16 rows by 32 columns. Each lane owns two adjacent values per 8x8 fragment.
    uint col0 = (id.x / 32) * 32;
    uint row = first + ((lane >> 1) & 3) + ((lane & 16) >> 2);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    simdgroup_float8x8 acc[2][4];
    uint input[2];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        uint src = min(row + 8*i, end - 1);
        if (K == 2048) src = order[src] / (backward ? 1 : 8);
        input[i] = src * K + col;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    w += expert * K * N;
    #pragma clang loop unroll_count(4)
    for (uint k = 0; k < K; k += 8) {
        simdgroup_bfloat8x8 a[2];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            bfloat2 v = *(device const bfloat2*)(x + input[i] + k);
            a[i].thread_elements()[0] = v.x;
            a[i].thread_elements()[1] = v.y;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            simdgroup_bfloat8x8 b;
            uint n = col0 + j*8;
            if (backward) simdgroup_load(b, w + k*N + n, N);
            else simdgroup_load(b, w + n*K + k, K, ulong2(0), true);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        uint dst = row + 8*i;
        if (dst >= end) continue;
        if (N == 2048) dst = order[dst];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            auto v = acc[i][j].thread_elements();
            *(device bfloat2*)(y + dst*N + col0 + j*8 + col) = bfloat2(float2(v[0], v[1]));
        }
    }
}
template [[host_name("gate_up")]] kernel decltype(project<2048, 1024, false>) project<2048, 1024, false>;
template [[host_name("down")]] kernel decltype(project<512, 2048, false>) project<512, 2048, false>;
template [[host_name("grad_down")]] kernel decltype(project<2048, 512, true>) project<2048, 512, true>;
template [[host_name("grad_gate_up")]] kernel decltype(project<1024, 2048, true>) project<1024, 2048, true>;
"""


@cache
def _library():
    return torch.mps.compile_shader(_METAL)


def _project(kernel, x, weight, order, ends, columns):
    out = x.new_empty((order.numel(), columns))
    tiles = (order.numel() + 15 * len(ends)) // 16
    kernel(x, weight, order, ends, out, len(ends), threads=(columns, tiles), group_size=(64, 1))
    return out


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, order, ends):
        ctx.save_for_backward(weight, order, ends)
        lib = _library()
        kernel = lib.gate_up if x.size(1) == 2048 else lib.down
        return _project(kernel, x, weight, order, ends, weight.size(1))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        weight, order, ends = ctx.saved_tensors
        lib = _library()
        gate = weight.size(2) == 2048
        kernel = lib.grad_gate_up if gate else lib.grad_down
        dx = _project(kernel, metal_contiguous(grad, alignment=2), weight, order, ends, weight.size(2))
        if gate:
            dx = dx.view(-1, 8, 2048).sum(1)
        return dx, None, None, None


def forward(x, ids, weights, gate_up, down):
    sorted_ids, order = torch.sort(ids.reshape(-1))
    count = gate_up.shape[0]
    ends = torch.histc(sorted_ids.float(), bins=count, min=0, max=count - 1).cumsum(0, dtype=torch.int32)
    gate, up = _Project.apply(x, gate_up, order, ends).chunk(2, dim=-1)
    out = _Project.apply(torch.nn.functional.silu(gate) * up, down, order, ends)
    return (out.view(-1, 8, 2048) * weights.unsqueeze(-1)).sum(1)
