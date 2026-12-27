"""Frozen BF16 Qwen4 experts on Apple M3 and M5. Keep the gate and router reductions in PyTorch."""

from functools import cache

import torch
from torch.autograd.function import once_differentiable

from .kernels import metal_contiguous, metal_is_m5


def supports(x, ids, weights, gate_up, down):
    # Native grouped_mm uses a faster small-row kernel at 32 routes or fewer.
    # Rows times the hidden dimension must fit the shader's uint element offsets.
    alignment = 4 if metal_is_m5() else 2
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
            t.device == x.device and t.dtype == torch.bfloat16 and t.is_contiguous() and t.storage_offset() % alignment == 0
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


# Metal 4 Neural Accelerator (mpp::tensor_ops::matmul2d) kernel tuned for Apple M5.
# Double-buffered threadgroup staging fuses token gather for gate_up / grad_down,
# while contiguous inputs (down / grad_gate_up) stream directly from device tensors.
_M5_BM = 32
_M5_BN = 128
_M5_NSG = 4

_METAL_M5 = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constexpr constant uint BM = 32;
constexpr constant uint BN = 128;
constexpr constant uint BK = 128;
constexpr constant uint NSG = 4;
constexpr constant uint TG_THREADS = NSG * 32;

template <uint K, uint N, bool backward>
kernel void project_m5(
    device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
    device const long* order [[buffer(2)]], device const int* ends [[buffer(3)]],
    device bfloat* y [[buffer(4)]], constant uint& experts [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint expert = 0;
    #pragma clang loop unroll(full)
    for (uint stride = 128; stride; stride >>= 1) {
        uint next = expert + stride;
        if (next < experts && (uint(ends[next - 1]) + (BM - 1) * next) / BM <= tgid.y) expert = next;
    }
    uint start = expert ? uint(ends[expert - 1]) : 0;
    uint end = uint(ends[expert]);
    uint first = start + (tgid.y - (start + (BM - 1) * expert) / BM) * BM;
    if (first >= end) return;
    uint rows = min(BM, end - first);
    uint n0 = tgid.x * BN;
    device bfloat* w_exp = w + ulong(expert) * K * N;

    constexpr bool GATHER_X = (K == 2048);
    constexpr bool SCATTER_Y = (N == 2048);

    threadgroup uint row_map[BM];
    if (tid < BM) {
        uint r = first + min(tid, rows - 1);
        if (GATHER_X) {
            row_map[tid] = uint(order[r] / (backward ? 1 : 8));
        } else if (SCATTER_Y) {
            row_map[tid] = uint(order[r]);
        } else {
            row_map[tid] = r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!GATHER_X) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> ta(x + ulong(first) * K, dextents<int, 2>(int(K), int(rows)));
        constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), dynamic_extent, false, !backward, false);
        matmul2d<desc, execution_simdgroups<NSG>> op;
        if (!backward) {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tb(w_exp, dextents<int, 2>(int(K), int(N)));
            auto sa = ta.template slice<dynamic_extent, int(BM)>(0, 0);
            auto sb = tb.template slice<dynamic_extent, int(BN)>(0, int(n0));
            auto ct = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), float>();
            op.run(sa, sb, ct);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    auto idx = ct.get_multidimensional_index(i);
                    uint r_local = uint(idx[1]);
                    if (r_local < rows) {
                        uint dst = SCATTER_Y ? row_map[r_local] : (first + r_local);
                        y[ulong(dst) * N + n0 + uint(idx[0])] = bfloat(ct[i]);
                    }
                }
            }
        } else {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tb(w_exp, dextents<int, 2>(int(N), int(K)));
            auto sa = ta.template slice<dynamic_extent, int(BM)>(0, 0);
            auto sb = tb.template slice<int(BN), dynamic_extent>(int(n0), 0);
            auto ct = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), float>();
            op.run(sa, sb, ct);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    auto idx = ct.get_multidimensional_index(i);
                    uint r_local = uint(idx[1]);
                    if (r_local < rows) {
                        uint dst = SCATTER_Y ? row_map[r_local] : (first + r_local);
                        y[ulong(dst) * N + n0 + uint(idx[0])] = bfloat(ct[i]);
                    }
                }
            }
        }
    } else {
        threadgroup bfloat a_tg[2][BM * BK];
        constexpr auto desc_first = matmul2d_descriptor(
            int(BM), int(BN), int(BK), false, !backward, false, matmul2d_descriptor::mode::multiply);
        constexpr auto desc_acc = matmul2d_descriptor(
            int(BM), int(BN), int(BK), false, !backward, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_first, execution_simdgroups<NSG>> op_first;
        matmul2d<desc_acc, execution_simdgroups<NSG>> op_acc;
        constexpr uint VECS_PER_ROW = BK / 4;
        constexpr uint TOTAL_VECS = BM * VECS_PER_ROW;
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> sa0(a_tg[0], dextents<int, 2>(int(BK), int(BM)));

        if (!backward) {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tb(w_exp, dextents<int, 2>(int(K), int(N)));
            auto sb0 = tb.template slice<int(BK), int(BN)>(0, int(n0));
            auto ct = op_first.template get_destination_cooperative_tensor<decltype(sa0), decltype(sb0), float>();
            for (uint step = 0, k = 0; k < K; ++step, k += BK) {
                uint s = step & 1;
                for (uint v = tid; v < TOTAL_VECS; v += TG_THREADS) {
                    uint r_l = v / VECS_PER_ROW;
                    uint c4 = (v % VECS_PER_ROW) * 4;
                    *(threadgroup bfloat4*)(a_tg[s] + r_l * BK + c4) =
                        *(device const bfloat4*)(x + ulong(row_map[r_l]) * K + k + c4);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> sa(a_tg[s], dextents<int, 2>(int(BK), int(BM)));
                auto sb = tb.template slice<int(BK), int(BN)>(int(k), int(n0));
                if (k == 0) op_first.run(sa, sb, ct);
                else op_acc.run(sa, sb, ct);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    auto idx = ct.get_multidimensional_index(i);
                    uint r_local = uint(idx[1]);
                    if (r_local < rows) {
                        y[ulong(first + r_local) * N + n0 + uint(idx[0])] = bfloat(ct[i]);
                    }
                }
            }
        } else {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tb(w_exp, dextents<int, 2>(int(N), int(K)));
            auto sb0 = tb.template slice<int(BN), int(BK)>(int(n0), 0);
            auto ct = op_first.template get_destination_cooperative_tensor<decltype(sa0), decltype(sb0), float>();
            for (uint step = 0, k = 0; k < K; ++step, k += BK) {
                uint s = step & 1;
                for (uint v = tid; v < TOTAL_VECS; v += TG_THREADS) {
                    uint r_l = v / VECS_PER_ROW;
                    uint c4 = (v % VECS_PER_ROW) * 4;
                    *(threadgroup bfloat4*)(a_tg[s] + r_l * BK + c4) =
                        *(device const bfloat4*)(x + ulong(row_map[r_l]) * K + k + c4);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> sa(a_tg[s], dextents<int, 2>(int(BK), int(BM)));
                auto sb = tb.template slice<int(BN), int(BK)>(int(n0), int(k));
                if (k == 0) op_first.run(sa, sb, ct);
                else op_acc.run(sa, sb, ct);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    auto idx = ct.get_multidimensional_index(i);
                    uint r_local = uint(idx[1]);
                    if (r_local < rows) {
                        y[ulong(first + r_local) * N + n0 + uint(idx[0])] = bfloat(ct[i]);
                    }
                }
            }
        }
    }
}
template [[host_name("gate_up")]] kernel decltype(project_m5<2048, 1024, false>) project_m5<2048, 1024, false>;
template [[host_name("down")]] kernel decltype(project_m5<512, 2048, false>) project_m5<512, 2048, false>;
template [[host_name("grad_down")]] kernel decltype(project_m5<2048, 512, true>) project_m5<2048, 512, true>;
template [[host_name("grad_gate_up")]] kernel decltype(project_m5<1024, 2048, true>) project_m5<1024, 2048, true>;
"""


@cache
def _library():
    return torch.mps.compile_shader(_METAL)


@cache
def _library_m5():
    try:
        return torch.mps.compile_shader(_METAL_M5)
    except (RuntimeError, SyntaxError):
        return None


def _project(name, x, weight, order, ends, columns):
    out = x.new_empty((order.numel(), columns))
    if metal_is_m5() and (lib_m5 := _library_m5()) is not None:
        tiles = (order.numel() + (_M5_BM - 1) * len(ends)) // _M5_BM
        getattr(lib_m5, name)(
            x,
            weight,
            order,
            ends,
            out,
            len(ends),
            threads=((columns // _M5_BN) * _M5_NSG * 32, tiles),
            group_size=(_M5_NSG * 32, 1),
        )
        return out
    tiles = (order.numel() + 15 * len(ends)) // 16
    getattr(_library(), name)(x, weight, order, ends, out, len(ends), threads=(columns, tiles), group_size=(64, 1))
    return out


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, order, ends):
        ctx.save_for_backward(weight, order, ends)
        name = "gate_up" if x.size(1) == 2048 else "down"
        return _project(name, x, weight, order, ends, weight.size(1))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        weight, order, ends = ctx.saved_tensors
        gate = weight.size(2) == 2048
        name = "grad_gate_up" if gate else "grad_down"
        alignment = 4 if metal_is_m5() else 2
        dx = _project(name, metal_contiguous(grad, alignment=alignment), weight, order, ends, weight.size(2))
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
