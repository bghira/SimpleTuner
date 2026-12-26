"""FP32 recurrent gated delta rule for Qwen4's 128-wide heads on Apple M3 and M5."""

from functools import cache

import torch
from torch.autograd.function import once_differentiable

from .kernels import metal_contiguous, metal_is_m5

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


# Apple M5 kernels: 8 SIMD groups per threadgroup cooperatively cache T_BLK=8
# timesteps of shared q/k/v/g/beta/grad vectors in threadgroup memory, and
# query_key_grad runs its independent forward and backward sweeps concurrently.
_SOURCE_M5 = """
#include <metal_stdlib>
using namespace metal;

constexpr constant uint NSG = 8;
constexpr constant uint T_BLK = 8;

inline float4x4 outer(float4 a, float4 b) {
    return float4x4(a * b.x, a * b.y, a * b.z, a * b.w);
}

template <uint CPS>
kernel void recurrent_m5(
    device const float4 *q [[buffer(0)]], device const float4 *k [[buffer(1)]], device const float4 *v [[buffer(2)]],
    device const float *g [[buffer(3)]], device const float *beta [[buffer(4)]],
    device float4 *out [[buffer(5)]], device float4 *read [[buffer(6)]], device float4 *pred [[buffer(7)]],
    constant uint &save [[buffer(8)]], constant uint &length [[buffer(9)]],
    constant uint &heads [[buffer(10)]], constant uint &group [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint TG_COLS = NSG * CPS;
    uint col0 = tgid.x * TG_COLS;
    uint my_col0 = col0 + sg * CPS;
    uint head = tgid.y, batch = tgid.z;
    uint k_heads = heads / group, k_head = head / group;
    ulong base_v = ulong(batch) * length * heads + head;
    ulong base_k = ulong(batch) * length * k_heads + k_head;

    threadgroup float4 s_q[T_BLK][32];
    threadgroup float4 s_k[T_BLK][32];
    threadgroup float4 s_v[T_BLK][TG_COLS];
    threadgroup float  s_g[T_BLK];
    threadgroup float  s_b[T_BLK];
    threadgroup float  s_qk[T_BLK];

    float4x4 state[CPS];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < CPS; ++c) state[c] = float4x4(0);

    for (uint t0 = 0; t0 < length; t0 += T_BLK) {
        uint t_cnt = min(T_BLK, length - t0);
        if (sg < t_cnt) {
            uint dt = sg;
            ulong i = base_v + ulong(t0 + dt) * heads;
            ulong j = base_k + ulong(t0 + dt) * k_heads;
            float4 qv = q[j * 32 + lane];
            float4 kv = k[j * 32 + lane];
            s_q[dt][lane] = qv;
            s_k[dt][lane] = kv;
            if (lane < TG_COLS) s_v[dt][lane] = v[i * 32 + col0 + lane];
            float qk = simd_sum(dot(qv, kv));
            if (lane == 0) {
                s_qk[dt] = qk;
                s_g[dt] = exp(g[i]);
                s_b[dt] = beta[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0; dt < t_cnt; ++dt) {
            ulong i = base_v + ulong(t0 + dt) * heads;
            float4 key = s_k[dt][lane], query = s_q[dt][lane];
            float gv = s_g[dt], bv = s_b[dt], qkv = s_qk[dt];
            #pragma clang loop unroll(full)
            for (uint c = 0; c < CPS; ++c) {
                uint cc = sg * CPS + c;
                state[c] *= gv;
                float4 prior = simd_sum(state[c] * query);
                float4 prediction = simd_sum(state[c] * key);
                float4 write = (s_v[dt][cc] - prediction) * bv;
                state[c] += outer(write, key);
                if (lane == 0) {
                    ulong index = i * 32 + my_col0 + c;
                    out[index] = prior + qkv * write;
                    if (save) {
                        read[index] = prior;
                        pred[index] = prediction;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint CPS>
kernel void adjoint_m5(
    device const float4 *q [[buffer(0)]], device const float4 *k [[buffer(1)]], device const float4 *v [[buffer(2)]],
    device const float *g [[buffer(3)]], device const float *beta [[buffer(4)]],
    device const float4 *read [[buffer(5)]], device const float4 *pred [[buffer(6)]],
    device const float4 *grad [[buffer(7)]], device float4 *dv [[buffer(8)]], device float2 *coeff [[buffer(9)]],
    constant uint &length [[buffer(10)]], constant uint &heads [[buffer(11)]], constant uint &group [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint TG_COLS = NSG * CPS;
    uint col0 = tgid.x * TG_COLS;
    uint my_col0 = col0 + sg * CPS;
    uint head = tgid.y, batch = tgid.z;
    uint k_heads = heads / group, k_head = head / group;
    ulong base_v = ulong(batch) * length * heads + head;
    ulong base_k = ulong(batch) * length * k_heads + k_head;

    threadgroup float4 s_q[T_BLK][32];
    threadgroup float4 s_k[T_BLK][32];
    threadgroup float4 s_gr[T_BLK][TG_COLS];
    threadgroup float  s_g[T_BLK];
    threadgroup float  s_b[T_BLK];
    threadgroup float  s_qk[T_BLK];

    float4x4 state[CPS];
    float dg[CPS];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < CPS; ++c) { state[c] = float4x4(0); dg[c] = 0; }

    for (uint t0 = 0; t0 < length; t0 += T_BLK) {
        uint t_cnt = min(T_BLK, length - t0);
        if (sg < t_cnt) {
            uint dt = sg;
            uint rev_t = length - 1 - (t0 + dt);
            ulong i = base_v + ulong(rev_t) * heads;
            ulong j = base_k + ulong(rev_t) * k_heads;
            float4 qv = q[j * 32 + lane];
            float4 kv = k[j * 32 + lane];
            s_q[dt][lane] = qv;
            s_k[dt][lane] = kv;
            if (lane < TG_COLS) s_gr[dt][lane] = grad[i * 32 + col0 + lane];
            float qk = simd_sum(dot(qv, kv));
            if (lane == 0) {
                s_qk[dt] = qk;
                s_g[dt] = exp(g[i]);
                s_b[dt] = beta[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0; dt < t_cnt; ++dt) {
            uint rev_t = length - 1 - (t0 + dt);
            ulong i = base_v + ulong(rev_t) * heads;
            float4 key = s_k[dt][lane], query = s_q[dt][lane];
            float gv = s_g[dt], bv = s_b[dt], qkv = s_qk[dt];
            #pragma clang loop unroll(full)
            for (uint c = 0; c < CPS; ++c) {
                uint cc = sg * CPS + c;
                float4 future = simd_sum(state[c] * key);
                float4 gr = s_gr[dt][cc];
                state[c] += outer(gr, query);
                float4 dr = future + qkv * gr;
                float4 dx = dr * bv;
                state[c] = (state[c] - outer(dx, key)) * gv;
                if (lane == 0) {
                    ulong index = i * 32 + my_col0 + c;
                    float4 pr = pred[index];
                    float4 error = v[index] - pr;
                    dg[c] -= dot(future, bv * error);
                    dg[c] += dot(gr, read[index]) - dot(dx, pr);
                    dv[index] = dx;
                    coeff[index] = float2(rev_t == 0 ? 0 : dg[c], dot(dr, error));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint CPS>
kernel void qk_grad_split_m5(
    device const float4 *q [[buffer(0)]], device const float4 *k [[buffer(1)]], device const float4 *v [[buffer(2)]],
    device const float *g [[buffer(3)]], device const float *beta [[buffer(4)]],
    device const float4 *pred [[buffer(5)]], device const float4 *grad [[buffer(6)]], device const float4 *dv [[buffer(7)]],
    device float4 *dq [[buffer(8)]], device float4 *dk_read [[buffer(9)]], device float4 *dk_write [[buffer(10)]],
    constant uint &length [[buffer(11)]], constant uint &heads [[buffer(12)]], constant uint &group [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint TG_COLS = NSG * CPS;
    constexpr uint N_COL_TGS = 32 / TG_COLS;
    uint pass = tgid.x / N_COL_TGS;
    uint col0 = (tgid.x % N_COL_TGS) * TG_COLS;
    uint my_col0 = col0 + sg * CPS;
    uint head = tgid.y, batch = tgid.z;
    uint k_heads = heads / group, k_head = head / group;
    ulong base_v = ulong(batch) * length * heads + head;
    ulong base_k = ulong(batch) * length * k_heads + k_head;

    threadgroup float4 s_err[T_BLK][32];
    threadgroup float4 s_gr[T_BLK][32];
    threadgroup float4 s_dv[T_BLK][32];
    threadgroup float4 s_k[T_BLK][TG_COLS];
    threadgroup float4 s_q[T_BLK][TG_COLS];
    threadgroup float  s_g[T_BLK];
    threadgroup float  s_b[T_BLK];

    float4x4 state[CPS];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < CPS; ++c) state[c] = float4x4(0);

    if (pass == 0) {
        for (uint t0 = 0; t0 < length; t0 += T_BLK) {
            uint t_cnt = min(T_BLK, length - t0);
            if (sg < t_cnt) {
                uint dt = sg;
                ulong i = base_v + ulong(t0 + dt) * heads;
                ulong j = base_k + ulong(t0 + dt) * k_heads;
                ulong index = i * 32 + lane;
                s_err[dt][lane] = v[index] - pred[index];
                s_gr[dt][lane] = grad[index];
                s_dv[dt][lane] = dv[index];
                if (lane < TG_COLS) s_k[dt][lane] = k[j * 32 + col0 + lane];
                if (lane == 0) { s_g[dt] = exp(g[i]); s_b[dt] = beta[i]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint dt = 0; dt < t_cnt; ++dt) {
                ulong i = base_v + ulong(t0 + dt) * heads;
                float4 err_v = s_err[dt][lane], gr_v = s_gr[dt][lane], dv_v = s_dv[dt][lane];
                float gv = s_g[dt], bv = s_b[dt];
                #pragma clang loop unroll(full)
                for (uint c = 0; c < CPS; ++c) {
                    uint cc = sg * CPS + c;
                    state[c] *= gv;
                    float4 d_read = simd_sum(state[c] * dv_v);
                    state[c] += outer(s_k[dt][cc] * bv, err_v);
                    float4 d_query = simd_sum(state[c] * gr_v);
                    if (lane == 0) {
                        dq[i * 32 + my_col0 + c] = d_query;
                        dk_read[i * 32 + my_col0 + c] = d_read;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint t0 = 0; t0 < length; t0 += T_BLK) {
            uint t_cnt = min(T_BLK, length - t0);
            if (sg < t_cnt) {
                uint dt = sg;
                uint rev_t = length - 1 - (t0 + dt);
                ulong i = base_v + ulong(rev_t) * heads;
                ulong j = base_k + ulong(rev_t) * k_heads;
                ulong index = i * 32 + lane;
                s_err[dt][lane] = v[index] - pred[index];
                s_gr[dt][lane] = grad[index];
                s_dv[dt][lane] = dv[index];
                if (lane < TG_COLS) {
                    s_k[dt][lane] = k[j * 32 + col0 + lane];
                    s_q[dt][lane] = q[j * 32 + col0 + lane];
                }
                if (lane == 0) { s_g[dt] = exp(g[i]); s_b[dt] = beta[i]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint dt = 0; dt < t_cnt; ++dt) {
                uint rev_t = length - 1 - (t0 + dt);
                ulong i = base_v + ulong(rev_t) * heads;
                float4 err_v = s_err[dt][lane], gr_v = s_gr[dt][lane], dv_v = s_dv[dt][lane];
                float gv = s_g[dt], bv = s_b[dt];
                #pragma clang loop unroll(full)
                for (uint c = 0; c < CPS; ++c) {
                    uint cc = sg * CPS + c;
                    state[c] += outer(s_q[dt][cc], gr_v);
                    float4 d_write = simd_sum(state[c] * err_v) * bv;
                    state[c] = (state[c] - outer(s_k[dt][cc], dv_v)) * gv;
                    if (lane == 0) dk_write[i * 32 + my_col0 + c] = d_write;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("recurrent_c2")]] kernel decltype(recurrent_m5<2>) recurrent_m5<2>;
template [[host_name("recurrent_c4")]] kernel decltype(recurrent_m5<4>) recurrent_m5<4>;
template [[host_name("adjoint_c2")]] kernel decltype(adjoint_m5<2>) adjoint_m5<2>;
template [[host_name("adjoint_c4")]] kernel decltype(adjoint_m5<4>) adjoint_m5<4>;
template [[host_name("qk_grad_split_c2")]] kernel decltype(qk_grad_split_m5<2>) qk_grad_split_m5<2>;
template [[host_name("qk_grad_split_c4")]] kernel decltype(qk_grad_split_m5<4>) qk_grad_split_m5<4>;
"""


@cache
def _library():
    return torch.mps.compile_shader(_SOURCE)


@cache
def _library_m5():
    return torch.mps.compile_shader(_SOURCE_M5)


def _launch(kernel, q, k, *args, heads):
    batch, length, key_heads, _ = q.shape
    kernel(q, k, *args, length, heads, heads // key_heads, threads=(1024, heads, batch), group_size=(64, 1, 1))


def _launch_m5(name, q, k, *args, heads, passes=1):
    batch, length, key_heads, _ = q.shape
    use_c4 = batch * heads >= 16
    n_col_tgs = 1 if use_c4 else 2
    kernel = getattr(_library_m5(), f"{name}_{'c4' if use_c4 else 'c2'}")
    kernel(
        q,
        k,
        *args,
        length,
        heads,
        heads // key_heads,
        threads=(passes * n_col_tgs * 256, heads, batch),
        group_size=(256, 1, 1),
    )


class _MetalDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta):
        out = torch.empty_like(v)
        save = any(ctx.needs_input_grad)
        read, pred = (torch.empty_like(v), torch.empty_like(v)) if save else (out, out)
        if metal_is_m5():
            _launch_m5("recurrent", q, k, v, g, beta, out, read, pred, int(save), heads=v.shape[2])
        else:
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
        if metal_is_m5():
            _launch_m5("adjoint", q, k, v, g, beta, read, pred, grad, dv, coeff, heads=heads)
            dk_read = torch.empty_like(v)
            _launch_m5("qk_grad_split", q, k, v, g, beta, pred, grad, dv, dq, dk_read, dk, heads=heads, passes=2)
            dk.sub_(dk_read)
        else:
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
