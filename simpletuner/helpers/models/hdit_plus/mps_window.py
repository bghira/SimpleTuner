"""Metal kernels for HDiT+'s 64-channel attention heads."""

from functools import lru_cache

import torch

from simpletuner.helpers.models.hdit_plus.mps_block import aligned_float4, can_fuse_norm, norm_weight, projection_weight


@lru_cache(maxsize=1)
def _rotary_shader():
    return torch.mps.compile_shader("""
        #include <metal_stdlib>
        using namespace metal;

        kernel void rotary(device float *cosine, device float *sine, constant uint &width,
                           uint tid [[thread_position_in_grid]]) {
            // A SIMD group generates the 16 row phases and 16 column phases of one token.
            uint token = tid / 32;
            float position = (tid & 16) ? token % width : token / width;
            float frequency = pow(10000.0f, -float(tid % 16) / 16.0f);
            float phase = position * frequency;
            cosine[tid] = cos(phase);
            sine[tid] = sin(phase);
        }
        """).rotary


def mps_rotary(height, width, device):
    cosine = torch.empty((height * width, 32), device=device, dtype=torch.float32)
    sine = torch.empty_like(cosine)
    _rotary_shader()(cosine, sine, width, threads=cosine.numel(), group_size=128)
    return cosine, sine


_TRAINING_RMS = f"""
    // Match PyTorch's composite MPS mean before BF16 rounding. Strided heads
    // sum eight adjacent squares sequentially, then reduce the eight sums.
    inline float inverse_rms(float4 x, uint col, bool contiguous) {{
        float4 lo = x * x;
        float sum;
        if (contiguous) {{
            lo += simd_shuffle_xor(lo, 8);
            sum = (lo.x + lo.y) + (lo.z + lo.w);
            for (ushort offset = 1; offset < 8; offset *= 2)
                sum += simd_shuffle_xor(sum, offset);
        }} else {{
            float4 hi = simd_shuffle_xor(lo, 1);
            if (col & 1) {{ float4 t = lo; lo = hi; hi = t; }}
            sum = lo.x + lo.y + lo.z + lo.w + hi.x + hi.y + hi.z + hi.w;
            for (ushort offset = 2; offset < 16; offset *= 2)
                sum += simd_shuffle_xor(sum, offset);
        }}
        return 1.0f / precise::sqrt(sum / 64.0f + {torch.finfo(torch.float32).eps}f);
    }}
"""


@lru_cache(maxsize=8)
def _qk_shader(rotary, windowed, training):
    vector = "bfloat4" if windowed else "float4"
    # The inference-only MPS RMSNorm uses double epsilon when eps is unset.
    normalize = "float inv = inverse_rms(x, col, heads == 1 || tokens == 1);" if training else f"""
            float sum = dot(x, x);
            for (ushort offset = 1; offset < 16; offset *= 2)
                sum += simd_shuffle_xor(sum, offset);
            float inv = rsqrt(sum * (1.0f / 64) + {torch.finfo(torch.float64).eps}f);
    """
    phases = rotate = ""
    if rotary:
        phases = "device const float2 *cosine, device const float2 *sine,"
        rotate = """
            float2 c = cosine[token * 16 + col], s = sine[token * 16 + col];
            y = y * c.xxyy + y.yxwz * float4(-s.x, s.x, -s.y, s.y);
        """
    return torch.mps.compile_shader(f"""
        #include <metal_stdlib>
        using namespace metal;

        // Preserve the separate multiply and add roundings of eager RoPE.
        #pragma clang fp contract(off)
        {_TRAINING_RMS if training else ""}
        kernel void prepare(device const float4 *q, device const float4 *k,
                            device const float4 *wq, device const float4 *wk,
                            {phases}
                            device {vector} *qo, device {vector} *ko,
                            constant uint &q_rows, constant uint &q_tokens,
                            constant uint &k_tokens, constant uint &heads,
                            uint tid [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {{
            // Each half SIMD group reduces one 64-channel head, even for unequal Q/K lengths.
            uint row = tid / 16;
            bool key = row >= q_rows;
            if (key) row -= q_rows;
            uint tokens = key ? k_tokens : q_tokens;
            uint col = lane % 16;
            float4 x = (key ? k : q)[row * 16 + col];
            float4 weight = (key ? wk : wq)[col];
            {normalize}
            float4 y = x * inv * weight;
            uint token = row / heads % tokens;
            uint batch = row / heads / tokens;
            {rotate}
            uint dst = ((batch * heads + row % heads) * tokens + token) * 16 + col;
            (key ? ko : qo)[dst] = {vector}(y);
        }}
        """)


def can_fuse_qk(q, k, v, q_norm, k_norm, rotary):
    if v.ndim != 4 or v.shape[-1] != 64 or v.dtype != torch.float32 or v.device != q.device:
        return False
    batch, heads, tokens, _ = v.shape
    if k.shape != (batch, tokens, heads * 64) or q.ndim != 3 or q.shape[0] != batch or q.shape[2] != heads * 64:
        return False
    if not q.numel() or not k.numel():
        return False
    if not can_fuse_norm(q_norm, 64, q.device) or not can_fuse_norm(k_norm, 64, q.device):
        return False
    if torch.is_grad_enabled() and (
        not (q.requires_grad or q_norm.weight.requires_grad)
        or not (k.requires_grad or k_norm.weight.requires_grad)
    ):
        return False
    if rotary is not None and (
        q.shape != k.shape
        or len(rotary) != 2
        or any(x.shape != (tokens, 32) or not aligned_float4(x, q.device) for x in rotary)
        or (torch.is_grad_enabled() and any(x.requires_grad for x in rotary))
    ):
        return False
    return aligned_float4(q) and aligned_float4(k, q.device)


def mps_prepare_qk(q, k, q_weight, k_weight, rotary, *, windowed):
    """Normalize projected [batch, tokens, width] rows directly into attention head layout."""
    if torch.is_grad_enabled():
        return _PrepareQK.apply(q, k, q_weight, k_weight, rotary, windowed)
    return _prepare_qk(q, k, q_weight, k_weight, rotary, windowed, training=False)


def _prepare_qk(q, k, q_weight, k_weight, rotary, windowed, training):
    batch, tokens, width = q.shape
    heads = width // 64
    dtype = torch.bfloat16 if windowed else torch.float32
    qo = q.new_empty((batch, heads, tokens, 64), dtype=dtype)
    ko = k.new_empty((batch, heads, k.shape[1], 64), dtype=dtype)
    _qk_shader(rotary is not None, windowed, training).prepare(
        q,
        k,
        q_weight,
        k_weight,
        *(rotary if rotary is not None else ()),
        qo,
        ko,
        batch * tokens * heads,
        tokens,
        k.shape[1],
        heads,
        threads=(q.numel() + k.numel()) // 4,
        group_size=128,
    )
    return qo, ko


@lru_cache(maxsize=4)
def _qk_backward_shader(rotary, windowed):
    scalar = "bfloat" if windowed else "float"
    phases = rotate = ""
    if rotary:
        phases = "device const packed_float2 *cosine, device const packed_float2 *sine,"
        rotate = """
                float2 c = cosine[token * 16 + col], s = sine[token * 16 + col];
                g = g * c.xxyy + g.yxwz * float4(s.x, -s.x, s.y, -s.y);
        """
    return torch.mps.compile_shader(f"""
        #include <metal_stdlib>
        using namespace metal;

        #pragma clang fp contract(off)
        {_TRAINING_RMS}
        kernel void prepare_backward(device const packed_float4 *q, device const packed_float4 *k,
                                     device const packed_float4 *wq, device const packed_float4 *wk,
                                     {phases}
                                     device const {scalar} *gq, device const {scalar} *gk,
                                     device float4 *dq, device float4 *dk, device float4 *partial,
                                     constant uint &q_groups, constant uint &batch_heads,
                                     constant uint &q_tokens, constant uint &k_tokens,
                                     constant uint &heads, constant uint &transposed,
                                     uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {{
            // Process adjacent tokens of one head. SDPA returns dK with tokens unit-stride.
            bool key = group >= q_groups;
            uint tokens = key ? k_tokens : q_tokens;
            uint row = (key ? group - q_groups : group) * 16 + tid / 16;
            uint col = tid % 16;
            float4 dw = 0;
            if (row < batch_heads * tokens) {{
                uint bh = row / tokens, token = row % tokens;
                uint dst = ((bh / heads * tokens + token) * heads + bh % heads) * 16 + col;
                float4 x = (key ? k : q)[dst];
                float4 g;
                if (key && transposed) {{
                    uint base = (bh * 64 + col * 4) * tokens + token;
                    g = float4(gk[base], gk[base + tokens], gk[base + 2 * tokens], gk[base + 3 * tokens]);
                }} else {{
                    g = float4(((device const packed_{scalar}4 *)(key ? gk : gq))[row * 16 + col]);
                }}
                {rotate}
                float4 weighted = g * float4((key ? wk : wq)[col]);
                float inv = inverse_rms(x, col, heads == 1 || tokens == 1);
                float4 norm = x * inv;
                float dot_grad = dot(norm, weighted);
                for (ushort offset = 1; offset < 16; offset *= 2)
                    dot_grad += simd_shuffle_xor(dot_grad, offset);
                (key ? dk : dq)[dst] = (weighted - norm * (dot_grad / 64.0f)) * inv;
                dw = g * norm;
            }}
            // Reduce 16 rows locally, leaving only one vector per channel per tile.
            threadgroup float4 sums[128];
            dw += simd_shuffle_xor(dw, 16);
            if (tid % 32 < 16) sums[tid / 32 * 16 + col] = dw;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16) {{
                float4 total = 0;
                for (uint i = 0; i < 8; ++i) total += sums[i * 16 + col];
                partial[group * 16 + col] = total;
            }}
        }}

        // One SIMD group per channel, with independent Q and K reduction lengths.
        kernel void weight_gradients(device const float *partial, device float *dwq, device float *dwk,
                                     constant uint &q_groups, constant uint &k_groups,
                                     uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {{
            bool key = tid >= 64 * 32;
            uint col = (tid / 32) % 64;
            uint start = key ? q_groups : 0, count = key ? k_groups : q_groups;
            float sum = 0;
            for (uint i = lane; i < count; i += 32)
                sum += partial[(start + i) * 64 + col];
            sum = simd_sum(sum);
            if (!lane) (key ? dwk : dwq)[col] = sum;
        }}
        """)


def _head_vjp(x, weight, grad, rotary):
    """Keep the derivative graph when higher-order gradients are requested."""
    heads = x.unflatten(-1, (-1, 64)).transpose(1, 2)
    inv = (heads.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps).rsqrt()
    norm = heads * inv
    g = grad.float()
    if rotary:
        cos, sin = rotary
        real, imag = g.unflatten(-1, (-1, 2)).unbind(-1)
        g = torch.stack((real * cos + imag * sin, imag * cos - real * sin), dim=-1).flatten(-2)
    weighted = g * weight
    dx = (weighted - norm * (weighted * norm).mean(-1, keepdim=True)) * inv
    return dx.transpose(1, 2).flatten(2), (g * norm).sum((0, 1, 2))


class _PrepareQK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, wq, wk, rotary, windowed):
        ctx.save_for_backward(q, k, wq, wk, *(rotary if rotary is not None else ()))
        ctx.windowed = windowed
        return _prepare_qk(q, k, wq, wk, rotary, windowed, training=True)

    @staticmethod
    def backward(ctx, gq, gk):
        # Saved-tensor hooks may unpack a strided view of the original values.
        q, k, wq, wk, *rotary = (x.resolve_neg().contiguous() for x in ctx.saved_tensors)
        if torch.is_grad_enabled():
            dq, dwq = _head_vjp(q, wq, gq, rotary)
            dk, dwk = _head_vjp(k, wk, gk, rotary)
            return dq, dk, dwq, dwk, None, None
        batch, tokens, width = q.shape
        heads = width // 64
        q_groups = (batch * heads * tokens + 15) // 16
        k_groups = (batch * heads * k.shape[1] + 15) // 16
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        partial = q.new_empty((q_groups + k_groups, 64))
        gk = gk.resolve_neg()
        transposed = gk.transpose(-1, -2).is_contiguous()
        shader = _qk_backward_shader(bool(rotary), ctx.windowed)
        shader.prepare_backward(
            q, k, wq, wk, *rotary, gq.resolve_neg().contiguous(), gk if transposed else gk.contiguous(),
            dq, dk, partial, q_groups, batch * heads, tokens, k.shape[1], heads, int(transposed),
            threads=(q_groups + k_groups) * 256, group_size=256,
        )
        dwq, dwk = torch.empty_like(wq), torch.empty_like(wk)
        shader.weight_gradients(partial, dwq, dwk, q_groups, k_groups, threads=2 * 64 * 32, group_size=128)
        return dq, dk, dwq, dwk, None, None


@lru_cache(maxsize=16)
def _window_shader(dtype, window, float_io, project_heads):
    scalar = "half" if dtype == torch.float16 else "bfloat"
    storage = "float" if float_io else scalar
    weight = "device const float *weight," if project_heads else ""
    store = """
            // Interleave the heads of eight queries in threadgroup memory.
            // Each SIMD group projects eight output channels across all heads.
            constexpr uint channels = heads * 64;
            threadgroup float tile[8 * channels];
            uint col = (sg % 8) * channels + (sg / 8) * 64;
            ((threadgroup float2 *)tile)[col / 2 + lane] = float2(pair_t(sum / total));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 acc(0);
            for (uint d = 0; d < channels; d += 8) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, tile + d, channels);
                simdgroup_load(b, weight + sg * 8 * channels + d, channels, ulong2(0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_store(acc, (device float *)out + start * channels + sg * 8, channels);
    """ if project_heads else f"out[channel] = {storage}2(pair_t(sum / total));"
    return torch.mps.compile_shader(f"""
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        using pair_t = {scalar}2;

        kernel void attention(device const packed_{scalar}2 *q, device const packed_{scalar}2 *k,
                              device const packed_{storage}2 *v, device {storage}2 *out,
                              {weight} constant int &height, constant int &width,
                              uint tid [[thread_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {{
            // Each SIMD group handles a query, with two adjacent channels per lane.
            constexpr int W = {window};
            constexpr int heads = {project_heads or 1};
            int query = tid / 32;
            int tokens = height * width;
            int start = query / (8 * heads) * 8;
            if (heads > 1) {{
                // Q/K/V are head-major, while the projection consumes token-major rows.
                int batch = start / tokens;
                query = (batch * heads + sg / 8) * tokens + start % tokens + sg % 8;
            }}
            int pos = query % tokens;
            int top = clamp(pos / width - W / 2, 0, height - W);
            int left = clamp(pos % width - W / 2, 0, width - W);
            int base = ((query - pos) + top * width + left) * 32 + lane;
            int channel = query * 32 + lane;
            float2 query_pair = float2(q[channel]);
            float scores[W * W];
            float maximum = -INFINITY;
            for (int i = 0; i < W * W; ++i) {{
                int offset = base + ((i / W) * width + i % W) * 32;
                float score = simd_sum(dot(query_pair, float2(k[offset]))) * 0.125f;
                scores[i] = score;
                maximum = max(maximum, score);
            }}
            float total = 0;
            float2 sum = 0;
            for (int i = 0; i < W * W; ++i) {{
                int offset = base + ((i / W) * width + i % W) * 32;
                float weight = exp(scores[i] - maximum);
                // Round V on load and the result on store, just like the two eager casts.
                sum += weight * float2(pair_t(v[offset]));
                total += weight;
            }}
            {store}
        }}
        """).attention


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@lru_cache(maxsize=5)
def _window_training_shader(window):
    return torch.mps.compile_shader(f"""
        #include <metal_stdlib>
        using namespace metal;
        constant int W = {window};
        constant float scale = 0.3535533905932738f; // sqrt(1 / sqrt(64))
        using pair_t = packed_bfloat2;

        inline int start(int pos, int size) {{
            return clamp(pos - W / 2, 0, size - W);
        }}

        inline int origin(int row, int height, int width) {{
            int pos = row % (height * width);
            return row - pos + start(pos / width, height) * width + start(pos % width, width);
        }}

        // Each lane computes one edge in the same channel order as the FP32 BMM.
        inline float inner(device const pair_t *a, device const pair_t *b, float factor) {{
            float total = 0;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 32; ++i) {{
                float2 x = float2(a[i]) * factor, y = float2(b[i]) * factor;
                total = fma(x.x, y.x, total);
                total = fma(x.y, y.y, total);
            }}
            return total;
        }}

        // Preserve the dense softmax's lane assignment without materializing the mask.
        inline float window_sum(float x, int first, int width, int lane) {{
            float partial = 0;
            for (int r = 0; r < W; ++r) {{
                int c = (lane - first - r * width) & 31;
                float term = simd_shuffle(x, ushort((r * W + c) & 31));
                if (c < W) partial += term;
            }}
            return simd_sum(partial);
        }}

        inline float2 mix_window(device const pair_t *values, int first, int width, int lane,
                                 float weight, float factor) {{
            float2 total = 0;
            for (int i = 0; i < W * W; ++i) {{
                int index = first + i / W * width + i % W;
                total += simd_shuffle(weight, ushort(i)) * (float2(values[index * 32 + lane]) * factor);
            }}
            return total;
        }}

        kernel void window_forward(device const pair_t *q, device const pair_t *k, device const pair_t *v,
                                   device bfloat2 *out, device float *prob,
                                   constant int &height, constant int &width,
                                   uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {{
            int row = tid / 32, first = origin(row, height, width);
            float score = -INFINITY;
            if (int(lane) < W * W) {{
                int key = first + lane / W * width + lane % W;
                score = inner(q + row * 32, k + key * 32, scale);
            }}
            float p = exp(score - simd_max(score));
            p *= 1.0f / window_sum(p, first % (height * width), width, lane);
            if (int(lane) < W * W) prob[row * W * W + lane] = p;
            out[tid] = bfloat2(mix_window(v, first, width, lane, p, 1.0f));
        }}

        kernel void window_dq(device const pair_t *k, device const pair_t *v, device const pair_t *grad,
                              device const float *prob, device bfloat2 *dq, device float *scores,
                              constant int &height, constant int &width,
                              uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {{
            int row = tid / 32, first = origin(row, height, width);
            float p = 0, dp = 0;
            if (int(lane) < W * W) {{
                int key = first + lane / W * width + lane % W;
                p = prob[row * W * W + lane];
                dp = inner(grad + row * 32, v + key * 32, 1.0f);
            }}
            float ds = p * (dp - window_sum(p * dp, first % (height * width), width, lane));
            if (int(lane) < W * W) scores[row * W * W + lane] = ds;
            dq[tid] = bfloat2(mix_window(k, first, width, lane, ds, scale) * scale);
        }}

        // Invert the clamped window so each key has one writer, including at shifted boundaries.
        inline int2 queries(int key, int size) {{
            return int2(key < W ? 0 : key - W + 1 + W / 2, key >= size - W ? size : key + W / 2 + 1);
        }}

        kernel void window_dkv(device const pair_t *q, device const pair_t *grad, device const float *prob,
                               device const float *scores, device bfloat2 *dk, device bfloat2 *dv,
                               constant int &height, constant int &width,
                               uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {{
            int row = tid / 32, pos = row % (height * width);
            int y = pos / width, x = pos % width;
            int2 rows = queries(y, height), cols = queries(x, width);
            float2 key = 0, value = 0;
            for (int r = rows.x; r < rows.y; ++r) {{
                int dy = y - start(r, height);
                for (int c = cols.x; c < cols.y; ++c) {{
                    int src = row - pos + r * width + c;
                    int edge = src * W * W + dy * W + x - start(c, width);
                    key += scores[edge] * (float2(q[src * 32 + lane]) * scale);
                    value += prob[edge] * float2(grad[src * 32 + lane]);
                }}
            }}
            dk[tid] = bfloat2(key * scale);
            dv[tid] = bfloat2(value);
        }}
        """)


def _window_vjp(q, k, v, grad, grid, window):
    """Differentiate local windows with autograd for higher-order derivatives."""
    height, width = grid
    q, k, v = (x.float().requires_grad_() for x in (q, k, v))
    pos = torch.arange(height * width, device=q.device)
    top = (pos // width - window // 2).clamp(0, height - window)
    left = (pos % width - window // 2).clamp(0, width - window)
    offsets = torch.arange(window * window, device=q.device)
    indices = (top * width + left)[:, None] + (offsets // window * width + offsets % window)
    scores = (q.unsqueeze(-2) * k[:, :, indices]).sum(-1) * 0.125
    out = (scores.softmax(-1).unsqueeze(-1) * v[:, :, indices]).sum(-2)
    return torch.autograd.grad(out, (q, k, v), grad.float(), create_graph=True)


class _WindowAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, grid, window):
        out = torch.empty_like(q)
        prob = q.new_empty((*q.shape[:-1], window**2), dtype=torch.float32)
        _window_training_shader(window).window_forward(q, k, v, out, prob, *grid, threads=q.numel() // 2, group_size=128)
        ctx.save_for_backward(q, k, v, prob)
        ctx.grid = tuple(grid)
        ctx.window = window
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, prob = (x.resolve_neg().contiguous() for x in ctx.saved_tensors)
        if torch.is_grad_enabled():
            return *_window_vjp(q, k, v, grad, ctx.grid, ctx.window), None, None
        grad = grad.resolve_neg().contiguous()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        scores = torch.empty_like(prob)
        shader = _window_training_shader(ctx.window)
        threads = q.numel() // 2
        shader.window_dq(k, v, grad, prob, dq, scores, *ctx.grid, threads=threads, group_size=128)
        shader.window_dkv(q, grad, prob, scores, dk, dv, *ctx.grid, threads=threads, group_size=128)
        return dq, dk, dv, None, None


def can_train_window(q, k, v, window):
    return (
        _positive_int(window) and window * window <= 32
        and q.dtype == k.dtype == torch.bfloat16 and v.dtype in (torch.bfloat16, torch.float32)
        and q.device.type == "mps" and q.device == k.device == v.device
        and q.ndim == 4 and q.shape == k.shape == v.shape and q.shape[-1] == 64
    )


def mps_window_attention(q, k, v, *, spatial_shape, window_size):
    """Attend in Q/K precision, rounding V on load and returning the original V dtype."""
    return _attend(q, k, v, spatial_shape, window_size, None)


def project_window(q, k, v, grid, window, projection):
    """Fuse one or two heads and their output projection on complete eight-query tiles."""
    heads = q.shape[1]
    if heads not in (1, 2) or q.shape[2] % 8 or v.dtype != torch.float32:
        return None
    weight = projection_weight(projection, (heads * 64, heads * 64), v.device)
    if weight is None:
        return None
    return _attend(q, k, v, grid, window, weight)


def _attend(q, k, v, spatial_shape, window_size, weight):
    if (
        not isinstance(spatial_shape, (tuple, list))
        or len(spatial_shape) != 2
        or not all(_positive_int(n) for n in spatial_shape)
    ):
        raise ValueError("spatial_shape must contain two positive integers.")
    height, width = spatial_shape
    if not _positive_int(window_size) or window_size > min(height, width):
        raise ValueError("window_size must contain positive integers no larger than spatial_shape.")
    if q.ndim != 4 or not q.numel() or q.shape != k.shape or q.shape != v.shape or q.shape[-2:] != (height * width, 64):
        raise ValueError("Neighborhood attention requires matching [B, heads, height*width, 64] Q/K/V.")
    if q.device.type != "mps" or k.device != q.device or v.device != q.device:
        raise ValueError("Metal attention requires Q/K/V on the same MPS device.")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype not in (q.dtype, torch.float32):
        raise ValueError("Expected FP16/BF16 Q/K and matching or FP32 V.")
    if weight is None and torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        if not can_train_window(q, k, v, window_size):
            raise ValueError("Metal window backward requires BF16 Q/K and at most 32 neighbors.")
        return _WindowAttention.apply(
            q.resolve_neg().contiguous(),
            k.resolve_neg().contiguous(),
            v.resolve_neg().to(q.dtype, memory_format=torch.contiguous_format),
            spatial_shape,
            window_size,
        ).to(v.dtype)
    project_heads = q.shape[1] if weight is not None else 0
    if project_heads:
        result = v.new_empty((q.shape[0], height * width, project_heads * 64))
    else:
        result = torch.empty_like(v, memory_format=torch.contiguous_format)
    _window_shader(q.dtype, int(window_size), v.dtype == torch.float32, project_heads)(
        q.resolve_neg().contiguous(),
        k.resolve_neg().contiguous(),
        v.resolve_neg().contiguous(),
        result,
        *((weight,) if weight is not None else ()),
        *spatial_shape,
        threads=q.numel() // 2,
        group_size=256 * project_heads if project_heads else 128,
    )
    return result


@lru_cache(maxsize=16)
def _projection_shader(rotary, windowed, rows, in_width, ctx_width, masked, paired=False):
    scalar = "bfloat" if windowed else "float"
    mask_arg = "device const bool *mask," if masked else ""
    text_args = """
                            device const float *twk, device const float *twv, device const float4 *tnk,
                            device float4 *tk, device float4 *tv,
    """ if paired else ""
    skip_padding = """
            // All SIMD groups test the same K/V tile. A completely masked
            // tile contributes nothing to softmax and needs no matrix products.
            if (text && !simd_any(mask[batch * kt + start + lane % (rows * 8)])) {
                uint base = ((batch * heads + head) * kt + start) * 16;
                for (uint i = sg * 32 + lane; i < rows * 8 * 16; i += groups * 32)
                    (part == 1 ? tk : tv)[base + i] = float4(0);
                return;
            }
    """ if masked else ""
    phase_args = "device const float2 *cosine, device const float2 *sine," if rotary else ""
    rotation = """
                float2 c = cosine[token * 16 + col], s = sine[token * 16 + col];
                y = y * c.xxyy + y.yxwz * float4(-s.x, s.x, -s.y, s.y);
    """ if rotary else ""
    return torch.mps.compile_shader(f"""
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        #pragma clang fp contract(off)
        kernel void project(device const float *hidden, device const float *context,
                            device const float *wq, device const float *wk, device const float *wv,
                            device const float4 *nq, device const float4 *nk,
                            {phase_args} {mask_arg} {text_args}
                            device {scalar}4 *q, device {scalar}4 *k, device float4 *v,
                            constant uint &qt, constant uint &kt, constant uint &heads,
                            uint3 group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {{
            // Four accumulators per SIMD group keep more head tiles in flight.
            constexpr uint rows = {rows};
            constexpr uint groups = 2 * rows;
            constexpr uint cols = 8 / groups;
            uint batch = group.z, head = group.y;
            uint start = group.x * rows * 8;
            #if {int(paired)}
            // Image Q/K/V and the independent text K/V share a grid.
            bool text = start >= 3 * qt;
            if (text) start -= 2 * qt;
            uint part = uint(start >= qt) + uint(start >= qt + (text ? kt : qt));
            if (text) {{ wk = twk; wv = twv; nk = tnk; v = tv; }}
            #else
            uint part = uint(start >= qt) + uint(start >= qt + kt);
            bool text = part != 0;
            #if {int(masked)}
            device float4 *tk = k, *tv = v;
            #endif
            #endif
            uint tokens = text ? kt : qt;
            if (part) start -= qt + (part - 1) * tokens;
            {skip_padding}
            uint width = text ? {ctx_width} : {in_width};
            device const float *x = (text ? context : hidden) + (batch * tokens + start) * width;
            device const float *weight = (part == 0 ? wq : part == 1 ? wk : wv) + head * 64 * width;
            weight += sg * cols * 8 * width;
            simdgroup_float8x8 acc[rows][cols];
            for (uint r = 0; r < rows; ++r)
                for (uint i = 0; i < cols; ++i) acc[r][i] = simdgroup_float8x8(0);
            #pragma clang loop unroll_count(4)
            for (uint d = 0; d < width; d += 8) {{
                simdgroup_float8x8 a[rows];
                for (uint r = 0; r < rows; ++r)
                    simdgroup_load(a[r], x + r * 8 * width + d, width);
                for (uint i = 0; i < cols; ++i) {{
                    simdgroup_float8x8 b;
                    simdgroup_load(b, weight + i * 8 * width + d, width, ulong2(0), true);
                    for (uint r = 0; r < rows; ++r)
                        simdgroup_multiply_accumulate(acc[r][i], a[r], b, acc[r][i]);
                }}
            }}
            if (part == 2) {{
                device float *dst = (device float *)v + ((batch * heads + head) * tokens + start) * 64;
                for (uint r = 0; r < rows; ++r)
                    for (uint i = 0; i < cols; ++i)
                        simdgroup_store(acc[r][i], dst + r * 8 * 64 + (sg * cols + i) * 8, 64);
                return;
            }}
            threadgroup float tile[rows * 8 * 64];
            for (uint r = 0; r < rows; ++r)
                for (uint i = 0; i < cols; ++i)
                    simdgroup_store(acc[r][i], tile + r * 8 * 64 + (sg * cols + i) * 8, 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint col = lane % 16;
            for (uint row = sg * 2 + lane / 16; row < 8 * rows; row += 2 * groups) {{
                uint token = start + row;
                uint dst = ((batch * heads + head) * tokens + token) * 16 + col;
                float4 y = ((threadgroup float4 *)tile)[row * 16 + col];
                float sum = dot(y, y);
                for (ushort step = 1; step < 16; step *= 2) sum += simd_shuffle_xor(sum, step);
                y = y * rsqrt(sum / 64.0f + {torch.finfo(torch.float64).eps}f) * (part ? nk : nq)[col];
                #if {int(paired)}
                if (text) {{
                    tk[dst] = y;
                    continue;
                }}
                #endif
                {rotation}
                (part ? k : q)[dst] = {scalar}4(y);
            }}
        }}
        """).project


def project_heads(attention, hidden, context, value_context, rotary, windowed):
    """Fuse ordinary FP32 inference projections and Q/K preparation over complete 8-token tiles."""
    if hidden.ndim != 3 or context.ndim != 3 or (value_context is not None and value_context is not context):
        return None
    return _project_heads(attention, hidden, context, rotary, windowed, None)


def project_text_heads(attention, hidden, context, mask):
    """Project cross-attention with the same padding mask consumed by dense_attention."""
    return _project_heads(attention, hidden, context, None, False, mask)


def _head_weights(attention, width, context_width, device):
    wq = projection_weight(attention.to_q, (width, width), device)
    wk = projection_weight(attention.to_k, (width, context_width), device)
    wv = projection_weight(attention.to_v, (width, context_width), device)
    nq = norm_weight(attention.q_norm, 64, device)
    nk = norm_weight(attention.k_norm, 64, device)
    if wq is None or wk is None or wv is None or nq is None or nk is None:
        return None
    return wq, wk, wv, nq, nk


def _project_heads(attention, hidden, context, rotary, windowed, mask, text_attention=None):
    batch, qt, width = hidden.shape
    kt, context_width = context.shape[1:]
    device = hidden.device
    if (
        width not in (64, 128, 256, 512) or not batch or not qt or not kt
        or qt % 8 or kt % 8 or context_width % 8 or context.shape[0] != batch
        or not aligned_float4(hidden) or (context is not hidden and not aligned_float4(context, device))
        or torch.is_grad_enabled() or torch.is_autocast_enabled("mps")
    ):
        return None
    paired = text_attention is not None
    weights = _head_weights(attention, width, width if paired else context_width, device)
    if weights is None:
        return None
    if rotary is not None and (
        (not paired and qt != kt) or len(rotary) != 2 or any(x.shape != (qt, 32) or not aligned_float4(x, hidden.device) for x in rotary)
    ):
        return None
    heads = width // 64
    dtype = torch.bfloat16 if windowed else torch.float32
    extra = ()
    if paired:
        text_weights = _head_weights(text_attention, width, context_width, device)
        if text_weights is None:
            return None
        wq, wk, wv, nq, nk = text_weights
        tk = hidden.new_empty((batch, heads, kt, 64))
        tv = torch.empty_like(tk)
        extra = (wk, wv, nk, tk, tv)
    q = hidden.new_empty((batch, heads, qt, 64), dtype=dtype)
    k = hidden.new_empty((batch, heads, qt if paired else kt, 64), dtype=dtype)
    v = torch.empty_like(k, dtype=torch.float32)
    rows = 2 if qt % 16 == 0 and kt % 16 == 0 else 1
    total = (3 if paired else 1) * qt + 2 * kt
    _projection_shader(rotary is not None, windowed, rows, width, context_width, mask is not None, paired)(
        hidden, context, *weights,
        *(rotary if rotary is not None else ()), *((mask,) if mask is not None else ()), *extra, q, k, v, qt, kt, heads,
        threads=(total // 8 * 64, heads, batch), group_size=(64 * rows, 1, 1),
    )
    if paired:
        return (q, k, v), (wq, nq, tk, tv)
    return q, k, v


@lru_cache(maxsize=4)
def _context_shader(width):
    return torch.mps.compile_shader(f"""
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        kernel void project_context(device const float *siglip, device const float *umt5,
                                    device const float *sw, device const float *uw,
                                    device const bool *sm, device const bool *um, device const float *null_text,
                                    device float *out, device bool *mask, constant uint &ns, constant uint &nu,
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {{
            constexpr uint width = {width};
            uint batch = group.z, token = group.y * 16, col = group.x * 16;
            bool second = token >= ns;
            uint inner = second ? 768 : 1152;
            uint src = batch * (second ? nu : ns) + token - (second ? ns : 0);
            uint dst = batch * (ns + nu) + token;
            device const float *x = (second ? umt5 : siglip) + src * inner;
            device const float *w = (second ? uw : sw) + col * inner;
            device const bool *valid = (second ? um : sm) + src;
            bool empty = false;
            if (token == 0) {{
                bool any = false;
                for (uint i = lane; i < ns; i += 32) any |= sm[batch * ns + i];
                for (uint i = lane; i < nu; i += 32) any |= um[batch * nu + i];
                empty = !simd_any(any);
            }}
            if (col == 0 && lane < 16) mask[dst + lane] = valid[lane] || (empty && lane == 0);
            simdgroup_float8x8 acc[2][2];
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0);
            #pragma clang loop unroll_count(4)
            for (uint d = 0; d < inner; d += 8) {{
                simdgroup_float8x8 a[2];
                for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], x + i * 8 * inner + d, inner);
                for (uint j = 0; j < 2; ++j) {{
                    simdgroup_float8x8 b;
                    simdgroup_load(b, w + j * 8 * inner + d, inner, ulong2(0), true);
                    for (uint i = 0; i < 2; ++i)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
                }}
            }}
            threadgroup float tile[16 * 16];
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j)
                    simdgroup_store(acc[i][j], tile + i * 8 * 16 + j * 8, 16);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lane; i < 16 * 16 / 4; i += 32) {{
                uint r = i / 4, c = col / 4 + i % 4;
                float4 v = valid[r] ? ((threadgroup float4 *)tile)[i] : float4(0);
                if (empty && r == 0) v = ((device const float4 *)null_text)[c];
                ((device float4 *)out)[(dst + r) * width / 4 + c] = v;
            }}
        }}
        """).project_context


def project_context(model, hidden, siglip, sm, umt5, um):
    """Project both text streams into the packed context and handle null rows on-chip."""
    if siglip is None or umt5 is None or sm is None or um is None or siglip.ndim != 3 or umt5.ndim != 3:
        return None
    b, w = hidden.shape[0], model.width
    ns, nu = siglip.shape[1], umt5.shape[1]
    device = hidden.device
    if (
        w not in (64, 128, 256, 512) or not b or not ns or not nu or ns % 16 or nu % 16
        or siglip.shape != (b, ns, 1152) or umt5.shape != (b, nu, 768)
        or not aligned_float4(siglip, device) or not aligned_float4(umt5, device)
        or model.null_text.shape != (w,) or not aligned_float4(model.null_text, device)
        or sm.shape != (b, ns) or um.shape != (b, nu)
        or any(m.dtype != torch.bool or m.device != device or not m.is_contiguous() for m in (sm, um))
    ):
        return None
    sw = projection_weight(model.siglip_proj, (w, 1152), device)
    uw = projection_weight(model.umt5_proj, (w, 768), device)
    if sw is None or uw is None:
        return None
    out = hidden.new_empty((b, ns + nu, w))
    mask = sm.new_empty((b, 1, 1, ns + nu))
    _context_shader(w)(
        siglip, umt5, sw, uw, sm, um, model.null_text, out, mask, ns, nu,
        threads=(w // 16 * 32, (ns + nu) // 16, b), group_size=(32, 1, 1),
    )
    return out, mask
