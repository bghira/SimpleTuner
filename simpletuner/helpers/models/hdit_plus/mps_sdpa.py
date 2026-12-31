"""FP32 Metal attention for the dense HDiT+ stages."""

from functools import lru_cache

import torch

from simpletuner.helpers.models.hdit_plus.mps_block import PRODUCT_SHADER, RMS_EPS, aligned_float4


@lru_cache(maxsize=16)
def _shader(masked, fused_parts, query_width=0, time_width=0):
    mask_arg = "device const bool *mask," if masked else ""
    mask_pass = "mask," if masked else ""
    validity = "mask[batch * keys + key + lane]" if masked else "true"
    query_args = (
        """
                                    device const float *weight, device const float4 *norm,
                                    device const float4 *hidden, device const float4 *scale, device float4 *residual,
                                    device const float4 *time, device const float4 *mlp, device float *modulation,
    """
        if query_width
        else ""
    )
    lib = torch.mps.compile_shader(
        f"""
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        template <typename Query, typename Values, typename Stats>
        inline void attend(Query query_ptr, device const float *k, device const float *v,
                           {mask_arg} Values partial, Stats stats, threadgroup float *tile,
                           uint keys, uint heads, uint bh, uint start, uint lane) {{
            uint batch = bh / heads;
            bool valid[2], active[2];
            for (uint i = 0; i < 2; ++i) {{
                uint key = start + i * 32;
                valid[i] = key < keys && {validity};
                active[i] = simd_any(valid[i]);
            }}
            if (!active[0] && !active[1]) {{
                if (lane < 8) stats[lane] = float2(-INFINITY, 0);
                return;
            }}
            simdgroup_float8x8 query_tiles[8], values[8];
            for (uint d = 0; d < 8; ++d) {{
                simdgroup_load(query_tiles[d], query_ptr + 8 * d, 64);
                values[d] = simdgroup_float8x8(0);
            }}
            // Hold every logit of a key partition on chip for a single softmax.
            for (uint i = 0; i < 2; ++i) {{
                if (!active[i]) continue;
                uint key = start + i * 32;
                device const float *key_ptr = k + (bh * keys + key) * 64;
                for (uint c = 0; c < 4; ++c) {{
                    simdgroup_float8x8 score(0);
                    for (uint d = 0; d < 8; ++d) {{
                        simdgroup_float8x8 kt;
                        simdgroup_load(kt, key_ptr + c * 8 * 64 + d * 8, 64, ulong2(0), true);
                        simdgroup_multiply_accumulate(score, query_tiles[d], kt, score);
                    }}
                    simdgroup_store(score, tile + 32 * i + 8 * c, 64);
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < 8; ++r) {{
                float s[2];
                float top = -INFINITY;
                for (uint i = 0; i < 2; ++i) {{
                    s[i] = valid[i] ? tile[r * 64 + 32 * i + lane] * 0.125f : -INFINITY;
                    top = max(top, s[i]);
                }}
                top = simd_max(top);
                float total = 0;
                for (uint i = 0; i < 2; ++i) {{
                    float p = valid[i] ? exp(s[i] - top) : 0;
                    tile[r * 64 + 32 * i + lane] = p;
                    total += p;
                }}
                total = simd_sum(total);
                if (lane == r) stats[r] = float2(top, total);
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 2; ++i) {{
                if (!active[i]) continue;
                device const float *vp = v + (bh * keys + start + 32 * i) * 64;
                for (uint c = 0; c < 4; ++c) {{
                    simdgroup_float8x8 p;
                    simdgroup_load(p, tile + 32 * i + c * 8, 64);
                    for (uint d = 0; d < 8; ++d) {{
                        simdgroup_float8x8 val;
                        simdgroup_load(val, vp + c * 8 * 64 + d * 8, 64);
                        simdgroup_multiply_accumulate(values[d], p, val, values[d]);
                    }}
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint d = 0; d < 8; ++d) simdgroup_store(values[d], partial + d * 8, 64);
        }}

        template <typename Values, typename Stats>
        inline float2 reduce_parts(Values partial, Stats stats, uint parts, uint stride, uint lane) {{
            float maximum = -INFINITY;
            for (uint i = 0; i < parts; ++i) maximum = max(maximum, stats[i * stride].x);
            float2 sum = 0; float total = 0;
            for (uint i = 0; i < parts; ++i) {{
                uint pos = i * stride;
                float2 s = stats[pos];
                if (s.y == 0) continue;
                float weight = exp(s.x - maximum);
                total += weight * s.y;
                sum += weight * partial[pos * 32 + lane];
            }}
            return total ? sum / total : float2(0);
        }}

        #if {fused_parts}
        kernel void fused_attention(device const float *q, device const float *k, device const float *v,
                                    {mask_arg} {query_args} device float2 *out,
                                    constant uint &queries, constant uint &keys, constant uint &heads,
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {{
            constexpr uint parts = {fused_parts};
            uint bh = group.z, query = group.x * 8;
            // Reuse the logit tiles for the partial results, one per SIMD group.
            threadgroup float tiles[parts * 8 * 64];
            threadgroup float2 stats[parts * 8];
            threadgroup float *tile = tiles + sg * 8 * 64;
            #if {query_width}
            // Eight SIMD groups project one head. The other key partitions
            // consume the same normalized queries without a device round trip.
            constexpr uint width = {query_width};
            threadgroup float query_ptr[8 * 64];
            // Reuse the logit storage for an eight-row residual tile. Each
            // head consumes the tile, only head zero publishes the residual.
            if (sg < 8) {{
                #pragma clang fp contract(off)
                constexpr uint items = width / 128;
                uint row = (bh / heads) * queries + query + sg;
                float4 x[items];
                float s[items];
                for (uint i = 0; i < items; ++i) {{
                    uint c = i * 32 + lane;
                    uint idx = row * (width / 4) + c;
                    x[i] = hidden[idx] + ((device const float4 *)q)[idx];
                    if (bh % heads == 0) residual[idx] = x[i];
                    s[i] = simd_sum(dot(x[i], x[i]));
                }}
                for (uint step = 1; step < items; step *= 2)
                    for (uint i = 0; i < items; i += 2 * step) s[i] += s[i + step];
                float inv = rsqrt(s[0] / float(width) + {RMS_EPS}f);
                for (uint i = 0; i < items; ++i) {{
                    uint c = i * 32 + lane;
                    ((threadgroup float4 *)tiles)[sg * (width / 4) + c] = x[i] * inv * scale[c];
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 8) {{
                uint col = (bh % heads) * 64 + sg * 8;
                simdgroup_float8x8 acc(0);
                #pragma clang loop unroll_count(4)
                for (uint d = 0; d < width; d += 8) {{
                    simdgroup_float8x8 x, w;
                    simdgroup_load(x, tiles + d, width);
                    simdgroup_load(w, weight + col * width + d, width, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc, x, w, acc);
                }}
                simdgroup_store(acc, query_ptr + sg * 8, 64);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 4) {{
                #pragma clang fp contract(off)
                uint idx = sg * 32 + lane;
                float4 x = ((threadgroup float4 *)query_ptr)[idx];
                float sum = dot(x, x);
                for (ushort step = 1; step < 16; step *= 2) sum += simd_shuffle_xor(sum, step);
                float inv = rsqrt(sum / 64.0f + {RMS_EPS}f);
                ((threadgroup float4 *)query_ptr)[idx] = x * inv * norm[lane % 16];
            }} else {{
                // Use the remaining SIMD groups for the independent MLP modulation.
                // Match the MPS vector-matrix reduction order, four FMAs per lane.
                constexpr uint stride = {time_width // 4};
                uint channel = group.x * (parts - 4) + sg - 4;
                for (; channel < 64; channel += (queries / 8) * (parts - 4)) {{
                    uint row = bh * 64 + channel;
                    float sum = 0;
                    for (uint i = lane; i < stride; i += 32) {{
                        float4 x = time[i], w = mlp[row * stride + i];
                        for (uint j = 0; j < 4; ++j) sum = fma(x[j], w[j], sum);
                    }}
                    sum = simd_sum(sum);
                    if (lane == 0) modulation[row] = sum;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #else
            device const float *query_ptr = q + (bh * queries + query) * 64;
            #endif
            attend(query_ptr, k, v, {mask_pass} tile, stats + sg * 8, tile,
                   keys, heads, bh, sg * 64, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = sg; r < 8; r += parts) {{
                uint dst = ((bh / heads) * queries + query + r) * heads + bh % heads;
                out[dst * 32 + lane] = reduce_parts((threadgroup float2 *)tiles + r * 32,
                                                   stats + r, parts, 8, lane);
            }}
        }}
        #else
        kernel void partial(device const float *q, device const float *k, device const float *v,
                            {mask_arg} device float *partial, device float2 *stats,
                            constant uint &queries, constant uint &keys, constant uint &heads,
                            uint3 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {{
            uint query = group.x * 8;
            uint row = (group.z * ((keys + 63) / 64) + group.y) * queries + query;
            threadgroup float tile[8 * 64];
            attend(q + (group.z * queries + query) * 64, k, v, {mask_pass} partial + row * 64, stats + row, tile,
                   keys, heads, group.z, group.y * 64, lane);
        }}

        kernel void combine(device const float2 *partial, device const float2 *stats, device float2 *out,
                            constant uint &queries, constant uint &parts, constant uint &heads,
                            uint tid [[thread_position_in_grid]]) {{
            uint lane = tid % 32, row = tid / 32;
            uint bh = row / queries, query = row % queries;
            uint base = bh * parts * queries + query;
            uint dst = ((bh / heads) * queries + query) * heads + bh % heads;
            out[dst * 32 + lane] = reduce_parts(partial + base * 32, stats + base, parts, queries, lane);
        }}
        #endif
        """
    )
    if fused_parts:
        return lib.fused_attention
    return lib.partial, lib.combine


def query_attention(hidden, update, scale, weight, norm, k, v, mask, time, mlp):
    """Project and normalize queries inside the split-key text attention tile."""
    batch, queries, width = hidden.shape
    heads, keys = k.shape[1:3]
    parts = (keys + 63) // 64
    residual = torch.empty_like(hidden)
    output = torch.empty_like(hidden)
    modulation = hidden.new_empty((batch, width))
    _shader(True, parts, width, time.shape[1])(
        update,
        k,
        v,
        mask,
        weight,
        norm,
        hidden,
        scale,
        residual,
        time,
        mlp,
        modulation,
        output,
        queries,
        keys,
        heads,
        threads=(queries // 8 * 32 * parts, 1, batch * heads),
        group_size=(32 * parts, 1, 1),
    )
    return residual, output, modulation


def dense_attention(q, k, v, mask):
    batch, heads, queries, _ = q.shape
    keys = k.shape[2]
    parts = (keys + 63) // 64
    # Twelve SIMD groups share 24 KiB of logits and 768 bytes of statistics.
    if parts > 12:
        return split_attention(q, k, v, mask)
    output = q.new_empty((batch, queries, heads, 64))
    _shader(mask is not None, parts)(
        q,
        k,
        v,
        *((mask,) if mask is not None else ()),
        output,
        queries,
        keys,
        heads,
        threads=(queries // 8 * 32 * parts, 1, batch * heads),
        group_size=(32 * parts, 1, 1),
    )
    return output.transpose(1, 2)


def split_attention(q, k, v, mask):
    """Reduce partitions in a second dispatch for long contexts and depth mixing."""
    batch, heads, queries, _ = q.shape
    keys = k.shape[2]
    parts = (keys + 63) // 64
    partial = q.new_empty((batch, heads, parts, queries, 64))
    stats = q.new_empty((batch, heads, parts, queries, 2))
    partial_fn, combine_fn = _shader(mask is not None, 0)
    partial_fn(
        q,
        k,
        v,
        *((mask,) if mask is not None else ()),
        partial,
        stats,
        queries,
        keys,
        heads,
        threads=(queries // 8 * 32, parts, batch * heads),
        group_size=(32, 1, 1),
    )
    output = q.new_empty((batch, queries, heads, 64))
    combine_fn(partial, stats, output, queries, parts, heads, threads=q.numel() // 2, group_size=128)
    return output.transpose(1, 2)


# Eight rows of FP32 logits fit in 32 KiB at the largest tile size.
_TRAINING_KEYS = (32, 64, 128, 256, 512, 768, 1024)


@lru_cache(maxsize=2 * len(_TRAINING_KEYS))
def _training_shader(keys, wide=False):
    return torch.mps.compile_shader(f"""
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        constant float scale = 0.3535533905932738f;  // MPS scales Q and K separately by sqrt(1 / sqrt(64)).
        constant uint keys = {keys}, cols = {8 if wide else 4};
        using Tile = simdgroup_float8x8;

        inline void rescale(thread Tile &t) {{
            for (uint i = 0; i < 2; ++i) t.thread_elements()[i] *= scale;
        }}

        // Eight queries share key tiles. Each SIMD group computes a stripe
        // of logits, then normalizes one row without a device-memory round trip.
        kernel void dense_scores(device const float *q, device const float *k, device const bool *mask,
                                 device float *prob, constant uint &queries, constant uint &length,
                                 constant uint &heads, constant uint &masked,
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {{
            constexpr uint groups = {min(8, keys // 8)}, stripe = keys / groups;
            uint bh = group.z, top = group.x * 8, row = min(top, queries - 8);
            q += (bh * queries + row) * 64;
            k += bh * length * 64;
            threadgroup float logits[8 * keys];
            Tile query[8];
            for (uint d = 0; d < 8; ++d) {{
                simdgroup_load(query[d], q + d * 8, 64);
                rescale(query[d]);
            }}
            #pragma clang loop unroll_count(4)
            for (uint c = 0; c < stripe; c += 8) {{
                uint col = sg * stripe + c;
                Tile score(0);
                for (uint d = 0; d < 8; ++d) {{
                    Tile key;
                    simdgroup_load(key, k + col * 64 + d * 8, 64, ulong2(0), true);
                    rescale(key);
                    simdgroup_multiply_accumulate(score, query[d], key, score);
                }}
                simdgroup_store(score, logits + col, keys);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = sg; r < 8; r += groups) {{
                if (row + r < top) continue;
                float val[keys / 32], top_score = -INFINITY;
                for (uint i = 0; i < keys / 32; ++i) {{
                    uint j = i * 32 + lane;
                    val[i] = !masked || mask[bh / heads * length + j] ? logits[r * keys + j] : -INFINITY;
                    top_score = max(top_score, val[i]);
                }}
                // Keep one extra unmasked key per lane in registers for rectangular images.
                float tail = -INFINITY;
                if (keys + lane < length) {{
                    tail = 0;
                    #pragma clang loop unroll_count(8)
                    for (uint d = 0; d < 64; ++d)
                        tail = fma(q[r * 64 + d] * scale, k[(keys + lane) * 64 + d] * scale, tail);
                    top_score = max(top_score, tail);
                }}
                top_score = simd_max(top_score);
                float sum = 0;
                for (uint i = 0; i < keys / 32; ++i) {{
                    val[i] = top_score == -INFINITY ? 0 : exp(val[i] - top_score);
                    sum += val[i];
                }}
                if (keys + lane < length) {{
                    tail = exp(tail - top_score);
                    sum += tail;
                }}
                sum = simd_sum(sum);
                float inv = sum == 0 ? 0 : 1.0f / sum;
                device float *p = prob + ((bh * queries + row + r) * length);
                for (uint i = 0; i < keys / 32; ++i) p[i * 32 + lane] = val[i] * inv;
                if (keys + lane < length) p[keys + lane] = tail * inv;
            }}
        }}

        {PRODUCT_SHADER}

        kernel void output_forward(device const float *p, device const float *v, device float *y,
                                   device const bool *mask, constant uint &masked, constant uint &queries,
                                   constant uint &n, constant uint &heads, uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {{
            threadgroup float scratch[8 * cols * 8];
            product<false, false, 64, false, cols>(p, v, y, scratch, queries, n, heads, group.z, group.y * 16, group.x * 32, lane,
                                                  0, 0, masked ? mask + group.z / heads * n : nullptr);
        }}

        kernel void input_gradients(device const float *ds, device const float *p, device const float *grad,
                                    device const float *q, device const float *k,
                                    device float *dq, device float *dk, device float *dv,
                                    constant uint &queries, constant uint &n, constant uint &heads,
                                    constant uint &parts, device const bool *mask, constant uint &masked,
                                    uint3 grid [[threadgroups_per_grid]],
                                    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {{
            threadgroup float scratch[8 * cols * 8];
            // Launch the longer transposed reductions first, across heads.
            // Fine-grid text attention has few K/V tiles per head. Split
            // their query reduction on a complete matrix fragment.
            uint k_tiles = (n + 15) / 16;
            bool split = parts > 1;
            uint tile = split ? group.x : group.z;
            uint col = (split ? group.z : group.x) * 32, bh = group.y;
            if (tile >= 2 * k_tiles * parts) {{
                uint top = (tile - 2 * k_tiles * parts) * 16;
                product<false, true, 64, false, cols>(ds, k, dq, scratch, queries, n, heads, bh, top, col, lane);
                return;
            }}
            uint chunk = queries / (8 * parts) * 8;
            uint part = tile / (2 * k_tiles);
            uint start = part * chunk, end = part + 1 == parts ? queries : start + chunk;
            uint offset = part * 2 * grid.y * n * 64;
            uint top = (tile % k_tiles) * 16;
            // Fully masked key tiles have zero probability and zero dS.
            // Still write both zero gradients, including every split.
            if (masked && !simd_any(mask[bh / heads * n + top + lane % 16])) end = start;
            if (tile % (2 * k_tiles) < k_tiles)
                product<true, true, 64, false, cols>(ds, q, dk + offset, scratch, queries, n, heads, bh, top, col, lane, start, end);
            else
                product<true, false, 64, false, cols>(p, grad, dv + offset, scratch, queries, n, heads, bh, top, col, lane, start, end);
        }}
        """)


@lru_cache(maxsize=4)
def _score_backward_shader(rows, cols, partial):
    return torch.mps.compile_shader(f"""
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        using Tile = simdgroup_float8x8;
        constant uint R = {rows // 8}, C = {cols // 8};

        // sum_j P_ij dP_ij = dot(Y_i, dY_i). Replicate across one tile row
        // so a matrix load broadcasts the result without assuming a lane layout.
        kernel void row_dot(device const packed_float2 *grad, device const packed_float2 *out,
                            device float *delta, constant uint &queries, constant uint &heads,
                            uint tid [[thread_position_in_grid]]) {{
            float d = simd_sum(dot(float2(grad[tid]), float2(out[tid])));
            uint row = tid / 32, bh = row / (queries * heads) * heads + row % heads;
            uint dst = bh * queries + row / heads % queries;
            if (tid % 32 < 8) delta[dst * 8 + tid % 32] = d;
        }}

        // Two SIMD groups stream alternating key blocks into a shared
        // eight-row dQ. Only dK needs the score derivatives in device memory.
        kernel void score_query_backward(device const float *grad, device const float *value,
                                         device const float *prob, device const float *out,
                                         device float *ds, device const float *key, device float *dq,
                                         constant uint &queries, constant uint &keys, constant uint &heads,
                                         device const bool *mask, constant uint &masked,
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {{
            uint bh = group.y, top = group.x * 8, row = min(top, queries - 8);
            uint stride = heads * 64, head = bh % heads, batch = bh / heads;
            grad += (batch * queries + row) * stride + head * 64;
            value += batch * keys * stride + head * 64;
            key += bh * keys * 64;
            prob += (bh * queries + row) * keys;
            ds += (bh * queries + row) * keys;
            dq += (bh * queries + row) * 64;
            out += (batch * queries + row) * stride + head * 64;
            threadgroup float partial[2 * 8 * 64];
            threadgroup float *tile = partial + sg * 512;
            Tile g[8], bias, acc[8];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {{
                simdgroup_load(g[i], grad + i * 8, stride);
                acc[i] = Tile(0);
                uint idx = i * stride + lane * 2;
                float d = simd_sum(dot(float2(grad[idx], grad[idx + 1]), float2(out[idx], out[idx + 1])));
                if (lane < 8) tile[i * 8 + lane] = d;
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(bias, tile, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // Split adjacent 8-key fragments between the two groups. The
            // transposed pass skips the same fully masked key tiles.
            #pragma clang loop unroll_count(2)
            for (uint left = sg * 8; left < keys; left += 16) {{
                if (masked && !simd_any(mask[batch * keys + left + lane % 8])) {{
                    for (uint t = lane; t < 64; t += 32)
                        if (row + t / 8 >= top) ds[t / 8 * keys + left + t % 8] = 0;
                    continue;
                }}
                uint col = min(left, keys - 8);
                Tile score(0), p;
                simdgroup_load(p, prob + col, keys);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 8; ++i) {{
                    Tile v;
                    simdgroup_load(v, value + col * stride + i * 8, stride, ulong2(0), true);
                    simdgroup_multiply_accumulate(score, g[i], v, score);
                }}
                for (uint t = 0; t < 2; ++t)
                    score.thread_elements()[t] = 0.125f * p.thread_elements()[t] *
                        (score.thread_elements()[t] - bias.thread_elements()[t]);
                if (row == top && col == left) {{
                    simdgroup_store(score, ds + col, keys);
                }} else {{
                    simdgroup_store(score, tile, 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint t = lane; t < 64; t += 32) {{
                        if (col + t % 8 < left) tile[t] = 0;
                        else if (row + t / 8 >= top) ds[t / 8 * keys + col + t % 8] = tile[t];
                    }}
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(score, tile, 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }}
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 8; ++i) {{
                    Tile k;
                    simdgroup_load(k, key + col * 64 + i * 8, 64);
                    simdgroup_multiply_accumulate(acc[i], score, k, acc[i]);
                }}
            }}
            for (uint i = 0; i < 8; ++i) simdgroup_store(acc[i], tile + i * 8, 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = top - row; r < 8; ++r) {{
                uint t = r * 64 + sg * 32 + lane;
                dq[t] = partial[t] + partial[512 + t];
            }}
        }}

        // Keep dY V^T in registers until the softmax VJP. Each SIMD group
        // reuses its gradient and value fragments over a complete R x C tile.
        kernel void score_backward(device const float *grad, device const float *value,
                                   device const float *prob, device const float *delta,
                                   device float *ds, constant uint &queries, constant uint &keys,
                                   constant uint &heads, uint3 tid [[thread_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {{
            uint top = tid.y * R * 8, left = tid.x / 32 * C * 8, bh = tid.z;
            // Slide the final tile back for full, in-bounds matrix loads. Only
            // the non-overlapping suffix is written by the boundary SIMD group.
            uint row = top, col = left;
            #if {int(partial)}
            row = min(top, queries - R * 8);
            col = min(left, keys - C * 8);
            threadgroup float edge[4 * 64];
            #endif
            uint batch = bh / heads, head = bh % heads, stride = heads * 64;
            grad += (batch * queries + row) * stride + head * 64;
            value += (batch * keys + col) * stride + head * 64;
            delta += (bh * queries + row) * 8;
            uint offset = (bh * queries + row) * keys + col;
            Tile acc[R][C];
            for (uint i = 0; i < R; ++i)
                for (uint j = 0; j < C; ++j) acc[i][j] = Tile(0);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 64; d += 8) {{
                Tile a[R], b[C];
                for (uint i = 0; i < R; ++i)
                    simdgroup_load(a[i], grad + i * 8 * stride + d, stride);
                for (uint j = 0; j < C; ++j)
                    simdgroup_load(b[j], value + j * 8 * stride + d, stride, ulong2(0), true);
                for (uint i = 0; i < R; ++i)
                    for (uint j = 0; j < C; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }}
            for (uint i = 0; i < R; ++i) {{
                Tile bias;
                simdgroup_load(bias, delta + i * 64, 8);
                for (uint j = 0; j < C; ++j) {{
                    uint idx = offset + i * 8 * keys + j * 8;
                    Tile p;
                    simdgroup_load(p, prob + idx, keys);
                    // Fold the derivative of QK^T / sqrt(64) into both input products.
                    for (uint n = 0; n < 2; ++n)
                        acc[i][j].thread_elements()[n] = 0.125f * p.thread_elements()[n] *
                            (acc[i][j].thread_elements()[n] - bias.thread_elements()[n]);
                    #if {int(partial)}
                    if (row != top || col != left) {{
                        threadgroup float *tile = edge + sg * 64;
                        simdgroup_store(acc[i][j], tile, 8);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint t = lane; t < 64; t += 32) {{
                            if (row + i * 8 + t / 8 >= top && col + j * 8 + t % 8 >= left)
                                ds[idx + (t / 8) * keys + t % 8] = tile[t];
                        }}
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        continue;
                    }}
                    #endif
                    simdgroup_store(acc[i][j], ds + idx, keys);
                }}
            }}
        }}
        """)


def _score_backward(prob, out, grad, v, k, dq, mask):
    batch, heads, queries, keys = prob.shape
    # Retain exact tiles on aligned image grids and use wide tiles for partial edges.
    if keys % 32 and keys % 24 == 0 and queries % 24 == 0:
        rows, cols = 24, 24
    elif keys % 32 == 16:
        rows, cols = 16, 16
    else:
        rows, cols = 16, 32
    partial = bool(queries % rows or keys % cols)
    shader = _score_backward_shader(rows, cols, partial)
    ds = torch.empty_like(prob)
    if dq is not None:
        shader.score_query_backward(
            grad, v, prob, out, ds, k, dq, queries, keys, heads,
            mask if mask is not None else k, int(mask is not None),
            threads=((queries + 7) // 8 * 64, batch * heads), group_size=(64, 1),
        )
        return ds
    delta = prob.new_empty((batch, heads, queries, 8))
    shader.row_dot(grad, out, delta, queries, heads, threads=batch * heads * queries * 32, group_size=128)
    # Group adjacent key tiles to reuse dY, keeping wide 32-column grids independent.
    threads = (keys + cols - 1) // cols * 32
    group = 32 if cols == 32 and keys > 1024 and not partial else min(128, threads)
    shader.score_backward(
        grad, v, prob, delta, ds, queries, keys, heads,
        threads=(threads, (queries + rows - 1) // rows, batch * heads), group_size=(group, 1, 1),
    )
    return ds


def train_dense_attention(q, k, v, mask):
    """Return FP32 training attention, or None for layouts that need PyTorch SDPA."""
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or not q.numel():
        return None
    batch, heads, queries, channels = q.shape
    keys = k.shape[2]
    if (
        torch.nn.functional.scaled_dot_product_attention is torch._C._nn.scaled_dot_product_attention
        and channels == 64
        and (
            (keys in _TRAINING_KEYS and (queries % 16 == 0 or queries >= 256))
            or (mask is None and queries == keys >= 256)
        )
        and k.shape == (batch, heads, keys, channels)
        and max(q.numel(), k.numel(), batch * heads * queries * keys) < 2**32
        and aligned_float4(q) and aligned_float4(k, q.device) and aligned_float4(v.transpose(1, 2), q.device)
        and (q.requires_grad or k.requires_grad or v.requires_grad)
        and (mask is None or (
            mask.shape == (batch, 1, 1, keys) and mask.dtype == torch.bool
            and mask.device == q.device and mask.is_contiguous()
        ))
    ):
        return _DenseAttention.apply(q, k, v, mask)
    return None


class _DenseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask):
        batch, heads, queries, channels = q.shape
        keys = k.shape[2]
        # Only unmasked image attention can have a partial final key stripe.
        ctx.key_tile = next((n for n in reversed(_TRAINING_KEYS) if n <= keys <= n + 32), None)
        if ctx.key_tile is not None:
            # Use a whole head per SIMD group when there are enough independent
            # query and key tiles to occupy the GPU without splitting channels.
            ctx.wide = batch * heads >= 8 and queries >= 768 and keys >= 768
            shader = _training_shader(ctx.key_tile, wide=True) if ctx.wide else _training_shader(ctx.key_tile)
            ctx.shader = shader
            prob = q.new_empty((batch, heads, queries, keys))
            threads = min(8, ctx.key_tile // 8) * 32
            shader.dense_scores(
                q, k, mask if mask is not None else q, prob, queries, keys, heads, int(mask is not None),
                threads=((queries + 7) // 8 * threads, 1, batch * heads), group_size=(threads, 1, 1),
            )
            out = q.new_empty((batch, queries, heads, channels))
            shader.output_forward(
                prob, v.transpose(1, 2), out, mask if mask is not None else q, int(mask is not None), queries, keys, heads,
                threads=(32 if ctx.wide else 64, (queries + 15) // 16, batch * heads), group_size=(32, 1, 1),
            )
        else:
            scale = 0.125**0.5
            prob = ((q * scale) @ (k * scale).mT).softmax(-1)
            out = (prob @ v).transpose(1, 2).contiguous()
        ctx.save_for_backward(q, k, v, prob, mask, out)
        return out.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        q, k, v, prob, mask, out = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Rebuild the differentiable softmax for higher derivatives, including fully masked rows.
            inputs = tuple(x.view_as(x).requires_grad_() for x in (q, k, v))
            out = torch.nn.functional.scaled_dot_product_attention(*inputs, attn_mask=mask, scale=0.125)
            return *torch.autograd.grad(out, inputs, grad, create_graph=True), None

        batch, heads, queries, keys = prob.shape
        q, k, prob, out = (x.resolve_neg().contiguous() for x in (q, k, prob, out))
        v, grad = (x.transpose(1, 2).resolve_neg().contiguous() for x in (v, grad))
        fused = ctx.key_tile is not None and keys >= 512 and batch * heads * queries >= 4096
        dq = torch.empty_like(q) if fused else None
        ds = _score_backward(prob, out, grad, v, k, dq, mask)
        if ctx.key_tile is None:
            return ds @ k, ds.mT @ q, prob.mT @ grad.transpose(1, 2), None

        shader = ctx.shader
        parts = 1
        if batch * heads <= 2 and queries >= 2 * keys:
            parts = 4 if queries >= 8 * keys else 2
        if dq is None:
            dq = torch.empty_like(q)
        # Interleave each partition's dK and dV so a single reduction
        # combines both without transposing the token-major value gradient.
        if parts > 1:
            partial = k.new_empty((parts, 2, *k.shape))
            dk, dv = partial[0]
        else:
            dk, dv = torch.empty_like(k), torch.empty_like(v)
        tiles = (0 if fused else (queries + 15) // 16) + 2 * parts * ((keys + 15) // 16)
        shader.input_gradients(
            ds, prob, grad, q, k, dq, dk, dv, queries, keys, heads, parts,
            mask.contiguous() if mask is not None else q, int(mask is not None),
            threads=(tiles * 32, batch * heads, 2) if parts > 1 else (32 if ctx.wide else 64, batch * heads, tiles),
            group_size=(32, 1, 1),
        )
        if parts > 1:
            dk, dv = partial[0] + partial[1] if parts == 2 else partial.sum(0)
            dv = dv.view_as(v)
        return dq, dk, dv.transpose(1, 2), None
