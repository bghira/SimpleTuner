"""Split-key FP32 attention for the dense HDiT+ inference stages."""

from functools import lru_cache

import torch

from simpletuner.helpers.models.hdit_plus.mps_block import RMS_EPS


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
