"""Float32 Metal kernels for HDiT+ blocks."""

from functools import lru_cache

import torch

FUSED_WIDTHS = (64, 128, 256, 512)
# PyTorch 2.15 MPS inference RMSNorm uses double epsilon when eps is unset.
RMS_EPS = torch.finfo(torch.float64).eps
_CHUNK_MIN_NUMEL = 65536  # torch 2.15 ReduceOps.h, for rows up to 256 channels


@lru_cache(maxsize=2 * len(FUSED_WIDTHS))
def _training_norm_shader(width, chunked):
    lanes = width // 16 if chunked else (8 if width <= 128 else 32)
    return torch.mps.compile_shader(f"""
        #include <metal_stdlib>
        using namespace metal;

        constant uint width = {width}, cols = width / 4, lanes = {lanes}, items = cols / lanes;
        constant bool chunked = {int(chunked)};
        #pragma clang fp contract(off)

        // Preserve the MPS reduction order before the later BF16 casts.
        inline uint channel(uint lane, uint i) {{
            return lanes == 32 ? lane * 2 + (i & 1) + (i / 2) * 64 : lane + i * lanes;
        }}

        inline float row_sum(thread float4 *v) {{
            if (!chunked && width <= 128) {{
                // One SIMD group processes four rows. Each vector holds four
                // adjacent lanes of the original 32-lane reduction.
                float4 s = v[0];
                for (uint i = 1; i < items; ++i) s += v[i];
                float sum = (s.x + s.y) + (s.z + s.w);
                for (ushort offset = 1; offset < lanes; offset *= 2)
                    sum += simd_shuffle_xor(sum, offset);
                return sum;
            }}
            if (width == 512) {{
                v[0] += v[2];
                v[1] += v[3];
            }}
            float sum = 0;
            for (uint i = 0; i < (lanes == 32 ? 2 : items); ++i)
                sum = sum + v[i].x + v[i].y + v[i].z + v[i].w;
            if (lanes == 32) return simd_sum(sum);
            for (ushort offset = lanes / 2; offset; offset /= 2)
                sum += simd_shuffle_xor(sum, offset);
            return sum;
        }}

        inline float4 channel_sum(float4 value, uint tokens) {{
            if (tokens > 256) return simd_sum(value);
            for (ushort offset = 16; offset; offset /= 2)
                value += simd_shuffle_xor(value, offset);
            return value;
        }}

        kernel void norm_forward(device const float4 *x, device const float4 *update,
                                 device const float4 *weight, device const float4 *modulation,
                                 device float4 *residual, device float4 *out, device float *inv,
                                 constant uint &tokens, constant uint &add, constant uint &scaled,
                                 uint tid [[thread_position_in_grid]]) {{
            uint row = tid / lanes, lane = tid % lanes;
            float4 values[items], squares[items];
            for (uint i = 0; i < items; ++i) {{
                uint idx = row * cols + channel(lane, i);
                values[i] = x[idx];
                if (add) {{
                    values[i] += update[idx];
                    residual[idx] = values[i];
                }}
                squares[i] = values[i] * values[i];
            }}
            float r = 1.0f / precise::sqrt(row_sum(squares) / width + {torch.finfo(torch.float32).eps}f);
            if (!lane) inv[row] = r;
            for (uint i = 0; i < items; ++i) {{
                uint c = channel(lane, i);
                float4 result = values[i] * r * weight[c];
                if (scaled) result *= 1.0f + modulation[row / tokens * cols + c];
                out[row * cols + c] = result;
            }}
        }}

        kernel void norm_backward(device const packed_float4 *x, device const packed_float4 *weight,
                                  device const packed_float4 *modulation, device const float *inv,
                                  device const packed_float4 *skip, device const packed_float4 *grad, device float4 *dx,
                                  device float4 *dw, device float4 *dm,
                                  constant uint &tokens, constant uint &batch,
                                  constant uint &add, constant uint &scaled,
                                  uint tid [[thread_position_in_grid]]) {{
            // Independent SIMD groups reduce channel gradients without atomics or a partial buffer.
            if (tid < cols * 32) {{
                uint c = tid / 32;
                // Match the contiguous chunks of the MPS small outer reduction.
                // Keep the strided SIMD loop for longer sequences.
                uint chunk = (tokens + 31) / 32;
                uint start = tid % 32 * (tokens > 256 ? 1 : chunk);
                uint end = tokens > 256 ? tokens : min(start + chunk, tokens);
                uint stride = tokens > 256 ? 32 : 1;
                float4 w = weight[c], dweight = 0;
                for (uint b = 0; b < batch; ++b) {{
                    float4 scale = scaled ? 1.0f + float4(modulation[b * cols + c]) : float4(1.0f);
                    float4 dscale = 0;
                    for (uint t = start; t < end; t += stride) {{
                        uint row = b * tokens + t, idx = row * cols + c;
                        float4 norm = float4(x[idx]) * inv[row];
                        float4 g = grad[idx];
                        dweight += (g * scale) * norm;
                        if (scaled) dscale += g * (norm * w);
                    }}
                    if (scaled) {{
                        dscale = channel_sum(dscale, tokens);
                        if (tid % 32 == 0) dm[b * cols + c] = dscale;
                    }}
                }}
                dweight = channel_sum(dweight, tokens);
                if (tid % 32 == 0) dw[c] = dweight;
                return;
            }}

            uint row = (tid - cols * 32) / lanes, lane = tid % lanes;
            float4 values[items], weighted[items], products[items];
            for (uint i = 0; i < items; ++i) {{
                uint c = channel(lane, i), idx = row * cols + c;
                values[i] = x[idx];
                float4 g = grad[idx];
                if (scaled) g *= 1.0f + float4(modulation[row / tokens * cols + c]);
                weighted[i] = g * float4(weight[c]);
                products[i] = values[i] * weighted[i];
            }}
            float r = inv[row];
            float correction = row_sum(products) * pow(r, 3.0f) / width;
            for (uint i = 0; i < items; ++i) {{
                uint idx = row * cols + channel(lane, i);
                // At block entry the skip and direct paths accumulate before the RMS correction.
                float4 direct = weighted[i] * r, adjust = values[i] * correction;
                float4 residual = skip[idx];
                dx[idx] = add ? residual + (direct - adjust) : (residual + direct) - adjust;
            }}
        }}
        """), lanes


class _TrainNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, update, weight, modulation):
        batch, tokens, width = x.shape
        ctx.has_update = update is not None
        residual = torch.empty_like(x) if ctx.has_update else x
        out = torch.empty_like(x)
        inv = x.new_empty((batch, tokens))
        scaled = modulation is not None
        ctx.chunked = width <= 256 and x.numel() >= _CHUNK_MIN_NUMEL
        shader, lanes = _training_norm_shader(width, ctx.chunked)
        ctx.row_threads = batch * tokens * lanes
        ctx.group_size = 32 if ctx.row_threads < 4096 else 128
        shader.norm_forward(
            x, update if ctx.has_update else x, weight, modulation if scaled else weight,
            residual, out, inv, tokens, int(ctx.has_update), int(scaled),
            threads=ctx.row_threads, group_size=ctx.group_size,
        )
        ctx.save_for_backward(residual, weight, modulation, inv)
        return residual, out

    @staticmethod
    def backward(ctx, skip, grad):
        x, weight, modulation, inv = ctx.saved_tensors
        scaled = modulation is not None
        if torch.is_grad_enabled():
            # Recompute the inverse with its graph for higher derivatives.
            r = (x.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps).rsqrt()
            norm = x * r
            dm = (grad * (norm * weight)).sum(1) if scaled else None
            g = grad * (1 + modulation[:, None]) if scaled else grad
            weighted = g * weight
            dx = skip + (weighted - norm * (weighted * norm).mean(-1, keepdim=True)) * r
            return dx, dx if ctx.has_update else None, (g * norm).sum((0, 1)), dm

        batch, tokens, width = x.shape
        dx, dw = x.new_empty(x.shape), weight.new_empty(weight.shape)
        dm = modulation.new_empty(modulation.shape) if scaled else None
        shader, _ = _training_norm_shader(width, ctx.chunked)
        shader.norm_backward(
            x.resolve_neg().contiguous(), weight.resolve_neg().contiguous(),
            modulation.resolve_neg().contiguous() if scaled else weight, inv.resolve_neg().contiguous(),
            skip.resolve_neg().contiguous(), grad.resolve_neg().contiguous(),
            dx, dw, dm if scaled else dw, tokens, batch, int(ctx.has_update), int(scaled),
            threads=ctx.row_threads + width // 4 * 32, group_size=ctx.group_size,
        )
        return dx, dx if ctx.has_update else None, dw, dm


@lru_cache(maxsize=len(FUSED_WIDTHS))
def _block_shader(width):
    return torch.mps.compile_shader(
        f"""
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        #pragma clang fp contract(off)
        kernel void normalize(device const float4 *hidden, device const float4 *update,
                              device const float4 *weight, device const float4 *modulation,
                              device float4 *residual, device float4 *out,
                              constant uint &tokens, constant uint &add, constant uint &scale,
                              uint tid [[thread_position_in_grid]]) {{
            constexpr uint cols = {width // 4};
            constexpr uint lanes = {min(width // 4, 32)};
            constexpr uint items = cols / lanes;
            uint row = tid / lanes;
            uint col = tid % lanes;
            uint base = row * cols + col;
            float4 x[items];
            float partial[items];
            for (uint i = 0; i < items; ++i) {{
                uint idx = base + i * lanes;
                x[i] = hidden[idx];
                if (add) {{
                    x[i] += update[idx];
                    residual[idx] = x[i];
                }}
                // Match MPS RMSNorm's reduction tree: first each 128-channel tile, then tiles.
                float s = dot(x[i], x[i]);
                if (lanes == 32) {{
                    s = simd_sum(s);
                }} else {{
                    for (ushort delta = 1; delta < lanes; delta *= 2)
                        s += simd_shuffle_xor(s, delta);
                }}
                partial[i] = s;
            }}
            for (uint step = 1; step < items; step *= 2)
                for (uint i = 0; i < items; i += 2 * step)
                    partial[i] += partial[i + step];
            constexpr float eps = {RMS_EPS}f;
            float inv = rsqrt(partial[0] / {width}.0f + eps);
            for (uint i = 0; i < items; ++i) {{
                uint c = col + i * lanes;
                float4 y = x[i] * inv * weight[c];
                if (scale) y *= 1.0f + modulation[(row / tokens) * cols + c];
                out[row * cols + c] = y;
            }}
        }}

        // Write both halves of the projection gradient directly, without
        // materializing a gate gradient and then concatenating two buffers.
        kernel void geglu_backward(device const packed_float4 *input, device const packed_float4 *grad,
                                   device float4 *dx, uint tid [[thread_position_in_grid]]) {{
            constexpr uint split = {3 * width // 4};
            uint base = tid + (tid / split) * split;
            float4 signal = input[base], x = input[base + split], g = grad[tid];
            constexpr float alpha = 0.7978845608028654f;
            float4 t = tanh(alpha * (x + 0.044715f * x * x * x));
            dx[base] = g * (0.5f * x * (1.0f + t));
            dx[base + split] = (g * signal) * (0.5f * (1.0f + t) +
                0.5f * x * (1.0f - t * t) * alpha * (1.0f + 0.134145f * x * x));
        }}

        #pragma clang fp contract(on)
        template <typename T>
        inline T gated(T signal, T x) {{
            T z = 0.7978845608028654f * (x + 0.044715f * x * x * x);
            return signal * (0.5f * x * (1.0f + tanh(z)));
        }}

        kernel void geglu(device const float4 *input, device float4 *out,
                          uint tid [[thread_position_in_grid]]) {{
            constexpr uint split = {3 * width // 4};
            uint base = tid + (tid / split) * split;
            out[tid] = gated(input[base], input[base + split]);
        }}

        // Compute paired signal and gate columns. Training needs the
        // unactivated values as well, so save them before retiring each tile.
        kernel void training_up(device const float *x, device const float *weight,
                                device float *projected, device float *out, constant uint &tokens,
                                uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {{
            constexpr uint width = {width}, inner = width * 3;
            constexpr uint rows = {4 if width == 128 else 2};
            uint top = group.y * (8 * rows), row = min(top, tokens - 8 * rows), col = group.x * 16;
            using Tile = simdgroup_float8x8;
            Tile acc[rows][4];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < rows; ++i)
                for (uint j = 0; j < 4; ++j) acc[i][j] = Tile(0);
            #pragma clang loop unroll_count({2 if width == 128 else 4})
            for (uint d = 0; d < width; d += 8) {{
                Tile a[rows], b[4];
                for (uint i = 0; i < rows; ++i)
                    simdgroup_load(a[i], x + (row + i * 8) * width + d, width);
                for (uint j = 0; j < 4; ++j) {{
                    uint channel = col + j % 2 * 8 + j / 2 * inner;
                    simdgroup_load(b[j], weight + channel * width + d, width, ulong2(0), true);
                }}
                #pragma clang loop unroll(full)
                for (uint i = 0; i < rows; ++i)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }}
            threadgroup float scratch[64];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < rows; ++i) {{
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 2; ++j) {{
                    Tile a = acc[i][j], b = acc[i][j + 2], y;
                    for (uint t = 0; t < 2; ++t)
                        y.thread_elements()[t] = gated(a.thread_elements()[t], b.thread_elements()[t]);
                    device float *p = projected + (row + i * 8) * 2 * inner + col + j * 8;
                    device float *dst = out + (row + i * 8) * inner + col + j * 8;
                    if (row == top) {{
                        simdgroup_store(a, p, 2 * inner);
                        simdgroup_store(b, p + inner, 2 * inner);
                        simdgroup_store(y, dst, inner);
                    }} else {{
                        for (uint z = 0; z < 3; ++z) {{
                            if (z == 0) simdgroup_store(a, scratch, 8);
                            if (z == 1) simdgroup_store(b, scratch, 8);
                            if (z == 2) simdgroup_store(y, scratch, 8);
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint t = lane; t < 64; t += 32) {{
                                if (row + i * 8 + t / 8 < top) continue;
                                if (z == 2) dst[t / 8 * inner + t % 8] = scratch[t];
                                else p[(t / 8 * 2 + z) * inner + t % 8] = scratch[t];
                            }}
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                        }}
                    }}
                }}
            }}
        }}

        // Keep matching signal and gate fragments in registers until GEGLU.
        kernel void project_geglu(device const float *input, device const float *weight,
                                  device float *out, uint2 group [[threadgroup_position_in_grid]]) {{
            constexpr uint width = {width};
            uint row = group.y * 8, col = group.x * 8;
            simdgroup_float8x8 signal(0), gate(0);
            #pragma clang loop unroll_count(2)
            for (uint d = 0; d < width; d += 8) {{
                simdgroup_float8x8 x, a, b;
                simdgroup_load(x, input + row * width + d, width);
                simdgroup_load(a, weight + col * width + d, width, ulong2(0), true);
                simdgroup_load(b, weight + (col + 3 * width) * width + d, width, ulong2(0), true);
                simdgroup_multiply_accumulate(signal, x, a, signal);
                simdgroup_multiply_accumulate(gate, x, b, gate);
            }}
            for (uint i = 0; i < 2; ++i)
                signal.thread_elements()[i] = gated(signal.thread_elements()[i], gate.thread_elements()[i]);
            simdgroup_store(signal, out + row * 3 * width + col, 3 * width);
        }}

        kernel void project_add(device const float *input, device const float *weight,
                                device const float *hidden, device float *out,
                                uint2 group [[threadgroup_position_in_grid]]) {{
            constexpr uint width = {width}, inner = 3 * width;
            uint row = group.y * 8, col = group.x * 8;
            simdgroup_float8x8 acc(0), residual;
            #pragma clang loop unroll_count(4)
            for (uint d = 0; d < inner; d += 8) {{
                simdgroup_float8x8 x, w;
                simdgroup_load(x, input + row * inner + d, inner);
                simdgroup_load(w, weight + col * inner + d, inner, ulong2(0), true);
                simdgroup_multiply_accumulate(acc, x, w, acc);
            }}
            uint dst = row * width + col;
            simdgroup_load(residual, hidden + dst, width);
            for (uint i = 0; i < 2; ++i) acc.thread_elements()[i] += residual.thread_elements()[i];
            simdgroup_store(acc, out + dst, width);
        }}
        """
    )


def aligned_float4(x, device=None):
    return (
        x.device.type == "mps"
        and (device is None or x.device == device)
        and x.dtype == torch.float32
        and x.is_contiguous()
        and not x.is_neg()
        and x.storage_offset() % 4 == 0
    )


def plain_module(module, kind):
    return (
        type(module) is kind
        and "forward" not in vars(module)
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not (
            torch.is_grad_enabled()
            and (
                module._backward_hooks
                or module._backward_pre_hooks
                or torch.nn.modules.module._global_backward_hooks
                or torch.nn.modules.module._global_backward_pre_hooks
            )
        )
    )


def norm_weight(norm, width, device):
    if not plain_module(norm, torch.nn.RMSNorm) or norm.normalized_shape != (width,) or norm.eps is not None:
        return None
    weight = norm.weight
    if weight is not None and weight.shape == (width,) and aligned_float4(weight, device):
        return weight
    return None


def projection_weight(projection, shape, device):
    """Return a weight usable directly by a Metal projection in FP32 inference."""
    if not plain_module(projection, torch.nn.Linear) or projection.bias is not None:
        return None
    weight = projection.weight
    if weight.shape == shape and aligned_float4(weight, device):
        return weight
    return None


def _matmul_compatible(projection, x):
    """Use MPS matmul for the bias-free projection without bypassing adapters or hooks."""
    return (
        x.dtype == torch.float32
        and not torch.is_autocast_enabled("mps")
        and plain_module(projection, torch.nn.Linear)
        and projection.bias is None
        and projection.weight.dtype == x.dtype
        and projection.weight.device == x.device
    )


def can_use_matmul(projection, x):
    return not torch.is_grad_enabled() and _matmul_compatible(projection, x)


PRODUCT_SHADER = """
        // A SIMD group reuses each left fragment across 32 or 64 output columns.
        template <bool transpose, bool weight, uint cols>
        inline void accumulate(thread Tile (&acc)[2][cols], device const float *p, device const float *x,
                               uint n, uint stride, uint length, device const bool *mask = nullptr,
                               uint lane = 0) {
            for (uint block = 0; block < length; block += 32) {
                if (mask && !simd_any(mask[block + lane])) continue;
                #pragma clang loop unroll(full)
                for (uint j1 = 0; j1 < 32; j1 += 8) {
                    uint d = block + j1;
                    if (d + 8 > length) break;
                    Tile a[2], b[cols];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 2; ++i)
                        simdgroup_load(a[i], p + (transpose ? d * n + i * 8 : i * 8 * n + d), n, ulong2(0), transpose);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < cols; ++j)
                        simdgroup_load(b[j], x + (weight ? j * 8 * stride + d : d * stride + j * 8), stride, ulong2(0), weight);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 2; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < cols; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }

        template <uint cols>
        inline void store_tile(thread Tile (&acc)[2][cols], device float *out, threadgroup float *scratch,
                               uint stride, uint row, uint top, uint lane) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                device float *dst = out + i * 8 * stride;
                if (row == top) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < cols; ++j) simdgroup_store(acc[i][j], dst + j * 8, stride);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < cols; ++j) simdgroup_store(acc[i][j], scratch + j * 8, cols * 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = 0; r < 8; ++r)
                        for (uint l = lane; l < cols * 8; l += 32)
                            if (row + i * 8 + r >= top) dst[r * stride + l] = scratch[r * cols * 8 + l];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        template <bool transpose, bool head_major, uint width = 64, bool weight = false, uint cols = 4>
        inline void product(device const float *p, device const float *x, device float *out,
                            threadgroup float *scratch, uint queries, uint n, uint heads,
                            uint bh, uint top, uint col, uint lane, uint start = 0, uint end = 0,
                            device const bool *mask = nullptr) {
            uint length = transpose ? queries : n, rows = transpose ? n : queries;
            uint row = min(top, rows - 16);
            uint stride = head_major ? width : heads * width;
            uint base = head_major ? bh : bh / heads * heads;
            uint offset = head_major ? col : bh % heads * width + col;
            x += weight ? col * width : base * length * width + offset;
            out += base * rows * width + row * stride + offset;
            p += bh * queries * n + (transpose ? row : row * n);
            if (transpose) {
                p += start * n;
                x += start * stride;
                length = end - start;
            }
            Tile acc[2][cols];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < cols; ++j) acc[i][j] = Tile(0);
            accumulate<transpose, weight>(acc, p, x, n, stride, length, mask, lane);
            if (length % 8) {
                // The last matrix load overlaps earlier terms. Zero those
                // rows of the narrow operand only, keeping P unpadded.
                uint d = length - 8;
                for (uint r = 0; r < 8; ++r)
                    for (uint l = lane; l < cols * 8; l += 32)
                        scratch[r * cols * 8 + l] = r < 8 - length % 8 ? 0 : x[(d + r) * stride + l];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i) {
                    Tile a;
                    simdgroup_load(a, p + (transpose ? d * n + i * 8 : i * 8 * n + d), n, ulong2(0), transpose);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < cols; ++j) {
                        Tile b;
                        simdgroup_load(b, scratch + j * 8, cols * 8);
                        simdgroup_multiply_accumulate(acc[i][j], a, b, acc[i][j]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            store_tile(acc, out, scratch, stride, row, top, lane);
        }
"""


@lru_cache(maxsize=1)
def _down_backward_shader(width):
    return torch.mps.compile_shader("""
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        using Tile = simdgroup_float8x8;
    """ + PRODUCT_SHADER + f"constant uint width = {width}, inner = 3 * width;" + """
        #pragma clang fp contract(off)
        // Run dW alongside the hidden gradient and apply the gate VJP before
        // writing it, avoiding a full intermediate read and write.
        kernel void down_backward(device const float *x, device const float *w, device const float *grad,
                                  device const float *projected, device float *dp, device float *dw,
                                  constant uint &tokens, uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
            uint col = group.x * 32, top = group.y * 16;
            threadgroup float scratch[8 * 32];
            if (top < width) {
                product<true, true, inner>(grad, x, dw, scratch, tokens, width, 1, 0, top, col, lane, 0, tokens);
                return;
            }
            top -= width;
            uint row = min(top, tokens - 16);
            Tile acc[2][4], gate[2][4];
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 4; ++j) acc[i][j] = Tile(0);
            accumulate<false, false>(acc, grad + row * width, w + col, width, inner, width);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    uint off = (row + i * 8) * 2 * inner + col + j * 8;
                    Tile a, b;
                    simdgroup_load(a, projected + off, 2 * inner);
                    simdgroup_load(b, projected + off + inner, 2 * inner);
                    for (uint t = 0; t < 2; ++t) {
                        float signal = a.thread_elements()[t], v = b.thread_elements()[t], g = acc[i][j].thread_elements()[t];
                        constexpr float alpha = 0.7978845608028654f;
                        float z = tanh(alpha * (v + 0.044715f * v * v * v));
                        acc[i][j].thread_elements()[t] = g * (0.5f * v * (1.0f + z));
                        gate[i][j].thread_elements()[t] = (g * signal) * (0.5f * (1.0f + z) +
                            0.5f * v * (1.0f - z * z) * alpha * (1.0f + 0.134145f * v * v));
                    }
                }
            }
            dp += row * 2 * inner + col;
            store_tile(acc, dp, scratch, 2 * inner, row, top, lane);
            store_tile(gate, dp + inner, scratch, 2 * inner, row, top, lane);
        }
    """)


@lru_cache(maxsize=6)
def _projection_shader(count, width, parts, separate_context):
    return torch.mps.compile_shader("""
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        using Tile = simdgroup_float8x8;
    """ + PRODUCT_SHADER + f"constant uint count = {count}, width = {width}, parts = {parts}, separate_context = {int(separate_context)};" + """
        kernel void projection_forward(device const float *x,
                                       device const float *w0, device const float *w1, device const float *w2,
                                       device float *y0, device float *y1, device float *y2,
                                       device const float *context, constant uint &tokens, constant uint &keys,
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
            threadgroup float scratch[8 * 32];
            uint qtiles = (tokens + 15) / 16, ktiles = (keys + 15) / 16;
            uint i = group.y < qtiles ? 0 : 1 + (group.y - qtiles) / ktiles;
            uint tile = i == 0 ? group.y : (group.y - qtiles) % ktiles;
            device const float *w = i == 0 ? w0 : i == 1 ? w1 : w2;
            device float *y = i == 0 ? y0 : i == 1 ? y1 : y2;
            product<false, true, width, true>(separate_context && i ? context : x, w, y, scratch,
                                              i ? keys : tokens, width, 1, 0, tile * 16, group.x * 32, lane);
        }

        kernel void projection_backward(device const float *x,
                                        device const float *w0, device const float *w1, device const float *w2,
                                        device const float *g0, device const float *g1, device const float *g2,
                                        device float *dw0, device float *dw1, device float *dw2, device float *dx,
                                        device const float *context, device float *dc, constant uint &tokens,
                                        constant uint &keys, uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
            threadgroup float scratch[8 * 32];
            uint col = group.x * 32, qtiles = (tokens + 15) / 16;
            uint blocks = qtiles + (separate_context ? (keys + 15) / 16 : 0);
            // Schedule the longer product first to reduce idle lanes at the end.
            constexpr uint tiles = width / 16;
            uint tile = count == 1 || parts > 1 ? (group.y + blocks) % (blocks + count * parts * tiles) : group.y;
            if (tile >= blocks) {
                uint idx = tile - blocks, i = idx / tiles % count, part = idx / (count * tiles);
                uint length = i ? keys : tokens;
                uint chunk = length / (parts * 8) * 8;
                uint start = part * chunk, end = part == parts - 1 ? length : start + chunk;
                device const float *g = i == 0 ? g0 : i == 1 ? g1 : g2;
                device float *dw = i == 0 ? dw0 : i == 1 ? dw1 : dw2;
                product<true, true, width>(g, separate_context && i ? context : x, dw + part * count * width * width,
                                           scratch, length, width, 1, 0, idx % tiles * 16, col, lane, start, end);
                return;
            }
            // Shared inputs need just one dX write. Keep the sum in registers.
            bool kv = separate_context && tile < blocks - qtiles;
            uint top = (separate_context && !kv ? tile - (blocks - qtiles) : tile) * 16;
            uint row = min(top, (kv ? keys : tokens) - 16);
            Tile acc[2][4];
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 4; ++j) acc[i][j] = Tile(0);
            #pragma clang loop unroll(disable)
            for (uint i = kv ? 1 : 0; i < (separate_context && !kv ? 1 : count); ++i) {
                device const float *g = i == 0 ? g0 : i == 1 ? g1 : g2;
                device const float *w = i == 0 ? w0 : i == 1 ? w1 : w2;
                accumulate<false, false>(acc, g + row * width, w + col, width, width, width);
            }
            store_tile(acc, (kv ? dc : dx) + row * width + col, scratch, width, row, top, lane);
        }
    """)


def _tile_projection(x):
    return x.ndim == 3 and x.shape[0] == 1 and (
        (x.shape[2] == 512 and 512 <= x.shape[1] <= 1536)
        or (x.shape[2] == 128 and 2048 <= x.shape[1] <= 6144)
    ) and aligned_float4(x)


def _three_buffers(tensors):
    """Bind unused Metal buffer slots to an existing operand."""
    return tuple(tensors) + (tensors[0],) * (3 - len(tensors))


@lru_cache(maxsize=1)
def _modulation_backward_shader():
    return torch.mps.compile_shader("""
        #include <metal_stdlib>
        using namespace metal;

        // A batch-one modulation has an outer product instead of a GEMM.
        // Each SIMD group produces a column of dW and its matching dX.
        kernel void modulation_backward(device const float *x, device const float *w, device const float *g,
                                        device float *dx, device float *dw, constant uint &rows,
                                        constant uint &cols, uint tid [[thread_position_in_grid]]) {
            uint col = tid / 32, lane = tid % 32;
            float value = x[col], sum = 0;
            for (uint row = lane; row < rows; row += 32) {
                float grad = g[row];
                dw[row * cols + col] = grad * value;
                sum = fma(grad, w[row * cols + col], sum);
            }
            sum = simd_sum(sum);
            if (lane == 0) dx[col] = sum;
        }
    """)


class _TrainProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, context, *weights):
        ctx.save_for_backward(x, context, *weights)
        ctx.tiled = (
            _tile_projection(x)
            and all(w.shape == (x.shape[2], x.shape[2]) and aligned_float4(w, x.device) for w in weights)
        )
        if not ctx.tiled:
            return x @ weights[0].t()
        separate_context = context is not None
        kv = context if separate_context else x
        outputs = tuple(torch.empty_like(x if i == 0 else kv) for i in range(len(weights)))
        _, tokens, width = x.shape
        keys = kv.shape[1]
        ctx.parts = 8 if width == 128 else 1
        tiles = (tokens + 15) // 16 + (len(weights) - 1) * ((keys + 15) // 16)
        _projection_shader(len(weights), width, ctx.parts, separate_context).projection_forward(
            x, *_three_buffers(weights), *_three_buffers(outputs), kv, tokens, keys,
            threads=(width, tiles), group_size=(32, 1),
        )
        return outputs if len(weights) > 1 else outputs[0]

    @staticmethod
    def backward(ctx, *grads):
        x, context, *weights = ctx.saved_tensors
        needs = ctx.needs_input_grad
        train_all = needs[0] and (context is None or needs[1]) and all(needs[2:])
        if (
            x.ndim == 2 and x.shape[1] == 384 and weights[0].shape[0] in (128, 512)
            and not torch.is_grad_enabled() and train_all
            and aligned_float4(x) and aligned_float4(weights[0], x.device) and aligned_float4(grads[0], x.device)
        ):
            weight = weights[0]
            dx, dw = torch.empty_like(x), torch.empty_like(weight)
            _modulation_backward_shader().modulation_backward(
                x, weight, grads[0], dx, dw, *weight.shape, threads=x.numel() * 32, group_size=32,
            )
            return dx, None, dw
        if ctx.tiled and not torch.is_grad_enabled() and train_all:
            _, tokens, width = x.shape
            dx = x.new_empty(x.shape)
            if ctx.parts > 1:
                partial = x.new_empty((ctx.parts, len(weights), width, width))
                dw = partial[0].unbind()
            else:
                dw = tuple(w.new_empty(w.shape) for w in weights)
            separate_context = context is not None
            kv = context if separate_context else x
            dc = torch.empty_like(kv) if separate_context else dx
            blocks = (tokens + 15) // 16 + ((kv.shape[1] + 15) // 16 if separate_context else 0)
            _projection_shader(len(weights), width, ctx.parts, separate_context).projection_backward(
                x.resolve_neg().contiguous(), *(t.resolve_neg().contiguous() for t in _three_buffers(weights)),
                *(g.resolve_neg().contiguous() for g in _three_buffers(grads)), *_three_buffers(dw), dx, kv, dc, tokens, kv.shape[1],
                threads=(width, width // 16 * ctx.parts * len(weights) + blocks), group_size=(32, 1),
            )
            if ctx.parts > 1:
                dw = partial.sum(0).unbind()
            return dx, dc if separate_context else None, *dw
        if len(weights) == 1 and not torch.is_grad_enabled():
            dx, dw, _ = torch.ops.aten.linear_backward(x, grads[0], weights[0], [needs[0], needs[2], False])
            return dx, None, dw
        inputs = (x,) * len(weights) if context is None else (x, context, context)
        dx = [g @ w for g, w in zip(grads, weights)]
        dw = [g.flatten(0, -2).t() @ t.flatten(0, -2) for g, t in zip(grads, inputs)]
        return (sum(dx), None, *dw) if context is None else (dx[0], dx[1] + dx[2], *dw)


def _can_train_projection(layer, x):
    return torch.nn.functional.linear is torch._C._nn.linear and _matmul_compatible(layer, x)


def training_projection(layer, x):
    """Use MPS matmul for batch-one training and preserve module hooks."""
    if (
        x.device.type == "mps" and torch.is_grad_enabled() and not torch.compiler.is_compiling()
        and (x.ndim == 2 or (x.ndim == 3 and x.shape[1] >= 256)) and x.shape[0] == 1
        and _can_train_projection(layer, x)
    ):
        return _TrainProjection.apply(x, None, layer.weight)
    return layer(x)


def training_heads(attention, hidden, context):
    """Schedule compatible image and text projections together, sharing the input gradient for K and V."""
    layers = (attention.to_q, attention.to_k, attention.to_v) if hidden is context else (attention.to_k, attention.to_v)
    if (
        _tile_projection(context) and context.requires_grad
        and (hidden is context or _can_train_projection(attention.to_q, hidden))
        and all(
            _can_train_projection(layer, context) and layer.weight.requires_grad
            and layer.weight.shape == (context.shape[2], context.shape[2])
            and aligned_float4(layer.weight, context.device) for layer in layers
        )
    ):
        if (
            hidden is not context and _tile_projection(hidden) and hidden.requires_grad
            and hidden.shape[2] == context.shape[2] == 512 and hidden.device == context.device
            and attention.to_q.weight.requires_grad and attention.to_q.weight.shape == layers[0].weight.shape
            and aligned_float4(attention.to_q.weight, hidden.device)
        ):
            return _TrainProjection.apply(hidden, context, attention.to_q.weight, *(layer.weight for layer in layers))
        result = _TrainProjection.apply(context, None, *(layer.weight for layer in layers))
        return result if hidden is context else (training_projection(attention.to_q, hidden), *result)
    return None


def can_fuse_residual_norm(hidden):
    if torch.is_grad_enabled() and (
        torch.compiler.is_compiling()
        or torch.is_autocast_enabled("mps")
        or not hidden.requires_grad
        or hidden.numel() <= hidden.shape[-1]
    ):
        return False
    return hidden.shape[-1] in FUSED_WIDTHS and hidden.numel() > 0 and aligned_float4(hidden)


def residual_norm(hidden, update, norm, modulation=None):
    """Return the residual stream and its RMS-normalized, optionally modulated copy."""
    batch, tokens, width = hidden.shape
    standalone = update is None and modulation is None
    if (
        can_fuse_residual_norm(hidden)
        and not (standalone and torch.is_grad_enabled() and hidden.numel() < _CHUNK_MIN_NUMEL)
        and (weight := norm_weight(norm, width, hidden.device)) is not None
        and (update is None or (update.shape == hidden.shape and aligned_float4(update, hidden.device)))
        and (modulation is None or (modulation.shape == (batch, width) and aligned_float4(modulation, hidden.device)))
    ):
        if torch.is_grad_enabled():
            return _TrainNorm.apply(hidden, update, weight, modulation)
        out = torch.empty_like(hidden)
        residual = torch.empty_like(hidden) if update is not None else hidden
        _block_shader(width).normalize(
            hidden,
            update if update is not None else hidden,
            weight,
            modulation if modulation is not None else hidden,
            residual,
            out,
            tokens,
            int(update is not None),
            int(modulation is not None),
            threads=batch * tokens * min(width // 4, 32),
            group_size=128,
        )
        return residual, out
    if update is not None:
        hidden = hidden + update
    out = norm(hidden)
    if modulation is not None:
        out = out * (1 + modulation[:, None])
    return hidden, out


def _geglu(projected):
    signal, gate = projected.chunk(2, dim=-1)
    return signal * torch.nn.functional.gelu(gate, approximate="tanh")


class _TrainGeGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected):
        ctx.save_for_backward(projected)
        return geglu(projected)

    @staticmethod
    def backward(ctx, grad):
        (projected,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            return torch.autograd.grad(_geglu(projected), projected, grad, create_graph=True)[0]
        dx = projected.new_empty(projected.shape)
        _block_shader(projected.shape[-1] // 6).geglu_backward(
            projected.resolve_neg().contiguous(), grad.resolve_neg().contiguous(), dx,
            threads=grad.numel() // 4, group_size=128,
        )
        return dx


def training_geglu(projected):
    if (
        projected.device.type == "mps" and torch.is_grad_enabled() and projected.requires_grad
        and not torch.compiler.is_compiling() and not torch.is_autocast_enabled("mps")
        and torch.nn.functional.gelu is torch._C._nn.gelu
        and projected.shape[-1] % 6 == 0 and projected.shape[-1] // 6 in FUSED_WIDTHS
        and 0 < projected.numel() < 2**32 and aligned_float4(projected)
    ):
        return _TrainGeGLU.apply(projected)
    return _geglu(projected)


class _TrainMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, x, up, down):
        _, tokens, width = x.shape
        projected = x.new_empty((1, tokens, 6 * width))
        activated = x.new_empty((1, tokens, 3 * width))
        rows = 32 if width == 128 else 16
        _block_shader(width).training_up(
            x, up, projected, activated, tokens,
            threads=(6 * width, (tokens + rows - 1) // rows), group_size=(32, 1),
        )
        ctx.save_for_backward(x, up, down, projected, activated)
        return torch.addmm(hidden[0], activated[0], down.t()).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad):
        x, up, down, projected, activated = ctx.saved_tensors
        if torch.is_grad_enabled():
            inputs = tuple(t.view_as(t) for t in (x, up, down))
            y = _geglu(inputs[0] @ inputs[1].t()) @ inputs[2].t()
            return grad, *torch.autograd.grad(y, inputs, grad, create_graph=True)
        _, tokens, width = x.shape
        if width == 512:
            dp, dw = torch.empty_like(projected), torch.empty_like(down)
            _down_backward_shader(width).down_backward(
                activated, down, grad.resolve_neg().contiguous(), projected, dp, dw, tokens,
                threads=(3 * width, (tokens + width + 15) // 16), group_size=(32, 1),
            )
        else:
            da, dw, _ = torch.ops.aten.linear_backward(activated, grad, down, [True, True, False])
            dp = torch.empty_like(projected)
            _block_shader(width).geglu_backward(projected, da, dp, threads=da.numel() // 4, group_size=128)
        dx, du, _ = torch.ops.aten.linear_backward(x, dp, up, [True, True, False])
        return grad, dx, du, dw


def training_mlp(hidden, x, up, down):
    if (
        x.device.type == "mps" and torch.is_grad_enabled() and x.requires_grad
        and not torch.compiler.is_compiling() and _tile_projection(x)
        and hidden.shape == x.shape and aligned_float4(hidden, x.device)
        and torch.nn.functional.gelu is torch._C._nn.gelu
        and _can_train_projection(up, x) and _can_train_projection(down, x)
        and up.weight.requires_grad and down.weight.requires_grad
        and up.weight.shape == (6 * x.shape[2], x.shape[2]) and down.weight.shape == (x.shape[2], 3 * x.shape[2])
        and aligned_float4(up.weight, x.device) and aligned_float4(down.weight, x.device)
    ):
        return _TrainMLP.apply(hidden, x, up.weight, down.weight)
    activated = training_geglu(training_projection(up, x))
    return hidden + training_projection(down, activated)


def geglu(projected):
    width = projected.shape[-1] // 6
    if projected.shape[-1] == width * 6 and width in FUSED_WIDTHS and projected.numel() and aligned_float4(projected):
        out = projected.new_empty((*projected.shape[:-1], 3 * width))
        _block_shader(width).geglu(projected, out, threads=out.numel() // 4, group_size=256)
        return out
    return _geglu(projected)


def residual_mlp(hidden, normalized, mlp_in, mlp_out):
    batch, tokens, width = hidden.shape
    if (
        width in FUSED_WIDTHS
        and batch * tokens > 0
        and tokens % 8 == 0
        and aligned_float4(hidden)
        and normalized.shape == hidden.shape
        and aligned_float4(normalized, hidden.device)
        and (up := projection_weight(mlp_in, (6 * width, width), hidden.device)) is not None
        and (down := projection_weight(mlp_out, (width, 3 * width), hidden.device)) is not None
    ):
        shader = _block_shader(width)
        features = hidden.new_empty((batch, tokens, 3 * width))
        output = torch.empty_like(hidden)
        rows = batch * tokens // 8
        shader.project_geglu(normalized, up, features, threads=(3 * width * 4, rows), group_size=(32, 1))
        shader.project_add(features, down, hidden, output, threads=(width * 4, rows), group_size=(32, 1))
        return output
    return hidden + mlp_out(geglu(mlp_in(normalized)))
