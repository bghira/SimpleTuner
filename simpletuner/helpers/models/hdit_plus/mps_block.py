"""Float32 Metal kernels for HDiT+ inference blocks."""

from functools import lru_cache

import torch

FUSED_WIDTHS = (64, 128, 256, 512)
# PyTorch 2.15 MPS RMSNorm uses double epsilon when eps is unset.
RMS_EPS = torch.finfo(torch.float64).eps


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


def can_use_matmul(projection, x):
    """Use MPS matmul for the bias-free projection without bypassing adapters or hooks."""
    return (
        x.dtype == torch.float32
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("mps")
        and plain_module(projection, torch.nn.Linear)
        and projection.bias is None
        and projection.weight.dtype == x.dtype
        and projection.weight.device == x.device
    )


def residual_norm(hidden, update, norm, modulation=None):
    """Return the residual stream and its RMS-normalized, optionally modulated copy."""
    batch, tokens, width = hidden.shape
    if (
        width in FUSED_WIDTHS
        and hidden.numel()
        and aligned_float4(hidden)
        and (weight := norm_weight(norm, width, hidden.device)) is not None
        and (update is None or (update.shape == hidden.shape and aligned_float4(update, hidden.device)))
        and (modulation is None or (modulation.shape == (batch, width) and aligned_float4(modulation, hidden.device)))
    ):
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


def geglu(projected):
    width = projected.shape[-1] // 6
    if projected.shape[-1] == width * 6 and width in FUSED_WIDTHS and projected.numel() and aligned_float4(projected):
        out = projected.new_empty((*projected.shape[:-1], 3 * width))
        _block_shader(width).geglu(projected, out, threads=out.numel() // 4, group_size=256)
        return out
    signal, gate = projected.chunk(2, dim=-1)
    return signal * torch.nn.functional.gelu(gate, approximate="tanh")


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
