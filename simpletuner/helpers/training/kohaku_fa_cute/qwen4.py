"""CuTe operators for Qwen4 Gated DeltaNet and per-layer embeddings."""

import torch
from torch import Tensor


@torch.library.custom_op("simpletuner_cute_attention::conv_silu", mutates_args=())
def _conv(x: Tensor, weight: Tensor, dilation: int) -> tuple[Tensor, Tensor]:
    from .transformer_kernels import CausalConv, launch

    y, pre = _conv_fake(x, weight, dilation)
    launch(CausalConv, dilation, False, x, weight, pre, y)
    return y, pre


@_conv.register_fake
def _conv_fake(x, weight, dilation):
    return x.new_empty(x.shape), x.new_empty(x.shape)


@torch.library.custom_op("simpletuner_cute_attention::conv_silu_dx", mutates_args=())
def _conv_dx(dy: Tensor, weight: Tensor, pre: Tensor, dilation: int) -> Tensor:
    from .transformer_kernels import CausalConv, launch

    dx = torch.empty_like(pre)
    launch(CausalConv, dilation, True, dy, weight, pre, dx)
    return dx


@_conv_dx.register_fake
def _conv_dx_fake(dy, weight, pre, dilation):
    return torch.empty_like(pre)


def _conv_setup(ctx, inputs, output):
    x, w, ctx.dilation = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(w, output[1], x if ctx.needs_input_grad[1] else None)


def _conv_backward(ctx, dy, _):
    w, pre, x = ctx.saved_tensors
    dx = _conv_dx(dy, w, pre, ctx.dilation) if ctx.needs_input_grad[0] else None
    dw = None
    if x is not None:
        dz = torch.ops.aten.silu_backward(dy, pre).float()
        taps = []
        for i in range(4):
            offset = (3 - i) * ctx.dilation
            taps.append((x[:, : -offset or None].float() * dz[:, offset:]).sum(dim=(0, 1)))
        dw = torch.stack(taps, dim=-1).to(w.dtype)
    return dx, dw, None


_conv.register_autograd(_conv_backward, setup_context=_conv_setup)


def causal_conv1d_silu(x: Tensor, weight: Tensor, dilation: int = 1) -> Tensor:
    """Causal BF16 depthwise convolution on [batch, tokens, channels] with [channels, 4] filters.

    Use dilation 1 for GDN and 3 for PLE. Round the FP32 tap sum before SiLU.
    """
    if x.ndim != 3 or min(x.shape) < 1 or weight.shape != (x.shape[-1], 4):
        raise ValueError("Expected nonempty [batch, tokens, channels] and [channels, 4]")
    if dilation not in (1, 3):
        raise ValueError("Qwen4 requires dilation 1 or 3")
    if (
        not x.is_cuda
        or weight.device != x.device
        or x.dtype not in (torch.float32, torch.bfloat16)
        or weight.dtype != torch.bfloat16
    ):
        raise ValueError("Expected BF16 or FP32 input and BF16 weight on one CUDA device")
    return _conv(x.to(weight.dtype), weight, dilation)[0].to(x.dtype)


@torch.library.custom_op("simpletuner_cute_attention::qwen4_normalize", mutates_args=())
def _normalize(x: Tensor, weight: Tensor | None, dy: Tensor | None) -> Tensor:
    from .transformer_kernels import Normalize, launch

    out = torch.empty_like(x)
    launch(
        Normalize,
        weight is not None,
        dy is not None,
        x,
        weight if weight is not None else x,
        dy if dy is not None else x,
        out,
    )
    return out


@_normalize.register_fake
def _normalize_fake(x, weight, dy):
    return torch.empty_like(x)


def _norm_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1])


def _norm_backward(ctx, dy):
    x, w = ctx.saved_tensors
    dx = _normalize(x, w, dy) if ctx.needs_input_grad[0] else None
    dw = None
    if ctx.needs_input_grad[1]:
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
        dw = (normalized * dy.float()).view(-1, *w.shape).sum(0).to(w.dtype)
    return dx, dw, None


_normalize.register_autograd(_norm_backward, setup_context=_norm_setup)


def gdn_l2_norm(x: Tensor) -> Tensor:
    """Normalize 128-wide FP32 query or key heads with epsilon 1e-6."""
    if not x.is_cuda or x.dtype != torch.float32 or x.ndim == 0 or x.shape[-1] != 128 or x.numel() == 0:
        raise ValueError("Expected nonempty FP32 CUDA heads of width 128")
    return _normalize(x.reshape(-1, 128).contiguous(), None, None).view_as(x)


def ple_rms_norm(x: Tensor, weight: Tensor) -> Tensor:
    """Normalize 2048-wide residual streams with (1 + weight) and epsilon 1e-6."""
    if x.ndim == 0 or x.numel() == 0 or x.shape[-1] % 2048 or weight.shape != (x.shape[-1],):
        raise ValueError("Expected complete 2048-wide streams and one weight per channel")
    if (
        not x.is_cuda
        or weight.device != x.device
        or x.dtype not in (torch.float32, torch.bfloat16)
        or weight.dtype != torch.bfloat16
    ):
        raise ValueError("Expected BF16 or FP32 input and BF16 weight on one CUDA device")
    return _normalize(x.reshape(-1, 2048).contiguous(), weight.reshape(-1, 2048), None).view_as(x)


@torch.library.custom_op("simpletuner_cute_attention::gdn_solve", mutates_args=())
def _solve(system: Tensor, rhs: Tensor, transpose: bool) -> Tensor:
    from .transformer_kernels import UnitLower, launch

    result = rhs.new_empty(rhs.shape)
    launch(UnitLower, 16, transpose, system, rhs, result)
    return result


@_solve.register_fake
def _solve_fake(system, rhs, transpose):
    return rhs.new_empty(rhs.shape)


def _solve_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], output)


def _solve_backward(ctx, grad):
    system, result = ctx.saved_tensors
    drhs = _solve(system, grad, True)
    dsystem = None
    if ctx.needs_input_grad[0]:
        with torch.autocast("cuda", enabled=False):
            dsystem = -(drhs @ result.transpose(-1, -2)).tril(-1)
    return dsystem, drhs, None


_solve.register_autograd(_solve_backward, setup_context=_solve_setup)


def gdn_solve(system: Tensor, rhs: Tensor) -> Tensor:
    """Solve (I + tril(system, -1)) @ X = rhs for 64-token chunks and 128-wide heads."""
    if system.shape[-2:] != (64, 64) or rhs.shape != (*system.shape[:-2], 64, 128) or not rhs.numel():
        raise ValueError("Expected matching nonempty batches of [64, 64] systems and [64, 128] right-hand sides")
    if not system.is_cuda or rhs.device != system.device or system.dtype != torch.float32 or rhs.dtype != system.dtype:
        raise ValueError("Expected FP32 system and right-hand side on one CUDA device")
    return _solve(system.reshape(-1, 64, 64), rhs.reshape(-1, 64, 128), False).view_as(rhs)
