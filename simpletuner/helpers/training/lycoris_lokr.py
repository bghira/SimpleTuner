"""Temporary backport of https://github.com/KohakuBlueleaf/LyCORIS/pull/296 for lycoris-lora 4.1.3."""

from functools import wraps
from importlib.metadata import version

import torch
import torch.nn.functional as F

_HAS_CUDA_BMM_OUT_DTYPE = torch.version.cuda is not None and hasattr(torch.ops.aten.bmm, "dtype")


class _KronMix(torch.autograd.Function):
    """Compute the small LoKr factor's gradient in parallel across tokens."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x, weight):
        return F.linear(x, weight)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx = grad @ weight if ctx.needs_input_grad[0] else None
        # A single reduction over tokens and channels can leave cuBLAS with one block.
        dy = grad.reshape(-1, *grad.shape[-2:])
        inputs = x.reshape(-1, *x.shape[-2:])
        if torch.is_grad_enabled() or (torch.compiler.is_compiling() and torch._inductor.config.cpp_wrapper):
            # bmm(out_dtype=...) lacks a higher-order derivative and a CUDA C++ wrapper in PyTorch 2.15.
            partials = torch.bmm(dy.mT.float(), inputs.float())
        else:
            partials = torch.bmm(dy.mT, inputs, out_dtype=torch.float32)
        return dx, partials.sum(0).to(weight.dtype)


def _mix_groups(x, weight):
    # Limit temporary FP32 partials to 64 bytes per token.
    if (
        x.dtype == torch.bfloat16
        and weight.requires_grad
        and weight.numel() <= 16
        and 32 <= x.size(-2) <= 4096
        and x.numel() >= (1 << 18) * x.size(-1)
        and (weight.dtype == x.dtype or (weight.dtype == torch.float32 and torch.is_autocast_enabled()))
    ):
        return _KronMix.apply(x, weight.to(x.dtype))
    return F.linear(x, weight)


def patch_lokr_bypass(adapters):
    """Patch the torch implementation shared by eager and compiled LyCORIS bypasses."""
    if not _HAS_CUDA_BMM_OUT_DTYPE or version("lycoris-lora") != "4.1.3":
        return

    from lycoris import LokrModule
    from lycoris.functional import lokr

    if hasattr(lokr, "_mix_groups") or not any(isinstance(a, LokrModule) and a.bypass_mode for a in adapters):
        return
    original = lokr._kron_bypass
    if hasattr(original, "__wrapped__"):
        return

    @wraps(original)
    def bypass(h, w1, w1a, w1b, w2, w2a, w2b, t, scale, extra_args):
        if not h.is_cuda or not torch.is_grad_enabled() or t is not None or (w2 if w2 is not None else w2b).ndim != 2:
            return original(h, w1, w1a, w1b, w2, w2a, w2b, t, scale, extra_args)

        # LyCORIS 4.1.3 inlines the group mix in its linear bypass.
        weight = w1 if w1 is not None else w1a @ w1b
        grouped = h.reshape(*h.shape[:-1], weight.size(1), -1)
        projected = F.linear(grouped, w2) if w2 is not None else F.linear(F.linear(grouped, w2b), w2a)
        mixed = _mix_groups(projected.transpose(-1, -2), weight)
        return mixed.transpose(-1, -2).flatten(-2) * scale

    lokr._kron_bypass = bypass
