"""Hopper BF16 and INT8 kernels for the frozen experts of Qwen4-35B-A3B."""

from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F


@lru_cache(maxsize=1)
def _toolchain():
    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available

    return (
        find_spec("triton") is not None
        and CUDA_HOME is not None
        and (Path(CUDA_HOME) / "bin" / "nvcc").is_file()
        and is_ninja_available()
    )


@torch.compiler.assume_constant_result
def _hopper(device):
    return torch.cuda.get_device_capability(device) == (9, 0) and _toolchain()


def _layout(hidden: Tensor, indices: Tensor, weights: Tensor, gate_up: Tensor, down: Tensor) -> bool:
    """Check the local layout without reading router data or compiling any kernels."""
    return (
        hidden.is_cuda
        and hidden.ndim == 2
        and hidden.shape[0] > 0
        and hidden.shape[1] == 2048
        and indices.shape == weights.shape == (hidden.shape[0], 8)
        and gate_up.shape == (256, 1024, 2048)
        and down.shape == (256, 2048, 512)
        and hidden.dtype in (torch.bfloat16, torch.float32)
        and weights.dtype == torch.bfloat16
        and indices.dtype in (torch.int32, torch.int64)
        and not (gate_up.requires_grad or down.requires_grad)
        and all(t.device == hidden.device and t.is_contiguous() for t in (hidden, indices, weights, gate_up, down))
        and _hopper(hidden.device)
    )


def supports_qwen4_moe(hidden: Tensor, indices: Tensor, weights: Tensor, gate_up: Tensor, down: Tensor) -> bool:
    return (
        gate_up.dtype == down.dtype == torch.bfloat16
        and (torch.compiler.is_compiling() or gate_up.storage_offset() % 8 == down.storage_offset() % 8 == 0)
        and _layout(hidden, indices, weights, gate_up, down)
    )


def supports_qwen4_moe_int8(
    hidden: Tensor, indices: Tensor, weights: Tensor, gate_up: Tensor, down: Tensor, gate_scale: Tensor, down_scale: Tensor
) -> bool:
    if not _layout(hidden, indices, weights, gate_up, down):
        return False
    for projection, scale in ((gate_up, gate_scale), (down, down_scale)):
        if (
            projection.dtype != torch.int8
            or (not torch.compiler.is_compiling() and projection.storage_offset() % 16)
            or scale.device != hidden.device
            or scale.dtype not in (torch.bfloat16, torch.float32)
            or not scale.is_contiguous()
            or scale.requires_grad
            or scale.numel() not in (projection.shape[0] * projection.shape[1], projection.numel() // 32)
        ):
            return False
    return True


def qwen4_moe_int8(
    hidden: Tensor, indices: Tensor, weights: Tensor, gate_up: Tensor, down: Tensor, gate_scale: Tensor, down_scale: Tensor
) -> Tensor:
    """Frozen symmetric INT8 weights with one scale per output channel or group of 32.

    The compiled reduction matches Inductor with deterministic and emulate_precision_casts enabled.
    """
    if not supports_qwen4_moe_int8(hidden, indices, weights, gate_up, down, gate_scale, down_scale):
        raise ValueError("Expected frozen INT8 Qwen4 experts and BF16 or FP32 row or group scales on Hopper")
    grad_enabled = torch.is_grad_enabled()
    save_gate = grad_enabled and hidden.requires_grad
    use_w8a8 = (
        not grad_enabled
        and gate_scale.numel() == gate_up.shape[0] * gate_up.shape[1]
        and down_scale.numel() == down.shape[0] * down.shape[1]
    )
    out = _experts(
        hidden,
        indices,
        weights,
        gate_up,
        down,
        save_gate,
        torch.compiler.is_compiling(),
        gate_scale,
        down_scale,
        use_w8a8,
    )[0]
    return out.to(hidden.dtype)


def qwen4_moe(hidden: Tensor, indices: Tensor, weights: Tensor, gate_up: Tensor, down: Tensor) -> Tensor:
    """Apply eight local experts per token, with gradients for hidden states and routing weights.

    Indices must be valid global expert IDs in [0, 256). The two frozen parameter
    tensors use the original contiguous Transformers layout. Warm up before graph capture.
    """
    if not supports_qwen4_moe(hidden, indices, weights, gate_up, down):
        raise ValueError("Expected top-8 routing and frozen contiguous BF16 Qwen4 experts on Hopper with NVCC")
    save_gate = torch.is_grad_enabled() and hidden.requires_grad
    return _experts(hidden, indices, weights, gate_up, down, save_gate, torch.compiler.is_compiling(), None, None, False)[0]


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("qwen4_down.cu")
    return load(
        name="kohakufa_qwen4_down_" + sha256(source.read_bytes()).hexdigest()[:16],
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        extra_ldflags=["-lcuda"],
    )


@lru_cache(maxsize=1)
def _int8_extension():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("qwen4_int8_gemm.cu")
    return load(
        name="kohakufa_qwen4_int8_" + sha256(source.read_bytes()).hexdigest()[:16],
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        extra_ldflags=["-lcuda"],
    )


@lru_cache(maxsize=8)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@torch.library.custom_op("simpletuner_cute_attention::qwen4_moe", mutates_args=())
def _experts(
    hidden: Tensor,
    indices: Tensor,
    weights: Tensor,
    gate_up: Tensor,
    down: Tensor,
    save_gate: bool,
    compiled: bool,
    gate_scale: Tensor | None,
    down_scale: Tensor | None,
    use_w8a8: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    from ._qwen4_kernels import choose_bm, combine, project, project_down_bf16

    num_tokens = hidden.shape[0]
    total = num_tokens * 8
    bm = choose_bm(num_tokens)

    with torch.cuda.device(hidden.device):
        ordered, perm = indices.flatten().sort()
        torch._assert_async((ordered[0] >= 0) & (ordered[-1] < 256), "Invalid Qwen4 expert index")
        ends = torch.histc(ordered.int(), bins=256, min=0, max=255).cumsum(0, dtype=torch.int32)
        if gate_scale is not None:
            if gate_up.data_ptr() % 16 or down.data_ptr() % 16:
                raise ValueError("INT8 expert matrices must be 16-byte aligned")
            from . import _qwen4_int8 as int8

            tiles, max_tiles = int8.schedule(ends, total, bm)
            if use_w8a8:
                rows, pre = int8.project_w8a8(
                    hidden.bfloat16(),
                    gate_up,
                    gate_scale,
                    down,
                    down_scale,
                    perm,
                    ends,
                    tiles,
                    bm=bm,
                    max_tiles=max_tiles,
                    ext=_int8_extension(),
                    blocks=_sm_count(hidden.device.index or 0),
                )
            else:
                activated, pre = int8.project(
                    hidden.bfloat16(), gate_up, gate_scale, ends, tiles, perm, save_gate, bm=bm, max_tiles=max_tiles
                )
                rows, _ = int8.project(activated, down, down_scale, ends, tiles, bm=bm, max_tiles=max_tiles)
        else:
            activated, pre, tiles, bm, max_tiles = project(hidden.bfloat16(), gate_up, perm, ends, save_gate, bm=bm)
            if bm == 128:
                rows = down.new_empty((total, 2048))
                blocks = torch.cuda.get_device_properties(hidden.device).multi_processor_count
                _extension().down(activated, down, ends, tiles, rows, blocks, max_tiles)
            else:
                rows = project_down_bf16(activated, down, ends, tiles, bm, max_tiles)
        out = combine(rows, weights, perm, compiled, deterministic=compiled and gate_scale is not None and not use_w8a8)
        # Keep the BF16 boundary visible to Inductor for the residual gradient reduction.
        if not compiled or gate_scale is None:
            out = out.to(hidden.dtype)
        return out, pre, rows, perm, ends


@_experts.register_fake
def _fake(hidden, indices, weights, gate_up, down, save_gate, compiled, gate_scale, down_scale, use_w8a8=False):
    if hidden.is_cuda and _hopper(hidden.device):
        if use_w8a8:
            _int8_extension()
        elif gate_scale is None:
            _extension()
    total = hidden.shape[0] * 8
    return (
        torch.empty_like(hidden, dtype=torch.bfloat16 if compiled and gate_scale is not None else hidden.dtype),
        weights.new_empty((total if save_gate else 0, 1024)),
        weights.new_empty((total, 2048)),
        indices.new_empty(total, dtype=torch.int64),
        indices.new_empty(256, dtype=torch.int32),
    )


def _setup(ctx, inputs, output):
    hidden, _, weights, gate_up, down, _, _, gs, ds, _ = inputs
    _, pre, rows, perm, ends = output
    ctx.mark_non_differentiable(pre, rows, perm, ends)
    ctx.set_materialize_grads(False)
    ctx.hidden_dtype = hidden.dtype
    ctx.save_for_backward(weights, gate_up, down, pre, rows if ctx.needs_input_grad[2] else None, perm, ends, gs, ds)


@torch.library.custom_op("simpletuner_cute_attention::qwen4_dx_int8", mutates_args=())
def _dx_int8(dy: Tensor, q: Tensor, s: Tensor, ends: Tensor) -> Tensor:
    from . import _qwen4_int8 as int8
    from ._qwen4_kernels import choose_bm

    total = dy.shape[0]
    bm = choose_bm(total // 8)
    with torch.cuda.device(dy.device):
        tiles, max_tiles = int8.schedule(ends, total, bm)
        return int8.project(dy, q, s, ends, tiles, dx=True, bm=bm, max_tiles=max_tiles)[0]


@_dx_int8.register_fake
def _fake_dx(dy, q, s, ends):
    return dy.new_empty((dy.shape[0], q.shape[2]))


def _dx(dy, w, scale, ends):
    if scale is not None:
        return _dx_int8(dy, w, scale, ends)
    return F.grouped_mm(dy, w, offs=ends)


def _backward(ctx, grad, *_):
    weights, gate_up, down, pre, rows, perm, ends, gs, ds = ctx.saved_tensors
    grad = grad.bfloat16()
    dx = dw = None
    tokens = perm // 8
    if ctx.needs_input_grad[2]:
        dot = (grad[tokens] * rows).sum(dim=-1)
        dw = torch.empty_like(dot).index_copy_(0, perm, dot).view_as(weights)
    if ctx.needs_input_grad[0]:
        drows = (grad[:, None, :] * weights[:, :, None]).reshape(-1, 2048)[perm]
        dact = _dx(drows, down, ds, ends)
        gate, up = pre.chunk(2, dim=-1)
        dgate = torch.ops.aten.silu_backward(dact * up, gate)
        dup = dact * F.silu(gate)
        selected = _dx(torch.cat((dgate, dup), dim=-1), gate_up, gs, ends)
        dx = torch.zeros_like(grad, dtype=ctx.hidden_dtype)
        dx.index_put_((tokens,), selected.to(ctx.hidden_dtype), accumulate=True)
    return dx, None, dw, None, None, None, None, None, None, None


_experts.register_autograd(_backward, setup_context=_setup)


@torch.library.custom_op("simpletuner_cute_attention::qwen4_quant_per_row", mutates_args=())
def qwen4_quant_per_row(x: Tensor) -> tuple[Tensor, Tensor]:
    from . import _qwen4_int8 as int8

    with torch.cuda.device(x.device):
        k = x.shape[-1]
        x_2d = x.reshape(-1, k).contiguous()
        return int8.quant_per_row(x_2d, ext=_int8_extension())


@qwen4_quant_per_row.register_fake
def _fake_quant_per_row(x):
    if x.is_cuda and _hopper(x.device):
        _int8_extension()
    k = x.shape[-1]
    rows = x.numel() // k if x.numel() else 0
    return (
        x.new_empty((rows, k), dtype=torch.int8),
        x.new_empty((rows,), dtype=torch.float32),
    )


@torch.library.custom_op("simpletuner_cute_attention::qwen4_w8a8_mm", mutates_args=())
def qwen4_w8a8_mm(x_i8: Tensor, x_s: Tensor, w_i8: Tensor, w_scale: Tensor) -> Tensor:
    from . import _qwen4_int8 as int8

    with torch.cuda.device(x_i8.device):
        return int8.mm_w8a8(x_i8, x_s, w_i8, w_scale, ext=_int8_extension(), blocks=_sm_count(x_i8.device.index or 0))


@qwen4_w8a8_mm.register_fake
def _fake_w8a8_mm(x_i8, x_s, w_i8, w_scale):
    if x_i8.is_cuda and _hopper(x_i8.device):
        _int8_extension()
    return x_i8.new_empty((x_i8.shape[0], w_i8.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("simpletuner_cute_attention::qwen4_w8a8_linear", mutates_args=())
def qwen4_w8a8_linear(x: Tensor, w_i8: Tensor, w_scale: Tensor) -> Tensor:
    from . import _qwen4_int8 as int8

    with torch.cuda.device(x.device):
        return int8.linear_w8a8(x, w_i8, w_scale, ext=_int8_extension(), blocks=_sm_count(x.device.index or 0))


@qwen4_w8a8_linear.register_fake
def _fake_w8a8_linear(x, w_i8, w_scale):
    if x.is_cuda and _hopper(x.device):
        _int8_extension()
    return x.new_empty((*x.shape[:-1], w_i8.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("simpletuner_cute_attention::qwen4_router_topk", mutates_args=())
def qwen4_router_topk(logits: Tensor, norm_topk_prob: bool) -> tuple[Tensor, Tensor]:
    with torch.cuda.device(logits.device):
        return _int8_extension().router_topk_256_8(logits.contiguous(), norm_topk_prob)


@qwen4_router_topk.register_fake
def _fake_router_topk(logits, norm_topk_prob):
    if logits.is_cuda and _hopper(logits.device):
        _int8_extension()
    m = logits.shape[0]
    return (
        logits.new_empty((m, 8), dtype=logits.dtype),
        logits.new_empty((m, 8), dtype=torch.int64),
    )


@torch.library.custom_op("simpletuner_cute_attention::qwen4_hc_norm_inject", mutates_args=())
def qwen4_hc_norm_inject(
    x: Tensor, norm_w: Tensor, inj_w: Tensor, inj_s: Tensor | None, eps: float
) -> tuple[Tensor, Tensor]:
    with torch.cuda.device(x.device):
        return _int8_extension().hc_norm_inject(
            x.contiguous(),
            norm_w.contiguous(),
            inj_w.contiguous(),
            inj_s.reshape(-1).contiguous() if inj_s is not None else None,
            eps,
        )


@qwen4_hc_norm_inject.register_fake
def _fake_hc_norm_inject(x, norm_w, inj_w, inj_s, eps):
    if x.is_cuda and _hopper(x.device):
        _int8_extension()
    return torch.empty_like(x), x.new_empty((x.shape[0], 4))
