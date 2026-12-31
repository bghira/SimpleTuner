"""Parallel chunk transforms and a bounded autograd graph for Qwen4's delta scan."""

from contextlib import nullcontext

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import l2norm
from transformers.utils import is_triton_available

from .kernels import use_metal

CHUNK_SIZE = 64


def use_metal_delta(x, key_width, value_width):
    return key_width == value_width == 128 and use_metal(x)


def _scan_buffers(key, value):
    # State and value gradients need FP32. Residuals only feed the autocast matrix products.
    state_shape = (*key.shape[:3], key.shape[-1], value.shape[-1])
    return value.new_empty(state_shape), key.new_empty(value.shape)


@torch.compiler.assume_constant_result
def _hopper_triton(device):
    if not is_triton_available():
        return False
    from .delta_kernel import is_hopper

    return is_hopper(device)


def _supports_fusion(q, k, v, g, beta):
    return (
        v.is_cuda
        and q.device == k.device == v.device == g.device == beta.device
        and q.shape[-1] == v.shape[-1] == 128
        and q.shape == k.shape
        and q.shape[:2] == v.shape[:2]
        and v.shape[2] % k.shape[2] == 0
        and beta.shape == g.shape == v.shape[:3]
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and beta.dtype in (torch.float32, torch.bfloat16)
        and (
            not torch.is_grad_enabled()
            or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16)
        )
        and _hopper_triton(v.device)
    )


def _recurrence(key, read, source, decay, saved, residual, grad=None):
    reverse = grad is not None
    if key.is_cuda and key.dtype == torch.bfloat16 and key.shape[-1] == source.shape[-1] == 128 and is_triton_available():
        from .delta_kernel import fused_scan

        fused_scan(key, read, source, decay, saved, residual, grad)
        return

    state = torch.zeros_like(saved[:, :, 0])
    chunks = [x.unbind(2) for x in (key, read, source, decay, saved, residual)]
    if reverse:
        chunks.append(grad.unbind(2))
        chunks = [reversed(parts) for parts in chunks]
    for k, w, v, d, before, out, *ds in zip(*chunks, strict=True):
        before.copy_(state)
        prediction = w @ state.to(w.dtype)
        delta = v.to(state.dtype) + prediction if reverse else v - prediction
        out.copy_(delta)
        update = k.transpose(-1, -2) @ delta.to(k.dtype)
        state = state * d + ds[0] - update if reverse else state * d + update


@torch.library.custom_op("simpletuner_qwen4::delta_scan", mutates_args=())
def _scan(key: Tensor, read: Tensor, value: Tensor, decay: Tensor) -> tuple[Tensor, Tensor]:
    # Only prediction and state update are serial. Each chunk's output projection runs in parallel.
    states, residuals = _scan_buffers(key, value)
    _recurrence(key, read, value, decay, states, residuals)
    return states, residuals


@_scan.register_fake
def _scan_fake(key, read, value, decay):
    return _scan_buffers(key, value)


@torch.library.custom_op("simpletuner_qwen4::delta_scan_backward", mutates_args=())
def _scan_backward(
    key: Tensor, read: Tensor, decay: Tensor, states: Tensor, residuals: Tensor, grad_states: Tensor, grad_residuals: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # Forward: r = value - read @ state, next = decay * state + key.T @ r.
    # Its adjoint scans in reverse with key and read exchanged. Batch the remaining products.
    grad_next = torch.empty_like(states)
    grad_value = states.new_empty(residuals.shape)
    _recurrence(read, key, grad_residuals, decay, grad_next, grad_value, grad_states)
    grad_decay = (grad_next * states).sum((-1, -2), keepdim=True)
    grad_key = residuals @ grad_next.to(key.dtype).transpose(-1, -2)
    grad_read = -grad_value.to(read.dtype) @ states.to(read.dtype).transpose(-1, -2)
    return grad_key, grad_read, grad_value, grad_decay


@_scan_backward.register_fake
def _backward_fake(key, read, decay, states, residuals, grad_states, grad_residuals):
    return (
        key.new_empty(key.shape),
        read.new_empty(read.shape),
        states.new_empty(residuals.shape),
        decay.new_empty(decay.shape),
    )


def _save_scan(ctx, inputs, output):
    key, read, _, decay = inputs
    ctx.save_for_backward(key, read, decay, *output)


def _backward(ctx, grad_states, grad_residuals):
    return _scan_backward(*ctx.saved_tensors, grad_states, grad_residuals)


_scan.register_autograd(_backward, setup_context=_save_scan)


def chunk_gated_delta_rule(query, key, value, g, beta, *, kernels=None):
    """Qwen4's normalized, uncached rule. Keep solves and recurrent state in FP32."""
    chunk = CHUNK_SIZE
    batch, length, heads, width = value.shape
    if use_metal_delta(value, key.shape[-1], width):
        from .metal_delta import recurrent_delta

        q = l2norm(query.float()) * (key.shape[-1] ** -0.5)
        return recurrent_delta(q, l2norm(key.float()), value, g, beta)

    group = heads // key.shape[2]
    padding = -length % chunk
    decay = g.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
    if padding:
        decay = F.pad(decay, (0, padding))
    prefix = decay.unflatten(2, (-1, chunk)).cumsum(-1)
    use_cute = kernels is not None and query.shape[-1] == key.shape[-1] == width == 128
    fused = _supports_fusion(query, key, value, g, beta)
    if fused:
        query, key, value = (x if x.stride()[-2:] == (128, 1) else x.contiguous() for x in (query, key, value))
        chunks = _prepare_fused(query, key, value, beta.contiguous(), prefix, use_cute)
    else:
        chunks = _prepare(query, key, value, beta, prefix, kernels if use_cute else None, group, padding)
    writes, damped, values, query_read, system, intra = chunks
    if use_cute:
        values = kernels.gdn_solve(system, values)
        read = kernels.gdn_solve(system, damped)
    elif fused and batch * heads * prefix.shape[2] > 8:
        # PyTorch switches to batched TRSM above eight systems.
        values = _blocked_solve(system, values, False)
        read = _blocked_solve(system, damped, False)
    else:
        values = torch.linalg.solve_triangular(system, values, upper=False, unitriangular=True)
        read = torch.linalg.solve_triangular(system, damped, upper=False, unitriangular=True)
    read = read.to(writes.dtype)
    decay = prefix[..., -1].exp()[..., None, None]
    if fused:
        save = torch.is_grad_enabled() and any(x.requires_grad for x in (writes, read, values, query_read, intra, decay))
        return _project(writes, read, values, decay, query_read, intra, length, save)[0]
    states, residuals = _scan(writes, read, values, decay)
    output = query_read @ states + intra @ residuals
    return output.reshape(batch, heads, -1, width)[:, :, :length].transpose(1, 2).to(value.dtype).contiguous()


def _prepare(query, key, value, beta, prefix, kernels, group, padding):
    chunk = CHUNK_SIZE
    if group > 1:
        query, key = (x.repeat_interleave(group, dim=2) for x in (query, key))
    q, k, v, rate = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format) for x in (query, key, value, beta)
    ]
    normalize = kernels.gdn_l2_norm if kernels is not None else l2norm
    q = normalize(q) * (q.shape[-1] ** -0.5)
    k = normalize(k)
    if padding:
        q, k, v = [F.pad(x, (0, 0, 0, padding)) for x in (q, k, v)]
        rate = F.pad(rate, (0, padding))
    values = v * rate.unsqueeze(-1)
    weighted = k * rate.unsqueeze(-1)
    q, k, weighted, values = (x.unflatten(2, (-1, chunk)) for x in (q, k, weighted, values))
    future = torch.ones((chunk, chunk), device=q.device, dtype=torch.bool).triu(1)
    factors = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).masked_fill(future, -torch.inf).exp()
    system = (weighted @ k.transpose(-1, -2)) * factors
    scores = q @ k.transpose(-1, -2)
    intra = scores * factors
    damped = weighted * prefix.exp().unsqueeze(-1)
    query_read = q * prefix.exp().unsqueeze(-1)
    writes = k * (prefix[..., -1:] - prefix).exp().unsqueeze(-1)
    return writes.to(scores.dtype), damped, values, query_read, system, intra


def _chunk_buffers(q, k, v, beta, prefix, cute):
    chunk = prefix.shape[-1]
    shape = (*prefix.shape, v.shape[-1])
    square = (*prefix.shape, chunk)
    return (
        v.new_empty(shape),
        prefix.new_empty(shape),
        prefix.new_empty(shape),
        v.new_empty(shape),
        prefix.new_empty(square),
        v.new_empty(square),
    )


@torch.library.custom_op("simpletuner_qwen4::delta_prepare", mutates_args=())
def _prepare_fused(
    q: Tensor, k: Tensor, v: Tensor, beta: Tensor, prefix: Tensor, cute: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    from .delta_chunk import transform

    chunks = _chunk_buffers(q, k, v, beta, prefix, cute)
    transform(q, k, v, beta, prefix, cute, chunks)
    return chunks


_prepare_fused.register_fake(_chunk_buffers)


def _save_chunks(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:-1])
    ctx.cute = inputs[-1]


@torch.library.custom_op("simpletuner_qwen4::delta_prepare_backward", mutates_args=())
def _prepare_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    prefix: Tensor,
    cute: bool,
    write: Tensor,
    damped: Tensor,
    values: Tensor,
    query: Tensor,
    system: Tensor,
    intra: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    from .delta_chunk import transform

    grads = (
        v.new_empty(v.shape),
        v.new_empty(v.shape),
        v.new_empty(v.shape),
        beta.new_empty(beta.shape),
        torch.empty_like(prefix),
    )
    chunks = tuple(x.contiguous() for x in (write, damped, values, query, system, intra))
    transform(q, k, v, beta, prefix, cute, chunks, grads)
    dq, dk, dv, dbeta, dp = grads
    group = v.shape[2] // k.shape[2]
    if group > 1:
        dq, dk = (x.unflatten(2, (-1, group)).sum(3, dtype=x.dtype) for x in (dq, dk))
    return dq, dk, dv, dbeta, dp


@_prepare_backward.register_fake
def _prepare_backward_fake(q, k, v, beta, prefix, cute, *grads):
    return tuple(x.new_empty(x.shape) for x in (q, k, v, beta, prefix))


def _chunk_grad(ctx, *grads):
    return (*_prepare_backward(*ctx.saved_tensors, ctx.cute, *grads), None)


_prepare_fused.register_autograd(_chunk_grad, setup_context=_save_chunks)


def _project_buffers(key, read, value, decay, query, intra, length, save):
    output = key.new_empty((key.shape[0], length, key.shape[1], value.shape[-1]))
    if save:
        return output, *_scan_buffers(key, value)
    return output, value.new_empty(0), key.new_empty(0)


@torch.library.custom_op("simpletuner_qwen4::delta_scan_projected", mutates_args=())
def _project(
    key: Tensor, read: Tensor, value: Tensor, decay: Tensor, query: Tensor, intra: Tensor, length: int, save: bool
) -> tuple[Tensor, Tensor, Tensor]:
    from .delta_kernel import fused_scan

    output, states, residuals = _project_buffers(key, read, value, decay, query, intra, length, save)
    fused_scan(
        key,
        read,
        value,
        decay,
        states if save else None,
        residuals if save else None,
        grad=None,
        query=query,
        intra=intra,
        output=output,
    )
    return output, states, residuals


_project.register_fake(_project_buffers)


def _save_projection(ctx, inputs, output):
    key, read, _, decay, query, intra, _, _ = inputs
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(*output[1:])
    ctx.save_for_backward(key, read, decay, *output[1:], query, intra)


def _projection_grad_buffers(key, read, decay, states, residuals, query, intra, grad):
    return (
        key.new_empty(key.shape),
        read.new_empty(read.shape),
        states.new_empty(residuals.shape),
        torch.empty_like(decay),
        torch.empty_like(query),
        torch.empty_like(intra),
    )


@torch.library.custom_op("simpletuner_qwen4::delta_scan_projected_backward", mutates_args=())
def _project_backward(
    key: Tensor, read: Tensor, decay: Tensor, states: Tensor, residuals: Tensor, query: Tensor, intra: Tensor, grad: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    from .delta_kernel import fused_scan, projection_grads

    grads = _projection_grad_buffers(key, read, decay, states, residuals, query, intra, grad)
    grad_next = torch.empty_like(states)
    grad = grad.contiguous()
    fused_scan(read, key, None, decay, grad_next, grads[2], grad, query=query, intra=intra)
    projection_grads(states, residuals, grad, grad_next, grads)
    return grads


_project_backward.register_fake(_projection_grad_buffers)


def _projection_grad(ctx, grad, _states, _residuals):
    return (*_project_backward(*ctx.saved_tensors, grad), None, None)


_project.register_autograd(_projection_grad, setup_context=_save_projection)


def register_gdn_solve(op, *, fp32_backward):
    """The unit-lower solve and its transposed adjoint share the same implementation."""

    @op.register_fake
    def fake(system, rhs, transpose):
        return rhs.new_empty(rhs.shape)

    def setup(ctx, inputs, output):
        ctx.save_for_backward(inputs[0], output)

    def backward(ctx, grad):
        system, result = ctx.saved_tensors
        drhs = op(system, grad, True)
        dsystem = None
        if ctx.needs_input_grad[0]:
            with torch.autocast("cuda", enabled=False) if fp32_backward else nullcontext():
                dsystem = -(drhs @ result.transpose(-1, -2)).tril(-1)
        return dsystem, drhs, None

    op.register_autograd(backward, setup_context=setup)


@torch.library.custom_op("simpletuner_qwen4::delta_solve", mutates_args=())
def _blocked_solve(system: Tensor, rhs: Tensor, transpose: bool) -> Tensor:
    from .delta_kernel import solve

    return solve(system, rhs, transpose)


register_gdn_solve(_blocked_solve, fp32_backward=False)
