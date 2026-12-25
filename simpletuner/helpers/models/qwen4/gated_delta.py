"""Parallel chunk transforms and a bounded autograd graph for Qwen4's delta scan."""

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
    if group > 1:
        query, key = (x.repeat_interleave(group, dim=2) for x in (query, key))
    padding = -length % chunk
    q, k, v, decay, rate = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format) for x in (query, key, value, g, beta)
    ]
    use_cute = kernels is not None and q.shape[-1] == k.shape[-1] == width == 128
    normalize = kernels.gdn_l2_norm if use_cute else l2norm
    q = normalize(q) * (q.shape[-1] ** -0.5)
    k = normalize(k)
    if padding:
        q, k, v = [F.pad(x, (0, 0, 0, padding)) for x in (q, k, v)]
        rate, decay = (F.pad(x, (0, padding)) for x in (rate, decay))
    values = v * rate.unsqueeze(-1)
    weighted = k * rate.unsqueeze(-1)
    q, k, weighted, values = (x.unflatten(2, (-1, chunk)) for x in (q, k, weighted, values))
    prefix = decay.unflatten(2, (-1, chunk)).cumsum(-1)
    future = torch.ones((chunk, chunk), device=q.device, dtype=torch.bool).triu(1)
    factors = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).masked_fill(future, -torch.inf).exp()
    system = (weighted @ k.transpose(-1, -2)) * factors
    scores = q @ k.transpose(-1, -2)
    intra = scores * factors
    damped = weighted * prefix.exp().unsqueeze(-1)
    if use_cute:
        values = kernels.gdn_solve(system, values)
        read = kernels.gdn_solve(system, damped)
    else:
        values = torch.linalg.solve_triangular(system, values, upper=False, unitriangular=True)
        read = torch.linalg.solve_triangular(system, damped, upper=False, unitriangular=True)
    query_read = q * prefix.exp().unsqueeze(-1)
    writes = k * (prefix[..., -1:] - prefix).exp().unsqueeze(-1)
    states, residuals = _scan(writes.to(scores.dtype), read.to(scores.dtype), values, prefix[..., -1].exp()[..., None, None])
    output = query_read @ states + intra @ residuals
    return output.reshape(batch, heads, -1, width)[:, :, :length].transpose(1, 2).to(value.dtype).contiguous()
