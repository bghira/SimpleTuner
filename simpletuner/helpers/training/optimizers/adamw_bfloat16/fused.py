"""Fused CUDA update for contiguous, device-resident AdamWBF16 parameters."""

import torch
import triton
import triton.language as tl


@triton.jit
def _round(value, seed, thread, lane, counter):
    # Match ATen's CUDA randint grid-stride order. A Philox draw supplies four lanes.
    zero = tl.full(thread.shape, 0, tl.int32)
    a, b, c, d = tl.philox(seed, counter, zero, thread, zero)
    bits = tl.where(lane < 2, tl.where(lane == 0, a, b), tl.where(lane == 2, c, d))
    rounded = (value.to(tl.uint32, bitcast=True) + (bits & 65535)) & 0xFFFF0000
    return tl.where(value != value, value, rounded.to(tl.float32, bitcast=True))


@triton.jit
def _bf16(value):
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["seed", "n", "stride", "draws"])
def _update(
    P,
    Grad,
    Shift,
    Avg,
    Sq,
    n,
    seed,
    stride,
    draws,
    beta1,
    alpha1,
    beta2,
    alpha2,
    scale,
    eps,
    decay,
    CLEAR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    p = tl.load(P + i, valid, 0).to(tl.float32)
    g = tl.load(Grad + i, valid, 0).to(tl.float32)
    shift = tl.load(Shift + i, valid, 0).to(tl.float32)
    avg = tl.load(Avg + i, valid, 0).to(tl.float32)
    sq = tl.load(Sq + i, valid, 0).to(tl.float32)
    thread = i % stride
    lane = (i // stride) % 4
    counter = i // stride // 4

    # Preserve eager BF16 storage boundaries and the operation order of addcmul and addcdiv.
    avg = _round(tl.fma(g, alpha1, _bf16(avg * beta1)), seed, thread, lane, counter)
    sq = _bf16(tl.fma(g * g, alpha2, _bf16(sq * beta2)))
    denom = _bf16(_bf16(tl.sqrt_rn(sq)) + eps)
    shift = _round(tl.fma(tl.div_rn(avg, denom), scale, shift), seed, thread, lane, counter + draws)
    updated = _round(p + shift, seed, thread, lane, counter + 2 * draws)
    shift = _round(shift + _bf16(p - updated), seed, thread, lane, counter + 3 * draws)
    if decay > 0:
        shift = tl.fma(-decay, updated, shift)
    tl.store(Avg + i, avg, valid)
    tl.store(Sq + i, sq, valid)
    tl.store(Shift + i, shift, valid)
    tl.store(P + i, updated, valid)
    if CLEAR:
        tl.store(Grad + i, 0, valid)


def fused_step(p, grad, state, seed, beta1, beta2, lr, eps, decay, zero_grad):
    tensors = (p, grad, state["shift"], state["exp_avg"], state["exp_avg_sq"])
    if not all(
        t.is_contiguous() and t.dtype == p.dtype and t.device == p.device and t.shape == p.shape for t in tensors[2:]
    ):
        raise ValueError("Fused AdamWBF16 requires contiguous state matching its parameter.")
    n = p.numel()
    if not n:
        return
    # ATen launches groups of 256 threads, capped at the device's resident thread count.
    props = torch.cuda.get_device_properties(p.device)
    stride = min(triton.cdiv(n, 256) * 256, props.multi_processor_count * props.max_threads_per_multi_processor)
    draws = triton.cdiv(n, 4 * stride)
    scale = -lr * (1 - beta2 ** state["step"]) ** 0.5
    with torch.cuda.device(p.device):
        _update[(triton.cdiv(n, 512),)](
            *tensors,
            n,
            seed,
            stride,
            draws,
            beta1,
            1 - beta1,
            beta2,
            1 - beta2,
            scale,
            eps,
            decay,
            CLEAR=zero_grad,
            BLOCK=512,
            enable_fp_fusion=False,
        )
    torch.autograd.graph.increment_version((p, *tensors[2:]))
    if zero_grad:
        torch.autograd.graph.increment_version(grad)
