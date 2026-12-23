"""BF16 mixed-precision Gated DeltaNet scan for the 128-wide Qwen4 heads."""

import triton
import triton.language as tl


@triton.jit
def _scan_kernel(
    Key,
    Read,
    Source,
    Decay,
    Grad,
    Saved,
    Residual,
    chunks,
    CHUNK: tl.constexpr,
    WIDTH: tl.constexpr,
    REVERSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    rows = tl.arange(0, CHUNK)
    inner = tl.arange(0, WIDTH)
    tile = rows[:, None] * WIDTH + cols[None, :]
    matrix = rows[:, None] * WIDTH + inner[None, :]
    state_tile = inner[:, None] * WIDTH + cols[None, :]
    state = tl.full((WIDTH, BLOCK), 0.0, tl.float32)
    for step in range(chunks):
        i = head * chunks + (chunks - step - 1 if REVERSE else step)
        src = tl.load(Source + i * CHUNK * WIDTH + tile)
        w = tl.load(Read + i * CHUNK * WIDTH + matrix)
        k = tl.load(Key + i * CHUNK * WIDTH + matrix)
        d = tl.load(Decay + i)
        tl.store(Saved + i * WIDTH * WIDTH + state_tile, state)
        # Match autocast GEMM rounding before the FP32 state update.
        prediction = tl.dot(w, state.to(tl.bfloat16)).to(tl.bfloat16).to(tl.float32)
        delta = src + prediction if REVERSE else src - prediction
        tl.store(Residual + i * CHUNK * WIDTH + tile, delta)
        update = tl.dot(tl.trans(k), delta.to(tl.bfloat16)).to(tl.bfloat16).to(tl.float32)
        if REVERSE:
            ds = tl.load(Grad + i * WIDTH * WIDTH + state_tile)
            state = state * d + ds - update
        else:
            state = state * d + update


def fused_scan(key, read, source, decay, state, residual, grad):
    block = 16
    reverse = grad is not None
    b, h, chunks, chunk, width = source.shape
    _scan_kernel[(b * h, width // block)](
        key.contiguous(),
        read.contiguous(),
        source.contiguous(),
        decay.contiguous(),
        grad.contiguous() if reverse else None,
        state,
        residual,
        chunks,
        chunk,
        width,
        reverse,
        block,
        # Keep the decay multiplication separate from the update, as in PyTorch.
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
