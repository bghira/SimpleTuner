"""BF16 mixed-precision Gated DeltaNet scan for the 128-wide Qwen4 heads."""

import torch
import triton
import triton.language as tl


def is_hopper(device):
    return torch.version.hip is None and torch.cuda.get_device_capability(device) == (9, 0)


@triton.jit
def _scan_kernel(
    Key,
    Read,
    Source,
    Decay,
    Grad,
    Saved,
    Residual,
    Query,
    Intra,
    Output,
    length,
    heads,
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
        index = chunks - step - 1 if REVERSE else step
        i = head * chunks + index
        w = tl.load(Read + i * CHUNK * WIDTH + matrix)
        k = tl.load(Key + i * CHUNK * WIDTH + matrix)
        d = tl.load(Decay + i)
        if Query is not None:
            q = tl.load(Query + i * CHUNK * WIDTH + matrix)
            scores = tl.load(Intra + i * CHUNK * CHUNK + rows[:, None] * CHUNK + rows[None, :])
            t = index * CHUNK + rows
            token = (head // heads * length + t) * heads + head % heads
            offset = token[:, None] * WIDTH + cols[None, :]
        if REVERSE and Query is not None:
            dy = tl.load(Grad + offset, mask=t[:, None] < length, other=0.0)
            src = tl.dot(tl.trans(scores), dy).to(tl.bfloat16).to(tl.float32)
            ds = tl.dot(tl.trans(q), dy).to(tl.bfloat16).to(tl.float32)
        else:
            src = tl.load(Source + i * CHUNK * WIDTH + tile)
        if Saved is not None:
            tl.store(Saved + i * WIDTH * WIDTH + state_tile, state)
        # Match autocast GEMM rounding before the FP32 state update.
        prediction = tl.dot(w, state.to(tl.bfloat16)).to(tl.bfloat16).to(tl.float32)
        delta = src + prediction if REVERSE else src - prediction
        if Residual is not None:
            tl.store(Residual + i * CHUNK * WIDTH + tile, delta)
        if Output is not None:
            past = tl.dot(q, state.to(tl.bfloat16)).to(tl.bfloat16)
            current = tl.dot(scores, delta.to(tl.bfloat16)).to(tl.bfloat16)
            tl.store(Output + offset, past + current, mask=t[:, None] < length)
        update = tl.dot(tl.trans(k), delta.to(tl.bfloat16)).to(tl.bfloat16).to(tl.float32)
        if REVERSE:
            if Query is None:
                ds = tl.load(Grad + i * WIDTH * WIDTH + state_tile)
            state = state * d + ds - update
        else:
            state = state * d + update


def fused_scan(key, read, source, decay, state, residual, grad, *, query=None, intra=None, output=None):
    reverse = grad is not None
    b, h, chunks, chunk, width = key.shape
    hopper = query is not None or is_hopper(key.device)
    # At 32 heads, four tiles per head cover an H100 with a single wave.
    block = 32 if hopper and b * h >= 32 else 16
    stages = 3 if hopper and (query is not None or block == 32) else 2
    _scan_kernel[(b * h, width // block)](
        key.contiguous(),
        read.contiguous(),
        source.contiguous() if source is not None else None,
        decay.contiguous(),
        grad.contiguous() if reverse else None,
        state,
        residual,
        query,
        intra,
        output,
        (grad if reverse else output).shape[1] if query is not None else 0,
        h,
        chunks,
        chunk,
        width,
        reverse,
        block,
        # Keep the decay multiplication separate from the update, as in PyTorch.
        num_warps=4,
        num_stages=stages,
        enable_fp_fusion=False,
    )


@triton.jit
def chunk_offsets(length, chunks, heads):
    pid = tl.program_id(0).to(tl.int64)
    h = pid % heads
    batch = pid // heads // chunks
    i = pid // heads % chunks
    chunk = (batch * heads + h) * chunks + i
    rows = tl.arange(0, 64)
    t = i * 64 + rows
    token = (batch * length + t) * heads + h
    tile = rows[:, None] * 128 + tl.arange(0, 128)[None, :]
    return batch, h, chunk, t, token, tile


@triton.jit
def _projection_grads(States, Residuals, Grad, Next, Value, DK, DW, DD, DQ, DS, length, heads, chunks):
    # The reverse scan provides d(state_next) and d(value). Compute the
    # remaining four matrix products while the two FP32 states are resident.
    _, _, i, t, token, offset = chunk_offsets(length, chunks, heads)
    rows = tl.arange(0, 64)
    cols = tl.arange(0, 128)
    tile = i * 64 * 128 + offset
    square = i * 128 * 128 + cols[:, None] * 128 + cols[None, :]
    dy = tl.load(Grad + token[:, None] * 128 + cols[None, :], mask=t[:, None] < length, other=0.0)
    r = tl.load(Residuals + tile)
    tl.store(DS + i * 64 * 64 + rows[:, None] * 64 + rows[None, :], tl.dot(dy, tl.trans(r)))
    state = tl.load(States + square)
    tl.store(DQ + tile, tl.dot(dy, tl.trans(state.to(tl.bfloat16))))
    dv = tl.load(Value + tile)
    tl.store(DW + tile, tl.dot(-dv.to(tl.bfloat16), tl.trans(state.to(tl.bfloat16))))
    grad_next = tl.load(Next + square)
    tl.store(DK + tile, tl.dot(r, tl.trans(grad_next.to(tl.bfloat16))))
    tl.store(DD + i, tl.sum(state * grad_next))


def projection_grads(states, residuals, grad, grad_next, grads):
    dk, dw, dv, dd, dq, ds = grads
    b, h, n = states.shape[:3]
    _projection_grads[(b * h * n,)](
        states, residuals, grad, grad_next, dv, dk, dw, dd, dq, ds, grad.shape[1], h, n, enable_fp_fusion=False
    )


@triton.jit
def _solve_kernel(System, RHS, Result, TRANSPOSE: tl.constexpr):
    # Match batched FP32 TRSM. Subtract a dot product per preceding block,
    # then use forward substitution within the eight current rows.
    batch = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, 8)
    cols = tl.arange(0, 128)
    matrix = System + batch * 64 * 64
    source = RHS + batch * 64 * 128
    output = Result + batch * 64 * 128
    for block in range(8):
        row = 63 - block * 8 - rows if TRANSPOSE else block * 8 + rows
        rhs = tl.load(source + row[:, None] * 128 + cols[None, :])
        for prev in tl.range(0, block, num_stages=3):
            dot = tl.full((8, 128), 0.0, tl.float32)
            for j in tl.static_range(8):
                col = (7 - prev) * 8 + j if TRANSPOSE else prev * 8 + j
                w = tl.load(matrix + (col * 64 + row if TRANSPOSE else row * 64 + col))
                x = tl.load(output + col * 128 + cols)
                dot = tl.fma(w[:, None], x[None, :], dot)
            rhs -= dot
        for j in tl.static_range(8):
            col = 63 - block * 8 - j if TRANSPOSE else block * 8 + j
            x = tl.sum(tl.where(rows[:, None] == j, rhs, 0.0), 0)
            tl.store(output + col * 128 + cols, x)
            if j < 7:
                w = tl.load(matrix + (col * 64 + row if TRANSPOSE else row * 64 + col))
                rhs = tl.fma(-w[:, None], x[None, :], rhs)


def solve(system, rhs, transpose):
    result = rhs.new_empty(rhs.shape)
    _solve_kernel[(system.numel() // (64 * 64),)](
        system.contiguous(), rhs.contiguous(), result, transpose, num_warps=1, num_stages=1, enable_fp_fusion=False
    )
    return result
