"""Qwen4's independent 64-token BF16 chunks, before the two FP32 triangular solves."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .delta_kernel import chunk_offsets


@triton.jit
def _lanes(x, CUTE: tl.constexpr):
    # Match the warp reduction in the selected normalization kernel. CuTe loads
    # four stripes, while torch.sum vectorizes four adjacent FP32 elements.
    if CUTE:
        lanes = tl.permute(tl.reshape(x, (64, 4, 32)), (0, 2, 1))
    else:
        lanes = tl.reshape(x, (64, 32, 4))
    even, odd = tl.split(tl.reshape(lanes, (64, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return a, b, c, d


@triton.jit
def _row_sum(x, CUTE: tl.constexpr):
    a, b, c, d = _lanes(x, CUTE)
    partial = a + b + c + d
    if CUTE:
        return tl.sum(partial, 1)
    left, right = tl.split(tl.reshape(partial, (64, 16, 2)))
    return tl.sum(left, 1) + tl.sum(right, 1)


@triton.jit
def _norm_grad(x, inv, grad, CUTE: tl.constexpr):
    if CUTE:
        a, b, c, d = _lanes(x, True)
        da, db, dc, dd = _lanes(grad, True)
        dot = tl.sum(tl.fma(d, dd, tl.fma(c, dc, tl.fma(b, db, a * da))), 1)
        proj = dot * inv * inv * inv
        return tl.fma(grad, inv[:, None], -x * proj[:, None])
    dot = _row_sum(x * grad, False)
    half = x * (-0.5 * dot * (inv * inv * inv))[:, None]
    return grad * inv[:, None] + half + half


@triton.jit
def _gram(x, k):
    return tl.dot(x.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16))).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _load(X, stride, batch, t, head, length):
    cols = head * 128 + tl.arange(0, 128)
    offset = batch * stride[0] + t[:, None] * stride[1] + cols[None, :]
    return tl.load(X + offset, mask=t[:, None] < length, other=0.0).to(tl.float32)


@triton.jit
def _normalize(X, stride, batch, t, head, length, CUTE: tl.constexpr):
    x = _load(X, stride, batch, t, head, length)
    inv = tl.rsqrt(_row_sum(x * x, CUTE) + 1e-6)
    return x, inv, x * inv[:, None]


@triton.jit
def _chunk_kernel(
    inputs,
    outputs,
    Products,
    DPrefix,
    length,
    chunks,
    strides,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    CUTE: tl.constexpr,
):
    Q, K, V, Beta, Prefix = inputs
    Write, Damped, Values, QueryRead, System, Intra = outputs
    qs, ks, vs = strides
    batch, h, chunk, t, token, offset = chunk_offsets(length, chunks, HEADS)
    rows = tl.arange(0, 64)
    tile = chunk * 64 * 128 + offset
    p = tl.load(Prefix + chunk * 64 + rows)
    last = tl.load(Prefix + chunk * 64 + 63)
    beta = tl.load(Beta + token, mask=t < length, other=0.0).to(tl.float32)
    _, _, k = _normalize(K, ks, batch, t, h // GROUP, length, CUTE)
    w = k * beta[:, None]
    damp = libdevice.exp(p)
    end = libdevice.exp(last - p)
    if Products is None:
        tl.store(Damped + tile, w * damp[:, None])
        tl.store(Write + tile, k * end[:, None])
    square = chunk * 64 * 64 + rows[:, None] * 64 + rows[None, :]
    gram = _gram(w, k)
    lower = rows[:, None] >= rows[None, :]
    factors = libdevice.exp(tl.where(lower, p[:, None] - p[None, :], -float("inf")))
    if Products is None:
        tl.store(System + square, gram * factors)
    _, _, q = _normalize(Q, qs, batch, t, h // GROUP, length, CUTE)
    q = q * (128.0**-0.5)
    scores = _gram(q, k)
    if Products is None:
        v = _load(V, vs, batch, t, h, length)
        tl.store(QueryRead + tile, q * damp[:, None])
        tl.store(Intra + square, scores * factors)
        tl.store(Values + tile, v * beta[:, None])
    else:
        # Recompute both Gram matrices. Save only their four BF16 input gradients.
        ds = tl.load(System + square)
        di = tl.load(Intra + square).to(tl.float32)
        df = (ds * gram + di * scores) * factors
        dp = tl.sum(df, 1) - tl.sum(df, 0)
        ds_bf = (ds * factors).to(tl.bfloat16)
        di_bf = (di * factors).to(tl.bfloat16)
        tl.store(DPrefix + chunk * 64 + rows, dp)
        base = Products + (chunk * 4) * 64 * 128 + offset
        tl.store(base, tl.dot(di_bf, k.to(tl.bfloat16)))
        tl.store(base + 64 * 128, tl.dot(ds_bf, k.to(tl.bfloat16)))
        tl.store(base + 2 * 64 * 128, tl.dot(tl.trans(di_bf), q.to(tl.bfloat16)))
        tl.store(base + 3 * 64 * 128, tl.dot(tl.trans(ds_bf), w.to(tl.bfloat16)))


@triton.jit
def _input_grads(
    inputs,
    grads,
    Products,
    results,
    length,
    chunks,
    strides,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    CUTE: tl.constexpr,
):
    Q, K, V, Beta, Prefix = inputs
    Write, Damped, Values, QueryRead = grads
    DQ, DK, DV, DBeta, DPrefix = results
    qs, ks, vs = strides
    batch, h, chunk, t, token, offset = chunk_offsets(length, chunks, HEADS)
    rows = tl.arange(0, 64)
    tile = chunk * 64 * 128 + offset
    p = tl.load(Prefix + chunk * 64 + rows)
    last = tl.load(Prefix + chunk * 64 + 63)
    beta = tl.load(Beta + token, mask=t < length, other=0.0).to(tl.float32)

    out = token[:, None] * 128 + tl.arange(0, 128)[None, :]
    base = Products + (chunk * 4) * 64 * 128 + offset
    damp = libdevice.exp(p)
    xq, qinv, q = _normalize(Q, qs, batch, t, h // GROUP, length, CUTE)
    q = q * (128.0**-0.5)
    dqr = tl.load(QueryRead + tile).to(tl.float32)
    dq = dqr * damp[:, None] + tl.load(base).to(tl.float32)
    dxq = _norm_grad(xq, qinv, dq * (128.0**-0.5), CUTE)
    tl.store(DQ + out, dxq, mask=t[:, None] < length)
    dp = _row_sum(dqr * q, False) * damp
    xk, kinv, k = _normalize(K, ks, batch, t, h // GROUP, length, CUTE)
    w = k * beta[:, None]
    end = libdevice.exp(last - p)
    dd = tl.load(Damped + tile)
    dw = dd * damp[:, None] + tl.load(base + 64 * 128).to(tl.float32)
    dwrite = tl.load(Write + tile).to(tl.float32)
    dk = dwrite * end[:, None] + tl.load(base + 2 * 64 * 128).to(tl.float32)
    dk = dk + tl.load(base + 3 * 64 * 128).to(tl.float32) + dw * beta[:, None]
    dxk = _norm_grad(xk, kinv, dk, CUTE)
    tl.store(DK + out, dxk, mask=t[:, None] < length)
    v = _load(V, vs, batch, t, h, length)
    dv = tl.load(Values + tile)
    tl.store(DV + out, dv * beta[:, None], mask=t[:, None] < length)
    db = _row_sum(dv * v, False) + _row_sum(dw * k, False)
    tl.store(DBeta + token, db, mask=t < length)
    dend = _row_sum(dwrite * k, False) * end
    dp += _row_sum(dd * w, False) * damp - dend
    dp += tl.where(rows == 63, tl.sum(dend, 0), 0.0)
    dp += tl.load(DPrefix + chunk * 64 + rows)
    tl.store(DPrefix + chunk * 64 + rows, dp)


def transform(query, key, value, beta, prefix, cute, chunks, grads=None):
    batch, length, heads, _ = value.shape
    n = prefix.shape[2]
    strides = tuple(x.stride()[:2] for x in (query, key, value))
    args = (length, n, strides, heads, heads // key.shape[2], cute)
    inputs = (query, key, value, beta, prefix)
    grid = (batch * heads * n,)
    # Separate the matrix products from normalization in backward to avoid register spills.
    products = query.new_empty((grid[0], 4, 64, 128)) if grads is not None else None
    dp = grads[-1] if grads is not None else None
    _chunk_kernel[grid](inputs, chunks, products, dp, *args, num_warps=4, enable_fp_fusion=False)
    if grads is not None:
        _input_grads[grid](inputs, chunks[:4], products, grads, *args, num_warps=8, enable_fp_fusion=False)
