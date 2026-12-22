"""W8A16 grouped expert projections, with row or group scales."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

from ._qwen4_kernels import _tiles


@triton.jit
def _groups(q, s, rows, start, K: tl.constexpr, H: tl.constexpr, W: tl.constexpr, G: tl.constexpr):
    m = tl.arange(0, W // G)
    scales = tl.load(s + rows[:, None] * (K // G) + start // G + m[None, :])
    values = tl.reshape(q, (H, W // G, G)).to(tl.float32)
    return tl.reshape(values * scales[:, :, None], (H, W)).to(tl.bfloat16)


@triton.jit
def _w8(
    a,
    q,
    s,
    indices,
    ends,
    tiles,
    out,
    pre,
    K: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    BK: tl.constexpr,
    GATE: tl.constexpr,
    DX: tl.constexpr,
    SAVE: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    GRID: tl.constexpr = N // B
    if pid < tl.load(tiles + 768) * GRID:
        entry = tl.load(tiles + pid // GRID)
        e = entry % 256
        start = tl.load(ends + e - 1, e > 0, 0)
        end = tl.load(ends + e)
        height = tl.cdiv(end - start, 128)
        local = (entry // 256 - start) // 128 * GRID + pid % GRID
        col = local // height * B
        rows = start + local % height * 128 + tl.arange(0, 128)
        cols = col + tl.arange(0, B)
        if GATE:
            src = tl.load(indices + rows, rows < end, 0).to(tl.int32) // 8
        else:
            src = rows
        stride: tl.constexpr = 2 * N if GATE else N
        if not DX and GROUP == K:
            scale = tl.load(s + e * stride + cols).to(tl.float32)
            if GATE:
                scale2 = tl.load(s + e * stride + N + cols).to(tl.float32)
        # Put the decoded weight in the register operand of WGMMA.
        acc = tl.full((B, 128), 0.0, tl.float32)
        if GATE:
            acc2 = tl.full((B, 128), 0.0, tl.float32)
        for k in range(0, K, BK):
            kk = k + tl.arange(0, BK)
            x = tl.load(a + src[:, None] * K + kk[None, :], rows[:, None] < end, 0.0)
            if DX:
                tile = q.load([e * K + k, col])
                if GROUP == N:
                    mul = tl.load(s + e * K + kk).to(tl.float32)
                    w = tl.trans((tile.to(tl.float32) * mul[:, None]).to(tl.bfloat16))
                else:
                    w = tl.trans(_groups(tile, s, e * K + kk, col, N, BK, B, GROUP))
            else:
                tile = q.load([e * stride + col, k])
                if GROUP == K:
                    w = (tile.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
                else:
                    w = _groups(tile, s, e * stride + cols, k, K, B, BK, GROUP)
                if GATE:
                    tile2 = q.load([e * stride + N + col, k])
                    if GROUP == K:
                        w2 = (tile2.to(tl.float32) * scale2[:, None]).to(tl.bfloat16)
                    else:
                        w2 = _groups(tile2, s, e * stride + N + cols, k, K, B, BK, GROUP)
            acc = tl.dot(w, tl.trans(x), acc)
            if GATE:
                acc2 = tl.dot(w2, tl.trans(x), acc2)
        v = tl.trans(acc)
        offsets = rows[:, None] * N + cols[None, :]
        if GATE:
            u = tl.trans(acc2)
            g = v.to(tl.bfloat16).to(tl.float32)
            up = u.to(tl.bfloat16).to(tl.float32)
            if SAVE:
                raw = rows[:, None] * 1024 + cols[None, :]
                tl.store(pre + raw, g, rows[:, None] < end)
                tl.store(pre + raw + N, up, rows[:, None] < end)
            sig = (g / (1.0 + libdevice.exp(-g))).to(tl.bfloat16).to(tl.float32)
            tl.store(out + offsets, sig * up, rows[:, None] < end)
        else:
            tl.store(out + offsets, v, rows[:, None] < end)


def schedule(ends):
    tiles = ends.new_empty(769)
    _tiles[(256,)](ends, tiles, num_warps=1)
    return tiles


def project(a, q, s, ends, tiles, perm=None, save=False, dx=False):
    gate = perm is not None
    k = a.shape[-1]
    n = q.shape[-1] if dx else q.shape[-2] // (2 if gate else 1)
    b = 256 if dx else 128
    out = a.new_empty((65536, n))
    pre = a.new_empty((65536 if save else 0, 1024))
    desc = TensorDescriptor.from_tensor(q.view(-1, q.shape[-1]), [64, b] if dx else [b, 64])
    _w8[(768 * (n // b),)](
        a,
        desc,
        s,
        perm,
        ends,
        tiles,
        out,
        pre,
        k,
        n,
        b,
        64,
        gate,
        dx,
        save,
        q.numel() // s.numel(),
        num_warps=8,
        num_stages=3,
    )
    return out, pre
