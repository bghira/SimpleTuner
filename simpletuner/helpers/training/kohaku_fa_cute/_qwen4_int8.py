"""W8A16 and dynamic W8A8 grouped expert projections, with row or group scales."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

from ._qwen4_kernels import _tiles

_ALLOCATOR_SET = False


def _ensure_triton_allocator():
    global _ALLOCATOR_SET
    if not _ALLOCATOR_SET:
        def _alloc(size: int, alignment: int, stream: int):
            return torch.empty(size, device="cuda", dtype=torch.int8)

        triton.set_allocator(_alloc)
        _ALLOCATOR_SET = True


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
    max_tiles,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    B: tl.constexpr,
    BK: tl.constexpr,
    GATE: tl.constexpr,
    DX: tl.constexpr,
    SAVE: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    GRID: tl.constexpr = N // B
    if pid < tl.load(tiles + max_tiles) * GRID:
        entry = tl.load(tiles + pid // GRID)
        e = entry % 256
        start = tl.load(ends + e - 1, e > 0, 0)
        end = tl.load(ends + e)
        height = tl.cdiv(end - start, BM)
        local = (entry // 256 - start) // BM * GRID + pid % GRID
        col = local // height * B
        rows = start + local % height * BM + tl.arange(0, BM)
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
        acc = tl.full((B, BM), 0.0, tl.float32)
        if GATE:
            acc2 = tl.full((B, BM), 0.0, tl.float32)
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


@triton.jit
def _quant_per_row_kernel(X, Out, Scale, M, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    cols = tl.arange(0, BK)
    cmask = cols < K
    mask = rmask[:, None] & cmask[None, :]
    x = tl.load(X + rows[:, None] * K + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.maximum(amax * (1.0 / 127.0), 1e-12)
    q = libdevice.rint(x * (1.0 / scale)[:, None])
    q = tl.maximum(tl.minimum(q, 127.0), -128.0).to(tl.int8)
    tl.store(Out + rows[:, None] * K + cols[None, :], q, mask=mask)
    tl.store(Scale + rows, scale, mask=rmask)


def quant_per_row(x: torch.Tensor, *, ext=None) -> tuple[torch.Tensor, torch.Tensor]:
    rows, k = x.shape
    if ext is not None and x.dtype == torch.bfloat16 and k % 8 == 0 and k <= 8192 and (rows <= 4096 or k <= 4096):
        return ext.quant_per_row(x)
    bk = triton.next_power_of_2(k)
    out = torch.empty((rows, k), device=x.device, dtype=torch.int8)
    scale = torch.empty((rows,), device=x.device, dtype=torch.float32)
    if k <= 512:
        bm, warps = 8, 4
    elif k <= 2048:
        bm, warps = 4, 4
    else:
        bm, warps = 2, 8
    _quant_per_row_kernel[(triton.cdiv(rows, bm),)](x, out, scale, rows, k, bm, bk, num_warps=warps)
    return out, scale


@triton.jit
def _w8a8_gemm_tma(
    a_desc,
    b_desc,
    a_s,
    b_s,
    out,
    M,
    N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    GROUP_M: tl.constexpr = 8
    num_pid_in_group = GROUP_M * grid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(grid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    row0 = pid_m * BM
    col0 = pid_n * BN
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K, BK):
        a = a_desc.load([row0, k])
        b = b_desc.load([col0, k])
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)

    rows = row0 + tl.arange(0, BM)
    cols = col0 + tl.arange(0, BN)
    xs = tl.load(a_s + rows, mask=rows < M, other=0.0)
    ws = tl.load(b_s + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = (acc.to(tl.float32) * (xs[:, None] * ws[None, :])).to(tl.bfloat16)
    tl.store(out + rows[:, None] * N + cols[None, :], y, mask=(rows[:, None] < M) & (cols[None, :] < N))


def mm_w8a8(
    x_i8: torch.Tensor,
    x_s: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    ext=None,
    blocks: int = 0,
) -> torch.Tensor:
    m, k = x_i8.shape
    n = w_i8.shape[0]
    ws = w_scale.reshape(-1)
    if (
        ext is not None
        and k % 128 == 0
        and n % 128 == 0
        and x_i8.data_ptr() % 16 == 0
        and w_i8.data_ptr() % 16 == 0
    ):
        sm_count = blocks or torch.cuda.get_device_properties(x_i8.device).multi_processor_count
        return ext.int8_gemm(x_i8, w_i8, x_s, ws, sm_count)
    _ensure_triton_allocator()
    out = torch.empty((m, n), device=x_i8.device, dtype=torch.bfloat16)
    if m <= 1024:
        bm, bn, bk, nw, ns = 64, 128, 128, 4, 4
    else:
        bm, bn, bk, nw, ns = 128, 128, 128, 4, 3
    a_desc = TensorDescriptor.from_tensor(x_i8, [bm, bk])
    b_desc = TensorDescriptor.from_tensor(w_i8, [bn, bk])
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _w8a8_gemm_tma[grid](
        a_desc,
        b_desc,
        x_s,
        ws,
        out,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        num_warps=nw,
        num_stages=ns,
    )
    return out


def linear_w8a8(x: torch.Tensor, w_i8: torch.Tensor, w_scale: torch.Tensor, *, ext=None, blocks: int = 0) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.reshape(-1, k).contiguous()
    x_i8, x_s = quant_per_row(x_2d, ext=ext)
    out = mm_w8a8(x_i8, x_s, w_i8, w_scale, ext=ext, blocks=blocks)
    return out.view(*orig_shape[:-1], w_i8.shape[0])


@triton.jit
def _w8a8_gate_up(
    a_i8,
    a_s,
    q_desc,
    w_s,
    indices,
    ends,
    tiles,
    out,
    max_tiles,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    GRID: tl.constexpr = N // BN
    if pid < tl.load(tiles + max_tiles) * GRID:
        entry = tl.load(tiles + pid // GRID)
        e = entry % 256
        start = tl.load(ends + e - 1, e > 0, 0)
        end = tl.load(ends + e)
        height = tl.cdiv(end - start, BM)
        local = (entry // 256 - start) // BM * GRID + pid % GRID
        col = local // height * BN
        rows = start + local % height * BM + tl.arange(0, BM)
        cols = col + tl.arange(0, BN)
        row_mask = rows < end
        src = tl.load(indices + rows, row_mask, 0).to(tl.int32) // 8
        stride: tl.constexpr = 2 * N

        acc_g = tl.zeros((BM, BN), dtype=tl.int32)
        acc_u = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(0, K, BK):
            kk = k + tl.arange(0, BK)
            x = tl.load(a_i8 + src[:, None] * K + kk[None, :], row_mask[:, None], 0)
            wg = q_desc.load([e * stride + col, k])
            wu = q_desc.load([e * stride + N + col, k])
            acc_g = tl.dot(x, tl.trans(wg), acc_g, out_dtype=tl.int32)
            acc_u = tl.dot(x, tl.trans(wu), acc_u, out_dtype=tl.int32)

        xs = tl.load(a_s + src, row_mask, 0.0)
        sg = tl.load(w_s + e * stride + cols).to(tl.float32)
        su = tl.load(w_s + e * stride + N + cols).to(tl.float32)
        g = acc_g.to(tl.float32) * (xs[:, None] * sg[None, :])
        u = acc_u.to(tl.float32) * (xs[:, None] * su[None, :])
        sig = g / (1.0 + libdevice.exp(-g))
        tl.store(out + rows[:, None] * N + cols[None, :], (sig * u).to(tl.bfloat16), row_mask[:, None])


@triton.jit
def _w8a8_down(
    a_desc,
    a_s,
    q_desc,
    w_s,
    ends,
    tiles,
    out,
    max_tiles,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    GRID: tl.constexpr = N // BN
    if pid < tl.load(tiles + max_tiles) * GRID:
        entry = tl.load(tiles + pid // GRID)
        e = entry % 256
        start = tl.load(ends + e - 1, e > 0, 0)
        end = tl.load(ends + e)
        height = tl.cdiv(end - start, BM)
        local = (entry // 256 - start) // BM * GRID + pid % GRID
        col = local // height * BN
        row0 = start + local % height * BM
        rows = row0 + tl.arange(0, BM)
        cols = col + tl.arange(0, BN)
        row_mask = rows < end

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(0, K, BK):
            x = a_desc.load([row0, k])
            w = q_desc.load([e * N + col, k])
            acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)

        xs = tl.load(a_s + rows, row_mask, 0.0)
        ws = tl.load(w_s + e * N + cols).to(tl.float32)
        y = acc.to(tl.float32) * (xs[:, None] * ws[None, :])
        tl.store(out + rows[:, None] * N + cols[None, :], y.to(tl.bfloat16), row_mask[:, None])


def schedule(ends, total: int = 65536, bm: int = 128):
    max_tiles = (total + bm - 1) // bm + 256
    tiles = ends.new_empty(max_tiles + 1)
    _tiles[(256,)](ends, tiles, max_tiles, bm, num_warps=1)
    return tiles, max_tiles


def project(a, q, s, ends, tiles, perm=None, save=False, dx=False, *, bm: int = 128, max_tiles: int = 768):
    _ensure_triton_allocator()
    gate = perm is not None
    total = perm.shape[0] if gate else a.shape[0]
    k = a.shape[-1]
    n = q.shape[-1] if dx else q.shape[-2] // (2 if gate else 1)
    b = 256 if dx else 128
    out = a.new_empty((total, n))
    pre = a.new_empty((total if save else 0, 1024))
    desc = TensorDescriptor.from_tensor(q.view(-1, q.shape[-1]), [64, b] if dx else [b, 64])
    _w8[(max_tiles * (n // b),)](
        a,
        desc,
        s,
        perm,
        ends,
        tiles,
        out,
        pre,
        max_tiles,
        k,
        n,
        bm,
        b,
        64,
        gate,
        dx,
        save,
        q.numel() // s.numel(),
        num_warps=4 if bm < 64 else 8,
        num_stages=3,
    )
    return out, pre


def project_w8a8(
    hidden,
    gate_q,
    gate_s,
    down_q,
    down_s,
    perm,
    ends,
    tiles,
    *,
    bm: int,
    max_tiles: int,
    ext=None,
    blocks: int = 0,
    x_i8=None,
    x_s=None,
):
    _ensure_triton_allocator()
    total = perm.shape[0]
    if x_i8 is None or x_s is None:
        x_i8, x_s = quant_per_row(hidden, ext=ext)
    activated = hidden.new_empty((total, 512), dtype=torch.bfloat16)
    g_desc = TensorDescriptor.from_tensor(gate_q.view(-1, 2048), [128, 128])
    _w8a8_gate_up[(max_tiles * 4,)](
        x_i8,
        x_s,
        g_desc,
        gate_s,
        perm,
        ends,
        tiles,
        activated,
        max_tiles,
        2048,
        512,
        bm,
        128,
        128,
        num_warps=4 if bm <= 64 else 8,
        num_stages=3,
    )
    act_i8, act_s = quant_per_row(activated, ext=ext)
    rows = hidden.new_empty((total, 2048), dtype=torch.bfloat16)
    if ext is not None and bm == 128 and act_i8.data_ptr() % 16 == 0 and down_q.data_ptr() % 16 == 0:
        sm_count = blocks or torch.cuda.get_device_properties(hidden.device).multi_processor_count
        ext.down_int8(act_i8, act_s, down_q, down_s.reshape(-1), ends, tiles, rows, sm_count, max_tiles)
        return rows, hidden.new_empty((0, 1024))
    bn_d = 128 if bm <= 64 else 256
    a_desc = TensorDescriptor.from_tensor(act_i8, [bm, 128])
    d_desc = TensorDescriptor.from_tensor(down_q.view(-1, 512), [bn_d, 128])
    _w8a8_down[(max_tiles * (2048 // bn_d),)](
        a_desc,
        act_s,
        d_desc,
        down_s,
        ends,
        tiles,
        rows,
        max_tiles,
        512,
        2048,
        bm,
        bn_d,
        128,
        num_warps=4 if bm <= 64 else 8,
        num_stages=4,
    )
    return rows, hidden.new_empty((0, 1024))
