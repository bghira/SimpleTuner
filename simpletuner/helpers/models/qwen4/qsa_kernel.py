"""Hopper TMA causal block-sparse attention and fused indexer for no-grad Qwen4 indexed attention."""

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _fused_indexer_scores_kernel(
    Q,
    k_desc,
    Complete,
    Out,
    L_q,
    G,
    G_pad,
    scale,
    q_s0,
    q_s1,
    q_s2,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)
    q0 = pid_m * BM
    g0 = pid_n * BN

    qs = q0 + tl.arange(0, BM)
    q_valid = qs < L_q
    comp = tl.load(Complete + b * L_q + qs, mask=q_valid, other=0)
    max_comp = tl.max(comp, axis=0)

    gs = g0 + tl.arange(0, BN)
    g_valid = gs < G
    out_ptr = Out + (b * L_q + qs[:, None]) * G + gs[None, :]
    if g0 >= max_comp:
        tl.store(
            out_ptr,
            tl.full((BM, BN), -float("inf"), dtype=Out.dtype.element_ty),
            mask=q_valid[:, None] & g_valid[None, :],
        )
        return

    k_tile = k_desc.load([(b * G_pad + g0).to(tl.int32), 0])
    k_t = tl.trans(k_tile)
    d = tl.arange(0, D)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h in tl.static_range(H):
        q_tile = tl.load(
            Q + b * q_s0 + qs[:, None] * q_s1 + h * q_s2 + d[None, :],
            mask=q_valid[:, None],
            other=0.0,
        )
        s = tl.dot(q_tile, k_t)
        acc += tl.maximum(s, 0.0)
    acc = acc * scale
    vis = gs[None, :] < comp[:, None]
    res = tl.where(vis, acc, -float("inf"))
    tl.store(out_ptr, res.to(Out.dtype.element_ty), mask=q_valid[:, None] & g_valid[None, :])


def supports_fused_indexer(index_q: torch.Tensor, index_k: torch.Tensor) -> bool:
    return (
        index_q.is_cuda
        and index_k.is_cuda
        and index_q.dtype == torch.bfloat16
        and index_k.dtype == torch.bfloat16
        and index_q.shape[-1] in (64, 128)
        and index_q.shape[-2] in (1, 2, 4, 8)
        and torch.cuda.get_device_capability(index_q.device) >= (9, 0)
    )


@torch.library.custom_op("simpletuner_qwen4::fused_indexer_select", mutates_args=())
def _fused_indexer_select_op(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    counts: torch.Tensor,
    budget: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from simpletuner.helpers.training.kohaku_fa_cute._qwen4_int8 import _ensure_triton_allocator

    _ensure_triton_allocator()

    batch, length, n_heads, dim = index_q.shape
    total_groups = index_k.shape[1]
    limit = budget // group_size
    out_k = min((counts.shape[1] - 1) // group_size, limit)

    valid = counts[:, 1:].masked_fill(counts.diff(dim=1) == 0, 0).to(torch.int32).contiguous()
    complete = (valid // group_size).to(torch.int32).contiguous()

    if out_k == 0:
        return valid.new_empty((batch, length, 0), dtype=torch.int32), valid

    out_groups = valid.new_empty((batch, length, out_k), dtype=torch.int32)
    inv_sqrt = 1.0 / math.sqrt(dim)
    step = 2048
    k_contig = index_k.contiguous()

    for start in range(0, length, step):
        end = min(length, start + step)
        q_len = end - start
        comp_tile = complete[:, start:end].contiguous()
        if end // group_size <= limit:
            cand = torch.arange(out_k, device=counts.device, dtype=torch.int32)
            out_groups[:, start:end] = cand.masked_fill(cand >= comp_tile.unsqueeze(-1), -1)
            continue

        max_groups = min(total_groups, max(limit, end // group_size))
        q_tile = index_q[:, start:end].contiguous()
        k_causal = k_contig[:, :max_groups].contiguous()
        g_pad = max_groups
        if (batch > 1 and max_groups % 128 != 0) or max_groups < 128:
            g_pad = max(128, triton.cdiv(max_groups, 128) * 128)
            k_causal = F.pad(k_causal, (0, 0, 0, g_pad - max_groups))
        scores = torch.empty((batch, q_len, max_groups), device=index_q.device, dtype=torch.bfloat16)
        k_desc = TensorDescriptor.from_tensor(k_causal.view(batch * g_pad, dim), [128, dim])
        _fused_indexer_scores_kernel[(triton.cdiv(q_len, 64), triton.cdiv(max_groups, 128), batch)](
            q_tile,
            k_desc,
            comp_tile,
            scores,
            q_len,
            max_groups,
            g_pad,
            inv_sqrt,
            q_tile.stride(0),
            q_tile.stride(1),
            q_tile.stride(2),
            BM=64,
            BN=128,
            D=dim,
            H=n_heads,
            num_warps=4,
            num_stages=2,
        )
        vals, idx = torch.topk(scores, out_k, dim=-1, sorted=False)
        out_groups[:, start:end] = idx.masked_fill(vals.isinf(), -1).to(torch.int32)

    return out_groups, valid


@_fused_indexer_select_op.register_fake
def _fused_indexer_select_fake(index_q, index_k, counts, budget, group_size):
    batch, length = index_q.shape[:2]
    out_k = min((counts.shape[1] - 1) // group_size, budget // group_size)
    return (
        counts.new_empty((batch, length, out_k), dtype=torch.int32),
        counts.new_empty((batch, length), dtype=torch.int32),
    )


def fused_indexer_select(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    counts: torch.Tensor,
    budget: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fused_indexer_select_op(index_q, index_k, counts, int(budget), int(group_size))


@triton.jit
def _qsa_bs64_tma_kernel(
    Q,
    k_desc,
    v_desc,
    Words,
    Out,
    H_kv,
    L_q,
    L_k_pad,
    W_stride,
    scale,
    q_s0,
    q_s1,
    q_s2,
    o_s0,
    o_s1,
    o_s2,
    GROUP_H: tl.constexpr,
    Q_PER_CTA: tl.constexpr,
    D: tl.constexpr,
    NS: tl.constexpr,
    WS: tl.constexpr,
):
    # Launch the longest (trailing) query blocks first to minimize wave-tail imbalance.
    q_blk = ((tl.num_programs(0) - 1) - tl.program_id(0)).to(tl.int64)
    bh_kv = tl.program_id(1).to(tl.int64)
    b = bh_kv // H_kv
    h_kv = bh_kv % H_kv
    h_q_base = h_kv * GROUP_H

    q_start = q_blk * Q_PER_CTA
    BM: tl.constexpr = Q_PER_CTA * GROUP_H
    row_id = tl.arange(0, BM)
    q_off = row_id // GROUP_H
    h_off = row_id % GROUP_H
    q_idx = q_start + q_off
    h_idx = h_q_base + h_off
    q_valid = q_idx < L_q

    d = tl.arange(0, D)
    q_tile = tl.load(
        Q + b * q_s0 + h_idx[:, None] * q_s1 + q_idx[:, None] * q_s2 + d[None, :],
        mask=q_valid[:, None],
        other=0.0,
    )

    q_small = q_start + tl.arange(0, Q_PER_CTA)
    q_small_valid = q_small < L_q
    words_base = Words + b * (L_q * W_stride) + q_small * W_stride

    qk_scale = scale * 1.4426950408889634
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)

    col64 = tl.arange(0, 64)
    bit_idx = (col64 & 31).to(tl.uint32)
    is_hi = col64 >= 32
    # Causal visibility guarantees all visible keys have physical index <= query index
    # even with arbitrary padding, because positions is monotonically increasing.
    n_k_blocks64 = tl.cdiv(tl.minimum(W_stride * 32, q_start + Q_PER_CTA), 64)
    kv_row_base = (bh_kv * L_k_pad).to(tl.int32)

    for kb64 in tl.range(n_k_blocks64, num_stages=NS, warp_specialize=WS):
        k_row = (kv_row_base + kb64 * 64).to(tl.int32)
        k_tile = k_desc.load([k_row, 0])
        w_idx0 = kb64 * 2
        w_idx1 = w_idx0 + 1
        w0 = tl.load(words_base + w_idx0, mask=q_small_valid & (w_idx0 < W_stride), other=0).to(tl.uint32)
        w1 = tl.load(words_base + w_idx1, mask=q_small_valid & (w_idx1 < W_stride), other=0).to(tl.uint32)
        w_sel = tl.where(is_hi[None, :], w1[:, None], w0[:, None])
        vis_q = ((w_sel >> bit_idx[None, :]) & 1) != 0
        vis = tl.reshape(tl.broadcast_to(vis_q[:, None, :], (Q_PER_CTA, GROUP_H, 64)), (BM, 64))

        qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale
        qk = tl.where(vis, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        alpha = tl.math.exp2(m_i - m_safe)
        p = tl.math.exp2(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_tile = v_desc.load([k_row, 0])
        acc = tl.dot(p.to(tl.bfloat16), v_tile, acc)
        m_i = m_ij

    out = tl.where((l_i > 0.0)[:, None], acc / tl.maximum(l_i, 1e-30)[:, None], 0.0)
    tl.store(
        Out + b * o_s0 + h_idx[:, None] * o_s1 + q_idx[:, None] * o_s2 + d[None, :],
        out.to(tl.bfloat16),
        mask=q_valid[:, None],
    )


@triton.jit
def _pack_fp8_kv(
    K,
    V,
    K8,
    VT8,
    KS,
    VS,
    Valid,
    scale,
    length,
    padded,
    heads,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    BLOCK: tl.constexpr,
    D: tl.constexpr,
):
    bh = tl.program_id(1).to(tl.int64)
    b, h = bh // heads, bh % heads
    t = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, D)
    valid = tl.load(Valid + b * length + t, mask=t < length, other=0) > 0
    mask = valid[:, None]
    k = tl.load(K + b * ks0 + h * ks1 + t[:, None] * ks2 + d[None, :], mask=mask, other=0).to(tl.float32)
    v = tl.load(V + b * vs0 + h * vs1 + t[:, None] * vs2 + d[None, :], mask=mask, other=0).to(tl.float32)
    ks = tl.maximum(tl.max(tl.abs(k), 1) / 448.0, 1e-8)
    vs = tl.maximum(tl.max(tl.abs(v), 1) / 448.0, 1e-8)
    pos = bh * padded + t
    # Fold the attention scale and log2(e) into K once for all query heads.
    tl.store(KS + pos, ks * (scale * 1.4426950408889634))
    tl.store(VS + pos, vs)
    tl.store(K8 + pos[:, None] * D + d[None, :], (k / ks[:, None]).to(tl.float8e4nv))
    tl.store(VT8 + (bh * D + d[:, None]) * padded + t[None, :], tl.trans((v / vs[:, None]).to(tl.float8e4nv)))


@triton.jit
def _active_kv_blocks(Words, Blocks, queries, stride, ROWS: tl.constexpr, CHUNK: tl.constexpr):
    tile = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    row = tile * ROWS + tl.arange(0, ROWS)
    out = Blocks + (batch * tl.num_programs(0) + tile) * (stride // 4 + 1)
    limit = tile * ROWS // 128 + 1
    count = 0
    # A block is empty only when every query in this tile excludes all 128 keys.
    for start in range(0, limit, CHUNK):
        col = start * 4 + tl.arange(0, CHUNK * 4)
        offset = (batch * queries + row[:, None]) * stride + col[None, :]
        w = tl.load(Words + offset, mask=(row[:, None] < queries) & (col[None, :] < stride), other=0)
        active_words = tl.max((w != 0).to(tl.int32), axis=0)
        active = tl.max(tl.reshape(active_words, (CHUNK, 4)), axis=1)
        indices = count + tl.cumsum(active, axis=0)
        tl.store(out + indices, start + tl.arange(0, CHUNK), mask=active != 0)
        count += tl.sum(active, axis=0)
    # Use the contiguous loop unless the list can skip more than one in five blocks.
    tl.store(out, tl.where(count * 5 < limit * 4, count, -1))


@triton.jit
def _qsa_bs128_fp8_tma_kernel(
    Q,
    k_desc,
    vt_desc,
    K_s,
    V_s,
    Tiles,
    Words,
    Out,
    H_kv,
    L_q,
    L_k_pad,
    W_stride,
    q_s0,
    q_s1,
    q_s2,
    o_s0,
    o_s1,
    o_s2,
    GROUP_H: tl.constexpr,
    Q_PER_CTA: tl.constexpr,
    D: tl.constexpr,
    COMPACT: tl.constexpr,
):
    q_blk = ((tl.num_programs(0) - 1) - tl.program_id(0)).to(tl.int64)
    bh_kv = tl.program_id(1).to(tl.int64)
    b = bh_kv // H_kv
    h_kv = bh_kv % H_kv
    h_q_base = h_kv * GROUP_H

    q_start = q_blk * Q_PER_CTA
    if Tiles is not None:
        tile_row = Tiles + (b * tl.num_programs(0) + q_blk) * (W_stride // 4 + 1)
        kept = tl.load(tile_row)
        # Each launch owns a disjoint set of query tiles.
        if (kept >= 0) != COMPACT:
            return
        if COMPACT:
            n_k_blocks = kept.to(tl.int64)

    if not COMPACT:
        n_k_blocks = q_start // 128 + 1

    BM: tl.constexpr = Q_PER_CTA * GROUP_H
    row_id = tl.arange(0, BM)
    q_off = row_id // GROUP_H
    h_off = row_id % GROUP_H
    q_idx = q_start + q_off
    h_idx = h_q_base + h_off
    q_valid = q_idx < L_q

    d = tl.arange(0, D)
    q_bf = tl.load(
        Q + b * q_s0 + h_idx[:, None] * q_s1 + q_idx[:, None] * q_s2 + d[None, :],
        mask=q_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    q_amax = tl.maximum(tl.max(tl.abs(q_bf), axis=1), 1e-8)
    q_sc = q_amax / 448.0
    q_fp8 = (q_bf / q_sc[:, None]).to(tl.float8e4nv)

    q_small = tl.minimum(q_start + tl.arange(0, Q_PER_CTA), L_q - 1)
    words_base = Words + (b * L_q + q_small) * W_stride

    w_i = tl.zeros((BM,), dtype=tl.float32)
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)

    col = tl.arange(0, 128)
    bit_idx = (col & 31).to(tl.uint32)
    kv_row_base = (bh_kv * L_k_pad).to(tl.int32)
    vt_row_base = (bh_kv * D).to(tl.int32)

    # Wider mask tiles need two pipeline stages to fit H100 shared memory.
    for slot in tl.range(n_k_blocks, num_stages=3 if GROUP_H >= 8 else 2, warp_specialize=True):
        if COMPACT:
            kb = tl.load(tile_row + slot + 1).to(tl.int64)
        else:
            kb = slot
        k_off = (kb * 128).to(tl.int32)
        k_tile = k_desc.load([kv_row_base + k_off, 0])
        w_idx0 = kb * 4
        w0 = tl.load(words_base + w_idx0 + 0).to(tl.uint32)
        w1 = tl.load(words_base + w_idx0 + 1).to(tl.uint32)
        w2 = tl.load(words_base + w_idx0 + 2).to(tl.uint32)
        w3 = tl.load(words_base + w_idx0 + 3).to(tl.uint32)
        w_lo = tl.where(col[None, :] >= 32, w1[:, None], w0[:, None])
        w_hi = tl.where(col[None, :] >= 96, w3[:, None], w2[:, None])
        w_sel = tl.where(col[None, :] >= 64, w_hi, w_lo)
        vis_q = ((w_sel >> bit_idx[None, :]) & 1) != 0
        vis = tl.reshape(tl.broadcast_to(vis_q[:, None, :], (Q_PER_CTA, GROUP_H, 128)), (BM, 128))

        pos = (kv_row_base + k_off).to(tl.int64) + col
        ks = tl.load(K_s + pos)
        qk = tl.dot(q_fp8, tl.trans(k_tile)) * ks[None, :]
        qk = tl.where(vis, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        alpha = tl.math.exp2((m_i - m_safe) * q_sc)
        p = tl.math.exp2(tl.fma(qk, q_sc[:, None], -(m_safe * q_sc)[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_sc_tile = tl.load(V_s + pos)
        pv_w = p * v_sc_tile[None, :]
        w_prev = w_i * alpha
        w_ij = tl.maximum(w_prev, tl.max(pv_w, axis=1))
        inv_w = 1.0 / tl.maximum(w_ij, 1e-30)
        # An empty block must leave the accumulator bitwise unchanged when other queries visit it.
        acc_scale = tl.where(w_prev == w_ij, 1.0, w_prev * inv_w)
        acc = acc * acc_scale[:, None]

        vt_tile = vt_desc.load([vt_row_base, k_off])
        p_fp8 = (pv_w * (inv_w * 448.0)[:, None]).to(tl.float8e4nv)
        acc = tl.dot(p_fp8, tl.trans(vt_tile), acc)
        m_i = m_ij
        w_i = w_ij

    out_scale = tl.where(l_i > 0.0, (w_i * (1.0 / 448.0)) / tl.maximum(l_i, 1e-30), 0.0)
    out = (acc * out_scale[:, None]).to(tl.bfloat16)
    tl.store(
        Out + b * o_s0 + h_idx[:, None] * o_s1 + q_idx[:, None] * o_s2 + d[None, :],
        out,
        mask=q_valid[:, None],
    )


def supports_qsa_tma(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    if not (q.is_cuda and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16):
        return False
    if q.shape[2] != k.shape[2]:
        return False
    if torch.cuda.get_device_capability(q.device) < (9, 0):
        return False
    h_q, h_kv, dim = q.shape[1], k.shape[1], q.shape[-1]
    if h_q % h_kv != 0 or dim not in (128, 256):
        return False
    group_h = h_q // h_kv
    return group_h in (1, 2, 4, 8, 16, 32)


@torch.library.custom_op("simpletuner_qwen4::indexed_attention_tma", mutates_args=())
def _indexed_attention_tma_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    groups: torch.Tensor,
    counts: torch.Tensor,
    positions: torch.Tensor,
    group_size: int,
    scale: float,
) -> torch.Tensor:
    from simpletuner.helpers.training.kohaku_fa_cute import _ops
    from simpletuner.helpers.training.kohaku_fa_cute._qwen4_int8 import _ensure_triton_allocator

    _ensure_triton_allocator()

    b, h_q, l_q, d = q.shape
    h_kv, l_k = k.shape[1], k.shape[2]
    group_h = h_q // h_kv

    if l_q >= 2048 and group_h <= 16:
        q_per_cta = 128 // group_h
        nw, ns, ws = 8, 2, True
    else:
        q_per_cta = 64 // group_h
        nw, ns, ws = 4, 3, False

    if q.stride(-1) != 1:
        q = q.contiguous()
    use_fp8 = l_q >= 16384 and group_h <= 16 and d == 256
    l_k_pad = triton.cdiv(l_k, 128) * 128 if use_fp8 else l_k
    counts = counts.contiguous()
    # Align the mask with the four words read per 128-key TMA tile.
    words = _ops.pack_groups(groups, counts, positions, group_size, l_k_pad)
    out = torch.empty_like(q)
    if use_fp8:
        pack = 32
        n_tiles = triton.cdiv(l_q, q_per_cta)
        k_fp8 = torch.empty((b * h_kv * l_k_pad, d), device=q.device, dtype=torch.float8_e4m3fn)
        vt_fp8 = torch.empty((b * h_kv * d, l_k_pad), device=q.device, dtype=torch.float8_e4m3fn)
        k_sc = torch.empty((b * h_kv, l_k_pad), device=q.device, dtype=torch.float32)
        v_sc = torch.empty_like(k_sc)
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.stride(-1) != 1:
            v = v.contiguous()
        _pack_fp8_kv[(l_k_pad // pack, b * h_kv)](
            k,
            v,
            k_fp8,
            vt_fp8,
            k_sc,
            v_sc,
            counts,
            scale,
            l_k,
            l_k_pad,
            h_kv,
            *k.stride()[:3],
            *v.stride()[:3],
            pack,
            d,
            num_warps=4,
        )
        tiles = None
        if l_q >= 65536 and group_h >= 8:
            tiles = words.new_empty((b, n_tiles, l_k_pad // 128 + 1))
            _active_kv_blocks[(n_tiles, b)](words, tiles, l_q, words.shape[-1], q_per_cta, 128, num_warps=8)
        k_desc = TensorDescriptor.from_tensor(k_fp8, [128, d])
        vt_desc = TensorDescriptor.from_tensor(vt_fp8, [d, 128])
        modes = (False, True) if tiles is not None else (False,)
        for compact in modes:
            _qsa_bs128_fp8_tma_kernel[(n_tiles, b * h_kv)](
                q,
                k_desc,
                vt_desc,
                k_sc,
                v_sc,
                tiles,
                words,
                out,
                h_kv,
                l_q,
                l_k_pad,
                words.shape[-1],
                q.stride(0),
                q.stride(1),
                q.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                group_h,
                q_per_cta,
                d,
                compact,
                num_warps=8,
                num_stages=3,
            )
        return out

    rem = l_k % 64
    if rem:
        pad = 64 - rem
        k_pad = F.pad(k.contiguous(), (0, 0, 0, pad))
        v_pad = F.pad(v.contiguous(), (0, 0, 0, pad))
        l_k_pad = l_k + pad
    else:
        k_pad = k.contiguous()
        v_pad = v.contiguous()
        l_k_pad = l_k

    k_desc = TensorDescriptor.from_tensor(k_pad.view(b * h_kv * l_k_pad, d), [64, d])
    v_desc = TensorDescriptor.from_tensor(v_pad.view(b * h_kv * l_k_pad, d), [64, d])
    _qsa_bs64_tma_kernel[(triton.cdiv(l_q, q_per_cta), b * h_kv)](
        q,
        k_desc,
        v_desc,
        words,
        out,
        h_kv,
        l_q,
        l_k_pad,
        words.shape[-1],
        scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        group_h,
        q_per_cta,
        d,
        ns,
        ws,
        num_warps=nw,
    )
    return out


@_indexed_attention_tma_op.register_fake
def _indexed_attention_tma_fake(q, k, v, groups, counts, positions, group_size, scale):
    return torch.empty_like(q)


def indexed_attention_tma(q, k, v, groups, counts, positions, *, group_size=4, scale=None):
    return _indexed_attention_tma_op(
        q,
        k,
        v,
        groups,
        counts,
        positions,
        int(group_size),
        float(q.shape[-1] ** -0.5 if scale is None else scale),
    )
