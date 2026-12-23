"""Device-resident expert tiling, direct token gather, SwiGLU and weighted reduction."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _tiles(ends, tiles):
    expert = tl.program_id(0)
    ids = tl.arange(0, 256)
    sizes = tl.load(ends + ids) - tl.load(ends + ids - 1, ids > 0, 0)
    counts = tl.cdiv(sizes, 128)
    base = tl.sum(tl.where(ids < expert, counts, 0), 0)
    start = tl.load(ends + expert - 1, expert > 0, 0)
    count = tl.cdiv(tl.load(ends + expert) - start, 128)
    for j in range(count):
        tl.store(tiles + base + j, (start + j * 128) * 256 + expert)
    if expert == 255:
        tl.store(tiles + 768, base + count)


@triton.jit
def _gate_up(hidden, weight, perm, ends, tiles, activated, pre, SAVE: tl.constexpr):
    pid = tl.program_id(0)
    if pid < tl.load(tiles + 768) * 4:
        entry = tl.load(tiles + pid // 4)
        expert = entry % 256
        start = tl.load(ends + expert - 1, expert > 0, 0)
        end = tl.load(ends + expert)
        # Schedule rows sharing a weight tile consecutively within this expert.
        height = tl.cdiv(end - start, 128)
        local = (entry // 256 - start) // 128 * 4 + pid % 4
        col = local // height * 128
        rows = start + local % height * 128 + tl.arange(0, 128)
        tokens = tl.load(perm + rows, rows < end, 0).to(tl.int32) // 8
        gate = tl.full((128, 128), 0.0, tl.float32)
        up = tl.full((128, 128), 0.0, tl.float32)
        for k in range(0, 2048, 64):
            offsets = tokens[:, None] * 2048 + k + tl.arange(0, 64)[None, :]
            x = tl.load(hidden + offsets, rows[:, None] < end, 0)
            a = weight.load([expert * 1024 + col, k])
            b = weight.load([expert * 1024 + 512 + col, k])
            gate = tl.dot(x, tl.trans(a), gate)
            up = tl.dot(x, tl.trans(b), up)
        g = gate.to(tl.bfloat16).to(tl.float32)
        u = up.to(tl.bfloat16).to(tl.float32)
        cols = col + tl.arange(0, 128)
        if SAVE:
            offsets = rows[:, None] * 1024 + cols[None, :]
            tl.store(pre + offsets, g, rows[:, None] < end)
            tl.store(pre + offsets + 512, u, rows[:, None] < end)
        silu = (g / (1.0 + libdevice.exp(-g))).to(tl.bfloat16).to(tl.float32)
        tl.store(activated + rows[:, None] * 512 + cols[None, :], silu * u, rows[:, None] < end)


def project(hidden, gate_up, perm, ends, save):
    # At most 512 full tiles plus one partial tile per expert. The last slot holds the count.
    tiles = ends.new_empty(769)
    _tiles[(256,)](ends, tiles, num_warps=1)
    activated = hidden.new_empty((65536, 512))
    pre = hidden.new_empty((65536 if save else 0, 1024))
    weight = TensorDescriptor.from_tensor(gate_up.view(-1, 2048), [128, 64])
    _gate_up[(768 * 4,)](hidden, weight, perm, ends, tiles, activated, pre, save, num_warps=8, num_stages=4)
    return activated, pre, tiles


@triton.jit
def _combine(rows, weights, inverse, out, COMPILED: tl.constexpr, DETERMINISTIC: tl.constexpr):
    token = tl.program_id(0) // 2
    cols = (tl.program_id(0) % 2) * 1024 + tl.arange(0, 1024)
    if COMPILED:
        slots = token * 8 + tl.arange(0, 8)
        indices = tl.load(inverse + slots)
        w = tl.load(weights + slots).to(tl.float32)
        values = tl.load(rows + cols[:, None] + indices[None, :] * 2048).to(tl.float32)
        product = (values * w[None, :]).to(tl.bfloat16).to(tl.float32)
        if DETERMINISTIC:
            # Deterministic Inductor pairs slots at distances 4, 2, 1.
            low, high = tl.split(tl.trans(tl.reshape(product, (1024, 2, 4)), 0, 2, 1))
            left, right = tl.split(tl.trans(tl.reshape(low + high, (1024, 2, 2)), 0, 2, 1))
            even, odd = tl.split(left + right)
            result = even + odd
        else:
            result = tl.sum(product, 1)
    else:
        result = tl.full((1024,), 0.0, tl.float32)
        for i in tl.static_range(4):
            pair = tl.full((1024,), 0.0, tl.float32)
            for offset in tl.static_range(0, 8, 4):
                slot = token * 8 + i + offset
                index = tl.load(inverse + slot)
                weight = tl.load(weights + slot).to(tl.float32)
                value = tl.load(rows + index * 2048 + cols).to(tl.float32)
                pair += (value * weight).to(tl.bfloat16).to(tl.float32)
            result += pair
    tl.store(out + token * 2048 + cols, result)


def combine(rows, weights, perm, compiled, *, deterministic=False):
    inverse = perm.new_empty(65536, dtype=torch.int32)
    inverse.scatter_(0, perm, torch.arange(65536, device=perm.device, dtype=torch.int32))
    out = rows.new_empty((8192, 2048))
    _combine[(8192 * 2,)](rows, weights, inverse, out, compiled, deterministic, num_warps=4)
    return out
