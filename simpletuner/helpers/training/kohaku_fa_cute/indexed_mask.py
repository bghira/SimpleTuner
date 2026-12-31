"""Build bitsets directly from Qwen4's selected compressed groups."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(groups, counts, positions, words, queries, selected, keys, stride_b, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(counts + row)
    group = tl.load(groups + row * selected + slot, mask=slot < selected, other=-1)
    # The last slot covers the incomplete group outside the top-k budget.
    group = tl.where(slot == selected, count // GROUP, group)
    rank = group * GROUP
    valid = (group >= 0) & (rank >= 0) & (rank < count) & (rank < keys)
    base = (row // queries) * stride_b
    address = row * ((keys + 31) // 32)
    key = tl.load(positions + base + rank, mask=valid, other=-1)
    visible = valid & (key >= 0) & (key < keys)
    bit = 1 << (key.to(tl.int32) & 31)
    # Combine bits sharing the first word. Padding can split one group across words.
    for j in tl.static_range(1, GROUP):
        idx = rank + j
        take = valid & (idx < count) & (idx < keys)
        other_key = tl.load(positions + base + idx, mask=take, other=-1)
        current = take & (other_key >= 0) & (other_key < keys)
        same = (other_key // 32 == key // 32) & visible
        extra = 1 << (other_key.to(tl.int32) & 31)
        bit = bit | tl.where(same & current, extra, 0)
        tl.atomic_or(words + address + other_key // 32, extra, mask=current & ~same, sem="relaxed")
    tl.atomic_or(words + address + key // 32, bit, mask=visible, sem="relaxed")


def pack(groups, counts, positions, group_size, keys):
    batch, queries, selected = groups.shape
    words = groups.new_zeros((batch, 1, queries, (keys + 31) // 32), dtype=torch.int32)
    grid = (batch * queries, triton.cdiv(selected + 1, 128))
    positions = positions.contiguous()
    _pack[grid](
        groups.contiguous(),
        counts.contiguous(),
        positions,
        words,
        queries,
        selected,
        keys,
        positions.stride(0),
        group_size,
        128,
    )
    return words
