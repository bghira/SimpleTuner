"""Build bitsets directly from Qwen4's selected compressed groups."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(groups, counts, positions, words, queries, selected, keys, stride_b, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = offset // GROUP
    count = tl.load(counts + row)
    group = tl.load(groups + row * selected + slot, mask=slot < selected, other=-1)
    # The last slot covers the incomplete group outside the top-k budget.
    group = tl.where(slot == selected, count // GROUP, group)
    rank = group * GROUP + offset % GROUP
    valid = (group >= 0) & (rank >= 0) & (rank < count) & (rank < keys)
    base = (row // queries) * stride_b
    key = tl.load(positions + base + rank, mask=valid, other=-1)
    visible = valid & (key >= 0) & (key < keys)
    index = row * ((keys + 31) // 32) + key // 32
    # Distinct groups may share a word. Repeated indices are idempotent.
    bit = 1 << (key.to(tl.int32) & 31)
    tl.atomic_or(words + index, bit, mask=visible, sem="relaxed")


def pack(groups, counts, positions, group_size, keys):
    batch, queries, selected = groups.shape
    words = groups.new_zeros((batch, 1, queries, (keys + 31) // 32), dtype=torch.int32)
    grid = (batch * queries, triton.cdiv((selected + 1) * group_size, 256))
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
        256,
    )
    return words
