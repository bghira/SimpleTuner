"""Expand selected Qwen4 groups directly into a query tile's visibility mask."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_groups(
    groups, counts, positions, mask, queries, selected, length, stride_b, GROUP: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = offset // GROUP
    count = tl.load(counts + row)
    # The last slot holds the incomplete causal group outside the top-k budget.
    group = tl.load(groups + row * selected + slot, mask=slot < selected, other=-1)
    group = tl.where(slot == selected, count // GROUP, group)
    rank = group * GROUP + offset % GROUP
    valid = (rank >= 0) & (rank < count)
    base = (row // queries).to(tl.int64) * stride_b
    key = tl.load(positions + base + rank, mask=valid, other=-1)
    tl.store(mask + row.to(tl.int64) * length + key, 1, mask=valid & (key >= 0) & (key < length))


def _empty_mask(groups, counts, positions, group_size, length):
    return groups.new_empty((*groups.shape[:2], length), dtype=torch.bool)


@torch.library.custom_op("simpletuner_qwen4::selection_mask", mutates_args=())
def selection_mask(
    groups: torch.Tensor, counts: torch.Tensor, positions: torch.Tensor, group_size: int, length: int
) -> torch.Tensor:
    batch, queries, selected = groups.shape
    mask = _empty_mask(groups, counts, positions, group_size, length).zero_()
    grid = (batch * queries, triton.cdiv((selected + 1) * group_size, 256))
    _scatter_groups[grid](
        groups.contiguous(),
        counts.contiguous(),
        positions,
        mask.view(torch.uint8),
        queries,
        selected,
        length,
        positions.stride(0),
        group_size,
        256,
    )
    return mask


selection_mask.register_fake(_empty_mask)
