"""Dense BF16 image attention on a full H100 SXM."""

from copy import deepcopy

import torch


def is_full_h100(properties):
    return (
        properties.name == "NVIDIA H100 80GB HBM3"
        and (properties.major, properties.minor) == (9, 0)
        and properties.multi_processor_count == 132
        and properties.total_memory >= 79_000_000_000
    )


def eligible(device, mode, causal, masked, layouts, configuration, kv_configuration, vector, base_vector):
    """Match the static part of the native cache key. Lengths are dynamic."""
    if (
        causal
        or masked
        or mode not in ("forward", "backward")
        or vector != 8
        or base_vector != 8
        or layouts[0][0] != torch.bfloat16
        or layouts[0][1][0] not in (1, 4, 8, 16, 32)
        or layouts[0][1][1:] != (24, -1, 64)
        or any(layouts[i][:2] != layouts[0][:2] for i in (1, 2, 7))
        or configuration != (64, 64, 4, True, mode == "backward", True, True)
        or kv_configuration != (64, 64, 4, True, True, True, True)
    ):
        return False
    return is_full_h100(torch.cuda.get_device_properties(device))


def complete_tiles(program, mode):
    complete = deepcopy(program)
    owners = (complete,) if mode == "forward" else (complete.query, complete.keyvalue)
    for owner in owners:
        owner.full_visibility = True
        owner.full_copies = True
    if mode == "backward":
        # Each KV warpgroup consumes the same query statistics for all 64 keys.
        # Stage them once per tile alongside the two WGMMA products.
        complete.keyvalue.stage_statistics = True
    return complete


def partial_tiles(program, mode):
    """Keep bounds on all memory accesses when the last tile is partial."""
    partial = deepcopy(program)
    owners = (partial,) if mode == "forward" else (partial.query, partial.keyvalue)
    for owner in owners:
        owner.image_tail = True
    if mode == "backward":
        partial.keyvalue.stage_statistics = True
    return partial
