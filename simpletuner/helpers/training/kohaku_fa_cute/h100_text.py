"""BF16 cross-attention with one text mask per image on H100 SXM."""

from copy import deepcopy

import torch

from .h100_image import is_full_h100


def eligible(device, mode, causal, layouts, configuration, kv_configuration, vector, base_vector):
    """Check the static fields shared by all calls to a cached program."""
    dtype, (batch, heads, length, width), _, _ = layouts[0]
    if (
        causal
        or mode not in ("forward", "backward")
        or vector != 8
        or base_vector != 8
        or dtype != torch.bfloat16
        or batch not in (1, 4, 8, 16, 32)
        or heads not in (6, 24)
        or (length, width) != (-1, 64)
        or any(layouts[i][:2] != layouts[0][:2] for i in (1, 2, 7))
        or layouts[3][0] != torch.bool
        or layouts[3][2][1:] != (0, 0, 1)
        or mode == "backward"
        and any(layouts[i][0] != dtype for i in (9, 10, 11))
        or configuration != (64, 64, 4, True, mode == "backward", True, True)
        or kv_configuration != (64, 64, 4, True, True, True, True)
    ):
        return False
    return is_full_h100(torch.cuda.get_device_properties(device))


def text_tiles(program, mode):
    text = deepcopy(program)
    query = text.attention if mode == "forward" else text.query
    query.key_padding = True
    if mode == "backward":
        # Each key row has a single owner. Apply visibility at the final
        # stores instead of checking it across every tile of image queries.
        kv = text.keyvalue
        kv.key_padding = True
        kv.masked = False
        kv.full_copies = True
        kv.stage_statistics = True
        kv.full_visibility = True
    return text


def compact_text_context(context, valid):
    """Group each prompt's valid tokens before the first K/V projection.

    Pass a [batch, slots, width] context and a boolean [batch, slots] mask.
    The returned context has the original shape, with a broadcastable SDPA
    mask. Use it across layers that share the same context. Only reorder
    tokens after any position-dependent operations. Supply the model's
    chosen null token and visibility before calling this helper.
    """
    if context.ndim != 3 or valid.shape != context.shape[:2]:
        raise ValueError("Expected [batch, slots, width] context and [batch, slots] visibility.")
    if valid.dtype != torch.bool:
        raise TypeError("Text visibility must be boolean.")
    if context.device != valid.device:
        raise ValueError("Context and visibility must be on the same device.")
    order = torch.argsort((~valid).int(), dim=1, stable=True)
    packed = context.gather(1, order[..., None].expand_as(context))
    return packed, valid.gather(1, order)[:, None, None, :]
