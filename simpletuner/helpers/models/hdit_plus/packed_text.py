"""Fixed-size buffers for variable-length HDiT+ text attention on Hopper."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn

from simpletuner.helpers.training.kohaku_fa_cute import automatic_scaled_dot_product_attention
from simpletuner.helpers.training.kohaku_fa_cute.h100_image import is_full_h100


def use_packed_text(hidden):
    return (
        hidden.device.type == "cuda"
        and hidden.dtype == torch.bfloat16
        and F.scaled_dot_product_attention is automatic_scaled_dot_product_attention
        and torch.backends.cuda.flash_sdp_enabled()
        and is_full_h100(torch.cuda.get_device_properties(hidden.device))
    )


class NullText(NamedTuple):
    values: torch.Tensor


class CompactedText(NamedTuple):
    values: torch.Tensor
    mask: torch.Tensor


class ProjectedText(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor
    mask: torch.Tensor


class CoarseText(NamedTuple):
    layers: tuple[ProjectedText, ...]


class PackedText(NamedTuple):
    values: torch.Tensor
    offsets: torch.Tensor


def pack_text(context, valid):
    """Keep each prompt in token order, including the null token for dropped prompts."""
    batch, slots, width = context.shape
    lengths = valid.sum(1, dtype=torch.int32)
    # Put padding in separate sequences. One extra slot ensures every sequence
    # is nonempty, even for full prompts. No dynamic shapes or host reads.
    sizes = torch.cat((lengths, slots + 1 - lengths))
    offsets = F.pad(sizes.cumsum(0, dtype=torch.int32), (1, 0))
    order = torch.argsort((~valid).flatten().int(), stable=True)
    ordered = context.flatten(0, 1).index_select(0, order)
    values = torch.cat((ordered, context.new_zeros((batch, width))))
    return PackedText(values.view(batch, slots + 1, width), offsets)


def attend_packed_text(q, k, v, offsets):
    """Attend real queries to valid keys and discard one dummy query per padding sequence."""
    batch, heads, length, dim = q.shape
    starts = torch.arange(batch, device=q.device, dtype=torch.int32) * length
    padding = torch.arange(batch + 1, device=q.device, dtype=torch.int32) + batch * length
    queries = q.transpose(1, 2).flatten(0, 1)
    output = varlen_attn(
        torch.cat((queries, queries.new_zeros((batch, heads, dim)))),
        k.transpose(1, 2).flatten(0, 1),
        v.transpose(1, 2).flatten(0, 1),
        torch.cat((starts, padding)),
        offsets,
        length,
        k.shape[2],
    )
    return output[: batch * length].reshape(batch, length, heads * dim)
