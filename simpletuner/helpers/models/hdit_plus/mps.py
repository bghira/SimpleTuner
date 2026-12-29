"""Dispatch HDiT+ inference to Metal only for layouts supported by each kernel."""

import torch
import torch.nn.functional as F

from simpletuner.helpers.models.hdit_plus.mps_block import (
    aligned_float4,
    norm_weight,
    plain_module,
    projection_weight,
    residual_mlp,
    residual_norm,
)
from simpletuner.helpers.models.hdit_plus.mps_sdpa import dense_attention, query_attention
from simpletuner.helpers.models.hdit_plus.mps_window import project_heads, project_window


def fp32_inference(hidden):
    return (
        hidden.device.type == "mps"
        and hidden.dtype == torch.float32
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("mps")
    )


def _dense_layout(hidden, context, mask):
    # SDPA loads whole 32-key tiles and reads one padding mask per batch row.
    return (
        context.shape[1] % 32 == 0
        and F.scaled_dot_product_attention is torch._C._nn.scaled_dot_product_attention
        and (
            mask is None
            or (
                mask.shape == (hidden.shape[0], 1, 1, context.shape[1])
                and mask.dtype == torch.bool
                and mask.device == hidden.device
                and mask.is_contiguous()
            )
        )
    )


def project_attention(attention, hidden, context, value_context, rotary, window, mask, exclusive):
    if hidden.ndim != 3 or context.ndim != 3 or (value_context is not None and value_context is not context):
        return None, False
    dense = window is None and _dense_layout(hidden, context, mask)
    # Skipping padding is only valid when the same mask is consumed by the attention kernel.
    padding = mask if dense and rotary is None and value_context is None and not exclusive else None
    return project_heads(attention, hidden, context, rotary, window is not None, padding), dense


def _paired_attention(block, hidden, query, rotary, grid, context, mask, time, attention_type):
    batch, tokens, width = hidden.shape
    image, text = block.attention, block.text_attention
    if (
        batch != 1
        or width not in (128, 256, 512)
        or not aligned_float4(hidden)
        or query.shape != hidden.shape
        or time.ndim != 2
        or time.shape[0] != batch
        or time.shape[1] not in (192, 384)
        or not aligned_float4(time, hidden.device)
        or context is None
        or context.ndim != 3
        or mask is None
        or not 8 <= (context.shape[1] + 63) // 64 <= 12
        or not _dense_layout(hidden, context, mask)
        or (tokens % 32 if block.window is None else width > 128)
        or not plain_module(image, attention_type)
        or not plain_module(text, attention_type)
        or not image._fuse_partitions
        or not text._fuse_partitions
    ):
        return None
    image_weight = projection_weight(image.to_out, (width, width), hidden.device)
    text_weight = projection_weight(text.to_out, (width, width), hidden.device)
    scale = norm_weight(block.text_norm, width, hidden.device)
    mlp = projection_weight(block.mlp_modulation, (width, time.shape[1]), hidden.device)
    if image_weight is None or text_weight is None or scale is None or mlp is None:
        return None
    pair = project_heads(image, query, context, rotary, block.window is not None, mask, text)
    if pair is None:
        return None
    qkv, kv = pair
    if block.window is None:
        update = dense_attention(*qkv, None).transpose(1, 2).flatten(2) @ image_weight.t()
    else:
        update = project_window(*qkv, grid, block.window, image.to_out)
        if update is None:
            return None
    hidden, attended, modulation = query_attention(hidden, update, scale, *kv, mask, time, mlp)
    return hidden, attended @ text_weight.t(), modulation


def block_forward(block, hidden, time, rotary, grid, context, mask, exclusive, attention_type):
    """Fuse FP32 residuals and modulation for blocks with one timestep per image."""
    hidden = hidden.contiguous()
    _, query = residual_norm(hidden, None, block.attention_norm, block.attention_modulation(time))
    paired = None
    if block.text_attention is not None and not exclusive:
        paired = _paired_attention(block, hidden, query, rotary, grid, context, mask, time, attention_type)
    if paired is not None:
        hidden, update, modulation = paired
    else:
        update = block.attention(
            query, query, value_context=query, rotary=rotary, grid=grid, window=block.window, exclusive=exclusive
        )
        if block.text_attention is not None:
            hidden, query = residual_norm(hidden, update, block.text_norm)
            update = block.text_attention(query, context, mask=mask)
        modulation = block.mlp_modulation(time)
    hidden, normalized = residual_norm(hidden, update, block.mlp_norm, modulation)
    return residual_mlp(hidden, normalized, block.mlp_in, block.mlp_out)
