"""Tile Qwen4 index scores and bound saved attention masks during training."""

import math
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import build_selection_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    apply_rotary_pos_emb,
    prepare_compression_groups,
    select_topk_indices,
)
from transformers.utils import is_triton_available

if is_triton_available():
    from .selection_mask import selection_mask

QUERY_TILE = 512
# One bit per query/key, shared across heads. Cap the saved mask at 8 MiB per sequence.
MAX_PACKED_LENGTH = 8192


@torch.no_grad()
def _index_projections(indexer, hidden, positions, counts, cp=None):
    # Top-k returns integer indices only. Project and compress once for all tiles.
    batch, length = hidden.shape[:2]
    heads = indexer.index_n_heads
    dim = indexer.index_head_dim
    cos, sin = positions
    qk = indexer.index_qk_proj(hidden).view(batch, length, heads + 1, dim)
    queries = apply_rotary_pos_emb(indexer.q_layernorm(qk[:, :, :heads]), cos=cos, sin=sin, unsqueeze_dim=2)
    states = torch.cat((qk[:, :, heads], cos.expand(batch, -1, -1), sin.expand(batch, -1, -1)), dim=-1)
    if cp is not None:
        states = cp.gather(states, 1)
    groups, _ = prepare_compression_groups(states, counts, indexer.compress_ratio)
    keys, cos, sin = groups.split((dim, cos.shape[-1], sin.shape[-1]), dim=-1)
    keys = indexer.k_layernorm(keys.float().mean(dim=2).to(keys.dtype))
    keys = apply_rotary_pos_emb(keys.unsqueeze(2), cos=cos[:, :, 0], sin=sin[:, :, 0], unsqueeze_dim=2)
    return queries, keys.squeeze(2)


def _token_positions(counts):
    # Invert the cumulative padding mask once per layer, not once per selected token.
    ranks = torch.arange(counts.shape[1] - 1, device=counts.device).expand(counts.shape[0], -1).contiguous()
    return torch.searchsorted(counts.contiguous(), ranks, right=True, out_int32=True) - 1


def _valid_counts(counts):
    return counts[:, 1:].masked_fill(counts.diff(dim=1) == 0, 0)


def _select_groups(scores, counts, budget, group_size):
    valid = _valid_counts(counts)
    complete = valid // group_size
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    groups = select_topk_indices(scores.masked_fill(candidates >= complete.unsqueeze(-1), -torch.inf), budget // group_size)
    return groups, valid


def _selection_mask(groups, valid, positions, group_size, length):
    if groups.is_cuda and is_triton_available():
        return selection_mask(groups, valid, positions, group_size, length)

    # The unfinished group contributes only its tokens up to the current query.
    groups = torch.cat((groups, (valid // group_size).unsqueeze(-1)), dim=-1)
    offsets = torch.arange(group_size, device=groups.device)
    ranks = (groups.unsqueeze(-1) * group_size + offsets).flatten(-2)
    ranks = ranks.masked_fill(ranks >= valid.unsqueeze(-1), -1)
    indices = positions.gather(1, ranks.flatten(1).clamp_min(0)).view_as(ranks)
    return build_selection_mask(indices.masked_fill(ranks < 0, -1), length)


def _tile_groups(indexer, index, counts, start, end, offset=0):
    size = indexer.compress_ratio
    limit = indexer.token_budget // size
    tile = counts[:, start : end + 1]
    if end // size <= limit:
        # Every complete causal group fits, so neither scores nor tie breaking affect visibility.
        valid = _valid_counts(tile)
        groups = torch.arange(min((counts.shape[1] - 1) // size, limit), device=counts.device)
        return groups.masked_fill(groups >= (valid // size).unsqueeze(-1), -1), valid
    index_q, index_k = index
    scores = torch.matmul(index_q[:, start - offset : end - offset].float(), index_k.transpose(-1, -2).float().unsqueeze(1))
    scores = scores.relu().sum(dim=-2) / math.sqrt(indexer.index_head_dim)
    return _select_groups(scores, tile, indexer.token_budget, size)


def _packed_backend(q, k, v, dropout, size):
    if (
        q.is_cuda
        and not dropout
        and size in (1, 2, 4, 8)
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
    ):
        from simpletuner.helpers.training import kohaku_fa_cute as cute

        sdpa = torch.nn.functional.scaled_dot_product_attention
        if sdpa is cute.scaled_dot_product_attention or sdpa is cute.automatic_scaled_dot_product_attention:
            return cute.indexed_attention
    return None


def _attention_tile(module, q, k, v, index, counts, positions, packed, dropout, offset):
    end = k.shape[-2]
    groups, valid = _tile_groups(module.indexer, index, counts, end - q.shape[-2], end, offset)
    size = module.indexer.compress_ratio
    if packed is not None:
        return packed(q, k, v, groups, valid, positions, group_size=size, scale=module.scaling).transpose(1, 2)
    mask = _selection_mask(groups, valid, positions, size, k.shape[-2]).unsqueeze(1)
    output, _ = sdpa_attention_forward(module, q, k, v, mask, scaling=module.scaling, dropout=dropout)
    return output


def _packed_attention(module, q, k, v, index, counts, positions, packed):
    # Tile only the scores. One attention call shares K/V and accumulates their gradients once.
    groups, valid = [], []
    length = q.shape[-2]
    for start in range(0, length, QUERY_TILE):
        end = min(length, start + QUERY_TILE)
        selected, visible = _tile_groups(module.indexer, index, counts, start, end)
        groups.append(selected.to(torch.int32))
        valid.append(visible)
    return packed(
        q,
        k,
        v,
        torch.cat(groups, dim=1),
        torch.cat(valid, dim=1),
        positions,
        group_size=module.indexer.compress_ratio,
        scale=module.scaling,
    ).transpose(1, 2)


def tiled_attention(module, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    batch, length = hidden_states.shape[:2]
    cp = kwargs.pop("qwen4_cp", None)
    if (cp is None and length <= QUERY_TILE) or cache is not None:
        return type(module).forward(module, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

    shape = (batch, length, -1, module.head_dim)
    q, gate = module.q_proj(hidden_states).view(batch, length, -1, 2 * module.head_dim).chunk(2, dim=-1)
    q = module.q_norm(q).transpose(1, 2)
    k = module.k_norm(module.k_proj(hidden_states).view(shape)).transpose(1, 2)
    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
    offset = 0
    if cp is not None:
        offset = cp.rank * length
        position_embeddings = tuple(x[:, offset : offset + length] for x in position_embeddings)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    if cp is not None:
        k, v = cp.gather(torch.cat((k, v), dim=1), 2).chunk(2, dim=1)
    indexer = module.indexer
    index = None
    if k.shape[-2] // indexer.compress_ratio > indexer.token_budget // indexer.compress_ratio:
        index = _index_projections(indexer, hidden_states, position_embeddings, attention_mask, cp)
    positions = _token_positions(attention_mask)
    dropout = module.attention_dropout if module.training else 0.0
    packed = _packed_backend(q, k, v, dropout, module.indexer.compress_ratio) if cp is None else None
    if packed is not None and length <= MAX_PACKED_LENGTH:
        output = _packed_attention(module, q, k, v, index, attention_mask, positions, packed)
    else:
        # Exchange only whole query tiles after RoPE. K/V, masks and positions remain in global order.
        balance = cp is not None and cp.size > 1 and length % (2 * QUERY_TILE) == 0 and not dropout
        if balance:
            q = cp.exchange_second_half(q.transpose(1, 2)).transpose(1, 2)
            if index is not None:
                index = (cp.exchange_second_half(index[0]), index[1])
        outputs = []
        # Keep the same global tile boundaries when a shard starts partway through a tile.
        for tile in range(-(offset % QUERY_TILE), length, QUERY_TILE):
            start, end = max(0, tile), min(length, tile + QUERY_TILE)
            tile_offset = cp.mirror_rank * length if balance and start >= length // 2 else offset
            # Keep all candidate scores for identical top-k tie breaking. Only the
            # causal KV prefix can be selected. Replay the mask instead of saving it.
            output = checkpoint(
                _attention_tile,
                module,
                q[:, :, start:end],
                k[:, :, : tile_offset + end],
                v[:, :, : tile_offset + end],
                index,
                attention_mask,
                positions,
                packed,
                dropout,
                tile_offset,
                use_reentrant=False,
                preserve_rng_state=bool(dropout),
            )
            outputs.append(output)
        output = torch.cat(outputs, dim=1)
        if balance:
            output = cp.exchange_second_half(output)
    output = output.reshape(batch, length, -1)
    return module.o_proj(output * torch.sigmoid(gate.reshape(batch, length, -1))), None


def install_tiled_attention(layers):
    for layer in layers:
        if layer.layer_type == "indexed_attention":
            layer.self_attn.forward = partial(tiled_attention, layer.self_attn)
