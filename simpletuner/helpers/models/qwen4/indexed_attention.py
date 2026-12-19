"""Bound Qwen4 training workspace by the query tile, including during backward."""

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


@torch.no_grad()
def _index_projections(indexer, hidden, positions, counts):
    # Top-k returns integer indices only. Project and compress once for all tiles.
    batch, length = hidden.shape[:2]
    heads = indexer.index_n_heads
    dim = indexer.index_head_dim
    cos, sin = positions
    qk = indexer.index_qk_proj(hidden).view(batch, length, heads + 1, dim)
    queries = apply_rotary_pos_emb(indexer.q_layernorm(qk[:, :, :heads]), cos=cos, sin=sin, unsqueeze_dim=2)
    states = torch.cat((qk[:, :, heads], cos.expand(batch, -1, -1), sin.expand(batch, -1, -1)), dim=-1)
    groups, _ = prepare_compression_groups(states, counts, indexer.compress_ratio)
    keys, cos, sin = groups.split((dim, cos.shape[-1], sin.shape[-1]), dim=-1)
    keys = indexer.k_layernorm(keys.float().mean(dim=2).to(keys.dtype))
    keys = apply_rotary_pos_emb(keys.unsqueeze(2), cos=cos[:, :, 0], sin=sin[:, :, 0], unsqueeze_dim=2)
    return queries, keys.squeeze(2)


def _token_positions(counts):
    # Invert the cumulative padding mask once per layer, not once per selected token.
    ranks = torch.arange(counts.shape[1] - 1, device=counts.device).expand(counts.shape[0], -1).contiguous()
    return torch.searchsorted(counts.contiguous(), ranks, right=True, out_int32=True) - 1


def _selection_mask(scores, counts, positions, budget, group_size, length):
    valid = counts[:, 1:].masked_fill(counts.diff(dim=1) == 0, 0)
    complete = valid // group_size
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    groups = select_topk_indices(scores.masked_fill(candidates >= complete.unsqueeze(-1), -torch.inf), budget // group_size)
    if scores.is_cuda and is_triton_available():
        return selection_mask(groups, valid, positions, group_size, length)

    # The unfinished group contributes only its tokens up to the current query.
    groups = torch.cat((groups, complete.unsqueeze(-1)), dim=-1)
    offsets = torch.arange(group_size, device=scores.device)
    ranks = (groups.unsqueeze(-1) * group_size + offsets).flatten(-2)
    ranks = ranks.masked_fill(ranks >= valid.unsqueeze(-1), -1)
    indices = positions.gather(1, ranks.flatten(1).clamp_min(0)).view_as(ranks)
    return build_selection_mask(indices.masked_fill(ranks < 0, -1), length)


def _attention_tile(module, q, k, v, index_q, index_k, counts, positions):
    indexer = module.indexer
    scores = torch.matmul(index_q.float(), index_k.transpose(-1, -2).float().unsqueeze(1))
    scores = scores.relu().sum(dim=-2) / math.sqrt(indexer.index_head_dim)
    mask = _selection_mask(scores, counts, positions, indexer.token_budget, indexer.compress_ratio, k.shape[-2]).unsqueeze(1)
    output, _ = sdpa_attention_forward(
        module, q, k, v, mask, scaling=module.scaling, dropout=module.attention_dropout if module.training else 0.0
    )
    return output


def tiled_attention(module, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    batch, length = hidden_states.shape[:2]
    if length <= QUERY_TILE or cache is not None:
        return type(module).forward(module, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

    shape = (batch, length, -1, module.head_dim)
    q, gate = module.q_proj(hidden_states).view(batch, length, -1, 2 * module.head_dim).chunk(2, dim=-1)
    q = module.q_norm(q).transpose(1, 2)
    k = module.k_norm(module.k_proj(hidden_states).view(shape)).transpose(1, 2)
    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    index_q, index_k = _index_projections(module.indexer, hidden_states, position_embeddings, attention_mask)
    positions = _token_positions(attention_mask)
    outputs = []
    for start in range(0, length, QUERY_TILE):
        end = min(length, start + QUERY_TILE)
        # Keep all candidate scores for identical top-k tie breaking. Only the
        # causal KV prefix can be selected. Replay the mask instead of saving it.
        output = checkpoint(
            _attention_tile,
            module,
            q[:, :, start:end],
            k[:, :, :end],
            v[:, :, :end],
            index_q[:, start:end],
            index_k,
            attention_mask[:, start : end + 1],
            positions,
            use_reentrant=False,
            preserve_rng_state=bool(module.attention_dropout),
        )
        outputs.append(output)
    output = torch.cat(outputs, dim=1).reshape(batch, length, -1)
    return module.o_proj(output * torch.sigmoid(gate.reshape(batch, length, -1))), None


def install_tiled_attention(layers):
    for layer in layers:
        if layer.layer_type == "indexed_attention":
            layer.self_attn.forward = partial(tiled_attention, layer.self_attn)
