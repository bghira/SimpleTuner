"""Sequence shards for Qwen4's indexed and recurrent decoder layers."""

from functools import partial

import torch
from torch.distributed import _functional_collectives as collectives
from torch.nn import functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    apply_mask_to_padding_states,
    causal_conv1d_fn,
    torch_chunk_gated_delta_rule,
)

from .model import next_token_loss


class Qwen4Context:
    def __init__(self, group):
        self.group = group
        self.rank = group.rank()
        self.size = group.size()

    def gather(self, tensor, dim):
        return collectives.all_gather_single(tensor.contiguous(), dim, self.group)

    def to_heads(self, *projections):
        # Pack all projections into a single exchange, preserving grouped key/value heads.
        packed = torch.cat([x.unflatten(-1, (self.size, -1)) for x in projections], dim=-1)
        received = collectives.all_to_all_single(packed.movedim(2, 0).contiguous(), None, None, self.group)
        return received.transpose(0, 1).flatten(1, 2)

    def to_sequence(self, heads):
        send = heads.unflatten(1, (self.size, -1)).transpose(0, 1).contiguous()
        received = collectives.all_to_all_single(send, None, None, self.group)
        return received.movedim(0, 2).flatten(2, 3)

    def loss(self, hidden, weight, labels):
        length = hidden.shape[1]
        start = self.rank * length
        # Include the next shard's first token as the final local prediction target.
        local = labels[:, start : start + length + 1]
        count = local[:, 1:].ne(-100).sum()
        loss = next_token_loss(hidden, weight, local).float() * count / labels[:, 1:].ne(-100).sum()
        # The trainer already compensates for DDP averaging across CP ranks.
        total = loss.detach().clone()
        torch.distributed.all_reduce(total, group=self.group)
        return total + (loss - loss.detach())


def _split_inputs(_module, args, kwargs):
    # Transformers has already merged visual embeddings and computed the global 3D positions.
    cp = kwargs.get("qwen4_cp")
    if cp is None:
        return
    (hidden,) = args
    local = hidden.chunk(cp.size, dim=1)[cp.rank].contiguous()
    return (local,), kwargs


def _ple(module, hidden, input_ids, cache, conv_mask=None, qwen4_cp=None, **kwargs):
    if qwen4_cp is None:
        return type(module).forward(module, hidden, input_ids, cache, conv_mask=conv_mask, **kwargs)

    # Only the dilated causal convolution and its n-grams need the preceding shard's tail.
    cp = qwen4_cp
    length = hidden.shape[1]
    width = module.short_conv_state_len + module.ple_embedding.context_len
    tails = cp.gather(hidden[:, -width:], 1)
    stop = cp.rank * min(width, length)
    prefix = tails[:, max(0, stop - width) : stop]
    window = slice(cp.rank * length - prefix.shape[1], (cp.rank + 1) * length)
    result = type(module).forward(
        module,
        torch.cat((prefix, hidden), dim=1),
        input_ids[:, window],
        cache,
        conv_mask=conv_mask[:, window] if conv_mask is not None else None,
        **kwargs,
    )
    return result[:, -length:]


def _linear_attention(module, hidden, cache=None, attention_mask=None, qwen4_cp=None, **kwargs):
    if qwen4_cp is None:
        return type(module).forward(module, hidden, cache=cache, attention_mask=attention_mask, **kwargs)

    # Transpose sequence shards to head shards for the convolution and recurrent scan.
    # Each head sees its complete history, including tokens on earlier ranks.
    cp = qwen4_cp
    batch, length, _ = hidden.shape
    if attention_mask is not None:
        hidden = apply_mask_to_padding_states(hidden, attention_mask.chunk(cp.size, dim=1)[cp.rank])
    dims = (module.key_dim, module.key_dim, module.value_dim)
    qkv = module.in_proj_qkv(hidden).split(dims, dim=-1)
    packed = cp.to_heads(*qkv, module.in_proj_b(hidden), module.in_proj_a(hidden))
    heads = module.num_v_heads // cp.size
    mixed, b, a = packed.split((module.conv_dim // cp.size, heads, heads), dim=-1)
    weight = torch.cat([w.chunk(cp.size)[cp.rank] for w in module.conv1d.weight.split(dims)])
    mixed = causal_conv1d_fn(mixed.transpose(1, 2), weight.squeeze(1), activation=module.activation).transpose(1, 2)
    query, key, value = mixed.split([d // cp.size for d in dims], dim=-1)
    decay = module.A_log.chunk(cp.size)[cp.rank].float().exp()
    bias = module.dt_bias.chunk(cp.size)[cp.rank]
    states, _ = torch_chunk_gated_delta_rule(
        query.unflatten(-1, (-1, module.head_k_dim)),
        key.unflatten(-1, (-1, module.head_k_dim)),
        value.unflatten(-1, (-1, module.head_v_dim)),
        g=-decay * F.softplus(a.float() + bias),
        beta=b.sigmoid(),
        use_qk_l2norm_in_kernel=True,
    )
    states = cp.to_sequence(states).reshape(-1, module.head_v_dim)
    gate = module.in_proj_z(hidden).reshape(-1, module.head_v_dim)
    return module.out_proj(module.norm(states, gate).reshape(batch, length, -1))


def install_context_parallel(decoder, group):
    cp = Qwen4Context(group)
    config = decoder.config
    if "linear_attention" in config.layer_types and (
        config.linear_num_key_heads % cp.size or config.linear_num_value_heads % cp.size
    ):
        raise ValueError("Qwen4 context_parallel_size must divide the linear attention key and value head counts.")
    decoder.layers[0].register_forward_pre_hook(_split_inputs, with_kwargs=True)
    for layer in decoder.layers:
        if layer.ple is not None:
            layer.ple.forward = partial(_ple, layer.ple)
        if layer.layer_type == "linear_attention":
            layer.linear_attn.forward = partial(_linear_attention, layer.linear_attn)
    return cp
