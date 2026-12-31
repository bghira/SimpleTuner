"""Sequence shards for Qwen4's indexed and recurrent decoder layers."""

from functools import partial

import torch
from torch.distributed import _functional_collectives as collectives
from torch.nn import functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states, causal_conv1d_fn

from .gated_delta import chunk_gated_delta_rule
from .kernels import layer_kernels, metal_conv_kernel
from .model import next_token_loss


class Qwen4Context:
    def __init__(self, group):
        self.group = group
        # Replaying on an autograd thread should not retrace process-group resolution.
        self.collective_group = group if torch.compiler.config.compile_on_one_rank else group.group_name
        self.rank = group.rank()
        self.size = group.size()

    def gather(self, tensor, dim):
        return collectives.all_gather_single(tensor.contiguous(), dim, self.collective_group)

    @property
    def mirror_rank(self):
        return self.size - self.rank - 1

    def exchange_second_half(self, tensor):
        # Pair early and late causal queries. Repeating the exchange restores sequence order.
        keep, send = tensor.chunk(2, dim=1)
        splits = [0] * self.size
        splits[self.mirror_rank] = send.shape[1]
        received = collectives.all_to_all_single(send.transpose(0, 1).contiguous(), splits, splits, self.collective_group)
        return torch.cat((keep, received.transpose(0, 1)), dim=1)

    def to_heads(self, *projections):
        # Pack all projections into a single exchange, preserving grouped key/value heads.
        packed = torch.cat([x.unflatten(-1, (self.size, -1)) for x in projections], dim=-1)
        received = collectives.all_to_all_single(packed.movedim(2, 0).contiguous(), None, None, self.collective_group)
        return received.transpose(0, 1).flatten(1, 2)

    def to_sequence(self, heads):
        send = heads.unflatten(1, (self.size, -1)).transpose(0, 1).contiguous()
        received = collectives.all_to_all_single(send, None, None, self.collective_group)
        return received.movedim(0, 2).flatten(2, 3)

    def gather_hidden(self, hidden, length):
        # Every rank scores the full schema. DDP combines gradients from the local sequence shards.
        shards = list(self.gather(hidden.detach(), 1).chunk(self.size, dim=1))
        shards[self.rank] = hidden
        return torch.cat(shards, dim=1)[:, :length]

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


_LINEAR_ATTN_CLASSES: dict[type, type] = {}


def _linear_attention(module, hidden_states, cache=None, attention_mask=None, qwen4_cp=None, base_cls=None, **kwargs):
    if cache is not None or (not module.training and not (hidden_states.is_cuda and not torch.is_grad_enabled())):
        orig_cls = base_cls if base_cls is not None else type(module)
        return orig_cls.forward(module, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    cp = qwen4_cp
    batch, length, _ = hidden_states.shape
    if cp is not None and attention_mask is not None:
        attention_mask = attention_mask.chunk(cp.size, dim=1)[cp.rank]
    hidden = apply_mask_to_padding_states(hidden_states, attention_mask)
    if not torch.is_grad_enabled() and hidden.is_cuda:
        from .memory import shared_w8a8_project

        mixed, gate_raw = shared_w8a8_project(hidden, (module.in_proj_qkv, module.in_proj_z))
    else:
        mixed = module.in_proj_qkv(hidden)
        gate_raw = module.in_proj_z(hidden)
    gate = gate_raw.reshape(-1, module.head_v_dim)
    b, a = module.in_proj_b(hidden), module.in_proj_a(hidden)
    weight, decay, bias = module.conv1d.weight, module.A_log, module.dt_bias
    dims = (module.key_dim, module.key_dim, module.value_dim)
    if cp is not None:
        # Each rank runs the full sequence for its subset of heads.
        packed = cp.to_heads(*mixed.split(dims, dim=-1), b, a)
        heads = module.num_v_heads // cp.size
        mixed, b, a = packed.split((module.conv_dim // cp.size, heads, heads), dim=-1)
        weight = torch.cat([w.chunk(cp.size)[cp.rank] for w in weight.split(dims)])
        decay, bias = decay.chunk(cp.size)[cp.rank], bias.chunk(cp.size)[cp.rank]
        dims = tuple(d // cp.size for d in dims)
    weight = weight.squeeze(1)
    kernels = layer_kernels(mixed, weight)
    conv = kernels or metal_conv_kernel(mixed, weight)
    if conv is not None and module.activation == "silu" and weight.shape[-1] == 4:
        mixed = conv.causal_conv1d_silu(mixed, weight)
    else:
        mixed = causal_conv1d_fn(mixed.transpose(1, 2), weight, activation=module.activation, **kwargs).transpose(1, 2)
    query, key, value = mixed.split(dims, dim=-1)
    states = chunk_gated_delta_rule(
        query.unflatten(-1, (-1, module.head_k_dim)),
        key.unflatten(-1, (-1, module.head_k_dim)),
        value.unflatten(-1, (-1, module.head_v_dim)),
        g=-decay.float().exp() * F.softplus(a.float() + bias),
        beta=b.sigmoid(),
        kernels=kernels,
    )
    if cp is not None:
        states = cp.to_sequence(states)
    states = states.reshape(-1, module.head_v_dim)
    return module.out_proj(module.norm(states, gate).reshape(batch, length, -1))


def _get_linear_attn_class(base_cls):
    if getattr(base_cls, "_qwen4_linear_attn_wrapped", False):
        return base_cls
    cls = _LINEAR_ATTN_CLASSES.get(base_cls)
    if cls is None:
        def forward(self, hidden_states, cache=None, attention_mask=None, qwen4_cp=None, **kwargs):
            return _linear_attention(
                self, hidden_states, cache=cache, attention_mask=attention_mask, qwen4_cp=qwen4_cp, base_cls=base_cls, **kwargs
            )

        cls = type(
            f"_Qwen4Fast{base_cls.__name__}",
            (base_cls,),
            {"forward": forward, "_qwen4_linear_attn_wrapped": True},
        )
        _LINEAR_ATTN_CLASSES[base_cls] = cls
    return cls


def install_linear_attention(layers):
    for layer in layers:
        if layer.layer_type == "linear_attention":
            if isinstance(layer.linear_attn, torch.nn.Module):
                layer.linear_attn.__class__ = _get_linear_attn_class(type(layer.linear_attn))
            else:
                layer.linear_attn.forward = partial(_linear_attention, layer.linear_attn)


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
    return cp
