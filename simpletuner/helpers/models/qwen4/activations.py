"""Qwen4 activation policies applied outside the repeated decoder graphs."""

from dataclasses import dataclass
from itertools import chain

import torch

from simpletuner.helpers.training.dynamo import _effective_dynamo_backend
from simpletuner.helpers.training.gradient_checkpointing_interval import get_checkpoint_backend_scope
from simpletuner.helpers.training.offloaded_gradient_checkpointer import CPUOffloadHooks


@dataclass(frozen=True)
class Qwen4Activations:
    keep_indexed: int = 0
    budget_layers: int = 0
    budget: float = 0.60
    offload_layers: int = 0
    checkpointing: bool = False

    @classmethod
    def from_config(cls, config):
        plan = cls(
            keep_indexed=getattr(config, "qwen4_keep_indexed_layers", 0),
            budget_layers=getattr(config, "qwen4_gdn_budget_layers", 0),
            budget=getattr(config, "qwen4_gdn_memory_budget", 0.60),
            offload_layers=getattr(config, "qwen4_offload_intermediate_layers", 0),
            checkpointing=getattr(config, "gradient_checkpointing", False),
        )
        if any(
            type(count) is not int or count < 0 for count in (plan.keep_indexed, plan.budget_layers, plan.offload_layers)
        ):
            raise ValueError("Qwen4 activation layer counts must be non-negative integers.")
        if not 0 <= plan.budget <= 1:
            raise ValueError("--qwen4_gdn_memory_budget must be between 0 and 1.")
        backend = getattr(config, "gradient_checkpointing_backend", None) or "torch"
        interval = getattr(config, "gradient_checkpointing_interval", None) or 1
        if plan.keep_indexed and (not plan.checkpointing or interval > 1 or get_checkpoint_backend_scope(backend) == "ffn"):
            raise ValueError("--qwen4_keep_indexed_layers requires per-layer checkpointing without an interval.")
        if plan.budget_layers:
            if plan.checkpointing:
                raise ValueError("Disable gradient checkpointing to use --qwen4_gdn_budget_layers.")
            if not hasattr(torch.autograd.graph, "region_activation_memory_budget"):
                raise ValueError(
                    "Qwen4 GDN budgeting requires PyTorch with torch.autograd.graph.region_activation_memory_budget."
                )
        if plan.budget_layers or plan.offload_layers:
            if (
                not getattr(config, "dynamo_use_regional_compilation", False)
                or _effective_dynamo_backend(config) != "inductor"
            ):
                raise ValueError("Qwen4 GDN budgeting and intermediate offload require regional Inductor compilation.")
            if getattr(config, "musubi_blocks_to_swap", 0) or get_checkpoint_backend_scope(backend) == "ffn":
                raise ValueError("Qwen4 activation policies require resident decoder blocks and whole-layer compilation.")
        if plan.offload_layers and plan.checkpointing:
            stride = getattr(config, "gradient_checkpointing_segment_stride", None) or interval
            if interval <= 1 or stride <= interval or plan.offload_layers <= interval:
                raise ValueError(
                    "Offload intermediates from a gap in a strided checkpoint schedule or disable checkpointing."
                )
        return plan

    def retained_indices(self, layers):
        if not self.keep_indexed:
            return set()
        indexed = [i for i, layer in enumerate(layers) if layer.layer_type == "indexed_attention"]
        if self.keep_indexed > len(indexed):
            raise ValueError(f"--qwen4_keep_indexed_layers exceeds the {len(indexed)} indexed-attention layers.")
        return set(indexed[-self.keep_indexed :])

    def budget_indices(self, layers):
        if self.offload_layers > len(layers):
            raise ValueError(f"--qwen4_offload_intermediate_layers exceeds the {len(layers)} decoder layers.")
        if not self.budget_layers:
            return set()
        # Leave the input and n-gram regions on their original partition.
        first_ple = next((i for i, layer in enumerate(layers) if layer.ple is not None), -1)
        candidates = [
            i
            for i, layer in enumerate(layers)
            if i > first_ple and layer.layer_type == "linear_attention" and layer.ple is None
        ]
        if self.budget_layers > len(candidates):
            raise ValueError(f"--qwen4_gdn_budget_layers exceeds the {len(candidates)} eligible Gated DeltaNet layers.")
        return set(candidates[: self.budget_layers])


def budgeted_forward(forward, budget, layer, *args, **kwargs):
    with torch.autograd.graph.region_activation_memory_budget(budget):
        return forward(layer, *args, **kwargs)


def offload_intermediates(layer, forward, config, label, hidden_states, *args, **kwargs):
    """Transfer only full, independent saved MoE rows and recurrent states."""
    if not layer.training or not torch.is_grad_enabled():
        return forward(hidden_states, *args, **kwargs)
    from .gated_delta import CHUNK_SIZE

    batch, length = hidden_states.shape[:2]
    rows = (batch * length * config.num_experts_per_tok, config.hidden_size)
    states = (
        batch,
        config.linear_num_value_heads,
        (length + CHUNK_SIZE - 1) // CHUNK_SIZE,
        config.linear_key_head_dim,
        config.linear_value_head_dim,
    )
    protected = {p.untyped_storage().data_ptr() for p in chain(layer.parameters(), layer.buffers()) if p.is_cuda}
    hooks = CPUOffloadHooks(label=label, offload_leaf_tensors=True)

    def pack(tensor):
        if tensor.is_cuda and (
            (tensor.dtype == torch.bfloat16 and tensor.shape == rows)
            or (tensor.dtype == torch.float32 and tensor.shape == states)
        ):
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in protected and not tensor.storage_offset() and storage.nbytes() == tensor.nbytes:
                return hooks.pack(tensor)
        return tensor.detach(), None

    with torch.autograd.graph.saved_tensors_hooks(pack, hooks.unpack):
        return forward(hidden_states, *args, **kwargs)
