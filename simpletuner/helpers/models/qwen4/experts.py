"""Select the local Hopper expert implementation without changing parameter paths."""

from functools import partial

import torch


def _forward(module, hidden_states, top_k_index, top_k_weights):
    if (
        hidden_states.is_cuda
        and module.config._experts_implementation in ("auto", "grouped_mm")
        and not module._is_expert_parallel
        and isinstance(module.gate_up_proj, torch.nn.Parameter)
        and isinstance(module.down_proj, torch.nn.Parameter)
    ):
        from simpletuner.helpers.training import kohaku_fa_cute as cute

        sdpa = torch.nn.functional.scaled_dot_product_attention
        if sdpa is cute.scaled_dot_product_attention or sdpa is cute.automatic_scaled_dot_product_attention:
            from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import qwen4_moe, supports_qwen4_moe

            args = hidden_states, top_k_index, top_k_weights, module.gate_up_proj, module.down_proj
            if supports_qwen4_moe(*args):
                return qwen4_moe(*args)
    return type(module).forward(module, hidden_states, top_k_index, top_k_weights)


def install_hopper_experts(layers):
    for layer in layers:
        experts = layer.mlp.experts
        if experts.config.hidden_act == "silu" and "forward" not in vars(experts):
            experts.forward = partial(_forward, experts)
