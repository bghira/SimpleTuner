"""Select local Qwen4 expert implementations without changing parameter paths."""

from contextvars import ContextVar
from functools import partial

import torch

from .kernels import kohaku_enabled, use_metal

_compiled_int8 = ContextVar("qwen4_compiled_int8", default=False)


def _grouped(module):
    return (
        module.config._experts_implementation in ("auto", "grouped_mm")
        and not module._is_expert_parallel
        and module.config.hidden_act == "silu"
    )


def _eligible(module, hidden_states):
    return hidden_states.is_cuda and _grouped(module) and kohaku_enabled()


def _forward(module, hidden_states, top_k_index, top_k_weights):
    gate, down = module.gate_up_proj, module.down_proj
    if isinstance(gate, torch.nn.Parameter) and isinstance(down, torch.nn.Parameter):
        args = hidden_states, top_k_index, top_k_weights, gate, down
        if _eligible(module, hidden_states):
            from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import qwen4_moe, supports_qwen4_moe

            if supports_qwen4_moe(*args):
                return qwen4_moe(*args)
        elif use_metal(hidden_states) and _grouped(module):
            from . import metal_experts

            if metal_experts.supports(*args):
                return metal_experts.forward(*args)
    return type(module).forward(module, hidden_states, top_k_index, top_k_weights)


def packed_layout(weights, config):
    """Recognize only the symmetric formats verified with the packed expert path."""
    if len(weights) != 2 or any(w.dtype != torch.bfloat16 for w in weights.values()):
        return None
    if config.base_model_precision == "int8-torchao":
        for w in weights.values():
            if (
                not hasattr(w, "qdata")
                or list(w.block_size) != [1, w.shape[1]]
                or (w.zero_point is not None and w.zero_point.count_nonzero().item())
            ):
                return None
        return ("qdata", "scale")
    if config.base_model_precision == "int8-quanto":
        if all(getattr(w, "_axis", None) == 0 and hasattr(w, "_scale") and hasattr(w, "_data") for w in weights.values()):
            return ("_data", "_scale")
    if config.base_model_precision == "int8-sdnq":
        if (
            getattr(config, "sdnq_use_hadamard", False)
            or getattr(config, "sdnq_use_svd", False)
            or getattr(config, "sdnq_dequantize_fp32", None) is False
            or getattr(config, "sdnq_use_quantized_matmul", False)
        ):
            return None
        for w in weights.values():
            if (
                not hasattr(w, "weight")
                or w.weight.shape != (w.shape[0], w.shape[1] // 32, 32)
                or w.zero_point is not None
                or w.svd_down is not None
                or w.scale_2 is not None
            ):
                return None
        return ("weight", "scale")
    return None


def packed_compile_options(packed, kwargs):
    """Use the tested reduction order only for default, static Hopper regions."""
    if (
        packed.layout is None
        or packed.shapes["gate_up_proj"] != (256, 1024, 2048)
        or packed.shapes["down_proj"] != (256, 2048, 512)
        or kwargs.get("backend", "inductor") != "inductor"
        or kwargs.get("mode") not in (None, "default")
        or kwargs.get("dynamic")
        or kwargs.get("options")
    ):
        return None
    gate = getattr(packed.weights["gate_up_proj"], packed.layout[0])
    down = getattr(packed.weights["down_proj"], packed.layout[0])
    if not _eligible(packed.experts, gate) or down.device != gate.device:
        return None
    if any(t.dtype != torch.int8 or not t.is_contiguous() or t.storage_offset() % 16 for t in (gate, down)):
        return None
    from torch._inductor import config as inductor_config

    from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import _hopper

    if inductor_config.cpp_wrapper or not _hopper(gate.device):
        return None
    return {"emulate_precision_casts": True, "deterministic": True}


def select_region(regular, packed, layer, hidden_states, *args, **kwargs):
    if hidden_states.ndim != 3 or hidden_states.shape[0] * hidden_states.shape[1] != 8192:
        return regular(layer, hidden_states, *args, **kwargs)
    token = _compiled_int8.set(True)
    try:
        return packed(layer, hidden_states, *args, **kwargs)
    finally:
        _compiled_int8.reset(token)


def packed_forward(packed, x, ids, weights):
    if torch.compiler.is_compiling() and not _compiled_int8.get():
        return None
    if _eligible(packed.experts, x):
        from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import qwen4_moe_int8, supports_qwen4_moe_int8

        data, scale = packed.layout
        gate = packed.weights["gate_up_proj"]
        down = packed.weights["down_proj"]
        a = getattr(gate, data)
        b = getattr(down, data)
        if not a.is_contiguous() or not b.is_contiguous():
            return None
        args = (
            x,
            ids,
            weights,
            a.view(packed.shapes["gate_up_proj"]),
            b.view(packed.shapes["down_proj"]),
            getattr(gate, scale),
            getattr(down, scale),
        )
        if supports_qwen4_moe_int8(*args):
            return qwen4_moe_int8(*args)
    return None


def install_expert_kernels(layers):
    for layer in layers:
        experts = layer.mlp.experts
        if experts.config.hidden_act == "silu" and "forward" not in vars(experts):
            experts.forward = partial(_forward, experts)
