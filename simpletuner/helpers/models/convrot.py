from __future__ import annotations

import json
from typing import Any

import torch
import torch.nn as nn


def _decode_comfy_quant(value: torch.Tensor) -> dict[str, Any]:
    if value.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 comfy_quant metadata, got {value.dtype}")
    raw = bytes(value.cpu().tolist()).decode("utf-8").rstrip("\x00")
    return json.loads(raw)


def _load_sdnq_training_symbols():
    from simpletuner.helpers.training.sdnq_compile import configure_sdnq_compile_mode
    from simpletuner.helpers.training.sdnq_workarounds import apply_sdnq_workarounds

    configure_sdnq_compile_mode()
    try:
        from sdnq.dequantizer import SDNQDequantizer
        from sdnq.layers import get_sdnq_wrapper_class
        from sdnq.training.forward import get_forward_func
        from sdnq.training.tensor import SDNQTensor
    except ImportError as exc:
        raise ImportError("ConvRot INT8 weights require SDNQ. Install it with `pip install sdnq`.") from exc
    apply_sdnq_workarounds()
    return SDNQDequantizer, SDNQTensor, get_sdnq_wrapper_class, get_forward_func


def _wrap_convrot_linear(
    model: nn.Module,
    module_name: str,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    result_dtype: torch.dtype,
    hadamard_group_size: int,
) -> None:
    SDNQDequantizer, SDNQTensor, get_sdnq_wrapper_class, get_forward_func = _load_sdnq_training_symbols()

    module = model.get_submodule(module_name)
    if not isinstance(module, nn.Linear):
        raise RuntimeError(f"ConvRot target {module_name} is {module.__class__.__name__}, expected Linear")
    if tuple(weight.shape) != tuple(module.weight.shape):
        raise RuntimeError(
            f"ConvRot tensor {module_name}.weight has shape {tuple(weight.shape)}, " f"expected {tuple(module.weight.shape)}"
        )
    if tuple(scale.shape) != (weight.shape[0], 1):
        raise RuntimeError(
            f"ConvRot tensor {module_name}.weight_scale has shape {tuple(scale.shape)}, " f"expected {(weight.shape[0], 1)}"
        )

    dequantizer = SDNQDequantizer(
        result_dtype=result_dtype,
        result_shape=None,
        original_shape=weight.shape,
        original_stride=list(weight.stride()),
        quantized_weight_shape=weight.shape,
        weights_dtype="int8",
        quantized_matmul_dtype="int8",
        hadamard_group_size=hadamard_group_size,
        group_size=-1,
        svd_rank=32,
        svd_steps=8,
        use_quantized_matmul=False,
        re_quantize_for_matmul=False,
        use_stochastic_rounding=False,
        use_hadamard=True,
        layer_class_name="Linear",
    )
    module.weight = nn.Parameter(
        SDNQTensor(
            weight=weight.contiguous(),
            scale=scale.to(torch.float32).contiguous(),
            zero_point=None,
            svd_up=None,
            svd_down=None,
            sdnq_dequantizer=dequantizer,
        ),
        requires_grad=module.weight.requires_grad,
    )
    module.weight._is_hf_initialized = True

    forward = get_forward_func(
        "int8",
        "int8",
        True,
        True,
        True,
        -1,
    )
    wrapped_module = get_sdnq_wrapper_class(module, forward)
    wrapped_module.compute_dtype = result_dtype
    model.set_submodule(module_name, wrapped_module, strict=True)
