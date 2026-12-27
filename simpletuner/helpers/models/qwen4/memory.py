"""Memory placement for the frozen Qwen4 language backbone."""

import torch
from torch import nn

from .experts import packed_forward, packed_layout
from .kernels import kohaku_enabled


class FrozenNGramLookup(nn.Module):
    """Qwen4 places indices on the table device and copies just the selected rows back."""

    def __init__(self, embedding):
        super().__init__()
        # Keep the read-only table outside module moves and block transfers.
        self.weight = embedding.weight.detach().cpu()
        self._pinned = None

    @torch._dynamo.disable
    def _lookup_pinned(self, indices):
        flat = indices.reshape(-1)
        need = flat.numel()
        dim = self.weight.shape[-1]
        if self._pinned is None or self._pinned.shape[0] < need or self._pinned.dtype != self.weight.dtype:
            if torch.cuda.is_current_stream_capturing():
                return nn.functional.embedding(indices, self.weight)
            self._pinned = torch.empty((need, dim), dtype=self.weight.dtype, pin_memory=True)
        out = self._pinned[:need]
        torch.index_select(self.weight, 0, flat, out=out)
        return out.view(*indices.shape, dim)

    def forward(self, indices):
        if (
            not torch.is_grad_enabled()
            and torch.cuda.is_available()
            and indices.device.type == "cpu"
            and indices.numel() > 0
        ):
            return self._lookup_pinned(indices)
        return nn.functional.embedding(indices, self.weight)


def offload_ngram_tables(layers):
    for layer in layers:
        if getattr(layer, "ple", None) is not None:
            lookup = layer.ple.ple_embedding
            lookup.ngram_embedding = FrozenNGramLookup(lookup.ngram_embedding)


class _PackedExperts(nn.Module):
    """Keep one module type across decoder layers so Dynamo can reuse each compiled region."""

    def __init__(self, experts, projections, config):
        super().__init__()
        self.experts = experts
        self.weights = nn.ParameterDict()
        self.shapes = {}
        for name, projection in projections.items():
            if type(projection.weight) is not nn.Parameter:
                self.shapes[name] = getattr(experts, name).shape
                self.weights[name] = projection.weight.requires_grad_(False)
                delattr(experts, name)
        self.layout = packed_layout(self.weights, config)

    def forward(self, *args, **kwargs):
        if self.layout is not None and len(args) == 3 and not kwargs:
            result = packed_forward(self, *args)
            if result is not None:
                return result
        weights = {name: weight.dequantize().view(self.shapes[name]) for name, weight in self.weights.items()}
        return torch.func.functional_call(self.experts, weights, args, kwargs)


def _expert_quantizer(config):
    if config.base_model_precision == "int8-quanto":
        from optimum.quanto import freeze, qint8, quantize

        def convert(projections):
            quantize(projections, weights=qint8)
            freeze(projections)

    elif config.base_model_precision == "int8-torchao":
        from torchao.quantization import Int8WeightOnlyConfig, quantize_

        def convert(projections):
            quantize_(projections, Int8WeightOnlyConfig(version=2))

    elif config.base_model_precision == "int8-sdnq":
        from simpletuner.helpers.training.quantisation import sdnq_training_options

        options = sdnq_training_options(config, config.base_model_precision)
        from sdnq.training import sdnq_training_post_load_quant

        def convert(projections):
            sdnq_training_post_load_quant(projections, **options)

    else:
        raise ValueError(f"Unsupported Qwen4 expert precision: {config.base_model_precision}")
    return convert


def _per_row_int8_attrs(weight, precision):
    if getattr(weight, "dtype", None) != torch.bfloat16:
        return None
    if precision == "int8-torchao":
        if (
            hasattr(weight, "qdata")
            and hasattr(weight, "scale")
            and list(getattr(weight, "block_size", ())) == [1, weight.shape[1]]
            and (weight.zero_point is None or not weight.zero_point.count_nonzero().item())
        ):
            return ("qdata", "scale")
    elif (
        precision == "int8-quanto"
        and getattr(weight, "_axis", None) == 0
        and hasattr(weight, "_data")
        and hasattr(weight, "_scale")
    ):
        return ("_data", "_scale")
    return None


_INT8_LINEAR_CLASSES: dict[tuple, type] = {}


def _get_int8_linear_class(base_cls, data_attr: str, scale_attr: str, use_w8a8: bool):
    key = (base_cls, data_attr, scale_attr, use_w8a8)
    cls = _INT8_LINEAR_CLASSES.get(key)
    if cls is None:
        if data_attr == "qdata":
            def forward(self, x):
                w = self.weight
                return _fast_int8_linear(self, w.qdata, w.scale, use_w8a8, base_cls, x)
        else:
            def forward(self, x):
                w = self.weight
                return _fast_int8_linear(self, w._data, w._scale, use_w8a8, base_cls, x)

        name = f"_Qwen4{'W8A8' if use_w8a8 else 'W8A16'}{base_cls.__name__}"
        cls = type(
            name,
            (base_cls,),
            {
                "forward": forward,
                "_qwen4_int8_wrapped": True,
                "_qwen4_int8_data_attr": data_attr,
            },
        )
        _INT8_LINEAR_CLASSES[key] = cls
    return cls


def extract_int8_weight(module):
    """Return (q_i8, scale) for a wrapped frozen per-row INT8 linear, or None."""
    data_attr = getattr(module, "_qwen4_int8_data_attr", None)
    if data_attr is None:
        return None
    w = module.weight
    if data_attr == "qdata":
        return w.qdata, w.scale
    return w._data, w._scale


def shared_w8a8_project(x: torch.Tensor, modules: tuple[nn.Module, ...]) -> tuple[torch.Tensor, ...]:
    """Quantize x once and run Hopper W8A8 GEMM across eligible sibling projections during no-grad forward."""
    if not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16 and kohaku_enabled():
        rows = x.numel() // x.shape[-1] if x.numel() else 0
        if rows >= 256 and x.shape[-1] % 128 == 0:
            eligible = []
            for module in modules:
                pair = extract_int8_weight(module)
                if (
                    pair is not None
                    and module.bias is None
                    and pair[0].dtype == torch.int8
                    and pair[0].is_contiguous()
                    and pair[0].device == x.device
                    and pair[0].shape[0] >= 512
                    and pair[0].shape[0] % 128 == 0
                    and pair[1].is_contiguous()
                    and pair[1].device == x.device
                    and pair[1].dtype in (torch.bfloat16, torch.float32)
                ):
                    eligible.append(pair)
                else:
                    eligible.append(None)
            if sum(1 for item in eligible if item is not None) >= 2:
                from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import (
                    _hopper,
                    qwen4_quant_per_row,
                    qwen4_w8a8_mm,
                )

                if _hopper(x.device):
                    x_i8, x_s = qwen4_quant_per_row(x)
                    out_prefix = x.shape[:-1]
                    results = []
                    for module, pair in zip(modules, eligible, strict=True):
                        if pair is not None:
                            q, s = pair
                            results.append(qwen4_w8a8_mm(x_i8, x_s, q, s).view(*out_prefix, q.shape[0]))
                        else:
                            results.append(module(x))
                    return tuple(results)
    return tuple(module(x) for module in modules)


def _fast_int8_linear(module, q, s, use_w8a8, base_cls, x):
    if (
        not torch.is_grad_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and q.dtype == torch.int8
        and q.is_contiguous()
        and q.device == x.device
        and s.is_contiguous()
        and s.device == x.device
        and s.dtype in (torch.bfloat16, torch.float32)
    ):
        if use_w8a8 and module.bias is None and kohaku_enabled():
            rows = x.numel() // x.shape[-1] if x.numel() else 0
            if rows >= 256:
                from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import _hopper, qwen4_w8a8_linear

                if _hopper(x.device):
                    return qwen4_w8a8_linear(x, q, s)
        y = nn.functional.linear(x, q.to(x.dtype)) * s.reshape(-1).to(x.dtype)
        if module.bias is not None:
            y = y + module.bias
        return y
    return base_cls.forward(module, x)


def accelerate_int8_linears(layers, config):
    """Use Hopper W8A8 TMA GEMM for large frozen INT8 linears and plain W8A16 for small ones during no-grad forward."""
    precision = getattr(config, "base_model_precision", None)
    if precision not in ("int8-torchao", "int8-quanto"):
        return
    for layer in layers:
        for module in layer.modules():
            if (
                isinstance(module, nn.Linear)
                and not getattr(module, "_qwen4_int8_wrapped", False)
                and "forward" not in vars(module)
            ):
                attrs = _per_row_int8_attrs(module.weight, precision)
                if attrs is not None:
                    use_w8a8 = (
                        module.bias is None
                        and module.in_features >= 512
                        and module.out_features >= 512
                        and module.in_features % 128 == 0
                        and module.out_features % 128 == 0
                    )
                    module.__class__ = _get_int8_linear_class(type(module), attrs[0], attrs[1], use_w8a8)


@torch.no_grad()
def quantize_experts(layers, config):
    """Quantizers target linear modules, but Qwen4 packs all routed experts into two 3D parameters."""
    convert = _expert_quantizer(config)
    for layer in layers:
        experts = layer.mlp.experts
        projections = nn.ModuleDict()
        for name in ("gate_up_proj", "down_proj"):
            weight = getattr(experts, name).flatten(0, 1)
            projection = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
            projection.weight = nn.Parameter(weight, requires_grad=False)
            projections[name] = projection
        convert(projections)
        layer.mlp.experts = _PackedExperts(experts, projections, config)
    accelerate_int8_linears(layers, config)
