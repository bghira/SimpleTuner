"""Memory placement and checkpointing for the Qwen4 language backbone."""

from functools import partial

import torch
from torch import nn

from simpletuner.helpers.training.dynamo import regional_checkpoint_function


def _regional_forward(layer, compiled, *args, **kwargs):
    if layer.gradient_checkpointing and layer.training and torch.is_grad_enabled():
        checkpoint = regional_checkpoint_function(layer._gradient_checkpointing_func)
        return checkpoint(compiled, layer, *args, **kwargs)
    return compiled(layer, *args, **kwargs)


def compile_decoder_layers(layers, **kwargs):
    # Transformers wraps forward in GradientCheckpointingLayer. Keep RNG replay outside
    # the C++ graph while leaving module hooks (including block swaps) in place.
    compiled = torch.compile(type(layers[0]).forward.__wrapped__, **kwargs)
    for layer in layers:
        layer.forward = partial(_regional_forward, layer, compiled)


class FrozenNGramLookup(nn.Module):
    """Qwen4 places indices on the table device and copies just the selected rows back."""

    def __init__(self, embedding):
        super().__init__()
        # Keep the read-only table outside module moves and block transfers.
        self.weight = embedding.weight.detach().cpu()

    def forward(self, indices):
        return nn.functional.embedding(indices, self.weight)


def offload_ngram_tables(layers):
    for layer in layers:
        if getattr(layer, "ple", None) is not None:
            lookup = layer.ple.ple_embedding
            lookup.ngram_embedding = FrozenNGramLookup(lookup.ngram_embedding)


class _PackedExperts(nn.Module):
    """Keep one module type across decoder layers so Dynamo can reuse each compiled region."""

    def __init__(self, experts, projections):
        super().__init__()
        self.experts = experts
        self.weights = nn.ParameterDict()
        self.shapes = {}
        for name, projection in projections.items():
            if type(projection.weight) is not nn.Parameter:
                self.shapes[name] = getattr(experts, name).shape
                self.weights[name] = projection.weight.requires_grad_(False)
                delattr(experts, name)

    def forward(self, *args, **kwargs):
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
        layer.mlp.experts = _PackedExperts(experts, projections)
