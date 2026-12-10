"""Convert the released Wan2.1 14B AnyFlow 2 PEFT snapshot for SimpleTuner init_lora."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from simpletuner.helpers.models.anyflow2 import WAN_BLOCK_TARGETS


def convert_snapshot(source, output, entry):
    checkpoint = torch.load(source, mmap=True, weights_only=True, map_location="cpu")
    weights = checkpoint[entry]
    result = {}
    modules = [f"blocks.{i}.{name}" for i in range(40) for name in WAN_BLOCK_TARGETS]
    modules.append("proj_out.basis_proj")
    expected = {f"base_model.model.{module}.lora_{factor}.real.weight" for module in modules for factor in ("A", "B")}
    if set(weights) != expected:
        raise ValueError(
            f"Unexpected Wan 14B adapter layout: missing={sorted(expected-set(weights))}, "
            f"unexpected={sorted(set(weights)-expected)}"
        )
    for module in modules:
        input_dim = 13824 if module.endswith("ffn.net.2") else 5120
        output_dim = 13824 if module.endswith("ffn.net.0.proj") else 8192 if module == "proj_out.basis_proj" else 5120
        for factor, shape in (("A", (256, input_dim)), ("B", (output_dim, 256))):
            key = f"base_model.model.{module}.lora_{factor}.real.weight"
            if tuple(weights[key].shape) != shape:
                raise ValueError(f"Unexpected shape for {key}: {tuple(weights[key].shape)}, expected {shape}")
            result[f"transformer.{module}.lora_{factor}.weight"] = weights[key]
    metadata = {
        "anyflow2": json.dumps(
            dict(
                version=1,
                family="wan",
                base="Wan-AI/Wan2.1-T2V-14B-Diffusers",
                num_horizon_basis=128,
                shift=10.0,
                final_step_size_scale=0.3,
            )
        )
    }
    save_file(result, output, metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--entry", choices=("ema", "model"), default="ema")
    args = parser.parse_args()
    convert_snapshot(args.source, args.output, args.entry)
