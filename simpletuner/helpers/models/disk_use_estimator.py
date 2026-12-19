"""Per-family disk estimates. Sizes are uncompressed bytes, None means unmeasured."""

import json
import math
import re
from abc import ABC, abstractmethod
from importlib import import_module

from safetensors import safe_open

from simpletuner.helpers.configuration.cli_utils import _is_truthy
from simpletuner.helpers.models.registry import ModelRegistry


def cached_shapes(paths):
    for path in paths:
        with safe_open(path, framework="np") as weights:
            for name in weights.keys():
                yield name, weights.get_slice(name).get_shape()


def _lokr_parameters(settings, shapes, groups):
    if not isinstance(settings, dict) or settings.get("algo") != "lokr":
        return None
    preset = settings.get("apply_preset") or {}
    if not isinstance(preset, dict) or any(
        preset.get(key) for key in ("target_name", "exclude_name", "name_algo_map", "use_fnmatch")
    ):
        return None
    overrides = preset.get("module_algo_map") or {}
    modules = preset.get("target_module", [])
    if not isinstance(overrides, dict) or not isinstance(modules, list):
        return None
    targets = set(modules) | overrides.keys()
    if not targets and groups:
        targets = {"Attention"}
    if not groups:
        if modules != ["Attention"]:
            return None
        groups = {"Attention": r"(?:^|\.)(?:attn|attention)\d*\."}
    count = 0
    for group in targets:
        if group not in groups:
            return None
        options = {**settings, **overrides.get(group, {})}
        if options["algo"] != "lokr" or options.get("train_norm") or options.get("dora_wd"):
            return None
        for name, shape in shapes.items():
            if len(shape) == 2 and name.endswith(".weight") and re.search(groups[group], name.removesuffix(".weight")):
                count += _lokr_linear_parameters(options, shape)
    return count or None


def _lokr_linear_parameters(options, shape):
    from lycoris.functional import factorization

    factor = int(options.get("factor", -1))
    rank = int(options.get("dim") or options.get("linear_dim", 4))
    full = _is_truthy(options.get("full_matrix"))

    def matrix(rows, columns, decompose):
        if decompose and not full and rank < max(rows, columns) / 2:
            return rank * (rows + columns)
        return rows * columns

    a, b = factorization(shape[0], factor)
    c, d = factorization(shape[1], factor)
    if options.get("unbalanced_factorization"):
        a, b = b, a
    return matrix(a, c, options.get("decompose_both")) + matrix(b, d, True)


def _checkpoint_counts(config, notes):
    steps = int(config.get("max_train_steps") or 0)
    legacy = config.get("checkpointing_steps")
    interval = int(config.get("checkpoint_step_interval", 500 if legacy is None else legacy) or legacy or 0)
    rolling = int(config.get("checkpointing_rolling_steps") or 0)
    epoch_interval = int(config.get("checkpoint_epoch_interval") or 0)
    epochs = int(config.get("num_train_epochs") or 0)

    def count(interval, duration):
        if interval <= 0:
            return 0
        return duration // interval if duration > 0 else None

    regular = count(interval, steps)
    by_epoch = count(epoch_interval, epochs)
    if regular is None or by_epoch is None:
        regular = None
    else:
        regular += by_epoch
    frequent = count(rolling, steps)
    if interval > 0 and rolling > 0:
        # A regular checkpoint wins on coincident steps.
        if rolling % interval == 0:
            frequent = 0
        elif steps > 0:
            frequent -= steps // math.lcm(interval, rolling)

    def retained(total, limit):
        if limit and int(limit) > 0:
            return (int(limit), True) if total is None else (min(total, int(limit)), total > int(limit))
        if total is None:
            return None, True
        return total, False

    normal, prune = retained(regular, config.get("checkpoints_total_limit", 5))
    frequent, prune_rolling = retained(frequent, config.get("checkpoints_rolling_total_limit", 1))
    if normal is None or frequent is None:
        notes.append("Unlimited retention with unknown duration. Budget for additional checkpoints.")
    if normal == frequent == 0 and steps > 0 and interval > steps:
        notes.append(f"Training ends at step {steps:,}, before the first regular checkpoint at step {interval:,}.")
    return normal, frequent, prune or prune_rolling


class DiskUseEstimator(ABC):
    """Estimate one cache entry at a time. Dataset discovery and storage placement belong to the caller."""

    lokr_groups = None
    per_file_dropout = False
    latent_label = "VAE latent cache"
    text_label = "Text embedding cache"

    def __init__(self, config: dict):
        self.config = config
        self.flavour = config.get("model_flavour")
        self.weight_bytes = 2 if config.get("mixed_precision", "bf16") in ("bf16", "fp16") else 4
        self.vae_bytes = 4 if config.get("vae_dtype") == "fp32" else 2

    @property
    def shares_instance_prompts(self) -> bool:
        """A shared caption may still have different embeddings for each reference or clip."""
        return not self.per_file_dropout

    @abstractmethod
    def latent_bytes(self, dataset: dict) -> int | None:
        """One image, video or audio clip. Return zero for models without a latent cache."""
        raise NotImplementedError

    @abstractmethod
    def text_bytes(self, dataset: dict) -> int | None:
        """One caption or per-file conditioning tensor."""
        raise NotImplementedError

    def model_subfolder(self, model) -> str | None:
        return getattr(model, "MODEL_SUBFOLDER", None)

    def lora_targets(self, model):
        return getattr(model, "DEFAULT_LORA_TARGET", None)

    def trainable_parameters(self, model, tensors) -> int | None:
        config = self.config
        if any(_is_truthy(config.get(key)) for key in ("train_text_encoder", "controlnet")):
            return None
        # Shards and precision variants can share tensor names.
        shapes = dict(tensors)
        if config.get("model_type") != "lora":
            return sum(math.prod(shape) for shape in shapes.values()) or None
        if config.get("lora_type") == "lycoris":
            return _lokr_parameters(config.get("lycoris_config"), shapes, self.lokr_groups)
        if config.get("lora_type", "standard") != "standard":
            return None
        targets = config.get("peft_lora_target_modules") or self.lora_targets(model)
        if isinstance(targets, str):
            if not targets.strip().startswith("["):
                return None
            targets = json.loads(targets)
        if not targets:
            return None
        rank = int(config.get("lora_rank") or 16)
        suffixes = tuple(f".{target}.weight" for target in targets)
        return (
            sum(sum(shape) * rank for name, shape in shapes.items() if len(shape) == 2 and ("." + name).endswith(suffixes))
            or None
        )

    def outputs(self, model: int | None, parameters: int | None, notes: list[str]) -> dict:
        """Calculate the peak while checkpoints, EMA and the final export share a disk."""
        config = self.config
        adapter = config.get("model_type") == "lora"
        lycoris = config.get("lycoris_config")
        lokr = (
            adapter and config.get("lora_type") == "lycoris" and isinstance(lycoris, dict) and lycoris.get("algo") == "lokr"
        )
        width = 4 if adapter and config.get("adapter_model_precision") == "fp32" else self.weight_bytes
        weights = (parameters or 0) * width
        optimizer = config.get("optimizer", "adamw_bf16")
        # AdamW BF16 also saves a stochastic rounding shift tensor.
        state = (parameters or 0) * (6 if optimizer == "adamw_bf16" else 8)
        if optimizer not in ("adamw_bf16", "torch-adamw"):
            notes.append("Optimizer budget assumes two FP32 moment buffers.")
        # EMA saves FP32 shadows and a separate inference export.
        ema = (parameters or 0) * (4 + (width if adapter else 4)) if _is_truthy(config.get("use_ema")) else 0
        checkpoint = weights + state + ema
        normal, rolling, prune = _checkpoint_counts(config, notes)
        # Save precedes pruning. The final export and the in-flight checkpoint are separate peaks.
        export = weights if adapter else max(weights, model or 0)
        peak = ((normal or 0) + (rolling or 0)) * checkpoint + max(export, checkpoint if prune else 0)
        return {
            "mode": "LyCORIS LoKr" if lokr else "LoRA" if adapter else "Full model",
            "weight_bytes": width,
            "trainable_parameters": parameters,
            "model_bytes": model,
            "optimizer_bytes": state,
            "ema_bytes": ema,
            "checkpoint_bytes": checkpoint,
            "standard": normal,
            "rolling": rolling,
            "output_peak_bytes": peak or None,
        }


class SpatialDiskUseEstimator(DiskUseEstimator):
    """Image and video tensor layouts. Video encoders keep the first frame."""

    channels: int
    spatial_stride = 8
    temporal_stride: int | None = None
    text_width: int | None = None
    tokens: int | None = None
    pooled_width = 0

    def latent_bytes(self, dataset):
        if self.channels == 0:
            return 0
        frames = 1
        if dataset.get("dataset_type") == "video":
            count = int((dataset.get("video") or {}).get("num_frames") or 0)
            if not self.temporal_stride or count <= 0:
                return None
            frames = math.ceil(count / self.temporal_stride)
        elif dataset.get("dataset_type") == "audio":
            return None
        resolution = float(dataset.get("resolution") or self.config.get("resolution") or 0)
        mode = dataset.get("resolution_type") or self.config.get("resolution_type") or "pixel"
        if resolution <= 0 or mode not in ("area", "pixel", "pixel_area"):
            return None
        pixels = resolution * 10**6 if mode == "area" else resolution**2
        return math.ceil(pixels / self.spatial_stride**2) * self.channels * frames * self.vae_bytes

    def text_bytes(self, dataset):
        if self.text_width == 0:
            return 0
        tokens = self.tokens
        if not self.text_width or not tokens or dataset.get("dataset_type") == "audio":
            return None
        return (tokens * self.text_width + self.pooled_width) * self.weight_bytes

    def token_limit(self, default: int, maximum: int | None = None) -> int:
        length = int(self.config.get("tokenizer_max_length") or default)
        if length < 1:
            raise ValueError("Expected a positive tokenizer length")
        if maximum and not _is_truthy(self.config.get("i_know_what_i_am_doing")):
            return min(length, maximum)
        return length


class AudioDiskUseEstimator(DiskUseEstimator):
    latent_label = "Audio latent cache"

    @staticmethod
    def seconds(dataset: dict) -> float | None:
        limit = float(
            (dataset.get("audio") or {}).get("max_duration_seconds") or dataset.get("audio_max_duration_seconds") or 0
        )
        return limit if limit > 0 else None


class UnmeasuredDiskUseEstimator(DiskUseEstimator):
    """Unknown families can still be sized using manual weight and parameter counts."""

    def latent_bytes(self, dataset):
        return None

    def text_bytes(self, dataset):
        return None


def disk_use_estimator(config: dict) -> DiskUseEstimator:
    family = (config.get("model_family") or "").lower()
    package = ModelRegistry.model_package(family)
    if not package:
        return UnmeasuredDiskUseEstimator(config)
    module = import_module(f"{package}.disk_use_estimator")
    return module.DiskUseEstimator(config)
