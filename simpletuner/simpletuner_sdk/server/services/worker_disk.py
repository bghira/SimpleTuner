"""Estimate peak per-worker disk use without loading models or moving training data."""

import json
import math
import os
import re
import time
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from huggingface_hub.utils import HFValidationError
from safetensors import SafetensorError, safe_open

from simpletuner.helpers.models.registry import ModelRegistry

from .configs_service import ConfigsService
from .worker_config import resolve_worker_dataset_snapshot

GB = 10**9


def _snapshot(config):
    family = config.get("model_family")
    repo = config.get("pretrained_model_name_or_path") or ConfigsService._resolve_pretrained_path(
        family, config.get("model_flavour")
    )
    revision = config.get("revision") or "main"
    if not repo or not re.fullmatch(r"[\w.-]+", revision) or ".." in revision:
        return None
    try:
        return Path(snapshot_download(repo, revision=revision, local_files_only=True))
    except (LocalEntryNotFoundError, HFValidationError):
        return None


def _trainable_parameters(config, files):
    if any(ConfigsService._is_truthy(config.get(key)) for key in ("train_text_encoder", "controlnet")):
        return None
    model = ModelRegistry.get(config.get("model_family") or "")
    if not model or not getattr(model, "MODEL_SUBFOLDER", None):
        return None
    adapter = config.get("model_type") == "lora"
    if adapter and config.get("lora_type", "standard") != "standard":
        return None
    if adapter:
        targets = config.get("peft_lora_target_modules") or getattr(model, "DEFAULT_LORA_TARGET", None)
        if isinstance(targets, str):
            if not targets.strip().startswith("["):
                return None
            targets = json.loads(targets)
        if not targets:
            return None
        rank = int(config.get("lora_rank") or 16)
        suffixes = tuple(f".{target}.weight" for target in targets)
    params = 0
    seen = set()
    for path in files:
        if path.parent.name != model.MODEL_SUBFOLDER:
            continue
        with safe_open(path, framework="np") as weights:
            for name in weights.keys():
                # Cached precision variants share the same parameter names.
                if name in seen:
                    continue
                seen.add(name)
                shape = weights.get_slice(name).get_shape()
                if not adapter:
                    params += math.prod(shape)
                elif len(shape) == 2 and ("." + name).endswith(suffixes):
                    params += sum(shape) * rank
    return params or None


def _local_size(paths, root):
    # Bound interactive previews even when a dataset contains millions of files.
    deadline = time.monotonic() + 1
    size = 0
    complete = True
    visited = set()
    pending = list(paths)
    count = 0
    while pending:
        path = pending.pop()
        try:
            path = path.resolve(strict=True)
            if not root or not path.is_relative_to(root):
                complete = False
                continue
            if path in visited:
                continue
            visited.add(path)
            with os.scandir(path) as entries:
                for entry in entries:
                    count += 1
                    if count > 20000 or time.monotonic() > deadline:
                        return size, False
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        size += entry.stat(follow_symlinks=False).st_size
                    else:
                        complete = False
        except (OSError, RuntimeError):
            complete = False
    return size, complete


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
    return normal, frequent, prune or prune_rolling


class WorkerDiskEstimator:
    def __init__(self, config, config_dir, dataset_root):
        self.config, self.datasets = resolve_worker_dataset_snapshot(config, config_dir)
        self.root = dataset_root

    def _datasets(self, notes):
        paths = set()
        webshart = 0
        has_webshart = False
        if self.datasets is None:
            notes.append("Dataset configuration is on the worker. Its contents and cache sizes are unknown.")
        for dataset in self.datasets or []:
            if not isinstance(dataset, dict):
                raise ValueError("Expected a dataset object")
            if ConfigsService._is_truthy(dataset.get("disabled")):
                continue
            if dataset.get("type") in ("local", None, "") and dataset.get("instance_data_dir"):
                directories = dataset["instance_data_dir"]
                for directory in directories if isinstance(directories, list) else [directories]:
                    paths.add(Path(directory).expanduser())
            if dataset.get("type") == "webshart":
                block = dataset.get("webshart") or {}
                if not isinstance(block, dict):
                    raise ValueError("Expected Webshart settings")
                shards = block.get("shard_cache_gb", dataset.get("shard_cache_gb"))
                for budget in (25 if shards is None else float(shards), float(block.get("repacked_cache_gb", 0))):
                    if budget < 0:
                        raise ValueError("Invalid cache limit")
                    webshart += math.ceil(budget * 1024**3)
                has_webshart = True
        if has_webshart:
            notes.append("Webshart index and local geometry databases need space beyond the shard cache.")
        local, complete = _local_size(paths, self.root)
        return {
            "webshart_bytes": webshart,
            "local_directories": len(paths),
            "local_bytes": local,
            "local_complete": complete,
        }

    def _model(self, model_gb, trainable_millions, notes):
        config = self.config
        model = math.ceil(model_gb * GB) if model_gb else None
        parameters = math.ceil(trainable_millions * 10**6) if trainable_millions else None
        if not model or not parameters:
            snapshot = _snapshot(config)
            if snapshot:
                files = list(snapshot.glob("*.safetensors")) + list(snapshot.glob("*/*.safetensors"))
                model = model or sum(path.stat().st_size for path in files) or None
                if not parameters:
                    try:
                        parameters = _trainable_parameters(config, files)
                    except SafetensorError:
                        notes.append("Cached weight headers could not be read.")
                notes.append("Cached safetensors can include variants or omit components the worker will download.")
        if not model:
            notes.append("Model download size unknown. Include the base model, VAE and encoders.")
        if not parameters:
            notes.append("Trainable parameter count unknown. Checkpoint size is excluded.")
        elif not trainable_millions and config.get("model_type") == "lora":
            notes.append("LoRA count uses the configured rank and matching linear layers. Specialized targets can differ.")
        return model, parameters

    def estimate(self, *, model_gb=None, trainable_millions=None, extra_gb=0):
        config = self.config
        notes = []
        datasets = self._datasets(notes)
        model, parameters = self._model(model_gb, trainable_millions, notes)
        adapter = config.get("model_type") == "lora"
        dtype = config.get("mixed_precision", "bf16")
        if adapter and config.get("adapter_model_precision") == "fp32":
            dtype = "fp32"
        width = 2 if dtype in ("fp16", "bf16") else 4
        weights = (parameters or 0) * width
        optimizer = config.get("optimizer", "adamw_bf16")
        # AdamW BF16 also saves a stochastic rounding shift tensor.
        state = (parameters or 0) * (6 if optimizer == "adamw_bf16" else 8)
        if optimizer not in ("adamw_bf16", "torch-adamw"):
            notes.append("Optimizer budget assumes two FP32 moment buffers.")
        # EMA saves FP32 shadows and a separate inference export.
        ema = (parameters or 0) * (4 + (width if adapter else 4)) if ConfigsService._is_truthy(config.get("use_ema")) else 0
        checkpoint = weights + state + ema
        normal, rolling, prune = _checkpoint_counts(config, notes)
        # Save precedes pruning. The final export and the in-flight checkpoint are separate peaks.
        export = weights if adapter else max(weights, model or 0)
        peak = ((normal or 0) + (rolling or 0)) * checkpoint + max(export, checkpoint if prune else 0)
        extra = math.ceil(extra_gb * GB)
        subtotal = (model or 0) + datasets["webshart_bytes"] + peak + extra

        def buffered(size):
            return (size * 115 + 99) // 100

        return {
            "mode": "LoRA" if adapter else "Full model",
            "weight_bytes": width,
            "trainable_parameters": parameters,
            "model_bytes": model,
            "optimizer_bytes": state,
            "ema_bytes": ema,
            "checkpoint_bytes": checkpoint,
            "standard": normal,
            "rolling": rolling,
            "output_peak_bytes": peak,
            **datasets,
            "partial": not model or not parameters or normal is None or rolling is None,
            "extra_bytes": extra,
            "buffer_bytes": buffered(subtotal) - subtotal,
            "disk_gb": math.ceil(buffered(subtotal) / GB),
            "resume_disk_gb": math.ceil(buffered(subtotal + checkpoint) / GB),
            "notes": notes,
        }
