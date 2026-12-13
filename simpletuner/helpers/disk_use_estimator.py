"""Compose a per-machine training disk budget from measured inputs, without scanning files or fetching metadata."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from simpletuner.helpers.configuration.cli_utils import _is_truthy as _enabled
from simpletuner.helpers.models.disk_use_estimator import disk_use_estimator
from simpletuner.helpers.webshart_disk import cache_locations, catalogue_key, estimate_webshart

if TYPE_CHECKING:
    from webshart import DiskInventory

GB = 10**9
MEDIA_TYPES = frozenset({"image", "conditioning", "eval", "video", "audio"})


def active_datasets(datasets):
    """Keep original positions for matching measurements and transfer slots."""
    for index, dataset in enumerate(datasets or []):
        if not isinstance(dataset, dict):
            raise ValueError("Expected a dataset object")
        if not _enabled(dataset.get("disabled")) and not _enabled(dataset.get("disable")):
            yield index, dataset


@dataclass(frozen=True)
class DatasetSize:
    """A measured split and its on-disk source. Splits may share a prepared Hub configuration."""

    samples: int | None
    source_bytes: int | None = None
    source_key: tuple[str, str] | None = None
    webshart: DiskInventory | None = None
    local_shards: bool = False


def _capacity(subtotal: int, checkpoint: int, transfer: int) -> dict:
    # Dataset archives stream directly into the cache. Only extracted files occupy disk.
    subtotal += transfer
    resume = subtotal + checkpoint
    buffer = (subtotal * 15 + 99) // 100
    resume_buffer = (resume * 15 + 99) // 100
    return {
        "transfer_bytes": transfer,
        "subtotal_bytes": subtotal,
        "buffer_bytes": buffer,
        "total_bytes": subtotal + buffer,
        "disk_gb": (subtotal + buffer + GB - 1) // GB,
        "resume_buffer_bytes": resume_buffer,
        "resume_total_bytes": resume + resume_buffer,
        "resume_disk_gb": (resume + resume_buffer + GB - 1) // GB,
    }


def _local_text_cache(config, store):
    return store.get("type") not in ("aws", "memory") and not any(
        _enabled(value)
        for value in (config.get("text_cache_disable"), store.get("text_cache_disable"), store.get("text_cache_encode_only"))
    )


def _extra_prompts(config, dropout):
    unconditional = not _enabled(config.get("validation_disable_unconditional"))
    validation = bool(config.get("validation_prompt"))
    negative = (validation or unconditional) and bool(config.get("validation_negative_prompt"))
    return sum((dropout, unconditional, validation, negative))


class TrainingDiskUseEstimator:
    """Combine a model family's estimates with the dataset and launch costs of one training run."""

    def __init__(self, config: dict, datasets: list[dict] | None):
        self.model = disk_use_estimator(config)
        self.datasets_known = datasets is not None
        self.active = dict(active_datasets(datasets))
        self.media_datasets = {i: d for i, d in self.active.items() if d.get("dataset_type", "image") in MEDIA_TYPES}

        texts = [d for d in self.active.values() if d.get("dataset_type") == "text_embeds"]
        self.default_text = next((d for d in texts if _enabled(d.get("default"))), texts[0] if texts else {})
        self.stores = {d["id"]: d for d in self.active.values() if d.get("id")}

    def _text_store(self, dataset):
        return self.stores.get(dataset.get("text_embeds", dataset.get("text_embed_cache")), self.default_text)

    def _sources(self, sizes, notes):
        source = indexes = downloads = 0
        plans = []
        shard_budgets = {}
        catalogues = set()
        shared = set()
        missing = set()
        if not self.datasets_known:
            notes.append("Dataset configuration is on the worker. Its contents and cache sizes are unknown.")
        for index, dataset in self.media_datasets.items():
            if dataset.get("type") == "huggingface":
                hf = dataset.get("huggingface") or {}
                if _enabled(hf.get("streaming", dataset.get("streaming"))):
                    continue
                size = sizes.get(index)
                if size is None or size.source_bytes is None:
                    missing.add("Hugging Face dataset")
                elif size.source_key is None or size.source_key not in shared:
                    source += size.source_bytes
                    shared.add(size.source_key)
            elif dataset.get("type") == "webshart":
                budget, plan = estimate_webshart(self.model, dataset, self._text_store(dataset), sizes.get(index))
                _, directory = cache_locations(dataset, index)
                shard_budgets[directory] = max(shard_budgets.get(directory, 0), budget)
                if plan is None:
                    missing.add("Webshart index, transforms and downloads (catalogue unavailable)")
                    continue
                if plan["incomplete_tar"]:
                    missing.add("TAR companion indexes without published sizes")
                if plan["geometry_unmeasured"]:
                    missing.add("Webshart inline geometry and cached captions")
                plans.append(plan)
                key = catalogue_key(dataset, index)
                indexes += plan["current"]["index_bytes"]
                if key in catalogues:
                    indexes -= plan["catalogue_bytes"]
                catalogues.add(key)
                downloads += plan["current"]["download_bytes"]
        if source:
            notes.append(
                "Hugging Face storage includes source files and estimated prepared data for the entire dataset configuration."
            )
        if missing:
            notes.append("Add space for " + ", ".join(sorted(missing)) + ".")
        return {
            "dataset_bytes": source,
            "webshart_bytes": sum(shard_budgets.values()),
            "webshart_index_bytes": indexes,
            "webshart_download_bytes": downloads,
            "webshart_plans": plans,
            "source_partial": not self.datasets_known or bool(missing),
        }

    def _caches(self, sizes, notes):
        estimator = self.model
        config = estimator.config
        latents = prompts = items = text_bytes = extra = 0
        shared = set()
        missing = set()
        media = set()
        probability = config.get("caption_dropout_probability")
        dropout = probability is None or float(probability or 0) > 0
        default_prompt_bytes = 0
        for index, dataset in self.media_datasets.items():
            kind = dataset.get("dataset_type", "image")
            measurement = sizes.get(index)
            count = measurement.samples if measurement else None
            media.add(kind)
            vae = self.stores.get(dataset.get("image_embeds"), dataset)
            if (
                vae.get("type") not in ("aws", "memory")
                and not _enabled(config.get("vae_cache_disable"))
                and not _enabled(dataset.get("vae_cache_disable"))
            ):
                size = estimator.latent_bytes(dataset)
                if size is None or (size and count is None):
                    missing.add(estimator.latent_label)
                elif size:
                    latents += count * size
                    items += count

            if kind == "conditioning":
                continue
            text = self._text_store(dataset)
            size = estimator.text_bytes(dataset)
            if size and not estimator.per_file_dropout and _local_text_cache(config, self.default_text):
                default_prompt_bytes = size
            if not _local_text_cache(config, text) or size == 0:
                continue
            if size is None:
                missing.add(estimator.text_label)
                continue
            if estimator.shares_instance_prompts and (
                dataset.get("caption_strategy") == "instanceprompt" or _enabled(dataset.get("only_instance_prompt"))
            ):
                key = (text.get("id"), dataset.get("instance_prompt") or config.get("instance_prompt"))
                if key in shared:
                    continue
                shared.add(key)
                count = 1
            if count is None:
                missing.add(estimator.text_label)
                continue
            copies = count if estimator.per_file_dropout and dropout else 0
            extra += copies
            prompts += count
            text_bytes += (count + copies) * size

        if default_prompt_bytes:
            extra = _extra_prompts(config, dropout)
            text_bytes += extra * default_prompt_bytes
        if items or prompts:
            notes.append(
                "Cache estimates use uncompressed tensors and configured sequence lengths. "
                "Allow extra space for caption variants, prompt libraries and file overhead."
            )
            if media - {"audio"}:
                notes.append("Visual caches use square-equivalent resolutions and the configured frame count for videos.")
            if "audio" in media:
                notes.append("Audio estimates assume each clip reaches its configured maximum duration.")
            if estimator.per_file_dropout and extra:
                notes.append("Caption dropout adds a separate blank conditioning cache entry for every clip or image.")
        if missing:
            if "audio" in media and (estimator.latent_label in missing or estimator.text_label in missing):
                notes.append("Audio cache estimates require a clip count and audio.max_duration_seconds.")
            if "video" in media and estimator.latent_label in missing:
                notes.append("Video cache estimates require a clip count, resolution and video.num_frames.")
            notes.append("Add space for " + ", ".join(sorted(missing)) + ".")
        return {
            "vae_cache_bytes": latents,
            "vae_cache_samples": items,
            "vae_cache_label": estimator.latent_label,
            "text_cache_label": estimator.text_label,
            "text_cache_bytes": text_bytes,
            "text_cache_extra": extra,
            "text_cache_prompts": prompts,
            "cache_partial": bool(missing),
        }

    def estimate(
        self,
        *,
        model_bytes: int | None,
        trainable_parameters: int | None,
        dataset_sizes: dict[int, DatasetSize | None],
        transfer_bytes: int | None = None,
        extra_bytes: int = 0,
    ) -> dict:
        """Use original dataset indices. A measured transfer adds a separate opt-in copy scenario."""
        if extra_bytes < 0 or (transfer_bytes is not None and transfer_bytes < 0):
            raise ValueError("Disk reservations cannot be negative")
        notes = []
        sources = self._sources(dataset_sizes, notes)
        caches = self._caches(dataset_sizes, notes)
        outputs = self.model.outputs(model_bytes, trainable_parameters, notes)
        model_disk = (
            (model_bytes or 0) + (outputs["output_peak_bytes"] or 0) + caches["text_cache_bytes"] + caches["vae_cache_bytes"]
        )
        subtotal = (
            model_disk
            + sources["dataset_bytes"]
            + sources["webshart_bytes"]
            + sources["webshart_index_bytes"]
            + sources["webshart_download_bytes"]
            + extra_bytes
        )
        checkpoint = outputs["checkpoint_bytes"]
        return {
            **outputs,
            **sources,
            **caches,
            **_capacity(subtotal, checkpoint, 0),
            "model_disk_bytes": model_disk,
            "extra_bytes": extra_bytes,
            "copy": _capacity(subtotal, checkpoint, transfer_bytes) if transfer_bytes is not None else None,
            "partial": not model_bytes
            or not trainable_parameters
            or outputs["standard"] is None
            or outputs["rolling"] is None,
            "cache_partial": sources["source_partial"] or caches["cache_partial"],
            "notes": notes,
        }
