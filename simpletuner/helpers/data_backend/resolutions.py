"""Expand authored resolution lists before opening dataset or cache backends."""

import math
import os
from copy import deepcopy

from simpletuner.helpers.data_backend.dataset_types import DatasetType, ensure_dataset_type


def validate_unique_dataset_ids(configs):
    seen_ids = set()
    for config in configs:
        dataset_id = config.get("id")
        if not dataset_id or config.get("disabled") or config.get("disable"):
            continue
        if dataset_id in seen_ids:
            raise ValueError(f"Each dataset needs a unique 'id' field. Duplicate id: {dataset_id!r}.")
        seen_ids.add(dataset_id)


def _resolutions(dataset):
    values = dataset.get("resolution")
    if not isinstance(values, list) or dataset.get("disabled") or dataset.get("disable"):
        return None
    if ensure_dataset_type(dataset.get("dataset_type"), default=DatasetType.IMAGE) not in (
        DatasetType.IMAGE,
        DatasetType.VIDEO,
        DatasetType.CONDITIONING,
        DatasetType.EVAL,
    ):
        return None
    if not dataset.get("id"):
        raise ValueError("Each dataset needs a unique 'id' field.")
    if not values:
        raise ValueError(f"(id={dataset['id']}) resolution must be a non-empty list.")

    # Compare numeric values, retaining the first spelling for IDs and cache paths.
    unique = {}
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"(id={dataset['id']}) Invalid resolution {value!r}.") from exc
        if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"(id={dataset['id']}) Invalid resolution {value!r}.")
        unique.setdefault(number, value)
    return unique


def expand_dataset_resolutions(datasets: list[dict]) -> list[dict]:
    """Keep scalar entries and embedding stores intact, with independent copies for each size."""
    sizes = {}
    for dataset in datasets:
        if values := _resolutions(dataset):
            sizes[dataset["id"]] = values
    if not sizes:
        return datasets

    validate_unique_dataset_ids(datasets)

    def linked_id(target, size):
        if isinstance(target, str) and target in sizes and size in sizes[target]:
            return f"{target}-{sizes[target][size]}"
        return target

    expanded = []
    for dataset in datasets:
        dataset_id = dataset.get("id")
        if dataset_id not in sizes or dataset.get("disabled") or dataset.get("disable"):
            expanded.append(dataset)
            continue
        for size, value in sizes[dataset_id].items():
            entry = deepcopy(dataset)
            entry["id"] = f"{dataset_id}-{value}"
            entry["resolution"] = value
            if suffix := entry.pop("cache_file_suffix", None):
                suffix = str(suffix)
                entry["cache_file_suffix"] = (
                    suffix.replace("{resolution}", str(value)) if "{resolution}" in suffix else f"{suffix}-{value}"
                )
            if path := entry.get("cache_dir_vae"):
                entry["cache_dir_vae"] = (
                    path.replace("{resolution}", str(value)) if "{resolution}" in path else os.path.join(path, str(value))
                )

            # Paired datasets have to agree on geometry, even if their lists are ordered differently.
            for key in ("conditioning_data", "source_dataset_id", "metadata_clone_source_id"):
                if key in entry:
                    target = entry[key]
                    entry[key] = (
                        [linked_id(item, size) for item in target] if isinstance(target, list) else linked_id(target, size)
                    )
            expanded.append(entry)
    validate_unique_dataset_ids(expanded)
    return expanded
