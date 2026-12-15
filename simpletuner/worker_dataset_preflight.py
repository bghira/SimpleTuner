"""Bounded dataset and cache checks executed in a worker subprocess."""

import json
import os
import re
import stat
import sys
from collections import ChainMap
from collections.abc import Iterator, Mapping
from contextlib import redirect_stdout
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, Field

from simpletuner.helpers.data_backend.cache_paths import cache_only_directory, default_vae_cache_dir
from simpletuner.helpers.data_backend.dataset_types import DatasetType, ensure_dataset_type
from simpletuner.helpers.data_backend.resolutions import expand_dataset_resolutions

PREFLIGHT_WORKER_TIMEOUT = 30
MAX_DATASETS = 128

Backend = Literal["local", "aws", "csv", "huggingface", "webshart", "memory", "other"]
Source = Literal["managed", "worker"]
CacheKey = Literal[
    "cache_dir",
    "cache_dir_text",
    "cache_dir_vae",
    "cache_dir_conditioning_image_embeds",
    "csv_cache_dir",
    "huggingface_cache_dir",
    "webshart_cache_dir",
    "metadata_cache_dir",
    "shard_cache_dir",
    "output_dir",
]
DatasetId = Annotated[str, Field(min_length=1, max_length=160)]


class Check(str, Enum):
    ACCESSIBLE = "Directory is readable."
    REMOTE_ACCESSIBLE = "Source connection or metadata check passed."
    CACHE_ACCESSIBLE = "Directory has read, write and traversal permissions."
    CACHE_PARENT_ACCESSIBLE = "Directory is absent. Its nearest existing parent has read, write and traversal permissions."
    NO_INPUT = "This dataset is used for cache storage."
    DISABLED = "Dataset is disabled."
    PATH_REQUIRED = "A dataset input directory is required."
    DIRECTORY_UNAVAILABLE = "Directory is missing, unreadable or is not a directory."
    CACHE_DENIED = "Directory or its nearest existing parent does not allow read, write and traversal."
    REMOTE_DENIED = "Source check failed. Verify the path, endpoint, dataset settings and worker credentials."
    MANIFEST_INVALID = "The manifest is missing its configured caption or URL column."
    SPLIT_NOT_FOUND = "The configured split is absent from the declared metadata."
    HUB_SPLIT_DECLARED = "Repository metadata is reachable and declares the configured split. Samples were not read."
    HUB_METADATA_ONLY = "Repository metadata is reachable. The configured split and sample access are unverified."
    DEPENDENCIES_UNAVAILABLE = "A dependency needed to check this source is unavailable on the worker."
    UNSUPPORTED_SOURCE = "This source cannot be checked without loading or scanning the dataset."
    CACHE_UNVERIFIED = "Cache read and write access could not be confirmed with this read-only check."
    RANK_UNAVAILABLE = "Cannot verify a rank-dependent path without a launchable distributed worker group."

    @property
    def status(self) -> str:
        if self in {
            self.ACCESSIBLE,
            self.REMOTE_ACCESSIBLE,
            self.CACHE_ACCESSIBLE,
            self.CACHE_PARENT_ACCESSIBLE,
            self.HUB_SPLIT_DECLARED,
        }:
            return "ok"
        if self in {self.DISABLED, self.NO_INPUT}:
            return "skipped"
        if self in {
            self.DEPENDENCIES_UNAVAILABLE,
            self.UNSUPPORTED_SOURCE,
            self.CACHE_UNVERIFIED,
            self.HUB_METADATA_ONLY,
            self.RANK_UNAVAILABLE,
        }:
            return "unavailable"
        return "error"

    def describe(self) -> dict:
        return {"status": self.status, "message": self.value}


_RANK_ENV = (
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "GROUP_WORLD_SIZE",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
)
_RANK_PLACEHOLDER = re.compile(r"\{(?:global_rank|rank_group:[^{}]*|env:(?:" + "|".join(_RANK_ENV) + r"))\}")


class ProbeTopology(BaseModel):
    node_rank: int = Field(ge=0)
    nnodes: int = Field(gt=0)
    nproc_per_node: int = Field(ge=0)

    def ranks(self) -> Iterator[tuple[int | None, Mapping[str, str]]]:
        if not self.nproc_per_node:
            yield None, ChainMap({name: f"{{env:{name}}}" for name in _RANK_ENV}, os.environ)
            return

        world_size = self.nnodes * self.nproc_per_node
        for local_rank in range(self.nproc_per_node):
            global_rank = self.node_rank * self.nproc_per_node + local_rank
            environment = ChainMap(
                {
                    "RANK": str(global_rank),
                    "LOCAL_RANK": str(local_rank),
                    "WORLD_SIZE": str(world_size),
                    "LOCAL_WORLD_SIZE": str(self.nproc_per_node),
                    "GROUP_RANK": str(self.node_rank),
                    "GROUP_WORLD_SIZE": str(self.nnodes),
                    "ROLE_RANK": str(global_rank),
                    "ROLE_WORLD_SIZE": str(world_size),
                },
                os.environ,
            )
            yield global_rank, environment


class CacheCheck(BaseModel):
    key: CacheKey
    check: Check


class DatasetCheck(BaseModel):
    id: DatasetId
    backend: Backend
    input: Check
    caches: list[CacheCheck] = Field(max_length=10)

    def describe(self) -> dict:
        return {
            "id": self.id,
            "backend": self.backend,
            "input": self.input.describe(),
            "caches": [{"key": cache.key, **cache.check.describe()} for cache in self.caches],
        }


class ProbeError(str, Enum):
    MISSING_CONFIG = "Dataset configuration was not found on this host."
    INVALID_CONFIG = "Dataset configuration must be a JSON list of dataset objects."
    NO_DATASETS = "The saved dataset configuration includes no datasets."
    TOO_MANY_DATASETS = f"Preflight supports up to {MAX_DATASETS} configured datasets."
    TIMED_OUT = "The worker did not finish the check before the deadline."
    PROBE_FAILED = "The worker could not run the dataset check."
    RANK_UNAVAILABLE = "Cannot verify a rank-dependent dataset configuration without a launchable distributed worker group."


class DatasetProbeResult(BaseModel):
    source: Source
    error: ProbeError | None = None
    datasets: list[DatasetCheck] = Field(default_factory=list, max_length=MAX_DATASETS)


_CACHE_ONLY = {
    DatasetType.TEXT_EMBEDS,
    DatasetType.IMAGE_EMBEDS,
    DatasetType.CONDITIONING_IMAGE_EMBEDS,
    DatasetType.DISTILLATION_CACHE,
}
_BACKENDS = {"local", "aws", "csv", "huggingface", "webshart", "memory"}


def _local_input(paths, *, rank_unavailable: bool = False) -> Check:
    if not paths:
        return Check.PATH_REQUIRED
    has_rank_path = False
    for configured in paths if isinstance(paths, list) else [paths]:
        if not isinstance(configured, str) or not configured:
            return Check.PATH_REQUIRED
        if rank_unavailable and _rank_dependent(configured):
            has_rank_path = True
            continue
        path = Path(configured).expanduser()
        try:
            with os.scandir(path) as entries:
                next(entries, None)
        except OSError:
            return Check.DIRECTORY_UNAVAILABLE
    return Check.RANK_UNAVAILABLE if has_rank_path else Check.ACCESSIBLE


def _cache_access(path: str | None, *, remote: bool = False) -> Check:
    if not path or not isinstance(path, str) or remote or "://" in path:
        return Check.CACHE_UNVERIFIED

    target = Path(path).expanduser().absolute()
    for candidate in (target, *target.parents):
        try:
            info = candidate.stat()
        except FileNotFoundError:
            if candidate.is_symlink():
                return Check.CACHE_DENIED
            continue
        except OSError:
            return Check.CACHE_DENIED
        if not stat.S_ISDIR(info.st_mode) or not os.access(candidate, os.R_OK | os.W_OK | os.X_OK):
            return Check.CACHE_DENIED
        return Check.CACHE_ACCESSIBLE if candidate == target else Check.CACHE_PARENT_ACCESSIBLE
    return Check.CACHE_DENIED


def _rank_dependent(value) -> bool:
    if isinstance(value, str):
        return _RANK_PLACEHOLDER.search(value) is not None
    if isinstance(value, list):
        return any(_rank_dependent(item) for item in value)
    if isinstance(value, dict):
        return any(_rank_dependent(item) for key, item in value.items() if key not in get_args(CacheKey))
    return False


def _probe_input(
    dataset: dict, backend: Backend, connection, token_names: tuple[str, ...], *, rank_unavailable: bool = False
) -> Check:
    from simpletuner.simpletuner_sdk.server.services.dataset_connection_service import DatasetConnectionError

    cache_only = dataset.get("dataset_type") in _CACHE_ONLY
    if cache_only and backend != "aws":
        return Check.NO_INPUT
    if backend == "local":
        return _local_input(dataset.get("instance_data_dir"), rank_unavailable=rank_unavailable)
    if rank_unavailable and _rank_dependent(dataset):
        return Check.RANK_UNAVAILABLE
    if backend not in {"csv", "huggingface", "aws", "webshart"}:
        return Check.UNSUPPORTED_SOURCE
    if backend == "csv":
        from urllib.parse import urlsplit

        manifest = urlsplit(dataset.get("csv_file") or "")
        if manifest.scheme not in {"", "http", "https"} or manifest.path.lower().endswith(
            (".gz", ".bz2", ".zip", ".xz", ".zst", ".tar")
        ):
            return Check.UNSUPPORTED_SOURCE

    if backend == "huggingface":
        hub = dataset.get("huggingface") or {}
        if dataset.get("data_files") or hub.get("data_files") or hub.get("composite"):
            return Check.UNSUPPORTED_SOURCE
        dataset = {
            **dataset,
            "dataset_name": hub.get("dataset_name") or dataset.get("dataset_name"),
            "dataset_config": hub.get("dataset_config") or dataset.get("dataset_config"),
            "split": hub.get("split") or dataset.get("split") or "train",
            "revision": hub.get("revision") or dataset.get("revision"),
        }

    if backend == "webshart":
        webshart = dataset.get("webshart") or {}
        source = dataset.get("source") or webshart.get("source")
        if source and Path(source).is_dir() and _local_input(source) is not Check.ACCESSIBLE:
            return Check.DIRECTORY_UNAVAILABLE

    try:
        result = connection.test_connection(dataset, metadata_only=True, token_names=token_names)
    except DatasetConnectionError as error:
        return Check.DEPENDENCIES_UNAVAILABLE if isinstance(error.__cause__, ImportError) else Check.REMOTE_DENIED
    if backend == "csv" and result["details"].get("warnings"):
        return Check.MANIFEST_INVALID
    if backend == "huggingface":
        splits = result["details"].get("available_splits")
        if not splits:
            return Check.HUB_METADATA_ONLY
        return Check.HUB_SPLIT_DECLARED if dataset["split"] in splits else Check.SPLIT_NOT_FOUND
    return Check.REMOTE_ACCESSIBLE


def _cache_checks(
    dataset: dict, config: dict, dataset_id: str, backend: Backend, *, rank_unavailable: bool = False
) -> list[CacheCheck]:
    checks = {}
    kind = dataset["dataset_type"]
    if kind in _CACHE_ONLY:
        if backend == "memory" and kind in {DatasetType.TEXT_EMBEDS, DatasetType.IMAGE_EMBEDS}:
            checks["cache_dir"] = None
        else:
            checks["cache_dir"] = cache_only_directory({**dataset, "id": dataset_id}, config, kind)
    elif backend in {"local", "aws", "csv", "huggingface", "webshart"}:
        if not (config.get("vae_cache_disable") or dataset.get("vae_cache_disable") or kind is DatasetType.CAPTION):
            checks["cache_dir_vae"] = (
                dataset["cache_dir_vae"] if "cache_dir_vae" in dataset else default_vae_cache_dir(config, dataset_id, kind)
            )
        if "cache_dir_conditioning_image_embeds" in dataset:
            checks["cache_dir_conditioning_image_embeds"] = dataset["cache_dir_conditioning_image_embeds"]

    if backend == "csv":
        checks["csv_cache_dir"] = dataset.get("csv_cache_dir")
    elif backend == "huggingface":
        hub = dataset.get("huggingface") or {}
        from huggingface_hub.constants import HF_HOME

        checks["huggingface_cache_dir"] = (
            hub.get("cache_dir")
            or dataset.get("cache_dir")
            or os.getenv("HF_DATASETS_CACHE")
            or str(Path(HF_HOME, "datasets"))
        )
    elif backend == "webshart":
        webshart = dataset.get("webshart") or {}
        checks["webshart_cache_dir"] = (
            webshart.get("cache_dir") or dataset.get("cache_dir") or str(Path("cache", "webshart", dataset_id))
        )
        for key in ("metadata_cache_dir", "shard_cache_dir"):
            if key in webshart:
                checks[key] = webshart[key]

    return [
        CacheCheck(
            key=key,
            check=(
                Check.RANK_UNAVAILABLE
                if rank_unavailable and _rank_dependent(path)
                else _cache_access(path, remote=backend == "aws" and (kind in _CACHE_ONLY or key == "cache_dir_vae"))
            ),
        )
        for key, path in checks.items()
    ]


def _effective_config(config: dict, environment: Mapping[str, str]) -> dict:
    from simpletuner.helpers.configuration.cli_utils import normalize_model_family
    from simpletuner.helpers.configuration.json_file import normalize_args
    from simpletuner.simpletuner_sdk.server.services.field_registry import field_registry

    keys = ("cache_dir", "cache_dir_text", "cache_dir_vae", "model_family", "output_dir", "vae_cache_disable")
    effective = {key: field_registry.get_field(key).default_value for key in keys}
    for argument in normalize_args(config, environment=environment):
        key, _, value = argument.removeprefix("--").partition("=")
        key = key.replace("-", "_")
        if key in effective:
            effective[key] = value != "false" if key == "vae_cache_disable" else value
    effective["model_family"] = normalize_model_family(effective["model_family"])
    if not effective["cache_dir"]:
        effective["cache_dir"] = os.path.join(effective["output_dir"], "cache")
    return effective


_STATUS_ORDER = {"skipped": 0, "ok": 1, "unavailable": 2, "error": 3}


def _merge_checks(current: DatasetCheck, other: DatasetCheck) -> None:
    if _STATUS_ORDER[other.input.status] > _STATUS_ORDER[current.input.status]:
        current.input = other.input
    by_key = {cache.key: cache for cache in current.caches}
    for cache in other.caches:
        previous = by_key.get(cache.key)
        if previous is None or _STATUS_ORDER[cache.check.status] > _STATUS_ORDER[previous.check.status]:
            by_key[cache.key] = cache
    current.caches = list(by_key.values())


def probe_datasets(config: dict, datasets: list[dict] | None, topology: ProbeTopology | None = None) -> DatasetProbeResult:
    from simpletuner.helpers.configuration.json_file import worker_dataloader_path
    from simpletuner.helpers.configuration.template_vars import resolve_dataset_config_placeholders
    from simpletuner.helpers.data_backend.hub_credentials import config_names
    from simpletuner.simpletuner_sdk.server.services.dataset_connection_service import DatasetConnectionService

    source = "managed" if datasets is not None else "worker"
    connection = DatasetConnectionService(configs_dir=Path.cwd())
    token_names = config_names(config)
    results = {}
    bundles = {}
    input_checks = {}
    rank_unavailable = topology is not None and not topology.nproc_per_node
    ranks = topology.ranks() if topology is not None else [(None, os.environ)]
    for global_rank, environment in ranks:
        rank_datasets = datasets
        if rank_datasets is None:
            try:
                path = worker_dataloader_path(config, environment=environment)
                if rank_unavailable and _rank_dependent(str(path)):
                    return DatasetProbeResult(source=source, error=ProbeError.RANK_UNAVAILABLE)
                if path not in bundles:
                    bundles[path] = json.loads(path.read_text(encoding="utf-8"))
                rank_datasets = bundles[path]
            except OSError:
                return DatasetProbeResult(source=source, error=ProbeError.MISSING_CONFIG)
            except ValueError:
                return DatasetProbeResult(source=source, error=ProbeError.INVALID_CONFIG)
        if not isinstance(rank_datasets, list) or not all(isinstance(dataset, dict) for dataset in rank_datasets):
            return DatasetProbeResult(source=source, error=ProbeError.INVALID_CONFIG)
        if not rank_datasets:
            return DatasetProbeResult(source=source, error=ProbeError.NO_DATASETS)
        if len(rank_datasets) > MAX_DATASETS:
            return DatasetProbeResult(source=source, error=ProbeError.TOO_MANY_DATASETS)
        try:
            rank_datasets = expand_dataset_resolutions(rank_datasets)
        except ValueError:
            return DatasetProbeResult(source=source, error=ProbeError.INVALID_CONFIG)
        if len(rank_datasets) > MAX_DATASETS:
            return DatasetProbeResult(source=source, error=ProbeError.TOO_MANY_DATASETS)

        effective = _effective_config(config, environment)
        for index, dataset in enumerate(rank_datasets, 1):
            name = dataset.get("id")
            label = name if isinstance(name, str) and name.isprintable() and "://" not in name else f"Dataset {index}"
            backend = str(dataset.get("type") or "local")
            backend = backend if backend in _BACKENDS else "other"
            if dataset.get("disabled") or dataset.get("disable"):
                input_check, caches = Check.DISABLED, []
            else:
                try:
                    resolved = resolve_dataset_config_placeholders(
                        dataset,
                        effective,
                        global_rank=global_rank,
                        environment=environment,
                        resolve_rank=not rank_unavailable,
                    )
                    resolved["dataset_type"] = ensure_dataset_type(resolved.get("dataset_type"), default=DatasetType.IMAGE)
                    backend = str(resolved.get("type") or "local")
                    backend = backend if backend in _BACKENDS else "other"
                    input_key = json.dumps(resolved, sort_keys=True)
                    if input_key not in input_checks:
                        input_checks[input_key] = _probe_input(
                            resolved, backend, connection, token_names, rank_unavailable=rank_unavailable
                        )
                    input_check = input_checks[input_key]
                    caches = _cache_checks(
                        resolved, effective, resolved.get("id") or label, backend, rank_unavailable=rank_unavailable
                    )
                except (OSError, TypeError, ValueError):
                    input_check, caches = Check.UNSUPPORTED_SOURCE, []
            result = DatasetCheck(id=label[:160], backend=backend, input=input_check, caches=caches)
            key = (index, label, backend)
            if key in results:
                _merge_checks(results[key], result)
            elif len(results) == MAX_DATASETS:
                return DatasetProbeResult(source=source, error=ProbeError.TOO_MANY_DATASETS)
            else:
                results[key] = result
    return DatasetProbeResult(source=source, datasets=list(results.values()))


def main() -> None:
    from simpletuner.helpers.configuration.loader import load_env_variables

    payload = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        load_env_variables()
        topology = ProbeTopology.model_validate(payload["topology"]) if payload.get("topology") else None
        result = probe_datasets(payload["config"], payload.get("dataloader"), topology)
    print(result.model_dump_json())


if __name__ == "__main__":
    main()
