import json
import logging
import os
import random
import re
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, List, Optional, Tuple, Union
from urllib.parse import unquote, urlsplit

import requests
import torch
from atomicwrites import atomic_write
from httpx import RequestError
from PIL import Image

from simpletuner.helpers.data_backend.base import BaseDataBackend
from simpletuner.helpers.data_backend.config.image import ImageBackendConfig
from simpletuner.helpers.data_backend.config.validators import validate_webshart_caption_key
from simpletuner.helpers.data_backend.dataset_types import DatasetType, ensure_dataset_type
from simpletuner.helpers.data_backend.filters import DatasetFilter
from simpletuner.helpers.data_backend.hub_credentials import native_token, request_token, sdk_token
from simpletuner.helpers.data_backend.s3_settings import resolve_s3_options
from simpletuner.helpers.data_backend.source_inventory import SourceShard, SourceShardSample
from simpletuner.helpers.image_manipulation.load import load_image, load_video
from simpletuner.helpers.prompts import PromptHandler
from simpletuner.helpers.training import video_file_extensions
from simpletuner.helpers.training.multi_process import should_log

logger = logging.getLogger("WebshartDataBackend")
CaptionValue = Union[str, dict, List[Union[str, dict]]]
if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")


def _shard_cache_capacity(dataset_id: str, configured: float) -> float:
    name = "SIMPLETUNER_WEBSHART_SHARD_CACHE_GIB"
    overrides = os.environ.get(name)
    if overrides is None:
        return configured
    message = f"{name} must be a JSON object mapping dataset IDs to positive finite GiB values."
    try:
        capacities = json.loads(overrides, parse_int=float)
    except (ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not isinstance(capacities, dict) or any(
        not dataset or type(capacity) is not float or not 0 < capacity < float("inf")
        for dataset, capacity in capacities.items()
    ):
        raise ValueError(message)
    return capacities.get(dataset_id, configured)


def _webshart_hub_repo(source: str) -> str:
    repo = source.removeprefix("https://huggingface.co/datasets/").rstrip("/")
    if "://" in repo or source.startswith(("/", "./", "../", "~")):
        raise ValueError("Use a Hugging Face dataset repository, an S3 URL, or an existing local directory.")
    return repo


def _webshart_storage_options(config: ImageBackendConfig) -> dict:
    return {
        "region_name": config.aws_region_name,
        "endpoint_url": config.aws_endpoint_url,
        "aws_access_key_id": config.aws_access_key_id,
        "aws_secret_access_key": config.aws_secret_access_key,
        "aws_session_token": config.aws_session_token,
    }


def _revision_options(source, metadata, format, revision, metadata_revision):
    pins = {}
    for key, value, repository in (("revision", revision, source), ("metadata_revision", metadata_revision, metadata)):
        if value is None:
            continue
        if format != "parquet" or not repository or Path(repository).is_dir() or str(repository).startswith("s3://"):
            raise ValueError(f"webshart.{key} requires a Hugging Face Parquet repository.")
        _webshart_hub_repo(str(repository))
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
            raise ValueError(f"webshart.{key} requires a full Hub commit SHA.")
        pins[key] = value
    return pins


def _browse_revision(config, token):
    source, metadata = config.webshart_source, config.webshart_metadata
    opts = config.webshart or {}
    pins = _revision_options(
        source, metadata, opts.get("format", "tar"), opts.get("revision"), opts.get("metadata_revision")
    )
    if not pins or not metadata:
        return pins
    from webshart.parquet import MANIFEST, _Repository

    # The viewer reads source shards directly. Use the same source commit as the indexed trainer.
    repo = _Repository(metadata, token, revision=pins.get("metadata_revision"))
    manifest = repo.read_json(MANIFEST)
    if manifest.get("format") != "webshart-parquet" or manifest.get("version") != 1:
        raise ValueError("Unsupported Webshart Parquet metadata manifest.")
    pinned = manifest.get("source", {})
    if source.startswith("s3://"):
        if pinned.get("uri") != source.rstrip("/"):
            raise ValueError("The Parquet metadata manifest belongs to a different S3 source.")
    elif not Path(source).is_dir():
        commit = pinned.get("revision")
        if (
            pinned.get("repo_id") != _webshart_hub_repo(source)
            or not isinstance(commit, str)
            or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or pins.get("revision", commit) != commit
        ):
            raise ValueError("The Parquet metadata manifest does not match the selected source revision.")
        return {"revision": commit}
    return {"revision": pins["revision"]} if "revision" in pins else {}


def _pinned_tar_catalogue(config, token):
    location = config.webshart_metadata
    if (config.webshart or {}).get("format", "tar") != "tar" or not location or Path(config.webshart_source).is_dir():
        return None
    import webshart

    discover = getattr(webshart, "discover_tar_catalogue", None)
    if discover is None:
        if location.endswith(".json") and (location.startswith("hf://") or Path(location).is_file()):
            raise ValueError("Install a Webshart build with pinned TAR catalogue support.")
        return None
    return discover(
        _webshart_hub_repo(config.webshart_source),
        location,
        subfolder=config.webshart_subfolder,
        hf_token=token,
    )


def iter_webshart_shards(config: ImageBackendConfig, *, token_names=()) -> Iterator[SourceShard]:
    """Read source catalogue entries without opening shards or preparing sample metadata."""
    source = config.webshart_source
    if not isinstance(source, str) or not source.strip():
        raise ValueError("A WebShart dataset source is required.")
    source = source.strip()
    settings = config.webshart or {}
    format = settings.get("format", "tar")
    if format not in {"tar", "parquet"}:
        raise ValueError("WebShart format must be Tar or Parquet.")
    token = native_token(token_names, config.webshart_hf_token)
    revision = _browse_revision(config, token)
    catalogue = _pinned_tar_catalogue(config, token)
    if catalogue is not None:
        dataset, paths = catalogue
        for index, path in enumerate(paths):
            info = dataset.get_shard_info(index)
            yield SourceShard(path, info["size"], info["num_samples"])
        return
    suffix = f".{format}"
    subfolder = (config.webshart_subfolder or "").rstrip("/")
    folder = PurePosixPath(subfolder)
    if folder.is_absolute() or ".." in folder.parts:
        raise ValueError("The WebShart subfolder must be relative to the source.")
    prefix = f"{folder.as_posix()}/" if folder.parts else ""

    manifest = settings.get("manifest")
    if source.startswith("s3://") or manifest:
        if format != "parquet":
            raise ValueError("WebShart S3 sources and capture manifests require the Parquet format.")
        from webshart.parquet import _Repository

        options = _webshart_storage_options(config)
        options = {key: value for key, value in options.items() if value is not None}
        storage = resolve_s3_options(options) if source.startswith("s3://") else None
        repo = _Repository(source, token, s3_options=storage, **revision)
        if manifest:
            try:
                path = repo.capture_manifest_path(manifest)
            except (KeyError, TypeError) as exc:
                raise ValueError("The WebShart capture descriptor is malformed.") from exc
            records = (
                _iter_s3_capture_records(repo, path, storage) if repo.s3 is not None else repo.iter_capture_records(path)
            )
            try:
                for record in records:
                    if record["path"].startswith(prefix):
                        yield SourceShard(record["path"], record["size"], record["num_rows"])
            except (KeyError, TypeError) as exc:
                raise ValueError("The WebShart capture catalogue is malformed.") from exc
        else:
            for entry in repo.s3.list(repo.prefix + prefix):
                key = entry["key"]
                if key.startswith(repo.prefix + prefix) and key.endswith(suffix):
                    yield SourceShard(key.removeprefix(repo.prefix), entry["size"])
        return

    root = Path(source)
    if root.is_dir():
        for path in (root / subfolder).rglob(f"*{suffix}"):
            if path.is_file():
                yield SourceShard(path.relative_to(root).as_posix(), path.stat().st_size)
        return

    from huggingface_hub import HfApi, RepoFile
    from huggingface_hub.errors import HfHubHTTPError, HFValidationError

    hub = HfApi(token=sdk_token(token_names, config.webshart_hf_token))
    try:
        for entry in hub.list_repo_tree(
            _webshart_hub_repo(source), path_in_repo=subfolder or None, recursive=True, repo_type="dataset", **revision
        ):
            if isinstance(entry, RepoFile) and entry.path.endswith(suffix):
                yield SourceShard(entry.path, entry.size)
    except (HfHubHTTPError, RequestError, requests.RequestException, HFValidationError) as exc:
        raise ValueError("Unable to list WebShart shards on Hugging Face. Check the repository, path and token.") from exc


def read_webshart_shard(
    config: ImageBackendConfig, shard: SourceShard, *, offset: int, limit: int, token_names=()
) -> tuple[int, Iterator[SourceShardSample]]:
    """Read a page of source samples from a selected, catalogue-validated shard."""
    source = config.webshart_source.strip()
    options = config.webshart or {}
    token = native_token(token_names, config.webshart_hf_token)
    if token is None and not source.startswith("s3://") and not Path(source).is_dir():
        from huggingface_hub import get_token

        token = get_token()
    if options.get("format", "tar") == "tar":
        return _read_webshart_tar_shard(config, source, shard.path, token=token, offset=offset, limit=limit)

    from webshart.parquet import _ParquetFile, _Repository

    storage = None
    if source.startswith("s3://"):
        storage = resolve_s3_options({k: v for k, v in _webshart_storage_options(config).items() if v is not None})
    repo = _Repository(source, token, s3_options=storage, **_browse_revision(config, token))
    reader = _ParquetFile(repo.location(shard.path), size=shard.size_bytes, s3=repo.s3, hf_token=repo.token)
    info = reader.info()
    total = info["num_rows"]
    column = (options.get("columns") or {}).get("image") or "image"
    if column not in info["columns"]:
        raise ValueError("The selected Parquet shard has no configured image column.")

    def samples():
        if offset >= total:
            return
        rows = reader.rows(columns=[column], start=offset, stop=min(offset + limit, total))
        for index, row in enumerate(rows, offset):
            payload = row[column]
            if isinstance(payload, dict):
                payload = payload.get("bytes")
            yield SourceShardSample(index, f"Row {index + 1:,}", payload if isinstance(payload, bytes) else None)

    return total, samples()


def _read_webshart_tar_shard(config, source, path, *, token, offset, limit):
    from webshart import TarDataLoader

    dataset, index = _find_tar_shard(config, source, path, token)
    loader = TarDataLoader(dataset, max_file_size=config.webshart_max_file_size or 50_000_000)
    entries = loader.list_samples_in_shard(index)

    def samples():
        for entry in entries[offset : offset + limit]:
            sample = loader.load_sample(index, entry["sample_idx"])
            yield SourceShardSample(entry["sample_idx"], entry["filename"], bytes(sample.data) if sample else None)

    return len(entries), samples()


def _find_tar_shard(config, source, path, token):
    from webshart import discover_dataset

    catalogue = _pinned_tar_catalogue(config, token)
    if catalogue is not None:
        dataset, paths = catalogue
        try:
            return dataset, paths.index(path)
        except ValueError:
            raise ValueError("The selected TAR shard is absent from the pinned catalogue.") from None

    root = Path(source)
    relative = PurePosixPath(path)
    if root.is_dir():
        if not (root / path).resolve().is_relative_to(root.resolve()):
            raise ValueError("The selected shard is outside the dataset source.")
        dataset = discover_dataset(source, hf_token=token, metadata=config.webshart_metadata)
        name = relative.with_suffix("").as_posix()
    else:
        source = _webshart_hub_repo(source)
        parent = relative.parent.as_posix() if relative.parent.parts else None
        dataset = discover_dataset(source, hf_token=token, subfolder=parent, metadata=config.webshart_metadata)
        name = relative.stem

    match = next((entry for entry in dataset.get_stats()["shard_details"] if entry["name"] == name), None)
    if match is None:
        raise ValueError("The selected TAR shard does not have a WebShart index.")
    index = match["index"]
    if dataset.is_remote:
        location = unquote(urlsplit(dataset.get_shard_info(index)["tar_path"]).path)
        if location != f"/datasets/{source}/resolve/main/{path}":
            raise ValueError("The selected TAR shard does not have a WebShart index.")
    return dataset, index


def _iter_s3_capture_records(repo, path: str, storage: dict) -> Iterator[dict]:
    from boto3.s3.transfer import TransferConfig
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError

    from simpletuner.helpers.data_backend.aws import _s3_client

    # Use ranged S3 transfers for large catalogues and WebShart's parser to validate them.
    with TemporaryDirectory() as directory:
        filename = "manifest.jsonl"
        target = Path(directory) / filename
        try:
            with closing(_s3_client(storage, Config(connect_timeout=10, read_timeout=30))) as client:
                key = repo.prefix + path
                if client.head_object(Bucket=repo.bucket, Key=key)["ContentLength"] > 512 * 1024**2:
                    raise ValueError("The WebShart capture catalogue exceeds 512 MiB.")
                client.download_file(repo.bucket, key, str(target), Config=TransferConfig())
        except (BotoCoreError, ClientError) as exc:
            raise OSError("Unable to download the WebShart capture catalogue from S3.") from exc

        local = type(repo)(directory, None)
        local.capture_digest = repo.capture_digest
        yield from local.iter_capture_records(filename)


def test_webshart_connection(config: ImageBackendConfig, *, token_names=()) -> dict:
    """Check access to the configured source without preparing shards or caches."""
    source = config.webshart_source
    options = config.webshart or {}
    if not isinstance(source, str) or not source.strip():
        raise ValueError("A WebShart dataset source is required.")
    source = source.strip()
    format = options.get("format", "tar")
    if format not in {"tar", "parquet"}:
        raise ValueError("WebShart format must be Tar or Parquet.")
    revision = _browse_revision(config, native_token(token_names, config.webshart_hf_token))
    manifest = options.get("manifest")
    if manifest:
        if format != "parquet":
            raise ValueError("A WebShart capture manifest requires the Parquet format.")
        manifest_path = PurePosixPath(manifest)
        if manifest_path.is_absolute() or ".." in manifest_path.parts:
            raise ValueError("The capture manifest must be relative to the dataset source.")
        manifest = manifest_path.as_posix()

    if source.startswith("s3://"):
        if format != "parquet":
            raise ValueError("S3 WebShart sources require the Parquet format.")
        return _probe_s3_source(source, config, manifest)

    directory = Path(source)
    if directory.is_dir():
        if manifest and not (directory / manifest).is_file():
            raise ValueError("The WebShart capture manifest was not found.")
        return {"transport": "local", "manifest_checked": bool(manifest)}

    repo = _webshart_hub_repo(source)

    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError, HFValidationError

    hub_token = sdk_token(token_names, config.webshart_hf_token)
    hub = HfApi(token=hub_token)
    try:
        catalogue = _pinned_tar_catalogue(config, native_token(token_names, config.webshart_hf_token))
        if catalogue is not None:
            from huggingface_hub import get_hf_file_metadata

            dataset, _ = catalogue
            info = dataset.get_shard_info(0)
            for url in (info["tar_path"], info["json_path"]):
                get_hf_file_metadata(url, token=hub_token, timeout=10)
            return {"transport": "huggingface", "manifest_checked": True}
        if manifest:
            if not hub.file_exists(repo, manifest, repo_type="dataset", **revision):
                raise ValueError("The WebShart capture manifest was not found on Hugging Face.")
        elif config.webshart_subfolder:
            next(iter(hub.list_repo_tree(repo, config.webshart_subfolder, repo_type="dataset", **revision)), None)
        else:
            hub.dataset_info(repo, expand=["sha"], timeout=10, **revision)
    except (HfHubHTTPError, RequestError, requests.RequestException, HFValidationError) as exc:
        raise ValueError(
            "Unable to access the WebShart source on Hugging Face. Check the repository, path and token."
        ) from exc
    return {"transport": "huggingface", "manifest_checked": bool(manifest)}


def _probe_s3_source(source: str, config: ImageBackendConfig, manifest: str | None) -> dict:
    parsed = urlsplit(source)
    if not parsed.netloc or parsed.query or parsed.fragment or "@" in parsed.netloc:
        raise ValueError("The WebShart S3 source must be s3://bucket or s3://bucket/prefix.")
    prefix = parsed.path.strip("/")
    options = _webshart_storage_options(config)
    if manifest:
        from webshart._webshart import _S3Store

        resolved = resolve_s3_options({key: value for key, value in options.items() if value is not None})
        try:
            _S3Store(parsed.netloc, **resolved).head("/".join(part for part in (prefix, manifest) if part))
        except FileNotFoundError as exc:
            raise ValueError("The WebShart capture manifest was not found in S3.") from exc
        except PermissionError as exc:
            raise ValueError("S3 denied access to the WebShart capture manifest. Check this server’s credentials.") from exc
        except OSError as exc:
            raise ValueError("Unable to reach the WebShart capture manifest. Check the S3 endpoint and network.") from exc
        return {"transport": "s3", "manifest_checked": True}

    from simpletuner.helpers.data_backend.aws import test_s3_connection

    prefix = "/".join(part for part in (prefix, (config.webshart_subfolder or "").strip("/")) if part)
    details = test_s3_connection(parsed.netloc, prefix=f"{prefix}/" if prefix else "", max_keys=1, **options)
    return {"transport": "s3", "manifest_checked": False, "has_objects": bool(details["sample_keys"])}


@dataclass(frozen=True)
class WebshartSampleRef:
    shard_idx: int
    sample_idx: int
    filename: str


class WebshartDataBackend(BaseDataBackend):
    prepared_partition_shards = 64
    format = "tar"
    SAMPLE_PREFIX = "webshart://"
    PATH_NORMALIZED_SAMPLE_PREFIX = "webshart:/"
    CACHE_EXTENSIONS = {".json", ".pt", ".msgpack", ".safetensors"}

    def __init__(
        self,
        accelerator,
        id: str,
        source: str,
        metadata: Optional[str] = None,
        hf_token: Optional[str] = None,
        subfolder: Optional[str] = None,
        cache_dir: Optional[str] = None,
        metadata_cache_dir: Optional[str] = None,
        shard_cache_dir: Optional[str] = None,
        shard_cache_gb: float = 25.0,
        parallel_downloads: int = 4,
        buffer_size: int = 100,
        max_file_size: int = 500 * 1024 * 1024,
        compress_cache: bool = False,
        dataset_type: Union[str, DatasetType] = DatasetType.IMAGE,
        optimize_captions: bool = False,
        caption_key: Optional[Union[str, List[str]]] = None,
        format: str = "tar",
        manifest: Optional[str] = None,
        columns: Optional[dict] = None,
        aws_region_name: Optional[str] = None,
        aws_endpoint_url: Optional[str] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_session_token: Optional[str] = None,
        aws_max_pool_connections: int = 32,
        shuffle_seed: Optional[int] = None,
        repacked_cache_gb: float = 0,
        hf_dataset_token_names=(),
        revision: str | None = None,
        metadata_revision: str | None = None,
    ):
        if not source:
            raise ValueError("source is required for Webshart data backends.")
        validate_webshart_caption_key(caption_key)
        self.caption_key = caption_key
        if format not in {"tar", "parquet"}:
            raise ValueError("Webshart format must be 'tar' or 'parquet'.")
        if str(source).startswith("s3://") and format != "parquet":
            raise ValueError("S3 Webshart sources require format='parquet'.")
        if format == "tar" and (manifest or any(v not in (None, "") for v in (columns or {}).values())):
            raise ValueError("Webshart manifest and columns require format='parquet'.")
        self.shuffle_seed = shuffle_seed
        self.format = format
        self.manifest = manifest or None
        self.columns = {k: v for k, v in (columns or {}).items() if v not in (None, "")}
        allowed_columns = {"image", "captions", "width", "height"}
        if set(self.columns) - allowed_columns or any(not isinstance(v, str) or not v for v in self.columns.values()):
            raise ValueError("Webshart columns must map image, captions, width, or height to nonempty column names.")
        self.aws_region_name = aws_region_name
        self.aws_endpoint_url = aws_endpoint_url
        self.aws_max_pool_connections = aws_max_pool_connections

        try:
            import webshart
        except ImportError as exc:
            raise ImportError("Webshart data backends require the 'webshart' package to be installed.") from exc

        self.webshart = webshart
        self.accelerator = accelerator
        self.id = id
        self.type = "webshart"
        self.source = str(source)
        self.metadata = str(metadata) if metadata else None
        self.revision, self.metadata_revision = revision, metadata_revision
        pins = _revision_options(self.source, self.metadata, format, revision, metadata_revision)
        self.hf_dataset_token_names = tuple(hf_dataset_token_names)
        self._configured_hf_token = hf_token
        self.hf_token = sdk_token(self.hf_dataset_token_names, hf_token)
        self.subfolder = subfolder
        self.cache_dir = str(cache_dir) if cache_dir else str(Path("cache") / "webshart" / id)
        self.metadata_cache_dir = (
            str(metadata_cache_dir) if metadata_cache_dir else str(Path(self.cache_dir) / "metadata_cache")
        )
        self._configured_shard_cache_gb = float(shard_cache_gb)
        if not 0 <= self._configured_shard_cache_gb < float("inf"):
            raise ValueError("shard_cache_gb must be finite and non-negative; use 0 to disable whole-shard caching.")
        self.shard_cache_gb = _shard_cache_capacity(id, self._configured_shard_cache_gb)
        if self.shard_cache_gb != self._configured_shard_cache_gb:
            logger.info("(id=%s) Using a runtime shard cache capacity of %g GiB.", id, self.shard_cache_gb)
        self.shard_cache_dir = str(shard_cache_dir) if shard_cache_dir else str(Path(self.cache_dir) / "shard_cache")
        if self.shard_cache_gb == 0:
            self.shard_cache_dir = None
        elif (
            shuffle_seed is not None
            and accelerator is not None
            and accelerator.num_processes > 1
            and not Path(source).is_dir()
        ):
            # Webshart permits one active prefill order per cache directory.
            self.shard_cache_dir = str(Path(self.shard_cache_dir) / f"rank-{accelerator.process_index}")
        self.repacked_cache_gb = float(repacked_cache_gb)
        if not 0 <= self.repacked_cache_gb < float("inf"):
            raise ValueError("repacked_cache_gb must be finite and non-negative.")
        if self.repacked_cache_gb and (
            format != "parquet" or not self.shard_cache_dir or Path(source).is_dir() or str(source).startswith("s3://")
        ):
            raise ValueError("repacked_cache_gb requires a Hub Parquet source with a whole-shard cache.")
        self.parallel_downloads = int(parallel_downloads)
        self.buffer_size = int(buffer_size)
        self.max_file_size = int(max_file_size)
        self.compress_cache = compress_cache
        self.dataset_type = ensure_dataset_type(dataset_type, default=DatasetType.IMAGE)
        self.optimize_captions = bool(optimize_captions)
        self._shard_metadata_lock = Lock()
        self._shard_metadata_cache: dict[int, dict] = {}
        self._shard_metadata_cache_limit = 8

        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        Path(self.metadata_cache_dir).mkdir(parents=True, exist_ok=True)

        discovery = {}
        if self.format == "parquet":
            # Each retained payload reader locks its shard against shared-cache eviction.
            cache_remote_shards = self.shard_cache_dir is not None and not Path(self.source).is_dir()
            discovery = {
                "format": "parquet",
                "manifest": self.manifest,
                **pins,
                "metadata_cache_size": 1 if cache_remote_shards else self._shard_metadata_cache_limit,
            }
            if (
                self.manifest is not None
                and getattr(self.webshart.ParquetDataset, "supports_catalogue_cache", False) is True
            ):
                discovery["catalogue_cache_dir"] = self.metadata_cache_dir
            discovery.update({("caption_column" if k == "captions" else f"{k}_column"): v for k, v in self.columns.items()})
            if self.source.startswith("s3://"):
                s3_options = {
                    "region_name": aws_region_name,
                    "endpoint_url": aws_endpoint_url,
                    "aws_access_key_id": aws_access_key_id,
                    "aws_secret_access_key": aws_secret_access_key,
                    "aws_session_token": aws_session_token,
                    "max_connections": aws_max_pool_connections,
                }
                discovery["s3_options"] = resolve_s3_options(
                    {key: value for key, value in s3_options.items() if value is not None}
                )
        self._discovery_options = discovery
        self.dataset = self._open_source()
        if self.format == "parquet":
            self.loader = self.webshart.ParquetDataLoader(self.dataset)
        else:
            self.loader = self.webshart.TarDataLoader(
                self.dataset,
                buffer_size=self.buffer_size,
                max_file_size=self.max_file_size,
                load_file_data=True,
            )
        if self.caption_key is not None and self.format == "tar":
            self.caption_loader = self.webshart.TarDataLoader(
                self.dataset,
                buffer_size=self.buffer_size,
                max_file_size=self.max_file_size,
                load_file_data=False,
            )
        if not hasattr(self.loader, "list_shard_sample_aspect_buckets"):
            loader_name = "ParquetDataLoader" if self.format == "parquet" else "TarDataLoader"
            raise ImportError(
                "SimpleTuner's Webshart backend requires a webshart build that provides "
                f"{loader_name}.list_shard_sample_aspect_buckets()."
            )
        if self.optimize_captions and self.format == "tar":
            self._optimize_caption_metadata()

    def _open_source(self):
        dataset = self.webshart.discover_dataset(
            source=self.source,
            hf_token=native_token(self.hf_dataset_token_names, self._configured_hf_token),
            subfolder=self.subfolder,
            metadata=self.metadata,
            **self._discovery_options,
        )
        if self.format == "tar":
            dataset.enable_metadata_cache(location=self.metadata_cache_dir)
        if self.shard_cache_dir is not None:
            Path(self.shard_cache_dir).mkdir(parents=True, exist_ok=True)
            dataset.enable_shard_cache(
                location=self.shard_cache_dir,
                cache_limit_gb=self.shard_cache_gb,
                parallel_downloads=self.parallel_downloads,
            )
        if self.repacked_cache_gb:
            if not hasattr(dataset, "enable_repacked_cache"):
                raise ValueError("repacked_cache_gb requires Webshart with enable_repacked_cache support.")
            dataset.enable_repacked_cache(Path(self.shard_cache_dir) / ".repacked", self.repacked_cache_gb)
        return dataset

    def seeded_shards(self, seed, *, window_shards=1):
        from webshart.parquet_prefill import shard_order

        prefill = self.sequential_prefill(window_shards, shuffle_seed=seed)
        if prefill is not None:
            return prefill.shard_at, prefill
        order = shard_order(self.num_shards(), seed, group_size=window_shards, prefix_groups=0)
        return order.__getitem__, None

    def sequential_prefill(self, window_shards, *, shuffle_seed=None):
        if self.shard_cache_dir is None or Path(self.source).is_dir():
            return None
        options = {"active_shards": window_shards}
        if shuffle_seed is not None:
            options.update(shuffle_seed=shuffle_seed, group_size=window_shards)
        prefill_gib = os.environ.get("SIMPLETUNER_WEBSHART_PREFILL_GIB")
        if prefill_gib is not None:
            try:
                max_bytes = int(prefill_gib) * 1024**3
            except ValueError as exc:
                raise ValueError("SIMPLETUNER_WEBSHART_PREFILL_GIB must be a non-negative integer.") from exc
            if not 0 <= max_bytes <= 2**64 - 1:
                raise ValueError("SIMPLETUNER_WEBSHART_PREFILL_GIB is outside the supported range.")
            options["max_bytes"] = max_bytes
        downloads = os.environ.get("SIMPLETUNER_WEBSHART_PREFILL_DOWNLOADS")
        if downloads is None:
            return self.dataset.sequential_prefill(**options)
        downloads = int(downloads)
        if downloads < 1:
            raise ValueError("SIMPLETUNER_WEBSHART_PREFILL_DOWNLOADS must be positive.")
        # Keep foreground I/O and the checkpointed dataset configuration independent.
        reader = self._open_source() if self.format == "tar" else self.open_refresh_source().dataset
        reader.enable_shard_cache(self.shard_cache_dir, self.shard_cache_gb, downloads)
        self._share_retrieval_stats(reader)
        return reader.sequential_prefill(**options)

    def _share_retrieval_stats(self, reader):
        if self.shard_cache_dir is not None and (share := getattr(reader, "share_shard_retrieval_stats", None)) is not None:
            share(self.dataset)

    def aspect_batch_prefill(self, transport, *, rank=None):
        if transport is None:
            return None
        from simpletuner.helpers.metadata.backends.webshart_prefill import AspectBatchPrefill

        budget = int(self.repacked_cache_gb * 1024**3) if self.repacked_cache_gb else transport.budget
        shared_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", 1)) if rank is not None and self.shuffle_seed is None else 1
        return AspectBatchPrefill(
            transport, budget, rank=rank, shared_ranks=shared_ranks, range_read_on_miss=self.format == "tar"
        )

    def open_refresh_source(self):
        """An unpinned Parquet reader using the same transport and cache settings."""
        fresh = copy(self)
        fresh._shard_metadata_lock = Lock()
        fresh._shard_metadata_cache = {}
        fresh.dataset = fresh._open_source()
        self._share_retrieval_stats(fresh.dataset)
        if fresh.dataset.fingerprint != self.dataset.fingerprint:
            raise ValueError("The Webshart catalogue changed. Reopen the dataset before preparing the new catalogue.")
        fresh.loader = self.webshart.ParquetDataLoader(fresh.dataset)
        return fresh

    def adopt_refresh_source(self, fresh):
        with self._shard_metadata_lock:
            self.dataset, self.loader = fresh.dataset, fresh.loader
            self._shard_metadata_cache.clear()

    def _optimize_caption_metadata(self) -> None:
        """Fold sidecar captions into the local metadata cache via webshart's coalescer.

        Sidecar-caption datasets (e.g. plain webdataset ``.txt`` members) otherwise cost one
        range-read per sample every time captions are enumerated; after coalescing, the local
        metadata cache serves them as embedded captions.
        """
        probe = getattr(self.dataset, "probe_caption_layout", None)
        coalesce = getattr(self.loader, "coalesce_caption_metadata", None)
        if not callable(probe) or not callable(coalesce):
            raise ImportError(
                "webshart_optimize_captions requires a webshart build that provides "
                "DiscoveredDataset.probe_caption_layout() and TarDataLoader.coalesce_caption_metadata()."
            )

        is_main_process = self.accelerator is None or getattr(self.accelerator, "is_main_process", True)
        if is_main_process:
            layout = str(probe(max_shards=8).get("layout"))
            if layout in ("json_sidecar", "txt_sidecar", "mixed"):
                logger.info(
                    "(id=%s) Coalescing %s captions into the webshart metadata cache...",
                    self.id,
                    layout,
                )
                result = coalesce()
                logger.info(
                    "(id=%s) Coalesced %s captions across %s shards.",
                    self.id,
                    result.get("coalesced_samples"),
                    result.get("shards"),
                )
            else:
                logger.info("(id=%s) Caption layout is '%s'; no coalescing needed.", self.id, layout)
        if self.accelerator is not None and hasattr(self.accelerator, "wait_for_everyone"):
            self.accelerator.wait_for_everyone()

    @classmethod
    def sample_id(cls, shard_idx: int, sample_idx: int, filename: str) -> str:
        return f"{cls.SAMPLE_PREFIX}{int(shard_idx)}/{int(sample_idx)}/{filename}"

    def iter_cache_groups(self, bucket_files: dict):
        """Finish each shard's aspect groups before loading another shard."""
        shard_buckets = {}
        for bucket, files in bucket_files.items():
            for filepath in files:
                shard = self._resolve_sample_ref(filepath).shard_idx
                shard_buckets.setdefault(shard, {}).setdefault(bucket, []).append(filepath)
        for shard in sorted(shard_buckets):
            yield from shard_buckets[shard].items()

    @classmethod
    def normalize_sample_id(cls, identifier: Union[str, Path]) -> str:
        value = str(identifier)
        marker = value.find(cls.SAMPLE_PREFIX)
        if marker >= 0:
            return value[marker:]
        marker = value.find(cls.PATH_NORMALIZED_SAMPLE_PREFIX)
        if marker >= 0:
            remainder = value[marker + len(cls.PATH_NORMALIZED_SAMPLE_PREFIX) :]
            return f"{cls.SAMPLE_PREFIX}{remainder}"
        return value

    @classmethod
    def parse_sample_id(cls, identifier: Union[str, Path]) -> WebshartSampleRef:
        value = cls.normalize_sample_id(identifier)
        if not value.startswith(cls.SAMPLE_PREFIX):
            raise ValueError(f"Invalid webshart sample id: {identifier}")
        remainder = value[len(cls.SAMPLE_PREFIX) :]
        parts = remainder.split("/", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid webshart sample id: {identifier}")
        try:
            shard_idx = int(parts[0])
            sample_idx = int(parts[1])
        except ValueError as exc:
            raise ValueError(f"Invalid webshart sample id: {identifier}") from exc
        return WebshartSampleRef(shard_idx=shard_idx, sample_idx=sample_idx, filename=parts[2])

    def shard_of(self, identifier):
        return self.parse_sample_id(identifier).shard_idx

    def parquet_sample_refs_for_filename(self, filename, *, first_frame=False):
        """Resolve the Parquet source identities represented by a paired filename."""
        shard, separator, basename = filename.rpartition("/")
        row, dot, extension = basename.partition(".")
        if not separator or not dot or len(row) != 12 or not row.isascii() or not row.isdigit():
            return ()
        position = self.dataset.get_shard_position(shard)
        if position is None:
            return ()
        extensions = ("jpg", "jxl") if first_frame and extension == "png" else (extension,)
        return tuple(self.sample_id(position, int(row), f"{shard}/{row}.{suffix}") for suffix in extensions)

    def conditioning_ref(self, pairing_key, *, admits):
        if self.format == "parquet":
            filename = self.parse_sample_id(pairing_key).filename if self.is_sample_id(pairing_key) else pairing_key
            return next((ref for ref in self.parquet_sample_refs_for_filename(filename) if admits(ref)), None)
        self._resolve_sample_ref(pairing_key)
        ref = self.normalize_sample_id(pairing_key)
        return ref if admits(ref) else None

    def _resolve_sample_ref(self, identifier: Union[str, Path]) -> WebshartSampleRef:
        ref = self.parse_sample_id(identifier)
        if self.format == "parquet":
            shard = self.dataset.get_shard_info(ref.shard_idx)
            prefix, _, basename = ref.filename.rpartition("/")
            if prefix != shard["path"] or basename.rsplit(".", 1)[0] != f"{ref.sample_idx:012d}":
                raise ValueError("Parquet sample identity does not match the catalog; rebuild metadata for this snapshot.")
        return ref

    @classmethod
    def is_sample_id(cls, identifier: Union[str, Path]) -> bool:
        sample_id = cls.normalize_sample_id(identifier)
        if not sample_id.startswith(cls.SAMPLE_PREFIX):
            return False
        return cls.filename_suffix(sample_id) not in {".pt", ".safetensors"}

    @staticmethod
    def filename_suffix(filename: str) -> str:
        name = next((part for part in reversed(filename.split("/")) if part and part != "."), "")
        suffix_start = name.rfind(".")
        return name[suffix_start:].lower() if 0 < suffix_start < len(name) - 1 else ""

    @staticmethod
    def caption_sidecar_filename(filename: str) -> str:
        basename_start = filename.rfind("/") + 1
        suffix_start = filename.rfind(".")
        stem = filename[:suffix_start] if basename_start < suffix_start < len(filename) - 1 else filename
        return f"{stem}.txt"

    @classmethod
    def _normalise_file_extensions(cls, file_extensions: Optional[list]) -> set[str]:
        return {
            extension.lower() if str(extension).startswith(".") else f".{str(extension).lower()}"
            for extension in file_extensions or []
        }

    def _list_cache_files(
        self,
        file_extensions: Optional[list] = None,
        instance_data_dir: str = None,
    ) -> List[Tuple[str, List, List[str]]]:
        root = Path(instance_data_dir) if instance_data_dir else Path(self.cache_dir)
        if not root.exists():
            return []

        wanted_extensions = self._normalise_file_extensions(file_extensions)
        results = []
        for current_root, dirs, files in os.walk(root):
            matched_files = []
            for filename in files:
                if wanted_extensions and Path(filename).suffix.lower() not in wanted_extensions:
                    continue
                matched_files.append(filename)
            results.append((current_root, dirs, matched_files))
        return results

    def _cache_path(self, identifier: Union[str, Path]) -> Path:
        path = Path(identifier)
        if path.is_absolute() or str(path.parent) not in ("", "."):
            return path

        suffix = path.suffix.lower()
        if suffix == ".json":
            return Path(self.cache_dir) / "webshart_metadata" / self.id / path.name
        if suffix in {".pt", ".safetensors"}:
            return Path(self.cache_dir) / "vae" / self.id / path.name
        return Path(self.cache_dir) / "cache" / self.id / path.name

    def _is_cache_identifier(self, identifier: Union[str, Path]) -> bool:
        return self.filename_suffix(str(identifier)) in self.CACHE_EXTENSIONS

    def _read_sample_bytes(self, identifier: Union[str, Path]) -> bytes:
        sample_ref = self._resolve_sample_ref(identifier)
        max_attempts = 6
        for attempt in range(max_attempts):
            try:
                entry = self.loader.load_sample(
                    sample_ref.shard_idx, sample_ref.sample_idx, **({"load_sidecars": False} if self.format == "tar" else {})
                )
                return bytes(entry.data)
            except Exception as exc:
                message = str(exc).lower()
                retryable = any(
                    marker in message
                    for marker in (
                        "rate limit",
                        "http 429",
                        "status code 429",
                        "connection reset",
                        "temporarily unavailable",
                        "timed out",
                        "timeout",
                    )
                )
                if not retryable or attempt + 1 >= max_attempts:
                    raise
                delay = min(30.0, 2.0**attempt) + random.uniform(0.0, 1.0)
                logger.warning(
                    "Transient error reading Webshart sample %s; retrying in %.1fs (%d/%d): %s",
                    identifier,
                    delay,
                    attempt + 1,
                    max_attempts,
                    exc,
                )
                time.sleep(delay)

    def read_sample_head_tail(
        self,
        identifier: Union[str, Path],
        *,
        file_metadata: Optional[dict] = None,
        head_bytes: int = 4096,
        tail_bytes: int = 131072,
    ) -> tuple[bytes, bytes, int]:
        """Range-read the beginning and end of a sample without loading its full TAR member."""
        sample_ref = self._resolve_sample_ref(identifier)
        metadata = file_metadata or self.get_shard_metadata(sample_ref.shard_idx).get(sample_ref.filename, {})
        offset = metadata.get("offset")
        length = metadata.get("length", metadata.get("size"))
        shard_info = self.dataset.get_shard_info(sample_ref.shard_idx)
        tar_path = shard_info.get("tar_path") if isinstance(shard_info, dict) else None
        if offset is None or length is None or not str(tar_path or "").startswith(("http://", "https://")):
            raise ValueError(f"Range metadata is unavailable for Webshart sample {identifier}.")

        offset = int(offset)
        length = int(length)
        if length <= 0:
            raise ValueError(f"Invalid Webshart sample length for {identifier}: {length}")

        token = self._configured_hf_token
        if token is True:
            from huggingface_hub import get_token

            token = get_token()

        def _read_range(relative_start: int, relative_end: int) -> bytes:
            absolute_start = offset + relative_start
            absolute_end = offset + relative_end
            headers = {"Range": f"bytes={absolute_start}-{absolute_end}"}
            selected = request_token(self.hf_dataset_token_names, str(tar_path), token)
            if selected:
                headers["Authorization"] = f"Bearer {selected}"
            response = requests.get(str(tar_path), headers=headers, stream=True, timeout=(10, 60))
            try:
                if response.status_code != 206:
                    raise IOError(f"Range request for {identifier} returned HTTP {response.status_code} instead of 206.")
                payload = response.content
            finally:
                response.close()
            expected_size = relative_end - relative_start + 1
            if len(payload) != expected_size:
                raise IOError(f"Range request for {identifier} returned {len(payload)} bytes; expected {expected_size}.")
            return payload

        head_size = min(max(1, int(head_bytes)), length)
        tail_size = min(max(1, int(tail_bytes)), length)
        head = _read_range(0, head_size - 1)
        if tail_size == length:
            tail = head if head_size == length else _read_range(0, length - 1)
        else:
            tail = _read_range(length - tail_size, length - 1)
        return head, tail, length

    def get_sample_metadata(self, image_path: str) -> dict:
        sample_ref = self._resolve_sample_ref(image_path)
        sample_metadata = self.get_shard_metadata(sample_ref.shard_idx).get(sample_ref.filename, {}) or {}
        if (
            self.caption_key is not None
            and sample_metadata.get("json_metadata") is None
            and sample_metadata.get("json_path")
        ):
            payload = self.caption_loader.load_sample_json(sample_ref.shard_idx, sample_ref.sample_idx)
            if payload is not None:
                sample_metadata["json_metadata"] = json.loads(payload)
        return sample_metadata

    @property
    def supports_caption_projection(self):
        return self.format == "parquet" and hasattr(self.dataset, "read_metadata_rows")

    @property
    def caption_projection_strategy(self):
        return (
            "webshart"
            if self.supports_caption_projection or (self.format == "tar" and self.caption_key is not None)
            else None
        )

    def caption_fields(self):
        fields = {"captions", "url_status", "stored_bytes", "stored_format"}
        if self.caption_key is not None:
            fields.add("json_metadata")
            fields.update([self.caption_key] if isinstance(self.caption_key, str) else self.caption_key)
        return fields

    def read_caption_batch(self, paths):
        """Return captions in input order, including repeated and missing samples."""
        if self.format == "tar":
            paths = list(paths)
            unique = dict.fromkeys(paths)
            if len(unique) <= 1 or self.parallel_downloads == 1:
                captions = {path: self.get_caption(path) for path in unique}
            else:
                with ThreadPoolExecutor(max_workers=self.parallel_downloads) as pool:
                    captions = dict(zip(unique, pool.map(self.get_caption, unique), strict=True))
            return [captions[path] for path in paths]
        groups = {}
        for position, path in enumerate(paths):
            ref = self._resolve_sample_ref(path)
            groups.setdefault(ref.shard_idx, []).append((position, ref))
        result = [None] * len(paths)
        fields = self.caption_fields()
        if self.metadata and self.caption_key is None:
            fields.add("caption_present")
        for shard_idx, selected in groups.items():
            rows = self.dataset.read_metadata_rows(shard_idx, [ref.sample_idx for _, ref in selected], fields=fields)
            for (position, ref), row in zip(selected, rows, strict=True):
                if row.get("url_status", "ok") != "ok" or ("stored_bytes" in row and not row["stored_bytes"]):
                    continue
                suffix = ".jxl" if row.get("stored_format") == "jxl" else ".jpg"
                if self.filename_suffix(ref.filename) == suffix:
                    row.update(sample_idx=ref.sample_idx, shard_idx=shard_idx, filename=ref.filename)
                    caption = self._caption_from_metadata(row)
                    if row.get("caption_present") is True and not caption:
                        raise ValueError(
                            f"Webshart metadata marks {ref.filename} as captioned but its configured caption column is empty."
                        )
                    result[position] = caption
        return result

    def _caption_from_metadata(self, metadata):
        if self.caption_key is not None:
            return self._select_caption_keys(metadata)
        caption = metadata.get("captions")
        if caption:
            values = PromptHandler._caption_payload_values(caption)
            return values if isinstance(caption, list) else values[0] if values else None
        return None

    def get_caption(self, image_path: str) -> Optional[CaptionValue]:
        if not self.is_sample_id(image_path):
            return None
        if self.supports_caption_projection:
            return self.read_caption_batch([image_path])[0]
        caption = self._caption_from_metadata(self.get_sample_metadata(image_path))
        if caption is not None or self.caption_key is not None or self.format == "parquet":
            return caption
        sample_ref = self._resolve_sample_ref(image_path)
        caption_filename = self.caption_sidecar_filename(sample_ref.filename)
        if caption_filename not in self.get_shard_metadata(sample_ref.shard_idx):
            return None
        caption = self.loader.load_caption(sample_ref.shard_idx, sample_ref.sample_idx)
        return str(caption).strip() if caption is not None else None

    def _select_caption_keys(self, sample_metadata: dict) -> Optional[CaptionValue]:
        json_metadata = sample_metadata.get("json_metadata") or {}
        sources = [json_metadata, sample_metadata]
        sources.extend(source.get("captions") for source in list(sources) if isinstance(source, dict))
        keys = [self.caption_key] if isinstance(self.caption_key, str) else self.caption_key
        captions = []
        for key in keys:
            for source in sources:
                if isinstance(source, dict) and key in source:
                    captions.extend(PromptHandler._caption_payload_values(source[key]))
                    break
        if not captions:
            return None
        if isinstance(self.caption_key, str) and len(captions) == 1:
            return captions[0]
        return captions

    def read(self, identifier: Union[str, Path], as_byteIO: bool = False) -> Any:
        if self.is_sample_id(identifier):
            identifier = self.normalize_sample_id(identifier)
            data = self._read_sample_bytes(identifier)
            return BytesIO(data) if as_byteIO else data

        cache_path = self._cache_path(identifier)
        with cache_path.open("rb") as handle:
            data = handle.read()
        return BytesIO(data) if as_byteIO else data

    def write(self, identifier: Union[str, Path], data: Any) -> None:
        if self.is_sample_id(identifier):
            raise NotImplementedError("Webshart datasets are read-only.")

        cache_path = self._cache_path(identifier)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.suffix.lower() == ".json":
            with atomic_write(cache_path, mode="w", encoding="utf-8", overwrite=True) as handle:
                if isinstance(data, (dict, list)):
                    json.dump(data, handle, default=os.fspath)
                else:
                    handle.write(data.decode("utf-8") if isinstance(data, bytes) else str(data))
            return

        with atomic_write(cache_path, mode="wb", encoding=None, overwrite=True) as handle:
            if isinstance(data, bytes):
                handle.write(data)
            else:
                torch.save(data, handle)

    def write_membership(self, identifier, buckets, properties, *, shard_of=None):
        from simpletuner.helpers.metadata.backends.webshart_membership import write_membership

        write_membership(self._cache_path(identifier), buckets, properties, shard_of=shard_of)

    def write_geometry(self, identifier, records):
        path = self._cache_path(identifier)
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256()
        with atomic_write(path, mode="wb", overwrite=True) as handle:

            def write(data):
                digest.update(data)
                handle.write(data)

            write(b"{")
            for index, (ref, metadata) in enumerate(records.items()):
                if index:
                    write(b",")
                write(json.dumps(str(ref)).encode())
                write(b":")
                write(json.dumps(metadata).encode())
            write(b"}")
        return digest.hexdigest()

    def delete(self, identifier: Union[str, Path]) -> None:
        if self.is_sample_id(identifier):
            raise NotImplementedError("Webshart datasets are read-only.")
        self._cache_path(identifier).unlink()

    def exists(self, identifier: Union[str, Path]) -> bool:
        if self.is_sample_id(identifier):
            try:
                identifier = self.normalize_sample_id(identifier)
                sample_ref = self._resolve_sample_ref(identifier)
                shard_info = self.dataset.get_shard_info(sample_ref.shard_idx)
                num_samples = shard_info.get("num_samples")
                return num_samples is None or 0 <= sample_ref.sample_idx < int(num_samples)
            except Exception:
                return False
        return self._cache_path(identifier).exists()

    def open_file(self, identifier: Union[str, Path], mode: str):
        if mode not in {"r", "rt", "rb"}:
            raise NotImplementedError("Webshart data backend does not support open_file writes.")
        if self.is_sample_id(identifier):
            return BytesIO(self.read(identifier))
        return self._cache_path(identifier).open(mode)

    def list_files(self, file_extensions: list = None, instance_data_dir: str = None) -> List[Tuple[str, List, List[str]]]:
        requested_extensions = self._normalise_file_extensions(file_extensions)
        if requested_extensions and requested_extensions.issubset(self.CACHE_EXTENSIONS):
            return self._list_cache_files(file_extensions=file_extensions, instance_data_dir=instance_data_dir)

        files = []
        for shard_idx in range(self.num_shards()):
            samples = (
                self.loader.list_samples_in_shard(shard_idx)
                if self.format == "parquet"
                else [
                    {"sample_idx": i, "filename": name}
                    for i, name in enumerate(self.dataset.list_samples_in_shard(shard_idx))
                ]
            )
            for sample in samples:
                sample_idx, filename = sample["sample_idx"], sample["filename"]
                if file_extensions:
                    ext = os.path.splitext(filename)[1].lower().strip(".")
                    if ext not in file_extensions:
                        continue
                files.append(self.sample_id(shard_idx, sample_idx, filename))
        return [("", [], files)]

    def get_abs_path(self, sample_path: str = None) -> Optional[str]:
        if sample_path is None:
            return None
        if self.is_sample_id(sample_path) and self.exists(sample_path):
            return self.normalize_sample_id(sample_path)
        cache_path = self._cache_path(sample_path)
        return str(cache_path) if cache_path.exists() else None

    def _require_image_decoders(self, filepaths):
        if any(self.filename_suffix(self.normalize_sample_id(path)) == ".jxl" for path in filepaths):
            if ".jxl" not in Image.registered_extensions():
                raise ImportError(
                    "Webshart JPEG XL samples require pillow-jxl-plugin. Install SimpleTuner with the jxl extra."
                )

    def read_image(self, filepath: str, delete_problematic_images: bool = False):
        self._require_image_decoders((filepath,))
        try:
            file_extension = self.filename_suffix(self.normalize_sample_id(filepath)).strip(".")
            loader = load_video if file_extension in video_file_extensions else load_image
            return loader(self.read(filepath, as_byteIO=True))
        except Exception as exc:
            logger.error("Error opening webshart sample %s: %s", filepath, exc)
            if delete_problematic_images:
                logger.warning("Cannot delete from webshart dataset - skipping problematic image")
            return None

    @property
    def supports_sparse_payload_reads(self):
        # Indexed TAR members use byte ranges on a cache miss, including rows carried from an older shard.
        if self.format == "tar":
            return True
        return self.format == "parquet" and getattr(self.loader, "supports_sparse_payload_reads", False) is True

    def read_image_batch(self, filepaths: list, delete_problematic_images: bool = False, *, cache_payload=None):
        if self.format == "parquet" and all(self.is_sample_id(path) for path in filepaths):
            self._require_image_decoders(filepaths)
            refs = [self._resolve_sample_ref(path) for path in filepaths]
            read_options = {"metadata_fields": ()} if self.supports_caption_projection else {}
            if cache_payload is not None and self.supports_sparse_payload_reads:
                read_options["cache_payload"] = cache_payload
            samples = self.loader.load_samples(
                [(ref.shard_idx, ref.sample_idx) for ref in refs],
                parallel_reads=self.parallel_downloads,
                **read_options,
            )
            available_keys, output_images = [], []
            for filepath, sample in zip(filepaths, samples, strict=True):
                if sample.data is None:
                    continue
                try:
                    image = load_image(BytesIO(sample.data))
                except Exception as exc:
                    logger.warning("Unable to decode webshart sample %s: %s", filepath, exc)
                    continue
                if image is not None:
                    available_keys.append(filepath)
                    output_images.append(image)
            return available_keys, output_images
        available_keys = []
        output_images = []
        for filepath in filepaths:
            image = self.read_image(filepath, delete_problematic_images=delete_problematic_images)
            if image is None:
                logger.warning("Unable to load webshart sample '%s', skipping.", filepath)
                continue
            available_keys.append(filepath)
            output_images.append(image)
        return available_keys, output_images

    def create_directory(self, directory_path):
        Path(directory_path).mkdir(parents=True, exist_ok=True)

    def torch_load(self, filename):
        data = self.read(filename, as_byteIO=True)
        if self.compress_cache:
            data = self._decompress_torch(data)
        data.seek(0)
        return torch.load(data, map_location="cpu")

    def torch_save(self, data, filename):
        if self.compress_cache:
            data = self._compress_torch(data)
        self.write(filename, data)

    def write_batch(self, identifiers, files):
        for identifier, data in zip(identifiers, files):
            self.write(identifier, data)

    def get_instance_representation(self) -> dict:
        return {
            "backend_type": "webshart",
            "id": self.id,
            "source": self.source,
            "format": self.format,
            "revision": self.revision,
            "metadata_revision": self.metadata_revision,
            "dataset_fingerprint": self.dataset.fingerprint if self.format == "parquet" else None,
            "manifest": self.manifest,
            "shuffle_seed": self.shuffle_seed,
            "columns": self.columns,
            "aws_region_name": self.aws_region_name,
            "aws_endpoint_url": self.aws_endpoint_url,
            "aws_max_pool_connections": self.aws_max_pool_connections,
            "metadata": self.metadata,
            "hf_token": self._configured_hf_token,
            "hf_dataset_token_names": list(self.hf_dataset_token_names),
            "subfolder": self.subfolder,
            "cache_dir": self.cache_dir,
            "metadata_cache_dir": self.metadata_cache_dir,
            "shard_cache_dir": self.shard_cache_dir,
            "shard_cache_gb": self._configured_shard_cache_gb,
            "repacked_cache_gb": self.repacked_cache_gb,
            "parallel_downloads": self.parallel_downloads,
            "buffer_size": self.buffer_size,
            "max_file_size": self.max_file_size,
            "compress_cache": self.compress_cache,
            "dataset_type": self.dataset_type.value,
            "caption_key": self.caption_key,
        }

    @staticmethod
    def from_instance_representation(representation: dict) -> "WebshartDataBackend":
        if representation.get("backend_type") != "webshart":
            raise ValueError(f"Expected backend_type 'webshart', got {representation.get('backend_type')}")
        backend = WebshartDataBackend(
            accelerator=None,
            id=representation["id"],
            source=representation["source"],
            format=representation.get("format", "tar"),
            manifest=representation.get("manifest"),
            revision=representation.get("revision"),
            metadata_revision=representation.get("metadata_revision"),
            shuffle_seed=representation.get("shuffle_seed"),
            columns=representation.get("columns"),
            aws_region_name=representation.get("aws_region_name"),
            aws_endpoint_url=representation.get("aws_endpoint_url"),
            aws_max_pool_connections=representation.get("aws_max_pool_connections", 32),
            metadata=representation.get("metadata"),
            hf_token=representation.get("hf_token"),
            hf_dataset_token_names=representation.get("hf_dataset_token_names", ()),
            subfolder=representation.get("subfolder"),
            cache_dir=representation.get("cache_dir"),
            metadata_cache_dir=representation.get("metadata_cache_dir"),
            shard_cache_dir=representation.get("shard_cache_dir"),
            shard_cache_gb=representation.get("shard_cache_gb", 25.0),
            repacked_cache_gb=representation.get("repacked_cache_gb", 0),
            parallel_downloads=representation.get("parallel_downloads", 4),
            buffer_size=representation.get("buffer_size", 100),
            max_file_size=representation.get("max_file_size", 500 * 1024 * 1024),
            compress_cache=representation.get("compress_cache", False),
            dataset_type=representation.get("dataset_type", DatasetType.IMAGE),
            caption_key=representation.get("caption_key"),
        )
        expected = representation.get("dataset_fingerprint")
        if expected is not None and expected != backend.dataset.fingerprint:
            raise ValueError("Parquet catalog changed since worker serialization; reopen the dataset with a fixed snapshot.")
        return backend

    def count_source_rows(self, *, exclude_null_images=False):
        if self.format != "parquet":
            return super().count_source_rows(exclude_null_images=exclude_null_images)
        if not exclude_null_images:
            return len(self.dataset)
        count_rows = getattr(self.dataset, "count_rows", None)
        if count_rows is None:
            raise NotImplementedError("The installed Webshart reader does not support counting non-null image rows.")
        return count_rows(exclude_null_images=True)

    def prepared_partition_identity(self, indices):
        """Identify capture shards from the manifest without opening their objects."""
        if self.format != "parquet" or getattr(self.dataset, "physical_row_count", None) is None:
            return None
        shards = []
        for index in indices:
            shard = self.dataset.get_shard_info(index)
            if not shard.get("sha256"):
                return None
            shards.append((index, shard["path"], shard["sha256"], shard["size"], shard["num_rows"]))
        endpoint = None
        if self.source.startswith("s3://"):
            endpoint = (
                self.aws_endpoint_url
                or os.environ.get("AWS_ENDPOINT_URL_S3")
                or os.environ.get("AWS_ENDPOINT_URL")
                or os.environ.get("AWS_ENDPOINT")
            )
        return (self.source, endpoint, self.columns, shards)

    def num_shards(self) -> int:
        value = getattr(self.dataset, "num_shards", None)
        if callable(value):
            return int(value())
        return int(value)

    def shard_size(self, index: int) -> int:
        with self._shard_metadata_lock:
            return self.dataset.get_shard_info(index)["size"]

    def worker_runtime_stats(self):
        snapshot = getattr(self.dataset, "get_shard_retrieval_stats", None)
        if snapshot is not None:
            with self._shard_metadata_lock:
                cache = snapshot()
            if cache is not None:
                return {"shard_cache": cache}

    def get_shard_metadata(self, shard_idx: int) -> dict:
        # Caption scans call this once per sample; without memoization each call
        # re-fetches and copies the full shard metadata (~200ms x dataset size).
        shard_idx = int(shard_idx)
        with self._shard_metadata_lock:
            cached = self._shard_metadata_cache.get(shard_idx)
            if cached is None:
                cached = dict(self.loader.get_metadata(shard_idx))
                if len(self._shard_metadata_cache) >= self._shard_metadata_cache_limit:
                    self._shard_metadata_cache.pop(next(iter(self._shard_metadata_cache)))
                self._shard_metadata_cache[shard_idx] = cached
            return cached

    def list_shard_sample_aspect_buckets(
        self,
        shard_indices: list[int],
        key: str = "aspect",
        target_pixel_area: Optional[int] = None,
        target_resolution_multiple: int = 64,
        round_to: Optional[int] = 2,
        dataset_filter: Optional[DatasetFilter] = None,
        metadata_fields=None,
        row_filter=None,
    ) -> list[dict]:
        if self.format == "parquet":
            results = self.loader.list_shard_sample_aspect_buckets(
                shard_indices,
                key=key,
                target_pixel_area=target_pixel_area,
                target_resolution_multiple=target_resolution_multiple,
                round_to=round_to,
                **({"row_filter": row_filter} if row_filter is not None else {}),
                **({"metadata_fields": metadata_fields} if metadata_fields is not None else {}),
            )
            if dataset_filter is not None and dataset_filter.path_active():
                for result in results:
                    result["buckets"] = {
                        bucket: [entry for entry in entries if dataset_filter.matches_path(entry["filename"])]
                        for bucket, entries in result["buckets"].items()
                    }
            return results
        if dataset_filter is not None and dataset_filter.path_active():
            if not hasattr(self.loader, "list_shard_sample_aspect_buckets_filtered"):
                raise ImportError(
                    "Webshart path filtering requires a webshart build that provides "
                    "TarDataLoader.list_shard_sample_aspect_buckets_filtered()."
                )
            return self.loader.list_shard_sample_aspect_buckets_filtered(
                shard_indices,
                key=key,
                target_pixel_area=target_pixel_area,
                target_resolution_multiple=target_resolution_multiple,
                round_to=round_to,
                **dataset_filter.path.to_webshart_kwargs(),
            )
        return self.loader.list_shard_sample_aspect_buckets(
            shard_indices,
            key=key,
            target_pixel_area=target_pixel_area,
            target_resolution_multiple=target_resolution_multiple,
            round_to=round_to,
        )

    def list_samples_in_shard(
        self,
        shard_idx: int,
        dataset_filter: Optional[DatasetFilter] = None,
        row_filter=None,
    ) -> list[dict]:
        if self.format == "parquet":
            samples = self.loader.list_samples_in_shard(
                shard_idx, **({"row_filter": row_filter} if row_filter is not None else {})
            )
            return [entry for entry in samples if dataset_filter is None or dataset_filter.matches_path(entry["filename"])]
        if dataset_filter is not None and dataset_filter.path_active():
            if not hasattr(self.loader, "list_samples_in_shard_filtered"):
                raise ImportError(
                    "Webshart path filtering requires a webshart build that provides "
                    "TarDataLoader.list_samples_in_shard_filtered()."
                )
            return self.loader.list_samples_in_shard_filtered(
                shard_idx,
                **dataset_filter.path.to_webshart_kwargs(),
            )
        return list(self.loader.list_samples_in_shard(shard_idx))
