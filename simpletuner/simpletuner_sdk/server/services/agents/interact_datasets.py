"""Opt-in saved dataloader context and backend-bound metadata-only browsing."""

import hashlib
import json
import math
import os
import re
from collections import Counter
from contextlib import closing
from itertools import islice
from pathlib import Path

from fastapi import HTTPException

from .interact import InteractError

MAX_PATH = 1024
MAX_CURSOR = 4096
MAX_ENTRIES = 200
MAX_SCANNED = 2000
MAX_CONTEXT = 20 * 1024
BACKEND_TYPES = {"local", "aws", "csv", "huggingface", "webshart", "memory"}
SOURCE_FIELDS = {
    "local": ("instance_data_dir",),
    "aws": ("aws_data_prefix", "instance_data_dir"),
    "csv": ("csv_file",),
}
S3_OPTIONS = {
    "region_name": "aws_region_name",
    "endpoint_url": "aws_endpoint_url",
    "aws_access_key_id": "aws_access_key_id",
    "aws_secret_access_key": "aws_secret_access_key",
    "aws_session_token": "aws_session_token",
}
_SENSITIVE = re.compile(
    r"(?:\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|(?:hf_|gh[pousr]_|github_pat_|sk-(?:proj-|live-)?)[A-Za-z0-9_-]{12,}"
    r"|(?:^|[/._ -])(?:credentials?|secrets?|tokens?|id_rsa|id_ed25519|passwd|shadow)(?:$|[/._ =-]))",
    re.IGNORECASE,
)


def _safe_path(value: object, *, local: bool = False) -> bool:
    # Omit URIs entirely, including encoded delimiters and credentials in a URI's path.
    if not isinstance(value, str) or not 0 < len(value) <= MAX_PATH or value != value.strip():
        return False
    if local and re.match(r"^[A-Za-z]:[/\\]", value):
        value = value[2:].replace("\\", "/")
    forbidden = ":?\\" if local else ":?@#%&=\\"
    return (
        all(char.isprintable() and char not in forbidden for char in value)
        and not _SENSITIVE.search(value)
        and not re.search(r"%[A-Fa-f0-9]{2}", value)
    )


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[\w][\w .-]{0,127}", value)) and not _SENSITIVE.search(value)


def _bucket(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", value))


def _datasets(config: dict) -> list[dict]:
    from ..configs_service import CONFIGS_SERVICE, ConfigServiceError

    path = config.get("data_backend_config") or config.get("--data_backend_config")
    if not isinstance(path, str) or not path:
        raise InteractError(404, "No dataloader is configured in this saved environment.")
    try:
        # Apply the same path resolution and allowed directories as the editor's config read.
        entries = CONFIGS_SERVICE.read_data_backend_file(path)
    except ConfigServiceError as exc:
        raise InteractError(404, "The saved dataloader is unavailable on this server. It may be on a worker.") from exc
    if not isinstance(entries, list):
        raise InteractError(422, "The saved dataloader does not contain a list of datasets.")
    return [item for item in entries if isinstance(item, dict)]


def _kind(entry: dict) -> str:
    kind = entry.get("type", "local")
    return kind if isinstance(kind, str) and kind in BACKEND_TYPES else "unsupported"


def _browsable(entry: dict) -> bool:
    if entry.get("disabled") or entry.get("disable"):
        return False
    kind = _kind(entry)
    return (
        kind == "local"
        or (kind == "csv" and _safe_path(entry.get("csv_file"), local=True))
        or (kind == "aws" and _bucket(entry.get("aws_bucket_name")))
    )


def _source_paths(entry: dict) -> list[str]:
    paths = []
    kind = _kind(entry)
    sources = [entry.get(key) for key in SOURCE_FIELDS.get(kind, ())]
    if kind == "webshart":
        block = entry.get("webshart")
        sources.append(entry.get("source", block.get("source") if isinstance(block, dict) else None))
    for raw in sources:
        values = raw if isinstance(raw, list) else [raw]
        for value in values[:4]:
            if _safe_path(value, local=kind in {"local", "csv", "webshart"}) and value not in paths:
                paths.append(value)
    return paths


def dataset_context(config: dict) -> dict:
    from simpletuner.helpers.data_backend.dataset_types import DatasetType

    try:
        entries = _datasets(config)
    except InteractError as exc:
        return {"datasets": [], "dataset_notice": str(exc)}
    counts = Counter(entry["id"] for entry in entries if _identifier(entry.get("id")))
    summaries, scopes = [], {}
    context_size = 0
    local_scope = (
        _local_scope() if any(_kind(entry) in {"local", "csv"} and _browsable(entry) for entry in entries) else None
    )
    for entry in entries:
        backend_id = entry.get("id")
        if not _identifier(backend_id):
            continue
        kind = _kind(entry)
        can_browse = counts[backend_id] == 1 and _browsable(entry) and (kind == "aws" or local_scope is not None)
        summary = {"id": backend_id, "type": kind, "can_browse": can_browse}
        dataset_type = entry.get("dataset_type")
        if dataset_type in tuple(item.value for item in DatasetType):
            summary["dataset_type"] = dataset_type
        for key in ("resolution", "minimum_image_size", "maximum_image_size", "target_downsample_size"):
            value = entry.get(key)
            if type(value) in (int, float) and 0 < value <= 1_000_000 and math.isfinite(value):
                summary[key] = value
        resolution_type = entry.get("resolution_type")
        if resolution_type in ("pixel", "area", "pixel_area"):
            summary["resolution_type"] = resolution_type
        if kind == "aws" and _bucket(entry.get("aws_bucket_name")):
            summary["bucket"] = entry["aws_bucket_name"]
        if kind == "huggingface":
            block = entry.get("huggingface")
            name = entry.get("dataset_name", block.get("dataset_name") if isinstance(block, dict) else None)
            if _safe_path(name) and re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", name):
                summary["dataset_name"] = name
        if paths := _source_paths(entry):
            summary["paths"] = paths
        for cache_key in ("cache_dir", "cache_dir_vae"):
            cache_path = entry.get(cache_key)
            if _safe_path(cache_path, local=True):
                summary[cache_key] = cache_path
        if entry.get("disabled") is True or entry.get("disable") is True:
            summary["disabled"] = True
        context_size += len(json.dumps(summary, ensure_ascii=True)) + 2
        if context_size > MAX_CONTEXT:
            break
        summaries.append(summary)
        if can_browse:
            scopes[backend_id] = _fingerprint(config, entry, local_scope if kind != "aws" else None)
        if len(summaries) == 24:
            break
    result = {"datasets": summaries, "dataset_source": "saved_environment", "dataset_scopes": scopes}
    if len(summaries) < sum(counts.values()):
        result["dataset_notice"] = "The dataset summary was shortened to fit in the conversation."
    return result


def _local_scope() -> tuple[str | None, bool] | None:
    from ...routes.datasets import _dataset_browse_scope

    root, allow_outside = _dataset_browse_scope()
    if not root and not allow_outside:
        return None
    return str(Path(root).resolve()) if root else None, allow_outside


def _fingerprint(config: dict, entry: dict, local_scope: tuple | None) -> str:
    # Private binding only. Never return config values or the digest to the browser or agent.
    material = [config.get("data_backend_config") or config.get("--data_backend_config"), entry, local_scope]
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


def _scope(environment: str, backend_id: str) -> tuple[dict, tuple | None, str]:
    from ..configs_service import CONFIGS_SERVICE, ConfigServiceError

    if not _identifier(backend_id):
        raise InteractError(422, "Invalid dataset backend ID.")
    try:
        config = CONFIGS_SERVICE.get_config(environment)["config"]
    except ConfigServiceError as exc:
        raise InteractError(404, "The selected saved training environment is unavailable.") from exc
    entries = [entry for entry in _datasets(config) if entry.get("id") == backend_id]
    if len(entries) != 1 or not _browsable(entries[0]):
        raise InteractError(422, "File browsing is not available for this dataset backend.")
    entry = entries[0]
    local_scope = _local_scope() if _kind(entry) != "aws" else None
    if _kind(entry) != "aws" and local_scope is None:
        raise InteractError(422, "No dataset browser root is configured on this server.")
    return entry, local_scope, _fingerprint(config, entry, local_scope)


def _bound_backend(environment: str, backend_id: str, scope: str) -> tuple[dict, tuple | None]:
    entry, local_scope, current = _scope(environment, backend_id)
    if current != scope:
        raise InteractError(409, "The dataset configuration changed. Ask the agent to open a new form.")
    return entry, local_scope


def _local_path(path: str | None, scope: tuple, *, require_directory: bool = True) -> Path:
    from ...routes.datasets import _resolve_datasets_dir_and_validate_path

    if path is not None and (not _safe_path(path, local=True) or path.startswith(("//", "\\\\"))):
        raise InteractError(422, "Invalid dataset path.")
    try:
        result, _, _ = _resolve_datasets_dir_and_validate_path(path, scope=scope, require_directory=require_directory)
    except HTTPException as exc:
        raise InteractError(exc.status_code, "This path is unavailable to the server's dataset browser.") from exc
    except (OSError, RuntimeError, TypeError) as exc:
        raise InteractError(422, "This path is unavailable to the server's dataset browser.") from exc
    if not _safe_path(str(result), local=True):
        raise InteractError(422, "This path is unavailable to the server's dataset browser.")
    return result


def _visible(name: str, *, local: bool = False) -> bool:
    return not name.startswith(".") and _safe_path(name, local=local)


def _listing(current: str, parent: str | None, directories: list[dict], files: list[dict], cursor: str | None) -> dict:
    return {
        "currentPath": current,
        "parentPath": parent,
        "canGoUp": parent is not None,
        "directories": sorted(directories, key=lambda item: item["name"]),
        "files": sorted(files, key=lambda item: item["name"]),
        "truncated": cursor is not None,
        "nextCursor": cursor,
    }


def _browse_local(entry: dict, path: str | None, scope: tuple, cursor: str | None) -> dict:
    configured_path = next(iter(_source_paths(entry)), None)
    csv = _kind(entry) == "csv"
    if csv and configured_path:
        configured_path = str(Path(configured_path).parent)
    notice = None
    if path is None and configured_path:
        try:
            current = _local_path(configured_path, scope)
        except InteractError:
            notice = "The configured directory is unavailable on this server. Browse the server dataset root instead."
            current = _local_path(None, scope)
    else:
        current = _local_path(path, scope)
    root, allow_outside = scope
    parent = None
    if current.parent != current and (allow_outside or (root and current != Path(root))):
        parent = str(current.parent)
    if cursor is not None and not re.fullmatch(r"[1-9][0-9]{0,8}", cursor):
        raise InteractError(422, "Invalid directory cursor.")
    offset = int(cursor) if cursor else 0
    directories, files = [], []
    next_cursor = None
    try:
        with os.scandir(current) as entries:
            for index, item in enumerate(islice(entries, offset, offset + MAX_SCANNED + 1), start=offset):
                if index - offset == MAX_SCANNED or len(directories) + len(files) == MAX_ENTRIES:
                    next_cursor = str(index)
                    break
                if not _visible(item.name, local=True):
                    continue
                try:
                    # Validate each resolved child before advertising it, including symlink targets.
                    child = _local_path(item.path, scope, require_directory=False)
                except InteractError:
                    continue
                if child.is_dir():
                    directories.append({"name": item.name, "path": str(child)})
                elif child.is_file():
                    files.append({"name": item.name, "path": str(child)})
    except OSError as exc:
        raise InteractError(403, "This directory could not be read by the server.") from exc
    result = _listing(str(current), parent, directories, files, next_cursor)
    result["storageLabel"] = "WebUI server"
    result["selectionPath"] = None if csv else str(current)
    if notice:
        result["notice"] = notice
    return result


def _s3_path(value: str, *, allow_root: bool = False) -> str:
    if value == "" and allow_root:
        return value
    if not _safe_path(value) or any(not _visible(part) for part in value.removesuffix("/").split("/")):
        raise InteractError(422, "Invalid S3 key or prefix.")
    return value


def _s3_client(entry: dict):
    from botocore.config import Config

    from simpletuner.helpers.data_backend.aws import _s3_client as create_client

    return create_client(
        {key: entry.get(setting) for key, setting in S3_OPTIONS.items()},
        Config(connect_timeout=3, read_timeout=5, retries={"total_max_attempts": 1}),
    )


def _s3_page(client, bucket: str, prefix: str, *, limit: int = MAX_ENTRIES, cursor: str | None = None) -> dict:
    opts = {"ContinuationToken": cursor} if cursor is not None else {}
    return client.list_objects_v2(Bucket=bucket, Prefix=prefix, Delimiter="/", MaxKeys=limit, **opts)


def _configured_prefix(entry: dict) -> str:
    for value in _source_paths(entry):
        try:
            return _s3_path(value.rstrip("/") + "/")
        except InteractError:
            continue
    return ""


def _browse_aws(entry: dict, path: str | None, cursor: str | None) -> dict:
    from botocore.exceptions import BotoCoreError, ClientError

    initial = path is None
    prefix = _configured_prefix(entry) if initial else _s3_path(path, allow_root=True)
    if prefix and not prefix.endswith("/"):
        prefix = _s3_path(prefix + "/")
    bucket = entry["aws_bucket_name"]
    notice = None
    try:
        with closing(_s3_client(entry)) as client:
            page = _s3_page(client, bucket, prefix, cursor=cursor)
            if prefix and cursor is None and not (page.get("CommonPrefixes") or page.get("Contents")):
                if not initial:
                    raise InteractError(404, "This S3 prefix does not exist.")
                notice = "The configured prefix was not found. Browse from the bucket root instead."
                prefix = ""
                page = _s3_page(client, bucket, prefix)
    except (BotoCoreError, ClientError, ValueError) as exc:
        raise InteractError(422, "Could not list paths in the configured S3 bucket.") from exc

    def choices(items, key, directory):
        result = []
        for item in items:
            value = item[key]
            if not value.startswith(prefix) or value == prefix:
                continue
            name = value[len(prefix) :].rstrip("/") if directory else value[len(prefix) :]
            if "/" not in name and _visible(name) and _safe_path(value):
                result.append({"name": name, "path": value})
        return result

    parent = prefix.rstrip("/").rpartition("/")[0] if prefix else None
    if parent:
        parent += "/"
    result = _listing(
        prefix,
        parent,
        choices(page.get("CommonPrefixes", []), "Prefix", True),
        choices(page.get("Contents", []), "Key", False),
        page.get("NextContinuationToken") if page.get("IsTruncated") else None,
    )
    result["storageLabel"] = f"S3 bucket {bucket}"
    result["selectionPath"] = prefix or "/"
    if notice:
        result["notice"] = notice
    return result


def browse_dataset_path(
    environment: str, backend_id: str, path: str | None = None, *, scope: str, cursor: str | None = None
) -> dict:
    if cursor is not None and (path is None or not 0 < len(cursor) <= MAX_CURSOR or not cursor.isprintable()):
        raise InteractError(422, "Invalid dataset browser cursor.")
    entry, local_scope = _bound_backend(environment, backend_id, scope)
    if local_scope is not None:
        return _browse_local(entry, path, local_scope, cursor)
    return _browse_aws(entry, path, cursor)


def validate_dataset_path(environment: str, backend_id: str, path: str, *, scope: str) -> str:
    entry, local_scope = _bound_backend(environment, backend_id, scope)
    if local_scope is not None:
        resolved = _local_path(path, local_scope, require_directory=False)
        if _kind(entry) == "csv":
            if resolved.is_file():
                return str(resolved)
            raise InteractError(422, "Select an existing CSV manifest file.")
        if resolved.is_dir() or resolved.is_file():
            return str(resolved)
        raise InteractError(422, "Select an existing file or directory.")
    from botocore.exceptions import BotoCoreError, ClientError

    key = _s3_path("" if path == "/" else path, allow_root=True)
    bucket = entry["aws_bucket_name"]
    try:
        with closing(_s3_client(entry)) as client:
            if key and not key.endswith("/"):
                page = _s3_page(client, bucket, key, limit=1)
                if any(item["Key"] == key for item in page.get("Contents", [])):
                    return key
                key = _s3_path(key + "/")
            page = _s3_page(client, bucket, key, limit=1)
            if not key or page.get("Contents") or page.get("CommonPrefixes"):
                return key
    except (BotoCoreError, ClientError, ValueError) as exc:
        raise InteractError(422, "Could not verify this path in the configured S3 bucket.") from exc
    raise InteractError(404, "Select an existing S3 object or prefix.")
