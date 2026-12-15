"""Collect Webshart inventory metadata without constructing a training dataset."""

import json
import os
import re
import sqlite3
import time
from pathlib import Path

import httpx
from huggingface_hub import constants

from simpletuner.helpers.data_backend.s3_settings import resolve_s3_options
from simpletuner.helpers.disk_use_estimator import DatasetSize
from simpletuner.helpers.webshart_disk import cache_locations

_MAX_CATALOGUE = 64 * 1024**2


def _hub_catalogue(metadata, revision, deadline):
    if constants.HF_HUB_OFFLINE or constants.ENDPOINT != "https://huggingface.co":
        return None
    tar = re.fullmatch(r"hf://datasets/([\w.-]+/[\w.-]+)@([a-f0-9]{40})/([\w./-]+\.json)", metadata)
    if tar:
        repo, revision, filename = tar.groups()
    elif re.fullmatch(r"[\w.-]+/[\w.-]+", metadata):
        repo, filename = metadata, "webshart-parquet.json"
    else:
        return None
    if not re.fullmatch(r"[\w.-]+", revision) or ".." in (repo + "/" + revision + "/" + filename).split("/"):
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
    with httpx.stream("GET", url, timeout=remaining, follow_redirects=True) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_bytes():
            if time.monotonic() > deadline or len(data) + len(chunk) > _MAX_CATALOGUE:
                return None
            data.extend(chunk)
        return data


def measure_webshart(dataset, root, unrestricted, deadline, notes):
    import webshart

    if not hasattr(webshart, "DiskInventory"):
        note = "Install a Webshart build with DiskInventory to estimate indexes and tune caches."
        if note not in notes:
            notes.append(note)
        return None

    def permitted(path):
        path = Path(path).expanduser().resolve()
        return path if unrestricted or (root and path.is_relative_to(root)) else None

    block = dataset.get("webshart") or {}
    if not isinstance(block, dict):
        raise ValueError("Expected Webshart settings")
    source = dataset.get("source") or block.get("source")
    if not source:
        return None
    subfolder = dataset.get("subfolder") or block.get("subfolder") or ""
    manifest = block.get("manifest")
    metadata = dataset.get("metadata") or block.get("metadata")
    inventory = webshart.DiskInventory
    try:
        local = permitted(source) if "://" not in source else None
        local_source = bool(local and local.is_dir())
        if manifest and local_source:
            summary = inventory.from_capture_manifest(local, manifest, subfolder=subfolder)
        elif manifest and source.startswith("s3://"):
            metadata_dir, _ = cache_locations(dataset, "unknown")
            directory = permitted(metadata_dir)
            matches = list(directory.glob("capture-catalogue-v1-*.sqlite3")) if directory else []
            if len(matches) == 1 and permitted(matches[0]):
                summary = inventory.from_capture_catalogue(matches[0])
                notes.append(
                    f"{dataset.get('id', 'Webshart')} assumes the cached catalogue still matches this capture and subfolder."
                )
            else:
                options = resolve_s3_options({"region_name": dataset.get("aws_region_name") or "auto"})
                if dataset.get("aws_endpoint_url") and dataset["aws_endpoint_url"] != options.get("endpoint_url"):
                    return None
                if not (options.get("aws_access_key_id") or os.getenv("AWS_ACCESS_KEY_ID")):
                    return None
                summary = inventory.from_capture_manifest(source, manifest, subfolder=subfolder, s3_options=options)
        elif metadata:
            path = permitted(metadata) if "://" not in metadata else None
            if path and path.is_dir():
                path = permitted(path / ("webshart-parquet.json" if block.get("format") == "parquet" else "catalogue.json"))
            if path and path.is_file() and path.stat().st_size <= _MAX_CATALOGUE:
                payload = path.read_bytes()
            else:
                payload = _hub_catalogue(metadata, block.get("metadata_revision") or "main", deadline)
            if not payload:
                return None
            doc = json.loads(payload)
            expected = "webshart-parquet" if block.get("format") == "parquet" else "webshart-tar"
            if not isinstance(doc, dict) or doc.get("format") != expected or doc.get("version") != 1:
                return None
            origin = doc.get("source") or {}
            if not isinstance(origin, dict):
                return None
            if source.startswith("s3://"):
                if origin.get("uri") != source.rstrip("/"):
                    return None
            elif not local_source:
                if origin.get("repo_id") != source.removeprefix("https://huggingface.co/datasets/").rstrip("/"):
                    return None
                if not re.fullmatch(r"[0-9a-f]{40}", origin.get("revision", "")):
                    return None
            if block.get("revision") and block["revision"] != origin.get("revision"):
                return None
            if expected == "webshart-tar" and subfolder and doc.get("subfolder") != subfolder:
                return None
            summary = inventory.from_shards(doc["shards"], subfolder=subfolder, catalogue_bytes=len(payload))
        else:
            return None
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, httpx.HTTPError):
        notes.append(f"Could not read a valid Webshart catalogue for {dataset.get('id', 'this dataset')}.")
        return None
    return DatasetSize(samples=summary.rows, webshart=summary, local_shards=local_source)
