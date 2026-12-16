"""Durable R2 validation media serving and default R2 destination resolution.

Validation images, videos, and audio produced by Cloudflare-transport workers
are uploaded directly to R2 and indexed as compact manifests in each job's
SQLite Durable Object (``JobDO``). This service reads those manifests and
proxies Range-capable media responses so galleries, validation review tools,
and ``simpletuner monitor`` continue working after ephemeral GPU workers exit.
"""

from __future__ import annotations

import base64
import logging
import re
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

_SAFE_KEY_RE = re.compile(r"^(?:validations|jobs)/[A-Za-z0-9._/@:+-]+(?:/[A-Za-z0-9._/@:+-]+)*$")


def validate_media_key(key: str) -> str:
    """Validate an R2 validation media object key to prevent path traversal."""
    cleaned = (key or "").lstrip("/")
    if not cleaned or ".." in cleaned.split("/") or not _SAFE_KEY_RE.fullmatch(cleaned):
        raise ValueError("Invalid Cloudflare R2 media key.")
    return cleaned


async def _load_relay_client_config(store: Any = None, user_id: int | None = None) -> tuple[str, str] | None:
    from .cloud.container import get_job_store
    from .cloudflare_relay import get_relay_connection_config

    job_store = store or get_job_store()
    cfg = await get_relay_connection_config(job_store, user_id=user_id)
    if not cfg or not cfg.get("url") or not cfg.get("orchestrator_token"):
        return None
    return cfg["url"].rstrip("/"), cfg["orchestrator_token"]


async def fetch_job_validation_manifests(
    job_id: str,
    *,
    store: Any = None,
    user_id: int | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[dict[str, Any]]:
    """Fetch durable validation manifests for a job from its Cloudflare JobDO."""
    creds = await _load_relay_client_config(store=store, user_id=user_id)
    if creds is None:
        return []
    relay_url, orch_token = creds
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=15.0)
    try:
        resp = await http.get(
            f"{relay_url}/api/jobs/{quote(job_id, safe='')}",
            headers={"X-Orchestrator-Token": orch_token},
        )
        if resp.status_code != 200:
            return []
        data = resp.json()
    except Exception as exc:
        logger.debug("Could not fetch JobDO state for %s: %s", job_id, exc)
        return []
    finally:
        if owns_client:
            await http.aclose()

    validations = data.get("validations")
    return validations if isinstance(validations, list) else []


def flatten_validation_assets(
    manifests: list[dict[str, Any]],
    *,
    checkpoint_name: str | None = None,
    images_only: bool = False,
) -> list[dict[str, Any]]:
    """Flatten JobDO validation manifests into gallery-ready R2 asset records."""
    target_step: int | None = None
    if checkpoint_name and checkpoint_name.startswith("checkpoint-"):
        suffix = checkpoint_name.removeprefix("checkpoint-")
        if suffix.isdigit():
            target_step = int(suffix)

    kinds = ("images",) if images_only else ("images", "videos", "audios")
    kind_singular = {"images": "image", "videos": "video", "audios": "audio"}
    allowed_singular = {"image"} if images_only else {"image", "video", "audio"}
    assets: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for record in manifests:
        payload = record.get("payload") if isinstance(record.get("payload"), dict) else record
        if not isinstance(payload, dict):
            continue
        step = payload.get("step")
        if step is None and record.get("step") is not None:
            step = record.get("step")
        if target_step is not None and step is not None and int(step) != target_step:
            continue
        delivery_id = record.get("delivery_id") or payload.get("delivery_id")
        timestamp = payload.get("timestamp") or record.get("created_at")

        def _append_entry(entry: dict[str, Any], singular_kind: str) -> None:
            if not entry.get("key") or singular_kind not in allowed_singular:
                return
            try:
                key = validate_media_key(str(entry["key"]))
            except ValueError:
                return
            if key in seen_keys:
                return
            seen_keys.add(key)
            assets.append(
                {
                    "name": entry.get("name") or key.rsplit("/", 1)[-1],
                    "key": key,
                    "kind": singular_kind,
                    "content_type": entry.get("content_type") or "application/octet-stream",
                    "size": entry.get("size"),
                    "prompt": entry.get("prompt") or entry.get("caption"),
                    "step": step,
                    "delivery_id": delivery_id,
                    "timestamp": timestamp,
                    "url": f"/api/cloud/providers/cloudflare/media/{quote(key, safe='/')}",
                    "storage": "cloudflare_r2",
                }
            )

        for kind in kinds:
            entries = payload.get(kind)
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict):
                        _append_entry(entry, kind_singular[kind])

        flat_media = payload.get("media") if isinstance(payload.get("media"), list) else record.get("media")
        if isinstance(flat_media, list):
            for entry in flat_media:
                if not isinstance(entry, dict):
                    continue
                ct = str(entry.get("content_type") or "").lower()
                inferred = (
                    entry.get("kind")
                    or ("image" if ct.startswith("image/") else "video" if ct.startswith("video/") else "audio" if ct.startswith("audio/") else "image")
                )
                _append_entry(entry, str(inferred))

    return assets


async def fetch_r2_validation_gallery(
    job_id: str,
    *,
    checkpoint_name: str | None = None,
    offset: int = 0,
    limit: int = 48,
    images_only: bool = False,
    include_inline_data: bool = False,
    store: Any = None,
    user_id: int | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any] | None:
    """Return a paginated gallery page backed by JobDO manifests and R2 media URLs."""
    manifests = await fetch_job_validation_manifests(job_id, store=store, user_id=user_id, client=client)
    if not manifests:
        return None
    all_assets = flatten_validation_assets(manifests, checkpoint_name=checkpoint_name, images_only=images_only)
    if not all_assets:
        return None
    page_assets = [dict(item) for item in all_assets[offset : offset + limit]]
    if include_inline_data:
        for asset in page_assets:
            if asset.get("kind") != "image" or asset.get("data"):
                continue
            status_code, raw_bytes, headers = await fetch_r2_media_object(
                asset["key"], store=store, user_id=user_id, client=client
            )
            if status_code == 200 and raw_bytes:
                ct = headers.get("Content-Type") or asset.get("content_type") or "image/png"
                asset["data"] = f"data:{ct};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
    next_offset = offset + limit if (offset + limit) < len(all_assets) else None
    return {
        "assets": page_assets,
        "total": len(all_assets),
        "offset": offset,
        "limit": limit,
        "next_offset": next_offset,
        "source": "cloudflare_r2",
    }


async def fetch_r2_media_object(
    key: str,
    *,
    range_header: str | None = None,
    store: Any = None,
    user_id: int | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    """Proxy an R2 object read through the configured Cloudflare Relay Worker."""
    clean_key = validate_media_key(key)
    creds = await _load_relay_client_config(store=store, user_id=user_id)
    if creds is None:
        return 404, b"", {}
    relay_url, orch_token = creds
    headers = {"X-Orchestrator-Token": orch_token}
    if range_header:
        headers["Range"] = range_header

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=30.0)
    try:
        resp = await http.get(f"{relay_url}/api/media/{quote(clean_key, safe='/')}", headers=headers)
        out_headers: dict[str, str] = {"Accept-Ranges": "bytes"}
        for name in ("content-type", "content-range", "content-length", "etag", "cache-control"):
            if name in resp.headers:
                out_headers[name.title()] = resp.headers[name]
        return resp.status_code, resp.content, out_headers
    finally:
        if owns_client:
            await http.aclose()


def select_default_r2_output_destination(
    user_id: int,
    *,
    relay_bucket: str | None = None,
    output_store: Any = None,
) -> dict[str, Any] | None:
    """Resolve the user's preferred Cloudflare R2 output destination for default artifact publishing."""
    from .output_storage import OutputStore

    store = output_store or OutputStore()
    destinations = store.list_destinations(user_id) if hasattr(store, "list_destinations") else []
    r2_targets = [
        dest
        for dest in destinations
        if isinstance(dest, dict)
        and dest.get("kind") == "s3"
        and "r2.cloudflarestorage.com" in str(dest.get("endpoint") or "").lower()
    ]
    if not r2_targets:
        return None
    if relay_bucket:
        for dest in r2_targets:
            if dest.get("bucket") == relay_bucket:
                return dest
    return r2_targets[0]
