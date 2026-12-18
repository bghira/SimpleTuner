"""Durable R2 validation media serving and default R2 destination resolution.

Validation images, videos, and audio produced by Cloudflare-transport workers
are uploaded directly to R2 and indexed as compact manifests in each job's
SQLite Durable Object (``JobDO``). This service reads those manifests and
signs Range-capable media reads so galleries, validation review tools,
and ``simpletuner monitor`` continue working after ephemeral GPU workers exit.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import HTTPException

from simpletuner.checkpoint_storage import is_checkpoint_name

logger = logging.getLogger(__name__)

_SAFE_KEY_RE = re.compile(r"^(?:validations|jobs)/[A-Za-z0-9._/@:+-]+(?:/[A-Za-z0-9._/@:+-]+)*$")


def validate_media_key(key: str) -> str:
    """Validate an R2 validation media object key to prevent path traversal."""
    cleaned = (key or "").lstrip("/")
    if not cleaned or any(part in ("", ".", "..") for part in cleaned.split("/")) or not _SAFE_KEY_RE.fullmatch(cleaned):
        raise ValueError("Invalid Cloudflare R2 media key.")
    return cleaned


async def _load_relay_client_config(store: Any = None, user_id: int | None = None) -> tuple[str, str] | None:
    from .cloud.async_job_store import AsyncJobStore
    from .cloudflare_relay import get_relay_connection_config

    job_store = store or await AsyncJobStore.get_instance()
    cfg = await get_relay_connection_config(job_store)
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
    if checkpoint_name is not None:
        if not is_checkpoint_name(checkpoint_name):
            return []
        target_step = int(checkpoint_name.split("-")[1])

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
        if isinstance(step, str) and step.isdecimal():
            step = int(step)
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            step = None
        if target_step is not None and step != target_step:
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
                    "mime": entry.get("content_type") or "application/octet-stream",
                    "size": entry.get("size"),
                    "prompt": entry["prompt"] if entry.get("prompt") is not None else entry.get("caption"),
                    "seed": entry.get("seed"),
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
                inferred = entry.get("kind") or (
                    "image"
                    if ct.startswith("image/")
                    else "video" if ct.startswith("video/") else "audio" if ct.startswith("audio/") else "image"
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
    all_assets = [
        a
        for a in flatten_validation_assets(manifests, checkpoint_name=checkpoint_name, images_only=images_only)
        if a["key"].startswith(f"validations/{job_id}/")
    ]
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


async def relay_bucket(user_id, *, purpose, store=None):
    from .cloud.async_job_store import AsyncJobStore
    from .cloudflare_relay import get_relay_connection_config
    from .output_storage import OutputStore

    relay = await get_relay_connection_config(store or await AsyncJobStore.get_instance())
    if not relay or not relay["bucket"]:
        raise HTTPException(409, "Bind an R2 bucket to the relay.")

    def connect():
        import boto3
        from botocore.config import Config

        outputs = OutputStore()
        owner = user_id if user_id is not None else relay["owner_user_id"]
        target = next(
            (
                d
                for d in outputs.read(owner).destinations
                if d.r2_jurisdiction and getattr(d, purpose) and d.bucket == relay["bucket"]
            ),
            None,
        )
        if target is None:
            raise HTTPException(409, f"Add the relay bucket as an R2 storage target with {purpose} enabled.")
        access, secret = outputs.keys(owner, target)
        client = boto3.client(
            "s3",
            endpoint_url=target.endpoint,
            region_name="auto",
            aws_access_key_id=access,
            aws_secret_access_key=secret,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )
        return client, target.bucket

    return await asyncio.to_thread(connect)


class _ArchiveReader:
    """Adapt the existing tar chunk iterators to boto3's non-seekable multipart reader."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.pending = bytearray()

    def read(self, size=-1):
        while size < 0 or len(self.pending) < size:
            block = next(self.chunks, None)
            if block is None:
                break
            self.pending.extend(block)
        if size < 0:
            size = len(self.pending)
        data = bytes(self.pending[:size])
        del self.pending[:size]
        return data


async def stage_worker_input(job_id, token, operation):
    from uuid import uuid4

    from ..routes import workers

    if operation == "dataset-copy":
        job, chunks = await workers._dataset_chunks(job_id, token)
        purpose = "datasets"
    else:
        job, chunks = await workers._resume_chunks(job_id, token)
        purpose = "checkpoints"
    client, bucket = await relay_bucket(job.user_id, purpose=purpose)
    key = f"transfers/{job_id}/{operation}/{uuid4().hex}.tar"
    await asyncio.to_thread(client.upload_fileobj, _ArchiveReader(chunks), bucket, key)
    return client, {"Bucket": bucket, "Key": key}


async def return_archive_part(job_id, archive_id, token, body):
    """Only explicit return-to-orchestrator jobs need to retrieve archive parts."""
    from uuid import UUID

    from ..routes import workers

    archive_id = UUID(archive_id)
    job, _ = await workers._archive_worker(job_id, token)
    if job.status not in workers.WORKER_JOB_ACTIVE_STATUSES:
        raise HTTPException(409, "This job is no longer accepting archive parts.")
    offset = body.get("offset")
    if not isinstance(offset, int) or offset < 0:
        raise HTTPException(400, "Invalid archive offset")
    client, bucket = await relay_bucket(job.user_id, purpose="checkpoints")
    params = {"Bucket": bucket, "Key": f"transfers/{job_id}/{archive_id.hex}/{offset}"}
    if not body.get("commit"):
        return {"url": client.generate_presigned_url("put_object", Params=params, ExpiresIn=300)}

    def receive():
        obj = client.get_object(**params)
        with obj["Body"] as stream:
            data = stream.read(workers.ARTIFACT_CHUNK_BYTES + 1)
        if not 0 < len(data) <= workers.ARTIFACT_CHUNK_BYTES:
            raise HTTPException(400, "Invalid archive part size")
        try:
            workers.append_archive_chunk(workers.archive_path(job_id, archive_id), offset, data)
        except workers.ArchiveConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        client.delete_object(**params)

    await asyncio.to_thread(receive)
    return {"ok": True}


async def sign_validation_object(key, user_id, *, store=None, content_type=None, filename=None):
    """Issue a five-minute URL for one operation on a validation object."""
    try:
        key = validate_media_key(key)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    client, bucket = await relay_bucket(user_id, purpose="validations", store=store)
    params = {"Bucket": bucket, "Key": key}
    if content_type:
        params["ContentType"] = content_type
    if filename:
        params["ResponseContentDisposition"] = f'attachment; filename="{filename}"'
    return client.generate_presigned_url("put_object" if content_type else "get_object", Params=params, ExpiresIn=300)


async def fetch_r2_media_object(
    key: str,
    *,
    range_header: str | None = None,
    store: Any = None,
    user_id: int | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    """Read inline review images or byte ranges directly from R2."""
    url = await sign_validation_object(key, user_id, store=store)
    headers = {}
    if range_header:
        headers["Range"] = range_header

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=30.0)
    try:
        resp = await http.get(url, headers=headers)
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
):
    """Select a saved R2 publishing target without overriding an explicit choice."""
    from .output_storage import OutputStore

    targets = (output_store or OutputStore()).read(user_id).destinations
    r2_targets = [d for d in targets if d.kind == "s3" and d.r2_jurisdiction and d.checkpoints]
    return next((d for d in r2_targets if d.bucket == relay_bucket), None)
