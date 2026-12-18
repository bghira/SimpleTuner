"""Job management endpoints for cloud training.

Thin route handlers that delegate to service modules.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import os
import signal
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from simpletuner.helpers.utils.log_text import new_log_lines

from ...services.callback_presenter import CallbackPresenter
from ...services.cloud import CloudJobStatus, JobType, UnifiedJob
from ...services.cloud.auth import get_current_user, get_optional_user, require_permission
from ...services.cloud.auth.models import User
from ...services.cloud.commands import CommandContext, SubmitJobCommand
from ...services.cloud.credential_resolver import get_replicate_job_auth
from ...services.cloud.exceptions import PermissionDeniedError
from ...services.cloud.external_ids import get_external_job_id
from ...services.cloud.factory import ProviderFactory
from ...services.cloud.job_logs import fetch_job_log_streams
from ...services.cloud.job_logs import get_inline_progress as get_job_inline_progress
from ...services.cloud.job_logs import render_log_streams
from ...services.cloud.job_sync import sync_active_job_statuses, sync_replicate_jobs
from ...services.worker_artifact_store import received_archive
from ._shared import (
    JobListResponse,
    JobResponse,
    SubmitJobRequest,
    SubmitJobResponse,
    emit_cloud_event,
    enrich_jobs_with_queue_info,
    get_client_ip,
    get_job_store,
)

logger = logging.getLogger(__name__)

router = APIRouter()


async def _kill_process_by_stored_pid(job_id: str) -> bool:
    """Try to kill an orphaned process using the PID stored in queue metadata.

    Used when process_keeper doesn't have the process (e.g., after server restart).

    Args:
        job_id: The job ID to look up.

    Returns:
        True if the process was killed or already dead, False if no PID found.
    """
    try:
        from ...services.cloud.storage.job_repository import get_job_repository

        job_repo = get_job_repository()
        job = await job_repo.get(job_id)

        if not job or not job.metadata:
            return False

        pid = job.metadata.get("pid")
        if not pid:
            return False

        # Try SIGTERM first, then SIGKILL if needed
        try:
            os.kill(pid, signal.SIGTERM)
            time.sleep(0.5)
            # Check if still alive
            try:
                os.kill(pid, 0)  # Signal 0 = check existence
                # Still alive, force kill
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass  # Already dead from SIGTERM
            return True
        except OSError as e:
            if e.errno == 3:  # ESRCH - No such process
                return True  # Process already dead
            logger.warning("Failed to kill PID %d for job %s: %s", pid, job_id, e)
            return False

    except Exception as exc:
        logger.warning("Error looking up PID for job %s: %s", job_id, exc)
        return False


@router.post("/jobs/sync")
async def sync_jobs() -> Dict[str, Any]:
    """Sync jobs from cloud providers into local store."""
    store = get_job_store()
    new_count = await sync_replicate_jobs(store)
    return {"synced": new_count, "message": f"Discovered {new_count} new jobs from Replicate"}


def _history_user_id(user: User | None, user_id: int | None) -> int | None:
    if user and not user.has_permission("job.view.all"):
        if user_id is not None and user_id != user.id:
            raise PermissionDeniedError("job.view.all")
        return user.id
    return user_id


@router.get("/jobs", response_model=JobListResponse, response_model_exclude_unset=True)
async def list_jobs(
    job_type: Optional[str] = Query(None, description="Filter by job type (local/cloud)"),
    status_filter: Optional[str] = Query(None, alias="status", description="Filter by status"),
    provider: Optional[str] = Query(None, description="Filter by cloud provider (e.g., 'replicate')"),
    limit: int = Query(50, ge=1, le=500, description="Maximum number of jobs to return"),
    offset: int = Query(0, ge=0, description="Number of jobs to skip for pagination"),
    sync_active: bool = Query(False, description="Sync status of active cloud jobs from provider"),
    user: Optional[User] = Depends(get_optional_user),
    user_id: int | None = None,
    summary: bool = False,
    runtime_days: Annotated[
        int | None, Query(ge=0, le=365, description="Include runtime across all matching jobs, 0 for all history")
    ] = None,
) -> JobListResponse:
    """List jobs with optional filtering."""
    store = get_job_store()

    if sync_active:
        await sync_active_job_statuses(store)

    jt = None
    if job_type:
        try:
            jt = JobType(job_type)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid job_type: {job_type}. Must be 'local' or 'cloud'.",
            )

    filters = dict(job_type=jt, status=status_filter, user_id=_history_user_id(user, user_id), provider=provider)
    jobs = await store.list_jobs(limit=limit, offset=offset, **filters)

    if summary:
        job_dicts = [{"job_id": job.job_id, "config_name": job.config_name, "status": job.status} for job in jobs]
    else:
        job_dicts = await enrich_jobs_with_queue_info(jobs)
    result = JobListResponse(jobs=job_dicts, total=len(jobs))
    if runtime_days is not None:
        result.runtime_by_source = await store.get_job_runtime(runtime_days, **filters)
        result.total_runtime_hours = sum(result.runtime_by_source.values())
    return result


@router.get("/jobs/clearable-ids")
async def clearable_job_ids(
    job_type: JobType | None = None,
    status_filter: str | None = Query(None, alias="status"),
    provider: str | None = None,
    user_id: int | None = None,
    user: Optional[User] = Depends(get_optional_user),
) -> list[str]:
    owner = _history_user_id(user, user_id)
    if user and not user.has_permission("job.delete.all"):
        if not user.has_permission("job.delete.own") or owner not in (None, user.id):
            return []
        owner = user.id
    return await get_job_store().finished_job_ids(job_type, status_filter, owner, provider)


@router.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job(
    job_id: str,
    user: Optional[User] = Depends(get_optional_user),
) -> JobResponse:
    """Get details for a specific job."""
    from ...services.cloud.exceptions import JobNotFoundError

    store = get_job_store()
    job = await store.get_job(job_id)
    if job is None:
        raise JobNotFoundError(job_id)

    _require_job_view(job, user)

    enriched = await enrich_jobs_with_queue_info([job])
    return JobResponse(job=enriched[0])


@router.get("/jobs/{job_id}/output-archive")
async def download_worker_archive(job_id: str, user: User = Depends(get_current_user)) -> FileResponse:
    job = await get_job_store().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    _require_job_view(job, user)
    path = await asyncio.to_thread(received_archive, job_id, job.metadata or {})
    if path is None:
        raise HTTPException(status_code=404, detail="No completed output archive is available.")
    return FileResponse(path, media_type="application/x-tar", filename="training-output.tar")


class WorkerRetryRequest(BaseModel):
    require_revision: str | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=255)


retry_submitter = require_permission("job.submit")


@router.post("/jobs/{job_id}/retry")
async def retry_worker_job(
    job_id: str,
    request: Request,
    body: WorkerRetryRequest | None = None,
    user: User = Depends(retry_submitter),
) -> Dict[str, Any]:
    from ...services.worker_retry import retry_worker_job as replay

    body = body or WorkerRetryRequest()
    run = request.scope.get("simpletuner_agent_run") or {}
    return await replay(
        job_id,
        user,
        require_revision=body.require_revision,
        idempotency_key=body.idempotency_key,
        agent_run_id=run.get("id"),
        bound_job_id=run.get("job_id"),
    )


_CANCELLABLE_STATES = ("pending", "uploading", "queued", "running", "starting", "training")


def _can_cancel_job(job: UnifiedJob, user: User | None) -> bool:
    return (
        user is None
        or user.has_permission("job.cancel.all")
        or (job.user_id == user.id and user.has_permission("job.cancel.own"))
    )


@router.get("/jobs/{job_id}/monitor")
async def monitor_job(job_id: str, user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Return operational details scoped to one queue record."""
    from ...services.callback_events import EventType
    from ...services.callback_service import get_default_callback_service
    from ...services.system_metrics_service import worker_system_status
    from ...services.worker_repository import get_worker_repository
    from ..training import _manual_targets

    job = await get_job_store().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    _require_job_view(job, user)
    fields = ("job_id", "config_name", "provider", "status", "error_message")
    (detail,) = await enrich_jobs_with_queue_info([{key: getattr(job, key) for key in fields}])

    callback = get_default_callback_service()
    _, runs = callback.training_runs_since(-1, user)
    run = next((item for item in runs or [] if item["job_id"] == job_id), {})
    events = [event for event in callback.stream_since(-1) if event.job_id == job_id]
    stages = {event.stage.key: event.stage.to_dict() for event in events if event.stage}
    validation_events = [event for event in events if event.type == EventType.VALIDATION][-5:]
    validations = [_validation_references(event) for event in validation_events]
    if not validations and job.provider == "worker":
        validations = (await _durable_validations(job))[:5][::-1]

    metadata = job.metadata or {}
    worker_ids = metadata.get("worker_ids") or ([metadata["worker_id"]] if metadata.get("worker_id") else [])
    workers = await asyncio.gather(*(get_worker_repository().get_worker(worker_id) for worker_id in worker_ids))
    members = [
        {
            "id": worker_id,
            "rank": rank,
            "name": worker.name if worker else worker_id,
            "status": worker.status.value if worker else "offline",
            **(worker_system_status(worker) if worker and worker.current_job_id == job_id else {}),
        }
        for rank, (worker_id, worker) in enumerate(zip(worker_ids, workers, strict=True))
    ]
    if job.provider in (None, "local") and job.allocated_gpus and job.status in {"running", "training"}:
        from simpletuner.helpers.training.gpu_circuit_breaker import get_gpu_circuit_breaker

        gpus = await asyncio.to_thread(get_gpu_circuit_breaker().get_gpu_thermal_status)
        allocated = {str(index) for index in job.allocated_gpus}
        members.append({"rank": 0, "name": "Local", "gpus": [gpu for gpu in gpus if str(gpu.get("index")) in allocated]})
    target = None
    if job.status in _CANCELLABLE_STATES:
        target = next((item for item in await _manual_targets(user) if item["job_id"] == job_id), None)
    return {
        "job": detail,
        "progress": run.get("progress"),
        "stages": list(stages.values()),
        "members": members,
        "validations": validations,
        "can_cancel": job.status in _CANCELLABLE_STATES and _can_cancel_job(job, user),
        "can_run_manual_action": bool(target and target["available"]),
    }


_VALIDATION_MEDIA = {
    "image": {
        "image/png": "png",
        "image/jpeg": "jpg",
        "image/webp": "webp",
        "image/jxl": "jxl",
    },
    "video": {"video/mp4": "mp4", "video/webm": "webm"},
    "audio": {"audio/wav": "wav", "audio/mpeg": "mp3", "audio/ogg": "ogg", "audio/flac": "flac"},
}
_VALIDATION_SOURCES = {
    "image": ("images", CallbackPresenter._normalise_image_src),
    "video": ("videos", CallbackPresenter._normalise_video_src),
    "audio": ("audios", CallbackPresenter._normalise_audio_src),
}


def _validation_source(item, normalize, *, preview=False):
    source = (item.get("src") or item.get("url")) if isinstance(item, dict) else item
    if isinstance(source, str):
        if source.startswith(("https://", "http://", "/api/")):
            return source
        if preview:
            # A short prefix is enough to determine the format. Decode the complete payload on download.
            item = {**item, "src": source[:64]} if isinstance(item, dict) else source[:64]
    return normalize(item) or ""


def _validation_media_type(source: str, kind: str) -> str:
    # Inspect only the data URI header. Attachment bodies are decoded on demand.
    header, separator, _ = source[:64].partition(",")
    if separator and header.startswith("data:") and header.endswith(";base64"):
        media_type = header[5:-7]
        if media_type in _VALIDATION_MEDIA[kind]:
            return media_type
    return ""


async def _durable_validations(job):
    from hashlib import blake2b

    from ...services.cloudflare_media import fetch_job_validation_manifests, flatten_validation_assets

    manifests = await fetch_job_validation_manifests(job.job_id, user_id=job.user_id)
    events = []
    for record in manifests:
        delivery = record.get("delivery_id")
        if not delivery:
            continue
        # A stable, JS-safe ID in a separate range from callback sequence numbers.
        event_id = (1 << 48) | int.from_bytes(blake2b(delivery.encode(), digest_size=6).digest())
        outputs = []
        indices = {}
        for asset in flatten_validation_assets([record]):
            kind = asset["kind"]
            if not asset["key"].startswith(f"validations/{job.job_id}/"):
                continue
            indices[kind] = indices.get(kind, 0) + 1
            outputs.append(
                {
                    "kind": kind,
                    "index": indices[kind],
                    "reference": asset["url"],
                    "downloadable": asset["content_type"] in _VALIDATION_MEDIA[kind],
                    "key": asset["key"],
                    "content_type": asset["content_type"],
                }
            )
        if outputs:
            events.append(
                {
                    "id": event_id,
                    "timestamp": record.get("timestamp"),
                    "message": record.get("message", ""),
                    "outputs": outputs,
                }
            )
    return events


def _validation_references(event) -> dict:
    """Describe validation output without embedding media bytes."""
    outputs = []
    for kind, (attribute, normalize) in _VALIDATION_SOURCES.items():
        for index, item in enumerate(getattr(event, attribute), 1):
            source = _validation_source(item, normalize, preview=True)
            reference = (
                source if source.startswith(("https://", "http://", "/api/")) else f"Event {event.id}, {kind} {index}"
            )
            outputs.append(
                {
                    "kind": kind,
                    "index": index,
                    "reference": reference,
                    "downloadable": bool(_validation_media_type(source, kind)),
                }
            )
    return {"id": event.id, "timestamp": event.timestamp.isoformat(), "message": event.message, "outputs": outputs}


@router.get("/jobs/{job_id}/validation/{event_id}/{kind}/{output_index}")
async def download_validation_output(
    job_id: str, event_id: int, kind: str, output_index: int, user: User = Depends(get_current_user)
) -> Response:
    """Return one retained validation attachment visible to the job's viewers."""
    from ...services.callback_events import EventType
    from ...services.callback_service import get_default_callback_service

    job = await get_job_store().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    _require_job_view(job, user)

    def missing():
        return HTTPException(status_code=404, detail="Validation output is unavailable")

    if event_id < 0 or output_index < 1 or kind not in _VALIDATION_SOURCES:
        raise missing()
    if event_id >= (1 << 48) and job.provider == "worker":
        from fastapi.responses import RedirectResponse

        from ...services.cloudflare_media import sign_validation_object

        for record in await _durable_validations(job):
            if record["id"] != event_id:
                continue
            for output in record["outputs"]:
                if output["kind"] == kind and output["index"] == output_index and output["downloadable"]:
                    extension = _VALIDATION_MEDIA[kind][output["content_type"]]
                    url = await sign_validation_object(
                        output["key"], job.user_id, filename=f"validation-{event_id}-{kind}-{output_index}.{extension}"
                    )
                    return RedirectResponse(url, headers={"Cache-Control": "private, no-store"})
        raise missing()
    event = next(iter(get_default_callback_service().stream_since(event_id - 1)), None)
    if event is None or event.index != event_id or event.job_id != job_id or event.type != EventType.VALIDATION:
        raise missing()
    attribute, normalize = _VALIDATION_SOURCES[kind]
    items = getattr(event, attribute)
    if output_index > len(items):
        raise missing()
    source = _validation_source(items[output_index - 1], normalize)
    if not (media_type := _validation_media_type(source, kind)):
        raise missing()

    try:
        content = await asyncio.to_thread(base64.b64decode, source.partition(",")[2], validate=True)
    except binascii.Error as exc:
        raise missing() from exc
    extension = _VALIDATION_MEDIA[kind][media_type]
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="validation-{event_id}-{kind}-{output_index}.{extension}"',
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: str,
    http_request: Request,
    user: Optional[User] = Depends(get_optional_user),
) -> Dict[str, Any]:
    """Cancel a running job."""
    from ...services.cloud.exceptions import (
        InvalidConfigError,
        JobNotFoundError,
        JobStateError,
        PermissionDeniedError,
        ProviderError,
    )

    store = get_job_store()
    client_ip = get_client_ip(http_request)
    job = await store.get_job(job_id)

    if job is None:
        raise JobNotFoundError(job_id)

    if not _can_cancel_job(job, user):
        raise PermissionDeniedError("job.cancel.own" if job.user_id == user.id else "job.cancel.all")

    if job.status not in _CANCELLABLE_STATES:
        raise JobStateError(job_id, job.status, list(_CANCELLABLE_STATES))

    if job.job_type == JobType.CLOUD and job.provider:
        try:
            external_id = get_external_job_id(job)
            if not external_id:
                # Upload-only jobs have not reached the provider yet.
                now = datetime.now(timezone.utc).isoformat()
                await store.update_job(
                    job_id,
                    {
                        "status": CloudJobStatus.CANCELLED.value,
                        "completed_at": now,
                        "error_message": "Cancelled during upload",
                    },
                )
                return {"success": True, "job_id": job_id, "status": CloudJobStatus.CANCELLED.value}

            client = ProviderFactory.get_provider(job.provider)
            success = await client.cancel_job(external_id, **(await get_replicate_job_auth(job)))
            if not success:
                raise ProviderError(job.provider, f"Failed to cancel job {job_id}")
        except ValueError:
            raise InvalidConfigError(f"Unknown provider: {job.provider}")
        except (JobNotFoundError, JobStateError, PermissionDeniedError, ProviderError, InvalidConfigError):
            raise
        except Exception as exc:
            logger.error("Error cancelling cloud job %s: %s", job_id, exc)
            raise ProviderError(job.provider, f"Error cancelling job: {exc}", cause=exc)

    is_kubeflow_job = job.job_type == JobType.LOCAL and job.provider == "kubeflow"
    if is_kubeflow_job:
        from ...services.kubeflow_job_service import get_kubeflow_job_service

        service = get_kubeflow_job_service()
        if service is None:
            raise ProviderError("kubeflow", "Kubeflow integration is not initialized")
        try:
            await service.cancel(job_id)
        except Exception as exc:
            logger.error("Error cancelling Kubeflow job %s: %s", job_id, exc)
            raise ProviderError("kubeflow", f"Error cancelling job: {exc}", cause=exc)
    elif job.job_type == JobType.LOCAL and job.provider != "worker":
        try:
            from simpletuner.simpletuner_sdk import process_keeper

            success = process_keeper.terminate_process(job_id)
            if not success:
                # Process not in registry (server restarted?) - try stored PID
                logger.warning("Job %s not found in process_keeper registry, trying stored PID", job_id)
                success = await _kill_process_by_stored_pid(job_id)
                if success:
                    logger.info("Killed orphaned process for job %s via stored PID", job_id)
                else:
                    logger.warning("Could not kill job %s - no process found", job_id)
        except Exception as exc:
            logger.warning("Could not terminate local process %s: %s", job_id, exc)

    await store.update_job(
        job_id,
        {
            "status": CloudJobStatus.CANCELLED.value,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    if job.provider == "worker":
        from ..workers import push_to_worker

        # Read the assignment after cancellation in case dispatch claimed a pending job concurrently.
        cancelled = await store.get_job(job_id)
        metadata = cancelled.metadata or {}
        for worker_id in metadata.get("worker_ids") or [metadata.get("worker_id")]:
            if worker_id:
                await push_to_worker(worker_id, {"type": "job_cancel", "job_id": job_id})

    job_type_label = "Local" if job.is_local else "Cloud"

    await store.log_audit_event(
        action="job.cancelled",
        job_id=job_id,
        provider=job.provider,
        config_name=job.config_name,
        user_ip=client_ip,
        user_id=str(user.id) if user else None,
    )

    # Cloud auth audit log
    from ...services.cloud.audit import AuditEventType, audit_log

    await audit_log(
        AuditEventType.JOB_CANCELLED,
        f"Job '{job_id}' cancelled",
        actor_id=user.id if user else None,
        actor_username=user.username if user else None,
        actor_ip=client_ip,
        target_type="job",
        target_id=job_id,
        details={"provider": job.provider, "config_name": job.config_name},
    )

    emit_cloud_event(
        "cloud.job.cancelled",
        job_id,
        f"{job_type_label} job cancelled: {job.config_name or job_id[:12]}",
        severity="warning",
        config_name=job.config_name,
        provider=job.provider,
    )

    # Broadcast SSE event for cancellation BEFORE releasing GPUs and starting next job
    # This ensures the "cancelled" event arrives before any "starting" event for the next job
    try:
        from ...services.sse_manager import get_sse_manager

        sse_manager = get_sse_manager()
        await sse_manager.broadcast(
            data={
                "type": "training.status",
                "status": "cancelled",
                "job_id": job_id,
                "config_name": job.config_name,
                "message": f"{job_type_label} job cancelled",
            },
            event_type="training.status",
        )
    except Exception as exc:
        logger.warning("Failed to broadcast SSE event: %s", exc)

    # Release GPUs and process pending jobs for local jobs AFTER broadcasting cancellation
    if job.job_type == JobType.LOCAL and not is_kubeflow_job:
        try:
            from ...services.local_gpu_allocator import get_gpu_allocator

            allocator = get_gpu_allocator()
            await allocator.release(job_id)

            # Process pending jobs to start the next one if GPUs are available
            started = await allocator.process_pending_jobs()
            if started:
                logger.info("Started %d pending jobs after cancel", len(started))
        except Exception as exc:
            logger.warning("Could not release GPUs for %s: %s", job_id, exc)

    return {"success": True, "job_id": job_id, "status": CloudJobStatus.CANCELLED.value}


@router.delete("/jobs/{job_id}")
async def delete_job(
    job_id: str,
    http_request: Request,
    user: Optional[User] = Depends(get_optional_user),
    clear_logs: bool = False,
) -> Dict[str, Any]:
    """Delete a job from the local job history."""
    return await _delete_history_record(job_id, user, get_client_ip(http_request), clear_logs)


@router.post("/jobs/clear-history")
async def clear_job_history_batch(
    job_ids: Annotated[list[str], Field(min_length=1, max_length=200)],
    http_request: Request,
    user: Optional[User] = Depends(get_optional_user),
) -> Dict[str, Any]:
    cleared = 0
    first_error = None
    client_ip = get_client_ip(http_request)
    for job_id in dict.fromkeys(job_ids):
        try:
            await _delete_history_record(job_id, user, client_ip, True)
        except HTTPException as exc:
            if exc.status_code != 404:
                first_error = first_error or exc.detail
                continue
        cleared += 1
    return {"cleared": cleared, "error": first_error}


async def _delete_history_record(job_id: str, user: User | None, client_ip: str, clear_logs: bool) -> Dict[str, Any]:
    store = get_job_store()
    job = await store.get_job(job_id)

    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job not found: {job_id}")

    if user:
        is_own_job = job.user_id == user.id
        can_delete_all = user.has_permission("job.delete.all")
        can_delete_own = user.has_permission("job.delete.own")

        if is_own_job and not can_delete_own and not can_delete_all:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Permission denied: job.delete.own")
        if not is_own_job and not can_delete_all:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Permission denied: job.delete.all")

    if not job.is_terminal:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot delete job in state '{job.status}'. Cancel it first.",
        )

    if (job.metadata or {}).get("deployment_released") is False:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Worker deployment cleanup is still pending.")

    job_provider = job.provider
    job_config_name = job.config_name

    try:
        deleted = await store.clear_job_history(job, clear_logs=clear_logs)
    except OSError as exc:
        logger.warning("Could not clear logs for job %s", job_id, exc_info=True)
        raise HTTPException(500, "Could not remove the job logs. The queue record was kept.") from exc
    if not deleted:
        if await store.get_job(job_id) is None:
            raise HTTPException(404, "Job already deleted")
        raise HTTPException(409, "The job status changed. Refresh the queue and try again.")

    await store.log_audit_event(
        action="job.deleted",
        job_id=job_id,
        provider=job_provider,
        config_name=job_config_name,
        user_ip=client_ip,
        user_id=str(user.id) if user else None,
    )

    return {"success": True, "job_id": job_id}


def _require_job_view(job: UnifiedJob, user: User | None) -> None:
    if user and job.user_id != user.id and not user.has_permission("job.view.all"):
        raise PermissionDeniedError("job.view.all")


@router.get("/jobs/{job_id}/logs")
async def get_job_logs(job_id: str, user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Fetch logs for a job."""
    store = get_job_store()
    job = await store.get_job(job_id)

    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job not found: {job_id}")

    _require_job_view(job, user)
    streams = await fetch_job_log_streams(job)
    return {"job_id": job_id, "status": job.status, "logs": render_log_streams(streams), "streams": streams}


@router.get("/jobs/{job_id}/logs/stream")
async def stream_job_logs(job_id: str, user: User = Depends(get_current_user)) -> StreamingResponse:
    """Stream provider log snapshots as new lines until the job finishes."""
    store = get_job_store()
    job = await store.get_job(job_id)

    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job not found: {job_id}")
    _require_job_view(job, user)

    async def event_generator():
        previous = {}
        updated_job = job
        while updated_job is not None:
            streams = await fetch_job_log_streams(updated_job)
            current = {source: logs.splitlines() for source, logs in streams.items()}
            for source, lines in current.items():
                for line in new_log_lines(previous.get(source, []), lines):
                    label = f"[{source}] " if source and len(current) > 1 else ""
                    yield f"data: {label}{line}\n\n"

            previous = current
            if CloudJobStatus.is_terminal(updated_job.status):
                yield f"event: done\ndata: {updated_job.status}\n\n"
                return

            yield ": keep-alive\n\n"
            await asyncio.sleep(1)
            updated_job = await store.get_job(job_id)

        yield "event: done\ndata: stream_end\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/jobs/{job_id}/inline-progress")
async def get_inline_progress(job_id: str, user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Get compact inline progress for job list display."""
    store = get_job_store()
    job = await store.get_job(job_id)

    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job not found: {job_id}")

    _require_job_view(job, user)
    progress = await get_job_inline_progress(job)
    return {
        "job_id": progress.job_id,
        "stage": progress.stage,
        "last_log": progress.last_log,
        "progress": progress.progress,
    }


async def _build_submit_command(
    request: SubmitJobRequest,
    provider: str,
    webhook_url: Optional[str],
    user: Optional[User],
) -> "SubmitJobCommand":
    """Build a SubmitJobCommand from the request.

    Args:
        request: The job submission request
        provider: Cloud provider name
        webhook_url: Resolved webhook URL
        user: Authenticated user (if any)

    Returns:
        Configured SubmitJobCommand

    Raises:
        ValueError: If request validation fails
        Exception: If config loading fails
    """
    from ...services.cloud.commands import SubmitJobCommand

    return await SubmitJobCommand.from_request(
        config=request.config,
        validate_config=request.validate_config,
        dataloader_config=request.dataloader_config,
        config_name_to_load=request.config_name_to_load,
        config_name=request.config_name,
        provider=provider,
        user=user,
        webhook_url=webhook_url,
        tracker_run_name=request.tracker_run_name,
        snapshot_name=request.snapshot_name,
        snapshot_message=request.snapshot_message,
        upload_id=request.upload_id,
        idempotency_key=request.idempotency_key,
        hardware_profile=request.hardware_profile,
    )


def _build_command_context(
    user: Optional[User],
    client_ip: str,
    idempotency_key: Optional[str],
    store: Any,
) -> "CommandContext":
    """Build the command execution context.

    Args:
        user: Authenticated user (if any)
        client_ip: Client IP address
        idempotency_key: Optional idempotency key
        store: Job store instance

    Returns:
        Configured CommandContext
    """
    from ...services.cloud.auth.user_store import UserStore
    from ...services.cloud.commands import CommandContext

    user_store = UserStore() if user else None
    return CommandContext(
        user_id=user.id if user else None,
        user_permissions=[p for p in user.permissions] if user else [],
        client_ip=client_ip,
        idempotency_key=idempotency_key,
        job_store=store,
        user_store=user_store,
        audit_callback=store.log_audit_event,
    )


def _emit_job_submitted_event(job_id: str, config_name: Optional[str], provider: str) -> None:
    """Emit a cloud event for successful job submission.

    Args:
        job_id: The submitted job ID
        config_name: Config name used for the job
        provider: Cloud provider name
    """
    display_name = config_name or "unnamed"
    emit_cloud_event(
        "cloud.job.submitted",
        job_id,
        f"Cloud job submitted ({provider}): {display_name}",
        severity="info",
        config_name=config_name,
        provider=provider,
    )


def _build_submit_response(result: Any) -> SubmitJobResponse:
    """Build the submission response from the command result.

    Args:
        result: Command execution result

    Returns:
        SubmitJobResponse with success or error details
    """
    if not result.success:
        return SubmitJobResponse(success=False, error=result.error)

    return SubmitJobResponse(
        success=True,
        job_id=result.data.job_id,
        status=result.data.status,
        data_uploaded=result.data.data_uploaded,
        idempotent_hit=result.data.idempotent_hit,
        cost_limit_warning=result.data.cost_limit_warning,
        quota_warnings=result.warnings,
    )


@router.post("/jobs/submit", response_model=SubmitJobResponse)
async def submit_job(
    request: SubmitJobRequest,
    http_request: Request,
    provider: str = Query("replicate", description="Cloud provider to submit to"),
    user: Optional[User] = Depends(get_optional_user),
) -> SubmitJobResponse:
    """Submit a training job to a cloud provider."""
    from ...services.cloud.commands import get_dispatcher

    store = get_job_store()
    client_ip = get_client_ip(http_request)

    # Resolve webhook URL from provider config if not specified
    provider_config = await store.get_provider_config(provider)
    webhook_url = request.webhook_url or provider_config.get("webhook_url")
    if webhook_url and isinstance(webhook_url, str):
        webhook_url = webhook_url.strip() or None

    # Build command from request
    try:
        command = await _build_submit_command(request, provider, webhook_url, user)
    except ValueError as exc:
        return SubmitJobResponse(success=False, error=str(exc))
    except Exception as exc:
        logger.error("Failed to create submit command: %s", exc)
        return SubmitJobResponse(success=False, error=f"Failed to load config: {exc}")

    # Build context and dispatch
    ctx = _build_command_context(user, client_ip, request.idempotency_key, store)
    dispatcher = get_dispatcher()
    result = await dispatcher.dispatch(command, ctx)

    # Emit event and audit log on success
    if result.success and result.data and not result.data.idempotent_hit and result.data.status != "pending_approval":
        _emit_job_submitted_event(result.data.job_id, result.data.config_name, provider)

        # Audit log
        from ...services.cloud.audit import AuditEventType, audit_log

        await audit_log(
            AuditEventType.JOB_SUBMITTED,
            f"Job '{result.data.job_id}' submitted to {provider}",
            actor_id=user.id if user else None,
            actor_username=user.username if user else None,
            actor_ip=client_ip,
            target_type="job",
            target_id=result.data.job_id,
            details={"provider": provider, "config_name": result.data.config_name},
        )

    response = _build_submit_response(result)
    response.config_warnings = command.config_warnings
    return response
