"""Browse output directories through the workers that ran the training jobs."""

import asyncio
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote, urlencode
from uuid import UUID, uuid4

from fastapi.concurrency import run_in_threadpool

from simpletuner.worker_protocol import WORKER_JOB_ACTIVE_STATUSES, WORKER_JOB_PROVIDERS

from .checkpoints_service import CHECKPOINTS_SERVICE, GALLERY_PAGE_SIZE, CheckpointsServiceError
from .cloud.auth.models import User
from .cloud.base import JobType, UnifiedJob
from .cloud.storage.job_repository import get_job_repository

_REQUEST_TIMEOUT = 10
_pending: dict[UUID, tuple[tuple[str, str, str | None, str], asyncio.Future]] = {}


def managed_checkpoint_root(job: UnifiedJob) -> str | None:
    target = job.metadata.get("output_destination") or {}
    if target.get("kind") != "s3" or not target.get("checkpoints"):
        return None
    return target["uri"]


def _checkpoint_action(job: UnifiedJob, request_id: str) -> dict:
    event = {"type": "job_manual_action", "job_id": job.job_id, "action": "checkpoint", "checkpoint_request_id": request_id}
    if root := managed_checkpoint_root(job):
        event["checkpoint_base_uri"] = root
    return event


async def request_durable_worker_checkpoint(job_id: str, worker_id: str) -> str:
    """Persist the request before sending it and reuse it if the worker reconnects."""
    from ..routes.workers import push_to_worker
    from .worker_repository import get_worker_repository

    jobs = get_job_repository()
    job = await jobs.get(job_id)
    worker = await get_worker_repository().get_worker(worker_id)
    if not job or not worker or not worker.session_id or not worker.gpu_info.get("durable_worker_checkpoints"):
        raise CheckpointsServiceError("The worker does not support durable checkpoint requests.", 409)
    if job.status not in WORKER_JOB_ACTIVE_STATUSES or job.metadata.get("worker_id") != worker_id:
        raise CheckpointsServiceError("The worker assignment changed.", 409)
    if job.metadata.get("worker_rollover"):
        raise CheckpointsServiceError("A lifetime checkpoint is already in progress for this job.", 409)
    existing = job.metadata.get("durable_checkpoint") or {}
    if existing.get("id") and "receipt" not in existing:
        if existing.get("session_id") != worker.session_id or existing.get("attempt") != job.attempt:
            raise CheckpointsServiceError("A different worker session owns the pending checkpoint.", 409)
        request_id = existing["id"]
    else:
        request_id = uuid4().hex
        if not await jobs.record_worker_checkpoint(job_id, worker_id, job.attempt, request_id, worker.session_id):
            raise CheckpointsServiceError("The worker assignment or checkpoint request changed.", 409)
    if not await push_to_worker(worker_id, _checkpoint_action(job, request_id)):
        raise CheckpointsServiceError("The training worker disconnected. Retry to send the same request.", 409)
    return request_id


def worker_hardware(gpu_info: dict, gpu_ids: list[int] | None) -> dict:
    return {
        "gpu_ids": gpu_ids or [],
        **{key: gpu_info[key] for key in ("accelerator", "name", "count", "devices") if gpu_info.get(key) is not None},
    }


async def advance_worker_lifetime(worker, jobs, now: datetime) -> None:
    from ..routes.workers import push_to_worker

    if not worker.persistent or not worker.current_job_id or not worker.lifetime_elapsed(now):
        return
    job = await jobs.get(worker.current_job_id)
    if not job or job.status not in WORKER_JOB_ACTIVE_STATUSES:
        return
    if job.metadata.get("worker_session_id") != worker.session_id:
        return
    marker = job.metadata.get("worker_rollover") or await jobs.begin_worker_rollover(
        job.job_id, worker.worker_id, job.attempt, worker.session_id, uuid4().hex
    )
    if not marker:
        return
    checkpoint = job.metadata.get("durable_checkpoint") or {}
    event = {"job_id": job.job_id, "worker_session_id": worker.session_id}
    if marker["request_id"] == checkpoint.get("id") and "receipt" in checkpoint:
        if checkpoint["receipt"].get("uri"):
            await push_to_worker(worker.worker_id, {**event, "type": "job_pause_for_restart", "attempt": job.attempt})
        return
    await push_to_worker(
        worker.worker_id,
        {**event, **_checkpoint_action(job, marker["request_id"])},
    )


def has_returned_output(job: UnifiedJob) -> bool:
    metadata = job.metadata or {}
    return bool(job.provider == "worker" and metadata.get("worker_output_archive") and metadata.get("output_directory"))


def lead_checkpoint_worker(job: UnifiedJob) -> str | None:
    metadata = job.metadata or {}
    if job.provider in WORKER_JOB_PROVIDERS and not metadata.get("group_check") and not has_returned_output(job):
        return metadata.get("worker_id")
    return None


async def get_checkpoint_job(
    environment: str, user: User, job_id: str | None = None, *, for_resume: bool = False
) -> UnifiedJob | None:
    view_all = not for_resume and user.has_permission("job.view.all")
    user_id = None if view_all else user.id
    jobs = get_job_repository()
    if job_id is not None:
        job = await jobs.get(job_id)
        if job is None or job.config_name != environment or not job.can_access(user.id, view_all):
            raise CheckpointsServiceError("Training run not found.", 404)
        return job
    return await jobs.get_checkpoint_source_job(environment, user_id)


def complete_checkpoint_request(
    job: UnifiedJob, worker_id: str, request_id: UUID, payload: list[dict] | dict | None, *, operation: str = "list"
) -> bool:
    pending = _pending.get(request_id)
    if pending is None:
        return False
    assignment, response = pending
    if assignment != (job.job_id, worker_id, job.started_at, operation) or response.done():
        return False
    response.set_result(payload)
    return True


async def get_worker_checkpoints(job: UnifiedJob, *, names_only: bool = False) -> list[dict]:
    checkpoints = await _request_worker(job, "list", names_only=names_only)
    if checkpoints is None:
        raise CheckpointsServiceError("The lead worker could not read this run's checkpoint directory.", 409)
    if names_only:
        return [{"name": entry["name"], "step": entry["step"]} for entry in checkpoints]
    if any("size_bytes" not in entry for entry in checkpoints):
        raise CheckpointsServiceError("The lead worker did not return checkpoint details.", 409)
    return checkpoints


async def get_worker_model_inventory(job: UnifiedJob):
    return await _request_worker(job, "model_inventory", model_inventory=True)


async def _request_worker(job: UnifiedJob, operation: str, **fields):
    from ..routes.workers import checkpoint_browsing_workers, is_worker_connected, push_to_worker, worker_streams

    worker_id = job.metadata["worker_id"]
    if not is_worker_connected(worker_id):
        raise CheckpointsServiceError("The lead worker is disconnected.", 409)
    if operation == "list" and worker_id not in checkpoint_browsing_workers:
        raise CheckpointsServiceError("Update the lead worker agent to browse its checkpoints.", 409)
    if operation == "model_inventory" and not getattr(worker_streams.get(worker_id), "model_inventory", False):
        raise CheckpointsServiceError("Update the lead worker agent to measure its model files.", 409)
    if operation in ("page", "chunk") and not getattr(worker_streams.get(worker_id), "checkpoint_gallery", False):
        raise CheckpointsServiceError("Update the lead worker agent to open the full checkpoint gallery.", 409)

    request_id = uuid4()
    response = asyncio.get_running_loop().create_future()
    _pending[request_id] = ((job.job_id, worker_id, job.started_at, operation), response)
    try:
        if not await push_to_worker(
            worker_id,
            {
                "type": "job_checkpoint_gallery" if operation in ("page", "chunk") else "job_checkpoints",
                "job_id": job.job_id,
                "request_id": str(request_id),
                "distributed": bool(job.metadata.get("worker_ids")),
                **fields,
            },
        ):
            raise CheckpointsServiceError("The lead worker is disconnected.", 409)
        return await asyncio.wait_for(response, timeout=3 if operation == "model_inventory" else _REQUEST_TIMEOUT)
    except TimeoutError as exc:
        raise CheckpointsServiceError("The lead worker did not respond. Refresh to try again.", 504) from exc
    finally:
        del _pending[request_id]


async def get_checkpoint_assets(
    environment: str,
    user: User,
    checkpoint_name: str,
    *,
    job_id: str | None = None,
    offset: int = 0,
    limit: int = GALLERY_PAGE_SIZE,
    images_only: bool = False,
) -> dict:
    if offset < 0 or not 1 <= limit <= GALLERY_PAGE_SIZE:
        raise CheckpointsServiceError("Invalid gallery page.", 400)
    job = await get_checkpoint_job(environment, user, job_id)
    if job is not None and lead_checkpoint_worker(job):
        from .cloudflare_media import fetch_r2_validation_gallery

        durable = await fetch_r2_validation_gallery(
            job.job_id,
            checkpoint_name=checkpoint_name,
            offset=offset,
            limit=limit,
            images_only=images_only,
            include_inline_data=images_only,
            user_id=job.user_id,
        )
        if durable is not None:
            return durable
        page = await _request_worker(
            job, "page", checkpoint_name=checkpoint_name, offset=offset, limit=limit, images_only=images_only
        )
        if page is None:
            raise CheckpointsServiceError("The lead worker could not read the checkpoint gallery.", 404)
        if len(page["assets"]) > limit or page["next_offset"] not in (None, offset + limit):
            raise CheckpointsServiceError("The lead worker returned an invalid gallery page.", 502)
        job_id = job.job_id
    else:
        if job and has_returned_output(job):
            job_id = job.job_id
        try:
            output_dir = await run_in_threadpool(_local_gallery_output, environment, job if job_id else None)
            page = await run_in_threadpool(
                CHECKPOINTS_SERVICE.gallery_page,
                output_dir,
                checkpoint_name,
                offset=offset,
                limit=limit,
                images_only=images_only,
            )
        except CheckpointsServiceError:
            if job is not None:
                from .cloudflare_media import fetch_r2_validation_gallery

                r2_page = await fetch_r2_validation_gallery(
                    job.job_id,
                    checkpoint_name=checkpoint_name,
                    offset=offset,
                    limit=limit,
                    images_only=images_only,
                    include_inline_data=images_only,
                    user_id=job.user_id,
                )
                if r2_page is not None:
                    return r2_page
            raise
    if not images_only:
        scope = {"environment": environment}
        if job_id:
            scope["job_id"] = job_id
            scope["assignment"] = _gallery_assignment(job)
        for asset in page["assets"]:
            asset.pop("data", None)
            params = urlencode({**scope, "name": asset["name"]})
            asset["url"] = f"/api/checkpoints/{quote(checkpoint_name, safe='')}/asset?{params}"
    return page


def _gallery_assignment(job: UnifiedJob) -> str:
    return sha256(repr((job.job_id, lead_checkpoint_worker(job), job.started_at)).encode("utf-8")).hexdigest()


def _local_gallery_output(environment: str, job: UnifiedJob | None) -> Path:
    if job is None:
        return Path(CHECKPOINTS_SERVICE._get_output_dir(environment, require_contained=True))
    if has_returned_output(job) or (job.provider in (None, "local") and job.job_type == JobType.LOCAL):
        return CHECKPOINTS_SERVICE.local_job_output_dir(job)
    raise CheckpointsServiceError("Checkpoint gallery is unavailable for this training run.", 409)


async def get_checkpoint_asset_source(
    environment: str, user: User, job_id: str | None, checkpoint_name: str, name: str, assignment: str | None
):
    job = await get_checkpoint_job(environment, user, job_id) if job_id else None
    if assignment is not None and (job is None or assignment != _gallery_assignment(job)):
        raise CheckpointsServiceError("The training run assignment has changed. Reopen the checkpoint gallery.", 409)
    if job is not None and lead_checkpoint_worker(job):

        async def read(offset: int):
            chunk = await _request_worker(job, "chunk", checkpoint_name=checkpoint_name, name=name, offset=offset)
            if chunk is None:
                raise CheckpointsServiceError("The lead worker could not read the checkpoint asset.", 404)
            return chunk

    else:
        output_dir = await run_in_threadpool(_local_gallery_output, environment, job)

        async def read(offset: int):
            return await run_in_threadpool(CHECKPOINTS_SERVICE.gallery_chunk, output_dir, checkpoint_name, name, offset)

    return read
