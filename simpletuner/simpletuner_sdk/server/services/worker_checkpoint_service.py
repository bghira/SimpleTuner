"""Browse output directories through the workers that ran the training jobs."""

import asyncio
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote, urlencode
from uuid import UUID, uuid4

from fastapi.concurrency import run_in_threadpool

from simpletuner.worker_protocol import WORKER_JOB_PROVIDERS

from .checkpoints_service import CHECKPOINTS_SERVICE, GALLERY_PAGE_SIZE, CheckpointsServiceError
from .cloud.auth.models import User
from .cloud.base import JobType, UnifiedJob
from .cloud.storage.job_repository import get_job_repository

_REQUEST_TIMEOUT = 10
_pending: dict[UUID, tuple[tuple[str, str, str | None, str], asyncio.Future]] = {}


def lead_checkpoint_worker(job: UnifiedJob) -> str | None:
    metadata = job.metadata or {}
    if job.provider in WORKER_JOB_PROVIDERS and not metadata.get("group_check"):
        return metadata.get("worker_id")
    return None


async def get_checkpoint_job(environment: str, user: User, job_id: str | None = None) -> UnifiedJob | None:
    user_id = None if user.has_permission("job.view.all") else user.id
    jobs = get_job_repository()
    if job_id is not None:
        job = await jobs.get(job_id)
        if job is None or job.config_name != environment or not job.can_access(user.id, user.has_permission("job.view.all")):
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


async def _request_worker(job: UnifiedJob, operation: str, **fields):
    from ..routes.workers import checkpoint_browsing_workers, is_worker_connected, push_to_worker, worker_streams

    worker_id = job.metadata["worker_id"]
    if not is_worker_connected(worker_id):
        raise CheckpointsServiceError("The lead worker is disconnected.", 409)
    if operation == "list" and worker_id not in checkpoint_browsing_workers:
        raise CheckpointsServiceError("Update the lead worker agent to browse its checkpoints.", 409)
    if operation != "list" and not getattr(worker_streams.get(worker_id), "checkpoint_gallery", False):
        raise CheckpointsServiceError("Update the lead worker agent to open the full checkpoint gallery.", 409)

    request_id = uuid4()
    response = asyncio.get_running_loop().create_future()
    _pending[request_id] = ((job.job_id, worker_id, job.started_at, operation), response)
    try:
        if not await push_to_worker(
            worker_id,
            {
                "type": "job_checkpoints" if operation == "list" else "job_checkpoint_gallery",
                "job_id": job.job_id,
                "request_id": str(request_id),
                "distributed": bool(job.metadata.get("worker_ids")),
                **fields,
            },
        ):
            raise CheckpointsServiceError("The lead worker is disconnected.", 409)
        return await asyncio.wait_for(response, timeout=_REQUEST_TIMEOUT)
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
        page = await _request_worker(
            job, "page", checkpoint_name=checkpoint_name, offset=offset, limit=limit, images_only=images_only
        )
        if page is None:
            raise CheckpointsServiceError("The lead worker could not read the checkpoint gallery.", 404)
        if len(page["assets"]) > limit or page["next_offset"] not in (None, offset + limit):
            raise CheckpointsServiceError("The lead worker returned an invalid gallery page.", 502)
        job_id = job.job_id
    else:
        output_dir = await run_in_threadpool(_local_gallery_output, environment, job if job_id else None)
        page = await run_in_threadpool(
            CHECKPOINTS_SERVICE.gallery_page,
            output_dir,
            checkpoint_name,
            offset=offset,
            limit=limit,
            images_only=images_only,
        )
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
    if job.provider in (None, "local") and job.job_type == JobType.LOCAL:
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
