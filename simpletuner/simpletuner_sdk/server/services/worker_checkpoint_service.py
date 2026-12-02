"""Browse output directories through the workers that ran the training jobs."""

import asyncio
from uuid import UUID, uuid4

from simpletuner.worker_protocol import WORKER_JOB_PROVIDERS

from .checkpoints_service import CheckpointsServiceError
from .cloud.auth.models import User
from .cloud.base import UnifiedJob
from .cloud.storage.job_repository import get_job_repository
from .worker_repository import get_worker_repository

_REQUEST_TIMEOUT = 10
_pending: dict[UUID, tuple[tuple[str, str, str | None], asyncio.Future]] = {}


def lead_checkpoint_worker(job: UnifiedJob) -> str | None:
    metadata = job.metadata or {}
    if job.provider in WORKER_JOB_PROVIDERS and not metadata.get("group_check"):
        return metadata.get("worker_id")
    return None


async def list_worker_checkpoint_jobs(user: User) -> list[dict]:
    user_id = None if user.has_permission("job.view.all") else user.id
    jobs = await get_job_repository().list_worker_checkpoint_jobs(user_id)
    workers = await get_worker_repository().list_workers(limit=-1)
    names = {worker.worker_id: worker.name for worker in workers}
    for job in jobs:
        job["worker_name"] = names.get(job["worker_id"], job["worker_id"])
    return jobs


def complete_checkpoint_request(job: UnifiedJob, worker_id: str, request_id: UUID, checkpoints: list[dict] | None) -> bool:
    pending = _pending.get(request_id)
    if pending is None:
        return False
    assignment, response = pending
    if assignment != (job.job_id, worker_id, job.started_at) or response.done():
        return False
    response.set_result(checkpoints)
    return True


async def get_worker_checkpoints(job_id: str, user: User) -> list[dict]:
    from ..routes.workers import checkpoint_browsing_workers, is_worker_connected, push_to_worker

    job = await get_job_repository().get(job_id)
    if job is None or (job.user_id != user.id and not user.has_permission("job.view.all")):
        raise CheckpointsServiceError("Worker training run not found.", 404)
    worker_id = lead_checkpoint_worker(job)
    if not worker_id:
        raise CheckpointsServiceError("Worker training run not found.", 404)
    if not is_worker_connected(worker_id):
        raise CheckpointsServiceError("The lead worker is disconnected.", 409)
    if worker_id not in checkpoint_browsing_workers:
        raise CheckpointsServiceError("Update the lead worker agent to browse its checkpoints.", 409)

    request_id = uuid4()
    response = asyncio.get_running_loop().create_future()
    _pending[request_id] = ((job.job_id, worker_id, job.started_at), response)
    try:
        if not await push_to_worker(
            worker_id,
            {
                "type": "job_checkpoints",
                "job_id": job_id,
                "request_id": str(request_id),
                "distributed": bool(job.metadata.get("worker_ids")),
            },
        ):
            raise CheckpointsServiceError("The lead worker is disconnected.", 409)
        checkpoints = await asyncio.wait_for(response, timeout=_REQUEST_TIMEOUT)
        if checkpoints is None:
            raise CheckpointsServiceError("The lead worker could not read this run's checkpoint directory.", 409)
        return checkpoints
    except TimeoutError as exc:
        raise CheckpointsServiceError("The lead worker did not respond. Refresh to try again.", 504) from exc
    finally:
        del _pending[request_id]
