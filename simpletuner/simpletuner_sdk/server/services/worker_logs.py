"""Retrieve a bounded log snapshot for one GPU worker."""

import logging

import httpx

from simpletuner.helpers.utils.log_text import strip_ansi
from simpletuner.worker_protocol import WORKER_LOG_TAIL_SIZE

from ..models.worker import Worker
from .cloud.auth.models import User
from .cloud.job_logs import worker_log_lines
from .cloud.pool_providers import ReplicatePoolProvider, VastPoolProvider
from .cloud.storage.job_repository import get_job_repository
from .cloud.storage.worker_pools import WorkerPoolStore
from .cloud.vast_client import VastContainerMissing
from .kubeflow_job_service import get_kubeflow_job_service

logger = logging.getLogger(__name__)


async def _provider_logs(worker: Worker, user_scope: int | None) -> str | None:
    if worker.provider == "kubeflow" and worker.is_job_bound:
        service = get_kubeflow_job_service()
        job = await service.get_managed_job(worker.bound_job_id) if service else None
        if job and job.metadata.get("worker_id") == worker.worker_id and (user_scope is None or job.user_id == user_scope):
            try:
                return await service.get_logs(job)
            except Exception as exc:
                # The configured Kubernetes client can raise transport or cluster API errors.
                logger.warning("Could not read pod logs for %s (%s)", worker.worker_id, type(exc).__name__)
    elif worker.provider in ("vast", "replicate"):
        rental = None
        if worker.worker_id.startswith("pool-"):
            store = await WorkerPoolStore.get_instance()
            rental = await store.worker_rental(worker)
        if worker.provider == "vast":
            instance = rental.id if rental else worker.labels.get("vast_instance")
            if instance:
                client = await VastPoolProvider(worker.user_id).client()
                return await client.worker_logs(int(instance), worker.worker_id)
        elif rental:
            return await ReplicatePoolProvider(worker.user_id).worker_logs(rental)
    return None


async def get_worker_logs(worker: Worker, user: User) -> dict:
    notice = None
    user_scope = None if user.has_permission("job.view.all") else user.id
    if worker.provider and user_scope in (None, worker.user_id):
        try:
            logs = await _provider_logs(worker, user_scope)
        except VastContainerMissing as exc:
            notice = str(exc)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError) as exc:
            # Upstream errors can include credentials in signed URLs.
            logger.warning("Could not retrieve %s logs for %s (%s)", worker.provider, worker.worker_id, type(exc).__name__)
        else:
            if isinstance(logs, str):
                text = strip_ansi(logs[-WORKER_LOG_TAIL_SIZE:])
                if text.strip():
                    return {"source": worker.provider, "logs": text, "job_id": None}

    snapshot = await get_job_repository().latest_worker_log(worker.worker_id, user_scope)
    result = {"source": "submitted", "logs": "", "job_id": None}
    if notice:
        result.update(source=worker.provider, notice=notice)
    if snapshot:
        job_id, tail = snapshot
        result.update(source="submitted", logs="\n".join(worker_log_lines(tail)), job_id=job_id)
    return result
