"""Resolve ordered training hosts against the submitting user's worker inventory."""

from ..models.worker import WorkerStatus, WorkerType


async def launch_inventory(user, *, include_offline=False, allow_on_demand=False, repository=None):
    from ..routes.workers import is_worker_connected
    from .worker_repository import get_worker_repository

    if not user or not user.is_active or not user.has_permission("job.submit"):
        return []
    repository = repository or get_worker_repository()
    owner = None if user.has_permission("admin.workers") else user.id
    workers = await repository.list_workers(user_id=owner, limit=-1)
    return [
        w
        for w in workers
        if not w.is_job_bound
        and w.worker_type != WorkerType.PEER
        and (
            include_offline
            or (allow_on_demand and w.on_demand_instance(user))
            or (is_worker_connected(w.worker_id) and w.scheduling_status in (WorkerStatus.IDLE, WorkerStatus.BUSY))
        )
    ]


def launch_status(worker, user):
    from ..routes.workers import is_worker_connected

    if is_worker_connected(worker.worker_id) or worker.stopping:
        return worker.scheduling_status.value
    if not worker.on_demand_instance(user):
        return "offline"
    return "starting" if worker.status == WorkerStatus.STARTING else "on_demand"


def resolve_worker_group(ids, inventory, *, allow_mixed_gpu_models=False):
    by_id = {worker.worker_id: worker for worker in inventory}
    if len(set(ids)) != len(ids):
        raise ValueError("Select each worker only once.")
    workers = []
    for rank, worker_id in enumerate(ids):
        worker = by_id.get(worker_id)
        if worker is None:
            raise ValueError(f"The selected worker is unavailable at rank {rank}. Retry or change workers for this run.")
        if worker.gpu_ids:
            worker.validate_gpu_ids(worker.gpu_ids)
        if len(ids) > 1 and worker.lifetime_deadline is not None:
            raise ValueError(f"Rank {rank} ({worker.name}) has a lifetime limit. Use it for single-worker jobs.")
        if len(ids) > 1 and not worker.multinode_gpus:
            raise ValueError(f"Rank {rank} ({worker.name}) needs a multi-node CUDA worker.")
        if workers and not allow_mixed_gpu_models and worker.gpu_info["name"] != workers[0].gpu_info["name"]:
            raise ValueError(
                f"Rank {rank} ({worker.name}) uses a different GPU model. Enable mixed GPU models for this group."
            )
        workers.append(worker)
    return workers


def worker_processes_per_node(workers):
    """Match the worker launcher's process count for an ordered selection."""
    if len(workers) > 1:
        return min(worker.multinode_gpus for worker in workers)
    return len(workers[0].gpu_ids or ()) or 1
