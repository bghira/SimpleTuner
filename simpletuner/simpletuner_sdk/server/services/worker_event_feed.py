"""Read the worker inventory and log tails shared with the Training Events dock."""

from datetime import datetime, timedelta, timezone

from ..models.worker import WorkerStatus
from .cloud.auth.models import User
from .cloud.job_logs import worker_log_lines
from .cloud.storage.job_repository import get_job_repository
from .worker_repository import get_worker_repository


class WorkerEventFeed:
    """Track the snapshots already sent over one event stream."""

    def __init__(self, user: User):
        self._user = user
        self._workers: dict[str, str] | None = None
        self._tails: dict[tuple[str, str], tuple[str, list[str]]] = {}

    async def poll(self) -> dict | None:
        jobs = get_job_repository()
        repository = get_worker_repository()
        user_scope = None if self._user.has_permission("job.view.all") else self._user.id
        worker_scope = None if self._user.has_permission("admin.workers") else self._user.id
        inventory = await repository.list_workers(user_id=worker_scope, limit=-1)
        names = {worker.worker_id: worker.name for worker in inventory}
        workers = {
            worker.worker_id: worker.name
            for worker in inventory
            if worker.status in {WorkerStatus.IDLE, WorkerStatus.BUSY, WorkerStatus.DRAINING}
        }

        since = datetime.now(timezone.utc) - timedelta(minutes=2)
        tails = await jobs.list_worker_log_tails(user_scope, since)
        snapshots = {}
        logs = []
        for job_id, worker_id, tail in tails:
            key = (job_id, worker_id)
            previous_tail, previous_lines = self._tails.get(key, ("", []))
            lines = (
                previous_lines
                if tail == previous_tail
                else [line for line in worker_log_lines(tail, include_progress=False) if line.strip()][-50:]
            )
            snapshots[key] = (tail, lines)
            if not lines or lines == previous_lines:
                continue
            if worker_id not in names:
                worker = await repository.get_worker(worker_id)
                names[worker_id] = worker.name if worker else worker_id
            logs.append({"job_id": job_id, "worker_id": worker_id, "worker_name": names[worker_id], "lines": lines})

        self._tails = snapshots
        if self._workers == workers and not logs:
            return None
        self._workers = workers
        return {
            "type": "training.worker_logs",
            "workers": [{"id": worker_id, "name": name} for worker_id, name in workers.items()],
            "logs": logs,
        }
