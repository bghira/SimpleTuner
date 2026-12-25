"""Worker Manager Service for GPU worker lifecycle and job dispatch.

Manages:
- Worker health monitoring via heartbeat checks
- Timeout detection and offline handling
- Orphaned job recovery and requeueing
- Job dispatch to idle workers
- Reconciliation on server startup
- Ephemeral worker cleanup
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from simpletuner.worker_protocol import WORKER_JOB_ACTIVE_STATUSES, bundled_dataloader

from ..models.worker import WorkerType
from .cloud.spending import BudgetDenied
from .cloud.vast_client import VastOfferConflict, check_vast_worker_version, needs_embedded_files
from .cloud.vast_volume import volume_event
from .output_storage import OutputStore, StorageConflict, prepare_worker_output, worker_delivery

logger = logging.getLogger(__name__)

ACTIVE_WORKER_RECONNECT_TIMEOUT = timedelta(minutes=20)


class WorkerShutdownError(RuntimeError):
    """The requested worker jobs could not all be cancelled."""


async def cancel_worker_jobs_for_shutdown() -> None:
    """Cancel active worker jobs while their control streams are still open."""
    from ..routes.workers import is_worker_connected, push_group_commands
    from .cloud.storage.job_repository import get_job_repository
    from .kubeflow_job_service import get_kubeflow_job_service
    from .worker_groups import worker_processes_per_node

    repo = get_job_repository()
    jobs = await repo.list_active_training_jobs()
    kubeflow = get_kubeflow_job_service()
    if kubeflow is None and any(job.provider == "kubeflow" for job in jobs):
        raise WorkerShutdownError("Kubeflow is unavailable. Leave worker jobs running or try again.")

    cancellations = []
    for job in jobs:
        if job.provider != "worker":
            continue
        metadata = job.metadata or {}
        workers = metadata.get("worker_ids") or [metadata.get("worker_id")]
        remaining = set(workers) - set(metadata.get("completed_workers") or [])
        if not remaining or not all(worker_id and is_worker_connected(worker_id) for worker_id in remaining):
            raise WorkerShutdownError("A worker running a job is disconnected. Leave worker jobs running or try again.")
        cancellations.append((job, remaining))

    for job, workers in cancellations:
        if not push_group_commands({worker_id: {"type": "job_cancel", "job_id": job.job_id} for worker_id in workers}):
            raise WorkerShutdownError(
                "A worker disconnected before the stop request was sent. Try again once it reconnects."
            )
        updated = await repo.update(
            job.job_id,
            {"status": "cancelled", "completed_at": datetime.now(timezone.utc).isoformat()},
            expected_status=job.status,
        )
        if not updated:
            current = await repo.get(job.job_id)
            if current and not current.is_terminal:
                raise WorkerShutdownError("A worker job changed status. Try again.")

    for job in jobs:
        if job.provider == "kubeflow":
            await kubeflow.cancel(job.job_id)


class WorkerManager:
    """Manages worker lifecycle, health checks, and job dispatch."""

    def __init__(
        self,
        worker_repository,
        job_store,
        sse_manager,
        check_interval: int = 60,
        heartbeat_timeout: int = 120,
        connecting_timeout: int = 300,
        ephemeral_cleanup_timeout: int = 3600,
    ):
        """Initialize the worker manager.

        Args:
            worker_repository: Repository for worker CRUD operations
            job_store: Job store for job updates and queries
            sse_manager: SSE manager for broadcasting events
            check_interval: Seconds between health checks (default: 60)
            heartbeat_timeout: Seconds before marking worker offline (default: 120)
            connecting_timeout: Seconds before cleaning up never-registered workers (default: 300)
            ephemeral_cleanup_timeout: Seconds before removing offline ephemeral workers (default: 3600)
        """
        self.worker_repository = worker_repository
        self.job_store = job_store
        self.sse_manager = sse_manager
        self.check_interval = check_interval
        self.remote_access = None
        self.heartbeat_timeout = timedelta(seconds=heartbeat_timeout)
        self.connecting_timeout = timedelta(seconds=connecting_timeout)
        self.ephemeral_cleanup_timeout = timedelta(seconds=ephemeral_cleanup_timeout)
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._dispatch_lock = asyncio.Lock()
        self._retry_changed = asyncio.Event()
        self._next_vast_retry = float("inf")
        self._vast_cleanup_retries: set[str] | None = None
        self._last_health_check: Optional[datetime] = None
        self._health_checks_resumed_at: Optional[datetime] = None

    async def start(self):
        """Start the background health check loop."""
        self._stop_event.clear()
        for job in await self.job_store.list_jobs(status="pending", provider="worker", limit=-1):
            if retry := (job.metadata or {}).get("vast_retry"):
                self.schedule_vast_retry(retry["next_at"])
        self._task = asyncio.create_task(self._health_check_loop())
        logger.info("WorkerManager started")

    async def stop(self):
        """Stop the background loop."""
        self._stop_event.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                # Task cancellation is expected during shutdown
                pass
        logger.info("WorkerManager stopped")

    def schedule_vast_retry(self, timestamp: float):
        if timestamp < self._next_vast_retry:
            self._next_vast_retry = timestamp
            self._retry_changed.set()

    async def _health_check_loop(self):
        """Wake for pending Vast launches even when no worker has a power session."""
        next_check = 0
        while not self._stop_event.is_set():
            try:
                if time.monotonic() >= next_check:
                    try:
                        await self._check_all_workers()
                    finally:
                        next_check = time.monotonic() + self.check_interval
                if time.time() >= self._next_vast_retry:
                    self._next_vast_retry = float("inf")
                    await self.dispatch_pending_jobs()
            except Exception as e:
                logger.error(f"Error in worker health check: {e}", exc_info=True)

            self._retry_changed.clear()
            delay = min(next_check - time.monotonic(), self._next_vast_retry - time.time())
            try:
                await asyncio.wait_for(self._retry_changed.wait(), timeout=delay)
            except asyncio.TimeoutError:
                continue

    async def _check_all_workers(self):
        """Check health of all workers."""
        now = datetime.now(timezone.utc)
        # Use wall time so a suspended orchestrator can detect the gap on wake.
        if self._last_health_check and now - self._last_health_check > max(
            self.heartbeat_timeout, timedelta(seconds=2 * self.check_interval)
        ):
            self._health_checks_resumed_at = now
            logger.warning("Health checks resumed after a pause. Allowing workers time to reconnect.")
        self._last_health_check = now
        workers = await self.worker_repository.list_workers(limit=-1)

        for worker in workers:
            await self._check_worker(worker, now)

        powered = [w.worker_id for w in workers if w.power_session]
        if powered:
            await self.dispatch_pending_jobs(reconcile=powered)

        from .cloud.worker_power import reconcile_stopped_rentals

        self._vast_cleanup_retries = await reconcile_stopped_rentals(
            self, workers, now.timestamp(), self._vast_cleanup_retries
        )

    async def _check_worker(self, worker, now: datetime):
        """Check individual worker health."""
        from ..models.worker import WorkerStatus

        # The provider lifecycle owns health and cleanup for bound workers.
        if worker.is_job_bound:
            return

        if worker.current_job_id and worker.lifetime_elapsed(now):
            from .cloud.storage.job_repository import get_job_repository
            from .worker_checkpoint_service import advance_worker_lifetime

            await advance_worker_lifetime(worker, get_job_repository(), now)

        if worker.status == WorkerStatus.CONNECTING:
            # The pool scheduler enforces the approved connection deadline and verifies teardown.
            if "worker_pool" in worker.labels or worker.power_session:
                return
            time_since_created = now - worker.created_at
            if time_since_created > self.connecting_timeout:
                await self._handle_failed_launch(worker)

        elif worker.status in (WorkerStatus.IDLE, WorkerStatus.BUSY):
            if (
                worker.current_job_id
                and self.remote_access
                and self.remote_access.awaiting_reconnect(worker.worker_id, self.heartbeat_timeout.total_seconds())
            ):
                return
            if worker.last_heartbeat:
                timeout = self.heartbeat_timeout
                if worker.status == WorkerStatus.BUSY and worker.current_job_id and worker.persistent:
                    timeout = max(timeout, ACTIVE_WORKER_RECONNECT_TIMEOUT)
                last_seen = worker.last_heartbeat
                if self._health_checks_resumed_at:
                    last_seen = max(last_seen, self._health_checks_resumed_at)
                if now - last_seen >= timeout:
                    await self._handle_worker_offline(worker)

        elif worker.status == WorkerStatus.OFFLINE:
            if not worker.persistent:
                if worker.last_heartbeat:
                    time_offline = now - worker.last_heartbeat
                    if time_offline > self.ephemeral_cleanup_timeout:
                        await self._cleanup_ephemeral_worker(worker)

    async def _handle_failed_launch(self, worker):
        """Handle worker that never registered after creation."""
        from ..models.worker import WorkerStatus

        logger.warning(f"Worker {worker.worker_id} never registered, cleaning up")

        if worker.current_job_id and worker.worker_type != WorkerType.PEER:
            await self._handle_orphaned_job(worker.current_job_id, worker)

        if worker.persistent:
            await self.worker_repository.update_worker(
                worker.worker_id,
                {"status": WorkerStatus.OFFLINE},
            )
        else:
            await self.worker_repository.delete_worker(worker.worker_id)

    async def _handle_worker_offline(self, worker):
        """Handle worker that stopped sending heartbeats."""
        from ..models.worker import WorkerStatus

        logger.warning(f"Worker {worker.worker_id} went offline")

        updated = await self.worker_repository.update_worker(
            worker.worker_id,
            {"status": WorkerStatus.OFFLINE},
            **(
                {"expected_session_id": worker.session_id, "expected_job_id": worker.current_job_id}
                if worker.lifetime_deadline is not None
                else {}
            ),
        )
        if worker.lifetime_deadline is not None and updated is None:
            return

        if worker.current_job_id and worker.worker_type != WorkerType.PEER:
            await self._handle_orphaned_job(worker.current_job_id, worker)

        await self.sse_manager.broadcast(
            data={
                "type": "worker.status",
                "worker_id": worker.worker_id,
                "status": "offline",
            },
            event_type="worker.status",
        )

    async def _handle_orphaned_job(self, job_id: str, worker):
        """Handle job that was running on offline worker."""
        job = await self.job_store.get_job(job_id)
        if not job or job.is_terminal:
            return

        metadata = job.metadata or {}
        if metadata.get("worker_session_id") == worker.session_id and worker.lifetime_elapsed(datetime.now(timezone.utc)):
            # A self-hosted replacement must present a new session on the same enrollment.
            return

        if ids := metadata.get("worker_ids"):
            from ..routes.workers import _record_worker_stats, push_to_worker

            error = f"Worker {worker.name} went offline during training"
            if await self.job_store.finish_group_member(job_id, worker.worker_id, "failed", error, None):
                if not job.metadata.get("group_check"):
                    _record_worker_stats(job, worker, "failed", None)
                for worker_id in ids:
                    await push_to_worker(worker_id, {"type": "job_cancel", "job_id": job_id})
            return
        if await self._check_job_outputs_exist(job):
            await self.job_store.update_job(
                job_id,
                {"status": "completed"},
            )
            logger.info(f"Job {job_id} recovered as completed from offline worker")
        else:
            retry_count = job.metadata.get("retry_count", 0) if job.metadata else 0
            max_retries = job.metadata.get("max_retries", 1) if job.metadata else 1

            if retry_count < max_retries:
                await self._requeue_job(job, retry_count + 1)
            else:
                await self.job_store.update_job(
                    job_id,
                    {
                        "status": "failed",
                        "error": f"Worker {worker.name} went offline during training",
                    },
                )
                logger.error(f"Job {job_id} failed - worker offline, max retries exceeded")

    async def _requeue_job(self, job, retry_count: int):
        """Requeue a job for retry."""
        metadata = job.metadata or {}
        metadata["retry_count"] = retry_count

        await self.job_store.update_job(
            job.job_id,
            {
                "status": "pending",
                "metadata": metadata,
            },
        )
        logger.info(f"Job {job.job_id} requeued for retry (attempt {retry_count})")

        await self.dispatch_pending_jobs()

    async def reconcile_released_job(self, job, worker):
        """Close a single-worker assignment the worker has already released, without launching a retry."""
        metadata = job.metadata or {}
        if (
            job.provider != "worker"
            or job.status not in WORKER_JOB_ACTIVE_STATUSES
            or metadata.get("worker_id") != worker.worker_id
            or metadata.get("worker_ids")
            or worker.is_job_bound
            or worker.worker_type == WorkerType.PEER
        ):
            return

        completed = await self._check_job_outputs_exist(job)
        status = "completed" if completed else "failed"
        error = (
            None
            if completed
            else "The worker released this job without reporting its final status. Training outcome unknown."
        )
        updated = await self.job_store.update_job(
            job.job_id,
            {
                "status": status,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "error_message": error,
                "metadata": {"needs_reconciliation": None},
            },
            worker_id=worker.worker_id,
            expected_status=job.status,
            expected_attempt=job.attempt,
        )
        if updated:
            from ..routes.workers import _record_worker_stats

            await _record_worker_stats(job, worker, status, None)

    async def _check_job_outputs_exist(self, job) -> bool:
        """Recover a successful run if the worker disconnected after returning its archive."""
        from .worker_artifact_store import received_archive

        return await asyncio.to_thread(received_archive, job.job_id, job.metadata or {}) is not None

    async def _cleanup_ephemeral_worker(self, worker):
        """Remove ephemeral worker record after timeout."""
        logger.info(f"Cleaning up ephemeral worker {worker.worker_id}")
        await self.worker_repository.delete_worker(worker.worker_id)

    async def _vast_retry_due(self, job):
        from .cloud.storage.job_repository import get_job_repository

        retry = job.metadata["vast_retry"]
        now = time.time()
        if now < retry["next_at"]:
            self.schedule_vast_retry(retry["next_at"])
            return False

        updates = {"metadata": {"vast_retry": None}}
        if "deadline" in retry and int(now) > int(retry["deadline"]):
            updates.update(status="failed", error_message="The Vast retry window expired.")
            updates["metadata"]["vast_retryable"] = True
        elif await get_job_repository().list_active_training_jobs(job.config_name):
            updates.update(status="failed", error_message="This environment already has an active training run.")
        updated = await self.job_store.update_job(job.job_id, updates, expected_status="pending")
        return updated and "status" not in updates

    async def dispatch_pending_jobs(self, *, reconcile=()):
        """Try to dispatch pending jobs to idle workers."""
        async with self._dispatch_lock:
            try:
                pending_jobs = await self.job_store.list_jobs(status="pending", provider="worker", limit=-1)
            except TypeError:
                pending_jobs = await self.job_store.list_jobs(status="pending")
                pending_jobs = [job for job in pending_jobs if job.provider == "worker"]
            from simpletuner.helpers.data_backend.hub_credentials import DatasetCredentialError

            ready = []
            for job in reversed(pending_jobs):
                try:
                    if (job.metadata or {}).get("vast_retry") and not await self._vast_retry_due(job):
                        continue
                    ready.append(job)
                    if (job.metadata or {}).get("target_worker_ids"):
                        await self._dispatch_group(job)
                        continue
                    worker = await self._find_available_worker(job)
                    if worker:
                        await self._dispatch_job_to_worker(job, worker)
                except (BudgetDenied, DatasetCredentialError, StorageConflict, VastOfferConflict) as exc:
                    await self.job_store.update_job(
                        job.job_id, {"status": "failed", "error_message": str(exc)}, expected_status="pending"
                    )

            if reconcile:
                from .cloud.worker_power import reconcile_power

                for worker_id in reconcile:
                    worker = await self.worker_repository.get_worker(worker_id)
                    if worker and worker.power_session:
                        waiting = [
                            job
                            for job in ready
                            if (job.metadata or {}).get("target_worker_id") == worker_id
                            or worker_id in (job.metadata or {}).get("target_worker_ids", [])
                        ]
                        await reconcile_power(self, worker, waiting)

    async def _check_worker_budget(self, job, workers):
        for provider in {w.provider for w in workers} & {"vast", "replicate"}:
            async with self.job_store.spending.authorize(provider, job.user_id) as hold:
                if hold.warning:
                    job.metadata["cost_limit_warning"] = hold.warning

    @staticmethod
    async def _submit_event(job, workers=(), *, store=None):
        from simpletuner.worker_artifacts import wants_worker_outputs

        from .dataset_credentials import dataset_token_environment

        metadata = job.metadata or {}
        config = dict(metadata.get("config", {}))
        delivery = {}
        if job.provider == "worker" and not metadata.get("group_check") and needs_embedded_files(config):
            for worker in workers:
                if worker.provider == "vast":
                    check_vast_worker_version(worker)
        if workers and job.provider == "worker" and not metadata.get("group_check") and not metadata.get("replay_inputs"):
            destination = metadata.get("output_destination")
            if not destination and job.user_id is not None:
                from .worker_resume import prepare_worker_resume

                destination = prepare_worker_output(config, job.user_id, workers, job.job_id)
                metadata.update(config=dict(config), output_destination=destination)
                if config.get("resume_from_checkpoint") or config.get("--resume_from_checkpoint"):
                    await prepare_worker_resume(store, metadata, job.user_id, job.config_name, workers[0].worker_id)
            if destination:
                delivery = worker_delivery(job.user_id, destination, workers)
                if destination["kind"] == "hub" and destination.get("full_training_state"):
                    delivery["checkpoint_hub"] = destination["repo"]
                if metadata.get("checkpoint_source") and not metadata.get("worker_resume"):
                    delivery["checkpoint_source"] = metadata["checkpoint_source"]
                    if target := metadata.get("checkpoint_input_target"):
                        from .worker_resume import check_source_workers, source_target

                        check_source_workers(workers, job.user_id)
                        saved = source_target(job.user_id, target)
                        delivery["checkpoint_input"] = {"target": target, "keys": OutputStore().keys(job.user_id, saved)}
                if "checkpoint_source" in delivery or "checkpoint_hub" in delivery:
                    if not all(w.gpu_info.get("checkpoint_storage") for w in workers):
                        raise StorageConflict("Update all selected workers to read and write full managed checkpoints.")
        if plan := metadata.get("dataset_copy"):
            from .worker_dataset_copy import check_copy_workers

            check_copy_workers(workers, job.user_id)
            delivery["dataset_copy"] = {**plan, "owner": job.user_id}
        if not wants_worker_outputs(config):
            config.pop("return_worker_outputs", None)
            config.pop("--return_worker_outputs", None)
        credentials = {} if metadata.get("group_check") else await dataset_token_environment(config, job.user_id)
        hf_token = delivery.pop("hf_token", metadata.get("hf_token"))
        if (
            not hf_token
            and not metadata.get("group_check")
            and job.provider == "worker"
            and job.user_id is not None
            and workers
            and all(worker.user_id == job.user_id and worker.provider in {"vast", "replicate"} for worker in workers)
        ):
            from .cloud.credential_resolver import get_credential_resolver

            hf_token = await get_credential_resolver().get_worker_hf_token(job.user_id)
        return {
            **({"dataset_token_env": credentials} if credentials else {}),
            "type": "job_submit",
            "job_id": job.job_id,
            "config": config,
            "dataloader": bundled_dataloader(metadata),
            "provider": job.provider,
            "upload_endpoint": "/api/cloud/storage",
            "upload_token": job.upload_token or "",
            "hf_token": hf_token,
            **delivery,
            **({"group_check": True} if metadata.get("group_check") else {}),
        }

    async def _resolve_selected_workers(self, job, ids):
        from .cloud.auth.user_store import UserStore
        from .worker_groups import launch_inventory, resolve_worker_group

        user = await UserStore().get_user(job.user_id)
        inventory = await launch_inventory(user, include_offline=True, repository=self.worker_repository)
        try:
            workers = resolve_worker_group(
                ids, inventory, allow_mixed_gpu_models=job.metadata.get("allow_mixed_gpu_models") is True
            )
            instance = job.metadata.get("on_demand_instance")
            if instance and not workers[0].current_job_id:
                selected = workers[0].on_demand_instance(user)
                previous = (workers[0].power_session or {}).get("previous")
                if not selected or instance not in (selected, previous):
                    raise ValueError("The selected on-demand worker is no longer available.")
            return workers
        except ValueError as exc:
            await self.job_store.update_job(
                job.job_id, {"status": "failed", "error_message": str(exc)}, expected_status="pending"
            )
            return []

    @staticmethod
    def _launch_record(workers, *, topology=None, gpu_ids=None):
        return {
            "workers": [worker.worker_id for worker in workers],
            "gpu_ids": gpu_ids,
            **({"topology": topology} if topology is not None else {}),
        }

    async def _prepare_replay(self, job, workers, launch):
        metadata = job.metadata or {}
        if not metadata.get("parent_job_id"):
            return True
        recorded = metadata["replay_launch"]
        if "topology" in launch and isinstance(recorded.get("topology"), dict):
            # Rendezvous uses the leader's current address when its process reconnects.
            topology = {**recorded["topology"], "master_addr": launch["topology"]["master_addr"]}
            recorded = {**recorded, "topology": topology}
        if recorded != launch:
            await self.job_store.update_job(
                job.job_id,
                {"status": "failed", "error_message": "Original worker launch topology changed."},
                expected_status="pending",
            )
            return False
        required = metadata.get("required_worker_revision")
        return all(
            worker.gpu_info.get("worker_replay_protocol") == 1 and (not required or worker.revision == required)
            for worker in workers
        )

    @staticmethod
    def _replay_event(job, worker):
        if not (job.metadata or {}).get("parent_job_id"):
            return {}
        return {
            "expected_worker_revision": job.metadata.get("required_worker_revision") or worker.revision,
            "replay_input": job.metadata["replay_inputs"][worker.worker_id],
            "replay_output_nonce": job.metadata["replay_output_nonce"],
        }

    def new_power_session(self, instance_id: str) -> dict:
        return {
            "instance": instance_id,
            "stopping": False,
            "deadline": (datetime.now(timezone.utc) + self.connecting_timeout).timestamp(),
        }

    async def _track_running_rental(self, worker, job_id):
        """A worker deployed running has no start session until it receives its first job."""
        if (
            worker.provider == "vast"
            and not worker.power_session
            and (worker.vast_rental or {}).get("delete_stopped")
            and "worker_pool" not in worker.labels
            and worker.labels.get("vast_instance")
        ):
            rental = dict(worker.vast_rental)
            rental.pop("delete_at", None)
            session = self.new_power_session(worker.labels["vast_instance"])
            await self.worker_repository.update_worker(
                worker.worker_id,
                {"power_session": session, "vast_rental": rental},
                expected_job_id=job_id,
                expected_power_session=None,
                expected_vast_rental=worker.vast_rental,
            )

    async def _dispatch_group(self, job):
        from ..routes.workers import is_worker_connected, push_group_commands
        from .worker_groups import worker_processes_per_node

        ids = job.metadata["target_worker_ids"]
        workers = await self._resolve_selected_workers(job, ids)
        if not workers:
            return
        await self._check_worker_budget(job, workers)
        check = job.metadata.get("group_check")
        if check and not all(w.gpu_info.get("nccl_group_check") for w in workers):
            await self.job_store.update_job(
                job.job_id,
                {"status": "failed", "error_message": "Update all workers to agents with NCCL support."},
                expected_status="pending",
            )
            return
        topology = {
            "nnodes": len(ids),
            "nproc_per_node": worker_processes_per_node(workers),
            "master_addr": workers[0].distributed_address,
            "master_port": (job.metadata.get("config") or {}).get("main_process_port") or 29500,
        }
        gpu_ids = [worker.gpu_ids[: topology["nproc_per_node"]] if worker.gpu_ids else None for worker in workers]
        launch = self._launch_record(workers, topology=topology, gpu_ids=gpu_ids)
        if not await self._prepare_replay(job, workers, launch):
            return
        if not all(is_worker_connected(w.worker_id) for w in workers) or not await self.worker_repository.reserve_group(
            ids, job.job_id
        ):
            if check:
                await self.job_store.update_job(
                    job.job_id,
                    {
                        "status": "failed",
                        "error_message": "Every worker must be connected and idle to run the group check.",
                    },
                    expected_status="pending",
                )
            return
        delivered = False
        try:
            event = await self._submit_event(job, workers, store=self.job_store)
            claimed = await self.job_store.update_job(
                job.job_id,
                {
                    "status": "running",
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "metadata": {
                        **{
                            key: job.metadata[key]
                            for key in ("config", "output_destination", "cost_limit_warning")
                            if key in job.metadata
                        },
                        "worker_id": ids[0],
                        "worker_ids": ids,
                        "worker_names": [w.name for w in workers],
                        "worker_providers": [w.provider or "worker" for w in workers],
                        "worker_launch": launch,
                        "launch_inputs": None,
                    },
                },
                expected_status="pending",
            )
            if not claimed:
                return
            from .runtime_config_service import prepare_worker_runtime

            if not check:
                for worker in workers:
                    await self._track_running_rental(worker, job.job_id)
            prepare_worker_runtime(event, ids)
            delivered = push_group_commands(
                {
                    worker.worker_id: {
                        **volume_event(worker, event, job.user_id, job.config_name),
                        **worker.gpu_breaker_options(),
                        **({"gpu_ids": gpu_ids[rank]} if gpu_ids[rank] else {}),
                        **self._replay_event(job, worker),
                        "distributed": {**topology, "node_rank": rank},
                    }
                    for rank, worker in enumerate(workers)
                }
            )
            if not delivered:
                await self.job_store.update_job(
                    job.job_id,
                    {
                        "status": "failed" if check else "pending",
                        "error_message": "A worker disconnected before the check started." if check else None,
                        "started_at": None,
                        "metadata": {"worker_id": None, "worker_ids": None, "worker_names": None},
                    },
                    expected_status="running",
                )
        finally:
            if not delivered:
                for worker_id in ids:
                    await self.worker_repository.update_worker(
                        worker_id, {"status": "idle", "current_job_id": None}, expected_job_id=job.job_id
                    )

    async def _find_available_worker(self, job):
        """Find an idle worker that can handle the job."""
        from ..routes.workers import is_worker_connected

        metadata = job.metadata or {}
        if worker_id := (metadata.get("worker_resume") or {}).get("worker_id") or metadata.get("target_worker_id"):
            from ..models.worker import WorkerStatus

            workers = await self._resolve_selected_workers(job, [worker_id])
            if workers:
                (worker,) = workers
                if metadata.get("on_demand_instance") and not is_worker_connected(worker_id):
                    from .cloud.worker_power import start_for_job

                    if not worker.current_job_id and not worker.power_session:
                        from ..routes.workers import worker_scheduling_lock

                        async with worker_scheduling_lock(worker_id):
                            worker_delivery(job.user_id, metadata.get("output_destination"), [worker])
                            await start_for_job(self, worker, job, metadata["on_demand_instance"])
                    return None
                if worker.scheduling_status == WorkerStatus.IDLE and not worker.current_job_id and not worker.is_job_bound:
                    return worker
            return None

        from simpletuner.helpers.data_backend.hub_credentials import config_names

        scoped = False
        if job.user_id is not None:
            settings = OutputStore().read(job.user_id)
            scoped = any(
                d.kind in ("s3", "hub")
                and d.name in (settings.worker, settings.cloud, settings.vast, *settings.workers.values())
                for d in settings.destinations
            )
        owner = {"user_id": job.user_id} if scoped or config_names(metadata.get("config", {})) else {}
        required_gpu = metadata.get("required_gpu", {})
        required_labels = metadata.get("required_labels", {})

        return await self.worker_repository.get_idle_worker_for_job(
            gpu_requirements=required_gpu,
            labels=required_labels,
            is_connected=is_worker_connected,
            **owner,
        )

    async def dispatch_bound_job(self, worker_id: str) -> bool:
        """Dispatch the single job preassigned to a provisioned Worker.

        Args:
            worker_id: Worker that just established its SSE stream.

        Returns:
            True when the assigned job was pushed to that Worker.
        """
        worker = await self.worker_repository.get_worker(worker_id)
        if worker is None or not worker.is_job_bound:
            return False

        job = await self.job_store.get_job(worker.bound_job_id)
        if (
            job is None
            or job.provider != worker.provider
            or (job.metadata or {}).get("worker_id") != worker_id
            or job.status not in {"pending", "queued"}
        ):
            logger.warning(
                "Bound worker %s has no dispatchable job %s",
                worker_id,
                worker.bound_job_id,
            )
            return False

        return await self._dispatch_job_to_worker(job, worker, preserve_binding=True)

    async def _dispatch_job_to_worker(self, job, worker, *, preserve_binding: bool = False) -> bool:
        """Assign a job to a Worker and push it through SSE.

        Args:
            job: Unified job to dispatch.
            worker: Destination Worker.
            preserve_binding: Keep the fixed job assignment if the push fails.

        Returns:
            True when the event was pushed successfully.
        """
        from ..models.worker import WorkerStatus

        try:
            from ..routes.workers import is_worker_connected, push_to_worker
        except ImportError:
            logger.warning("Worker routes not available, cannot dispatch job")
            return False

        if not is_worker_connected(worker.worker_id):
            logger.warning(f"Worker {worker.worker_id} not connected, skipping dispatch")
            return False

        from datetime import datetime, timezone

        if not preserve_binding:
            await self._check_worker_budget(job, [worker])
        event = await self._submit_event(job, [worker], store=self.job_store)
        from ..routes.workers import worker_streams

        if getattr(worker_streams.get(worker.worker_id), "transport", None) == "cloudflare":
            event["attempt"] = job.attempt
        event = volume_event(worker, event, job.user_id, job.config_name)
        event.update(worker.gpu_breaker_options())

        if worker.gpu_ids:
            try:
                worker.validate_gpu_ids(worker.gpu_ids)
            except ValueError as exc:
                await self.job_store.update_job(
                    job.job_id, {"status": "failed", "error_message": str(exc)}, expected_status=job.status
                )
                return False
            event["gpu_ids"] = worker.gpu_ids

        launch = self._launch_record([worker], gpu_ids=[event.get("gpu_ids")])
        if not await self._prepare_replay(job, [worker], launch):
            return False
        event.update(self._replay_event(job, worker))
        lifetime = worker.lifetime_deadline is not None or (job.metadata or {}).get("worker_resume")
        lifetime_metadata = {}
        if lifetime and not preserve_binding:
            from .worker_checkpoint_service import worker_hardware

            hardware = worker_hardware(worker.gpu_info, worker.gpu_ids)
            if resume := (job.metadata or {}).get("worker_resume"):
                if not worker.persistent or worker.gpu_info.get("worker_rollover_protocol") != 1:
                    return False
                if hardware != job.metadata.get("worker_lifetime_hardware"):
                    await self.job_store.update_job(
                        job.job_id,
                        {"status": "failed", "error_message": "Worker GPU topology changed."},
                        expected_status=job.status,
                    )
                    return False
                event["worker_resume"] = resume
            if not worker.session_id:
                return False
            event.update(worker_session_id=worker.session_id, attempt=job.attempt)
            lifetime_metadata.update(worker_session_id=worker.session_id, worker_lifetime_hardware=hardware)

        # Update job with worker assignment in metadata for status check validation
        updated_metadata = dict(job.metadata or {})
        updated_metadata.update(
            worker_id=worker.worker_id,
            worker_providers=[worker.provider or "worker"],
            worker_launch=launch,
            launch_inputs=None,
            **lifetime_metadata,
        )
        if not preserve_binding and not await self.worker_repository.reserve_group(
            [worker.worker_id], job.job_id, **({"expected_session_id": worker.session_id} if lifetime else {})
        ):
            return False
        claimed = False
        try:
            claimed = await self.job_store.update_job(
                job.job_id,
                {
                    "status": "running",
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "metadata": updated_metadata,
                },
                expected_status=job.status,
            )
        finally:
            if not claimed and not preserve_binding:
                await self.worker_repository.update_worker(
                    worker.worker_id, {"status": WorkerStatus.IDLE, "current_job_id": None}, expected_job_id=job.job_id
                )

        if not claimed:
            return False

        assigned_worker = worker
        if preserve_binding:
            assigned_worker = await self.worker_repository.update_worker(
                worker.worker_id,
                {"status": WorkerStatus.BUSY, "current_job_id": job.job_id},
                expected_job_id=worker.current_job_id,
            )
        from .runtime_config_service import prepare_worker_runtime

        if assigned_worker is not None:
            await self._track_running_rental(worker, job.job_id)
            prepare_worker_runtime(event, [worker.worker_id])
        success = assigned_worker is not None and await push_to_worker(worker.worker_id, event)

        if success:
            logger.info(f"Dispatched job {job.job_id} to worker {worker.worker_id}")
            return True

        logger.error(f"Failed to dispatch job {job.job_id} to worker {worker.worker_id}")
        await self.worker_repository.update_worker(
            worker.worker_id,
            {
                "status": WorkerStatus.CONNECTING if preserve_binding else WorkerStatus.IDLE,
                "current_job_id": worker.current_job_id if preserve_binding else None,
            },
            expected_job_id=job.job_id,
        )

        # Bound jobs remain attached to their provisioned Worker so only the
        # same Pod can retry the SSE connection.
        reset_metadata = dict(job.metadata or {})
        if not preserve_binding:
            reset_metadata["worker_id"] = None  # Remove the assignment via JSON Merge Patch.
        await self.job_store.update_job(
            job.job_id,
            {
                "status": "queued" if preserve_binding else "pending",
                "started_at": None,
                "metadata": reset_metadata,
            },
        )
        return False

    async def reconcile_on_startup(self):
        """Called on server startup to reconcile state."""
        from ..models.worker import WorkerStatus

        logger.info("Reconciling worker state on startup")

        active = tuple(sorted(WORKER_JOB_ACTIVE_STATUSES))
        try:
            running_jobs = await self.job_store.list_jobs(status=active, provider="worker", limit=-1)
        except TypeError:
            running_jobs = await self.job_store.list_jobs(status=active)
            running_jobs = [j for j in running_jobs if getattr(j, "provider", None) == "worker"]

        workers = await self.worker_repository.list_workers(limit=-1)
        by_id = {worker.worker_id: worker for worker in workers}
        for worker in workers:
            if not worker.is_job_bound and worker.status in (WorkerStatus.IDLE, WorkerStatus.BUSY):
                if worker.current_job_id:
                    assigned = await self.job_store.get_job(worker.current_job_id)
                    if (
                        assigned
                        and assigned.status in WORKER_JOB_ACTIVE_STATUSES
                        and (
                            worker.worker_id == (assigned.metadata or {}).get("worker_id")
                            or worker.worker_id in ((assigned.metadata or {}).get("worker_ids") or [])
                        )
                    ):
                        # Start the reconnect timeout from the orchestrator restart.
                        await self.worker_repository.update_worker(
                            worker.worker_id, {"last_heartbeat": datetime.now(timezone.utc)}
                        )
                        continue
                await self.worker_repository.update_worker(
                    worker.worker_id,
                    {"status": WorkerStatus.OFFLINE, "current_job_id": None},
                    expected_job_id=worker.current_job_id,
                )

        for job in running_jobs:
            worker = by_id.get((job.metadata or {}).get("worker_id"))
            if (
                worker
                and (worker.status == WorkerStatus.IDLE or worker.current_job_id)
                and worker.current_job_id != job.job_id
                and not job.metadata.get("worker_ids")
            ):
                await self.reconcile_released_job(job, worker)
                continue
            await self.job_store.update_job(
                job.job_id,
                {"metadata": {"needs_reconciliation": True}},
                expected_status=job.status,
            )

        logger.info("Checked %d workers and %d active jobs on startup", len(workers), len(running_jobs))


_worker_manager_instance: Optional[WorkerManager] = None


def get_worker_manager() -> Optional[WorkerManager]:
    """Get the singleton worker manager instance.

    Returns:
        WorkerManager instance if initialized, None otherwise
    """
    return _worker_manager_instance


async def initialize_worker_manager(
    worker_repository,
    job_store,
    sse_manager,
    remote_access=None,
) -> WorkerManager:
    """Initialize the global worker manager instance.

    Args:
        worker_repository: Repository for worker operations
        job_store: Job store for job operations
        sse_manager: SSE manager for broadcasting

    Returns:
        Initialized WorkerManager instance
    """
    global _worker_manager_instance

    if _worker_manager_instance is None:
        _worker_manager_instance = WorkerManager(
            worker_repository=worker_repository,
            job_store=job_store,
            sse_manager=sse_manager,
        )
        _worker_manager_instance.remote_access = remote_access
        await _worker_manager_instance.reconcile_on_startup()
        await _worker_manager_instance.start()
        logger.info("Worker manager initialized and started")

    return _worker_manager_instance


async def shutdown_worker_manager():
    """Shutdown the global worker manager instance."""
    global _worker_manager_instance

    if _worker_manager_instance is not None:
        await _worker_manager_instance.stop()
        _worker_manager_instance = None
        logger.info("Worker manager shut down")
