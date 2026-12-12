"""Provider contract and common provisioning lifecycle for job-bound GPU workers."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol

from ..models.worker import WorkerType
from .cloud.base import CloudJobStatus, UnifiedJob
from .cloud.protocols import JobStoreProtocol
from .worker_credentials import create_worker_credentials
from .worker_repository import WorkerRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorkerDeployment:
    job_id: str
    worker_id: str
    user_id: int
    gpu_count: int

    def __post_init__(self) -> None:
        if self.gpu_count < 1:
            raise ValueError("A GPU worker deployment requires at least one GPU.")


class DeploymentPhase(str, Enum):
    WAITING = "waiting_resource"
    STARTING = "starting"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    MISSING = "missing"


@dataclass(frozen=True, slots=True)
class DeploymentStatus:
    phase: DeploymentPhase
    expires_at: datetime | None = None


class WorkerProvisioner(Protocol):
    """Adapters translate a request and keep their serialized handles free of secrets."""

    provider: str
    resource_key: str

    def prepare(self, deployment: WorkerDeployment) -> dict[str, Any]:
        """Return a deterministic resource identity before the provider API call."""
        ...

    async def provision(self, deployment: WorkerDeployment, handle: dict[str, Any], *, worker_token: str) -> dict[str, Any]:
        """Launch the agent and return the handle used to inspect and release it."""
        ...

    async def observe(self, handle: dict[str, Any]) -> DeploymentStatus: ...

    async def release(self, handle: dict[str, Any]) -> None:
        """Release the allocation idempotently, including from a pre-launch handle."""
        ...


class WorkerDeploymentLifecycle:
    """Persist a binding and provider identity before making a billable request."""

    def __init__(
        self, provisioner: WorkerProvisioner, job_store: JobStoreProtocol, worker_repository: WorkerRepository
    ) -> None:
        self.provisioner = provisioner
        self.job_store = job_store
        self.worker_repository = worker_repository
        self._launching: set[str] = set()

    def is_launching(self, job_id: str) -> bool:
        return job_id in self._launching

    async def launch(self, job: UnifiedJob, deployment: WorkerDeployment) -> UnifiedJob:
        if job.job_id != deployment.job_id or job.provider != self.provisioner.provider:
            raise ValueError("Worker deployment does not match its job.")
        if self.is_launching(job.job_id):
            raise ValueError("This job already has a pending worker deployment.")
        key = self.provisioner.resource_key
        handle = self.provisioner.prepare(deployment)
        job = replace(
            job,
            metadata={
                **job.metadata,
                "worker_id": deployment.worker_id,
                "infrastructure_phase": DeploymentPhase.WAITING.value,
                "deployment_released": False,
                key: handle,
            },
        )
        self._launching.add(job.job_id)
        try:
            if not await self.job_store.add_job(job):
                raise ValueError("This job already exists.")
            return await self._provision(job, deployment, handle)
        finally:
            self._launching.discard(job.job_id)

    async def _provision(self, job: UnifiedJob, deployment: WorkerDeployment, handle: dict[str, Any]) -> UnifiedJob:
        key = self.provisioner.resource_key
        try:
            credentials = await create_worker_credentials(
                self.worker_repository,
                worker_id=deployment.worker_id,
                name=deployment.worker_id,
                user_id=deployment.user_id,
                worker_type=WorkerType.EPHEMERAL,
                provider=self.provisioner.provider,
                bound_job_id=job.job_id,
            )
            handle = await self.provisioner.provision(deployment, handle, worker_token=credentials.token)
            if not await self.job_store.update_job(job.job_id, {"metadata": {key: handle}}):
                raise RuntimeError("Could not save the provisioned worker handle.")
        except Exception:
            job.metadata[key] = handle
            failed = await self.job_store.update_job(
                job.job_id,
                {
                    "status": CloudJobStatus.FAILED.value,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "error_message": f"{self.provisioner.provider} worker provisioning failed.",
                    "metadata": {key: handle, "infrastructure_phase": DeploymentPhase.FAILED.value},
                },
                expected_status=job.status,
            )
            if failed:
                await self._release(job)
            raise
        job.metadata[key] = handle
        return job

    async def observe(self, job: UnifiedJob) -> DeploymentStatus:
        return await self.provisioner.observe(self._handle(job))

    async def release(self, job: UnifiedJob) -> None:
        if self.is_launching(job.job_id) or job.metadata.get("deployment_released"):
            return
        await self._release(job)

    async def _release(self, job: UnifiedJob) -> None:
        try:
            await self.provisioner.release(self._handle(job))
            if worker_id := job.metadata.get("worker_id"):
                await self.worker_repository.delete_worker(worker_id, expected_job_id=job.job_id)
            await self.job_store.update_job(job.job_id, {"metadata": {"deployment_released": True}})
        except Exception:
            logger.warning("Worker deployment cleanup pending for job %s", job.job_id, exc_info=True)
        else:
            job.metadata["deployment_released"] = True

    def _handle(self, job: UnifiedJob) -> dict[str, Any]:
        if job.provider != self.provisioner.provider:
            raise ValueError("Worker deployment does not belong to this provider.")
        return job.metadata[self.provisioner.resource_key]
