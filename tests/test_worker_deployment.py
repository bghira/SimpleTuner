"""Test managed worker lifecycle without calling a GPU provider."""

import asyncio
import unittest
from datetime import datetime, timedelta, timezone
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.base import CloudJobStatus, JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.worker_deployment import (
    DeploymentPhase,
    DeploymentStatus,
    WorkerDeployment,
    WorkerDeploymentLifecycle,
)
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository


class WorkerDeploymentTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.jobs = AsyncJobStore(config_dir=directory.name)
        await self.jobs._ensure_initialized()
        self.workers = WorkerRepository(db_path=f"{directory.name}/workers.db")
        self.provider = AsyncMock()
        self.provider.provider = "test-provider"
        self.provider.resource_key = "allocation"
        self.prepared = {"name": "example"}
        self.provider.prepare = lambda deployment: self.prepared
        self.provider.provision.return_value = {"name": "example", "id": "remote"}
        self.deployment = WorkerDeployment("job-1", "worker-1", 7, gpu_count=2)
        self.lifecycle = WorkerDeploymentLifecycle(self.provider, self.jobs, self.workers)
        self.job = UnifiedJob(
            job_id=self.deployment.job_id,
            job_type=JobType.LOCAL,
            provider=self.provider.provider,
            status=CloudJobStatus.QUEUED.value,
            config_name="test",
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    async def test_persists_bound_credentials_and_intent_before_launch(self):
        async def provision(deployment, handle, *, worker_token):
            self.assertEqual(deployment.gpu_count, 2)
            persisted = await self.jobs.get_job(deployment.job_id)
            self.assertEqual(persisted.metadata["allocation"], self.prepared)
            self.assertEqual(persisted.metadata["worker_id"], deployment.worker_id)
            worker = await self.workers.get_worker(deployment.worker_id)
            self.assertEqual(worker.bound_job_id, deployment.job_id)
            self.assertEqual(worker.current_job_id, deployment.job_id)
            self.assertNotEqual(worker.token_hash, worker_token)
            self.assertNotIn(worker_token, repr(persisted.metadata))
            return {"name": "example", "id": "remote"}

        self.provider.provision.side_effect = provision
        await self.lifecycle.launch(self.job, self.deployment)
        loaded = await self.jobs.get_job(self.job.job_id)
        self.assertEqual(loaded.metadata["allocation"]["id"], "remote")
        expiry = datetime.now(timezone.utc) + timedelta(hours=6)
        self.provider.observe.return_value = DeploymentStatus(DeploymentPhase.RUNNING, expires_at=expiry)
        self.assertEqual((await self.lifecycle.observe(loaded)).expires_at, expiry)
        self.provider.observe.assert_awaited_once_with(loaded.metadata["allocation"])

    async def test_failed_launch_cleanup_can_retry_after_reload(self):
        self.provider.provision.side_effect = TimeoutError()
        self.provider.release.side_effect = ConnectionError()
        with self.assertRaises(TimeoutError):
            await self.lifecycle.launch(self.job, self.deployment)

        self.provider.release.assert_awaited_once_with(self.prepared)
        loaded = await self.jobs.get_job(self.job.job_id)
        self.assertEqual(loaded.status, "failed")
        self.assertFalse(loaded.metadata["deployment_released"])
        self.assertIsNotNone(await self.workers.get_worker(self.deployment.worker_id))

        self.provider.release.side_effect = None
        restarted = WorkerDeploymentLifecycle(self.provider, self.jobs, self.workers)
        await restarted.release(loaded)
        loaded = await self.jobs.get_job(self.job.job_id)
        await restarted.release(loaded)
        self.assertEqual(self.provider.release.await_count, 2)
        self.assertTrue(loaded.metadata["deployment_released"])
        self.assertIsNone(await self.workers.get_worker(self.deployment.worker_id))

    async def test_defers_release_until_inflight_launch_returns(self):
        provider_started = asyncio.Event()
        send_receipt = asyncio.Event()

        async def provision(deployment, handle, *, worker_token):
            provider_started.set()
            await send_receipt.wait()
            return {"name": "example", "id": "remote"}

        self.provider.provision.side_effect = provision
        launch = asyncio.create_task(self.lifecycle.launch(self.job, self.deployment))
        try:
            await asyncio.wait_for(provider_started.wait(), timeout=5)
            await self.jobs.update_job(self.job.job_id, {"status": "cancelled"})
            await self.lifecycle.release(await self.jobs.get_job(self.job.job_id))
            self.provider.release.assert_not_awaited()
        finally:
            send_receipt.set()
            await launch

        loaded = await self.jobs.get_job(self.job.job_id)
        self.assertEqual(loaded.status, "cancelled")
        await self.lifecycle.release(loaded)
        self.provider.release.assert_awaited_once_with({"name": "example", "id": "remote"})

    async def test_does_not_call_provider_when_job_cannot_be_persisted(self):
        with patch.object(self.jobs, "add_job", side_effect=OSError), self.assertRaises(OSError):
            await self.lifecycle.launch(self.job, self.deployment)

        self.assertFalse(self.lifecycle.is_launching(self.job.job_id))
        self.provider.provision.assert_not_awaited()
        self.provider.release.assert_not_awaited()

    async def test_duplicate_job_cannot_launch_a_second_worker(self):
        await self.lifecycle.launch(self.job, self.deployment)
        with self.assertRaisesRegex(ValueError, "already exists"):
            await self.lifecycle.launch(self.job, self.deployment)
        self.provider.provision.assert_awaited_once()
        self.provider.release.assert_not_awaited()
