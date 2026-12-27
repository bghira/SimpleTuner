"""
Tests for worker routes: /api/workers/* and /api/admin/workers/*

Covers worker registration, heartbeats, job status updates, SSE streaming,
and admin worker management endpoints.
"""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.routes.workers import (
    admin_router,
    generate_worker_token,
    hash_token,
    is_worker_connected,
    push_to_worker,
    router,
    validate_worker_token,
    worker_streams,
)
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository, get_job_repository
from simpletuner.simpletuner_sdk.server.services.config_store import ConfigStore
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository, get_worker_repository
from tests.unittest_support import APITestCase, create_router_client, run_async


class WorkerHelperFunctionsTestCase(unittest.TestCase):
    """Test helper functions: hash_token, generate_worker_token, etc."""

    def test_hash_token(self) -> None:
        """Test token hashing is deterministic."""
        token = "test-token-123"
        hash1 = hash_token(token)
        hash2 = hash_token(token)

        self.assertEqual(hash1, hash2)
        self.assertEqual(len(hash1), 64)  # SHA256 hex digest
        self.assertIsInstance(hash1, str)

    def test_hash_token_different_tokens(self) -> None:
        """Test different tokens produce different hashes."""
        token1 = "token-1"
        token2 = "token-2"

        hash1 = hash_token(token1)
        hash2 = hash_token(token2)

        self.assertNotEqual(hash1, hash2)

    def test_generate_worker_token(self) -> None:
        """Test token generation creates unique tokens."""
        token1 = generate_worker_token()
        token2 = generate_worker_token()

        self.assertIsInstance(token1, str)
        self.assertIsInstance(token2, str)
        self.assertNotEqual(token1, token2)
        self.assertGreater(len(token1), 20)  # Should be reasonably long

    def test_is_worker_connected_false(self) -> None:
        """Test is_worker_connected returns False for disconnected worker."""
        worker_id = "worker-123"
        self.assertFalse(is_worker_connected(worker_id))

    def test_is_worker_connected_true(self) -> None:
        """Test is_worker_connected returns True when worker has stream."""
        worker_id = "worker-123"
        worker_streams[worker_id] = asyncio.Queue()

        try:
            self.assertTrue(is_worker_connected(worker_id))
        finally:
            del worker_streams[worker_id]

    def test_push_to_worker_not_connected(self) -> None:
        """Test push_to_worker returns False when worker not connected."""

        async def _test():
            worker_id = "worker-123"
            event = {"type": "test", "data": {}}

            result = await push_to_worker(worker_id, event)
            self.assertFalse(result)

        run_async(_test())

    def test_push_to_worker_connected(self) -> None:
        """Test push_to_worker pushes event to worker's queue."""

        async def _test():
            worker_id = "worker-123"
            queue = asyncio.Queue()
            worker_streams[worker_id] = queue

            try:
                event = {"type": "test", "data": {"message": "hello"}}
                result = await push_to_worker(worker_id, event)

                self.assertTrue(result)
                self.assertEqual(queue.qsize(), 1)

                # Verify event was queued
                queued_event = await queue.get()
                self.assertEqual(queued_event, event)
            finally:
                del worker_streams[worker_id]

        run_async(_test())

    def test_validate_worker_token_valid(self) -> None:
        """Test validate_worker_token returns worker for valid token."""

        async def _test():
            token = "valid-token"
            token_hash = hash_token(token)

            mock_worker = Worker(
                worker_id="worker-123",
                name="Test Worker",
                worker_type=WorkerType.PERSISTENT,
                status=WorkerStatus.IDLE,
                token_hash=token_hash,
                user_id=1,
            )

            with patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo:
                mock_repo_instance = AsyncMock()
                mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=mock_worker)
                mock_repo.return_value = mock_repo_instance

                worker = await validate_worker_token(token)

                self.assertEqual(worker.worker_id, "worker-123")
                mock_repo_instance.get_worker_by_token_hash.assert_called_once_with(token_hash)

        run_async(_test())

    def test_validate_worker_token_invalid(self) -> None:
        """Test validate_worker_token raises 401 for invalid token."""

        async def _test():
            token = "invalid-token"

            with patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo:
                mock_repo_instance = AsyncMock()
                mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=None)
                mock_repo.return_value = mock_repo_instance

                from fastapi import HTTPException

                with self.assertRaises(HTTPException) as ctx:
                    await validate_worker_token(token)

                self.assertEqual(ctx.exception.status_code, 401)
                self.assertIn("Invalid worker token", ctx.exception.detail)

        run_async(_test())


class WorkerRegistrationTestCase(APITestCase, unittest.TestCase):
    """Test POST /api/workers/register endpoint."""

    def setUp(self) -> None:
        super().setUp()
        self.client: TestClient = create_router_client(router, admin_router)

        # Create a test token and worker
        self.token = generate_worker_token()
        self.token_hash = hash_token(self.token)
        self.worker = Worker(
            worker_id="worker-123",
            name="Test Worker",
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.CONNECTING,
            token_hash=self.token_hash,
            user_id=1,
        )

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def test_register_worker_success(self) -> None:
        """Test successful worker registration."""
        with patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo:
            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=self.worker)
            mock_repo_instance.update_worker = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            response = self.client.post(
                "/api/workers/register",
                json={
                    "name": "GPU Worker 1",
                    "gpu_info": {"name": "A100", "vram_gb": 80},
                    "persistent": True,
                    "provider": None,
                    "labels": {"region": "us-west"},
                },
                headers={"X-Worker-Token": self.token},
            )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["worker_id"], "worker-123")
            self.assertIn("/api/workers/stream", data["sse_url"])
            self.assertIsNone(data["resume_job"])
            self.assertIsNone(data["abandon_job"])

    def test_register_worker_invalid_token(self) -> None:
        """Test registration with invalid token returns 401."""
        with patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo:
            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=None)
            mock_repo.return_value = mock_repo_instance

            response = self.client.post(
                "/api/workers/register",
                json={"name": "Test Worker", "gpu_info": {}, "persistent": False},
                headers={"X-Worker-Token": "invalid-token"},
            )

            self.assertEqual(response.status_code, 401)
            self.assertIn("Invalid worker token", response.json()["detail"])

    def test_register_worker_missing_token(self) -> None:
        """Test registration without token returns 422."""
        response = self.client.post(
            "/api/workers/register",
            json={"name": "Test Worker", "gpu_info": {}, "persistent": False},
        )

        self.assertEqual(response.status_code, 422)

    def test_register_worker_with_resume_job(self) -> None:
        """Test registration when worker should resume a job."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository"
            ) as mock_job_repo,
        ):

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=self.worker)
            mock_repo_instance.update_worker = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            # Mock job that's still running
            mock_job = Mock()
            mock_job.job_id = "job-456"
            mock_job.config_name = "test-config"
            mock_job.status = "training"
            mock_job.metadata = {"worker_id": self.worker.worker_id}

            mock_job_repo_instance = AsyncMock()
            mock_job_repo_instance.get = AsyncMock(return_value=mock_job)
            mock_job_repo.return_value = mock_job_repo_instance

            response = self.client.post(
                "/api/workers/register",
                json={
                    "name": "GPU Worker 1",
                    "gpu_info": {},
                    "persistent": True,
                    "current_job_id": "job-456",
                },
                headers={"X-Worker-Token": self.token},
            )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIsNotNone(data["resume_job"])
            self.assertEqual(data["resume_job"]["job_id"], "job-456")
            self.assertIsNone(data["abandon_job"])

    def test_reconnect_and_busy_progress_recover_only_the_assigned_retry(self) -> None:
        from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        class IsolatedJobRepository(JobRepository):
            pass

        directory = self.enterContext(tempfile.TemporaryDirectory())
        jobs = IsolatedJobRepository(Path(directory) / "jobs.db")
        self.addCleanup(jobs.reset_instance)
        repo = AsyncMock()
        repo.get_worker_by_token_hash.return_value = self.worker
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
                return_value=repo,
            )
        )
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=jobs,
            )
        )
        self.enterContext(patch("simpletuner.simpletuner_sdk.server.routes.workers._record_worker_stats"))
        now = datetime.now(timezone.utc).isoformat()
        for job_id, status, owner, retry, should_resume in (
            ("reconnect", "pending", self.worker.worker_id, 1, True),
            ("progress", "pending", self.worker.worker_id, 1, True),
            ("redispatched", "running", "another-worker", 1, False),
            ("cancelled", "cancelled", self.worker.worker_id, 1, False),
            ("fresh", "pending", self.worker.worker_id, 0, False),
        ):
            with self.subTest(job_id=job_id):
                job = UnifiedJob(
                    job_id,
                    JobType.LOCAL,
                    "worker",
                    status,
                    "training",
                    now,
                    started_at=now,
                    completed_at=now,
                    error_message="old failure",
                    metadata={"worker_id": owner, "retry_count": retry, "needs_reconciliation": True},
                )
                run_async(jobs.add(job))
                headers = {"X-Worker-Token": self.token}
                if job_id == "progress":
                    reply = self.client.post(
                        "/api/workers/heartbeat",
                        headers=headers,
                        json={
                            "worker_id": self.worker.worker_id,
                            "status": "busy",
                            "current_job_id": job_id,
                            "job_progress": {"step": 100},
                        },
                    )
                else:
                    reply = self.client.post(
                        "/api/workers/register",
                        headers=headers,
                        json={"name": "training", "persistent": True, "current_job_id": job_id, "gpu_info": {}},
                    )
                self.assertEqual(reply.status_code, 200, reply.text)
                if job_id != "progress":
                    self.assertEqual(reply.json()["abandon_job"], None if should_resume else job_id)
                saved = run_async(jobs.get(job_id))
                self.assertEqual(saved.status, "running" if should_resume else status)
                self.assertEqual(saved.metadata["worker_id"], owner)
                if should_resume:
                    self.assertIsNone(saved.error_message)
                    self.assertIsNone(saved.completed_at)
                    self.assertEqual(saved.started_at, now)
                    self.assertNotIn("needs_reconciliation", saved.metadata)
                    self.assertEqual(saved.metadata["retry_count"], retry - 1)
                    self.assertFalse(run_async(jobs.update(job_id, {"status": "running"}, expected_status="pending")))

    def test_register_worker_with_abandon_job(self) -> None:
        """Test registration when worker should abandon a stale job."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository"
            ) as mock_job_repo,
        ):

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=self.worker)
            mock_repo_instance.update_worker = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            # Mock job that's been cancelled
            mock_job = Mock()
            mock_job.job_id = "job-456"
            mock_job.status = "cancelled"

            mock_job_repo_instance = AsyncMock()
            mock_job_repo_instance.get = AsyncMock(return_value=mock_job)
            mock_job_repo.return_value = mock_job_repo_instance

            response = self.client.post(
                "/api/workers/register",
                json={
                    "name": "GPU Worker 1",
                    "gpu_info": {},
                    "persistent": True,
                    "current_job_id": "job-456",
                },
                headers={"X-Worker-Token": self.token},
            )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIsNone(data["resume_job"])
            self.assertEqual(data["abandon_job"], "job-456")


class WorkerHeartbeatTestCase(APITestCase, unittest.TestCase):
    """Test POST /api/workers/heartbeat endpoint."""

    def setUp(self) -> None:
        super().setUp()
        self.client: TestClient = create_router_client(router, admin_router)

        self.token = generate_worker_token()
        self.token_hash = hash_token(self.token)
        self.worker = Worker(
            worker_id="worker-123",
            name="Test Worker",
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.IDLE,
            token_hash=self.token_hash,
            user_id=1,
        )

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def test_heartbeat_success(self) -> None:
        """Test successful heartbeat update."""
        with patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo:
            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=self.worker)
            mock_repo_instance.update_worker = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            response = self.client.post(
                "/api/workers/heartbeat",
                json={
                    "worker_id": "worker-123",
                    "status": "idle",
                    "gpu_utilization": 15.5,
                    "vram_used_gb": 8.2,
                },
                headers={"X-Worker-Token": self.token},
            )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertTrue(data["success"])

            # Verify update_worker was called with correct data
            mock_repo_instance.update_worker.assert_called_once()
            call_args = mock_repo_instance.update_worker.call_args
            self.assertEqual(call_args[0][0], "worker-123")
            updates = call_args[0][1]
            self.assertEqual(updates["status"], "idle")

    def test_heartbeat_invalid_token(self) -> None:
        """Test heartbeat with invalid token returns 401."""
        with patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo:
            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=None)
            mock_repo.return_value = mock_repo_instance

            response = self.client.post(
                "/api/workers/heartbeat",
                json={"worker_id": "worker-123", "status": "idle"},
                headers={"X-Worker-Token": "invalid-token"},
            )

            self.assertEqual(response.status_code, 401)

    def test_heartbeat_worker_id_mismatch(self) -> None:
        """Test heartbeat with mismatched worker_id returns 400."""
        with patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo:
            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            response = self.client.post(
                "/api/workers/heartbeat",
                json={"worker_id": "worker-999", "status": "idle"},
                headers={"X-Worker-Token": self.token},
            )

            self.assertEqual(response.status_code, 400)
            self.assertIn("Worker ID mismatch", response.json()["detail"])

    def test_heartbeat_with_current_job(self) -> None:
        """Test heartbeat updates current_job_id."""
        with patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo:
            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=self.worker)
            mock_repo_instance.update_worker = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            response = self.client.post(
                "/api/workers/heartbeat",
                json={
                    "worker_id": "worker-123",
                    "status": "busy",
                    "current_job_id": "job-456",
                },
                headers={"X-Worker-Token": self.token},
            )

            self.assertEqual(response.status_code, 200)

            # Verify current_job_id was included in update
            call_args = mock_repo_instance.update_worker.call_args
            updates = call_args[0][1]
            self.assertEqual(updates["current_job_id"], "job-456")

    @patch.dict(BaseSQLiteStore._instances, clear=True)
    @patch("simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository._job_repository", None)
    @patch("simpletuner.simpletuner_sdk.server.services.worker_repository._worker_repository", None)
    def test_heartbeat_only_repairs_active_jobs_assigned_to_its_worker(self) -> None:
        jobs = get_job_repository()
        worker = self.worker
        worker.current_job_id = "job-456"
        run_async(get_worker_repository().create_worker(worker))
        orphan_error = "Job orphaned (no PID tracked)"
        run_async(
            jobs.add(
                UnifiedJob(
                    job_id=worker.current_job_id,
                    job_type=JobType.LOCAL,
                    provider="worker",
                    status="running",
                    created_at=datetime.now(timezone.utc).isoformat(),
                    config_name="remote-training",
                    metadata={"worker_id": "worker-999"},
                    error_message=orphan_error,
                )
            )
        )
        heartbeat = {"worker_id": worker.worker_id, "status": "busy", "current_job_id": worker.current_job_id}
        headers = {"X-Worker-Token": self.token}

        response = self.client.post(
            "/api/workers/heartbeat", json={**heartbeat, "log_tail": "foreign output"}, headers=headers
        )
        self.assertEqual(response.status_code, 403)
        self.assertIsNone(run_async(jobs.get_worker_log_tail(worker.current_job_id)))

        for status, error in (("running", orphan_error), ("failed", orphan_error), ("running", "CUDA out of memory")):
            with self.subTest(status=status, error=error):
                assigned_worker = "worker-999" if (status, error) == ("running", orphan_error) else worker.worker_id
                run_async(
                    jobs.update(
                        worker.current_job_id,
                        {"status": status, "error_message": error, "metadata": {"worker_id": assigned_worker}},
                    )
                )
                response = self.client.post("/api/workers/heartbeat", json=heartbeat, headers=headers)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(run_async(jobs.get(worker.current_job_id)).error_message, error)


class MultinodePeerTestCase(APITestCase, unittest.TestCase):
    @patch.dict(BaseSQLiteStore._instances, clear=True)
    def test_monitor_peer_through_registration_reconnect_and_job_completion(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.auth import get_optional_user
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
        from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        workers = WorkerRepository(directory / "workers.db")
        jobs = JobRepository(directory / "jobs.db")
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
                return_value=workers,
            )
        )
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=jobs,
            )
        )
        client = self.enterContext(create_router_client(router, admin_router))
        client.app.dependency_overrides[get_optional_user] = lambda: Mock(id=1, username="admin")
        job = UnifiedJob(
            "run",
            JobType.LOCAL,
            "worker",
            "running",
            "train",
            datetime.now(timezone.utc).isoformat(),
            metadata={"worker_id": "leader"},
        )
        run_async(jobs.add(job))
        for invalid, code in [
            ({"worker_type": "peer"}, 422),
            ({"worker_type": "persistent", "job_id": "run"}, 422),
            ({"worker_type": "peer", "job_id": "missing"}, 404),
        ]:
            self.assertEqual(client.post("/api/admin/workers", json={"name": "node-2", **invalid}).status_code, code)
        with patch("simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log", new_callable=AsyncMock):
            response = client.post("/api/admin/workers", json={"name": "node-2", "worker_type": "peer", "job_id": "run"})
        self.assertEqual(response.status_code, 200, response.text)
        credentials = response.json()
        headers = {"X-Worker-Token": credentials["token"]}
        worker_id = credentials["worker_id"]
        registration = {"name": "peer-host", "persistent": True, "gpu_info": {"count": 8}}
        beat = {"worker_id": worker_id, "status": "idle", "system_metrics": {"gpu_0_utilization_percent": 90}}
        for _ in range(2):
            reply = client.post("/api/workers/register", headers=headers, json=registration)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertIsNone(reply.json()["resume_job"])
            response = client.post("/api/workers/heartbeat", headers=headers, json=beat)
            self.assertEqual(response.status_code, 200, response.text)
            peer = run_async(workers.get_worker(worker_id))
            self.assertEqual(
                (peer.worker_type, peer.status, peer.current_job_id), (WorkerType.PEER, WorkerStatus.BUSY, "run")
            )
            self.assertEqual(peer.system_sample["metrics"], beat["system_metrics"])
            self.assertIsNone(run_async(workers.get_idle_worker_for_job()))

        for extra, code in [
            ({"current_job_id": "other"}, 409),
            ({"log_tail": "text"}, 403),
            ({"job_progress": {"step": 3}}, 403),
        ]:
            self.assertEqual(
                client.post("/api/workers/heartbeat", headers=headers, json={**beat, **extra}).status_code, code
            )
        self.assertEqual(
            client.post("/api/workers/job/run/status", headers=headers, json={"status": "completed"}).status_code, 403
        )
        self.assertEqual(run_async(jobs.get("run")).metadata["worker_id"], "leader")
        run_async(jobs.update("run", {"status": "completed"}))
        self.assertEqual(client.post("/api/workers/heartbeat", headers=headers, json=beat).status_code, 410)
        self.assertEqual(client.post("/api/workers/register", headers=headers, json=registration).status_code, 410)
        self.assertIsNone(run_async(workers.get_worker(worker_id)).current_job_id)


class WorkerJobStatusTestCase(APITestCase, unittest.TestCase):
    """Test POST /api/workers/job/{job_id}/status endpoint."""

    def setUp(self) -> None:
        super().setUp()
        self.client: TestClient = create_router_client(router, admin_router)

        self.token = generate_worker_token()
        self.token_hash = hash_token(self.token)
        self.worker = Worker(
            worker_id="worker-123",
            name="Test Worker",
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.BUSY,
            token_hash=self.token_hash,
            user_id=1,
            current_job_id="job-456",
        )

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def test_stage_cannot_impersonate_a_terminal_job_update(self):
        for key in ("training_complete", "training_abort"):
            response = self.client.post(
                "/api/workers/job/job-456/status",
                headers={"X-Worker-Token": self.token},
                json={"stage": {"key": key, "status": "completed", "timestamp": datetime.now(timezone.utc).isoformat()}},
            )
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.json()["detail"][0]["loc"], ["body", "stage", "key"])

    def test_cuda_rank_reports_worker_visible_device_and_checkpoint_name(self):
        import os
        from types import SimpleNamespace

        import torch

        from simpletuner.helpers.training.run_observation import RankObservation

        acc = SimpleNamespace(process_index=3, local_process_index=1, num_processes=4, device=torch.device("cuda:1"))
        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,5"}),
            patch.object(torch.cuda, "get_device_name", return_value="H200") as device_name,
        ):
            observation = RankObservation.observe(acc, "loaded", "artifacts/checkpoint-10", 10)
        device_name.assert_called_once_with(1)
        self.assertEqual(
            (observation.visible_device, observation.gpu_model, observation.checkpoint), ("5", "H200", "checkpoint-10")
        )

    def test_secondary_worker_can_record_its_rank_without_updating_job_status(self):
        job = UnifiedJob(
            "job-456",
            JobType.LOCAL,
            "worker",
            "running",
            "example",
            "2026-01-01",
            metadata={"worker_id": "leader", "worker_ids": ["leader", self.worker.worker_id]},
        )
        jobs = Mock(get=AsyncMock(return_value=job))
        route = "/api/workers/job/job-456/status"
        headers = {"X-Worker-Token": self.token}
        observation = {"rank": 1, "world_size": 2, "local_rank": 0, "device": "cuda:0", "resume": "fresh"}
        with (
            patch("simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token", return_value=self.worker),
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=jobs,
            ),
        ):
            result = self.client.post(route, json={"rank_observation": observation}, headers=headers)
            self.assertEqual(result.status_code, 200, result.text)
            job_id, worker_id, report = jobs.record_rank_observation.call_args.args
            self.assertEqual((job_id, worker_id, report["rank"]), ("job-456", self.worker.worker_id, 1))
            invalid = {**observation, "resume": "loaded"}
            self.assertEqual(self.client.post(route, json={"rank_observation": invalid}, headers=headers).status_code, 422)
            job.metadata["worker_ids"].remove(self.worker.worker_id)
            self.assertEqual(
                self.client.post(route, json={"rank_observation": observation}, headers=headers).status_code, 403
            )
        jobs.record_rank_observation.assert_called_once()
        jobs.update.assert_not_called()

    def test_only_group_lead_publishes_idempotent_validation_events(self):
        from simpletuner.simpletuner_sdk.server.services.callback_service import CallbackService
        from simpletuner.simpletuner_sdk.server.services.event_store import EventStore

        callback_service = CallbackService(EventStore())
        job = UnifiedJob(
            job_id="job-456",
            job_type=JobType.LOCAL,
            provider="worker",
            status="training",
            created_at=datetime.now(timezone.utc).isoformat(),
            config_name="distributed",
            metadata={"worker_id": "leader", "worker_ids": ["leader", self.worker.worker_id]},
        )
        jobs = AsyncMock()
        jobs.get.return_value = job
        route = "/api/workers/job/job-456/validation"
        payload = {
            "message": "Validation: sample",
            "step": 425,
            "timestamp": "2026-01-01T00:00:00Z",
            "delivery_id": "ccf3f45c-f488-4f89-96ed-05e54401956f",
            "images": ["iVBORw0KGgo="],
        }
        headers = {"X-Worker-Token": self.token}
        with (
            patch("simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token", return_value=self.worker),
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=jobs,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.routes.workers.get_default_callback_service",
                return_value=callback_service,
            ),
        ):
            response = self.client.post(route, json=payload, headers=headers)
            self.assertEqual(response.status_code, 403)
            self.assertEqual(callback_service.stream_since(-1), [])

            job.metadata["worker_ids"].reverse()
            job.metadata["worker_id"] = self.worker.worker_id
            response = self.client.post(route, json=payload, headers=headers)
            response.raise_for_status()
            (event,) = callback_service.stream_since(-1)
            self.assertEqual(event.type.value, "training.validation")
            self.assertEqual(event.job_id, job.job_id)
            self.assertEqual(event.images, tuple(payload["images"]))
            self.assertEqual(event.data["worker"], self.worker.name)
            self.assertEqual(event.data["global_step"], 425)

            job.status = "completed"
            job.completed_at = datetime.now(timezone.utc).isoformat()
            response = self.client.post(route, json=payload, headers=headers)
            response.raise_for_status()
            self.assertEqual(len(callback_service.stream_since(-1)), 1)
            late = {
                "timestamp": payload["timestamp"],
                "delivery_id": "c28bd33d-c280-4012-9734-4fd0b7ac2808",
                "videos": [{"src": "data:video/mp4;base64,dmlkZW8=", "mime_type": "video/mp4"}],
                "audios": [{"src": "data:audio/wav;base64,YXVkaW8=", "mime_type": "audio/wav"}],
            }
            response = self.client.post(route, json=late, headers=headers)
            response.raise_for_status()
            (late_event,) = callback_service.stream_since(event.index)
            self.assertEqual(late_event.message, "Validation complete")
            self.assertNotIn("global_step", late_event.data)
            self.assertEqual(late_event.videos, tuple(late["videos"]))
            self.assertEqual(late_event.audios, tuple(late["audios"]))
            self.assertEqual(callback_service.training_runs_since(-1)[1], [])

            job.metadata["group_check"] = True
            self.assertEqual(self.client.post(route, json=late, headers=headers).status_code, 409)
            job.metadata.pop("group_check")
            job.completed_at = (datetime.now(timezone.utc) - timedelta(minutes=3)).isoformat()
            self.assertEqual(self.client.post(route, json=late, headers=headers).status_code, 409)

    @patch.dict(BaseSQLiteStore._instances, clear=True)
    def test_dataset_request_is_scoped_to_the_visible_job_and_its_lead(self):
        from dataclasses import replace

        import httpx

        from simpletuner.simpletuner_sdk.server.routes.workers import dataset_config_workers
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
        from simpletuner.simpletuner_sdk.server.services.worker_dataset_service import get_worker_dataset_config

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        jobs = JobRepository(directory / "jobs.db")
        self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token", return_value=self.worker)
        )
        for module in ("cloud.storage.job_repository", "worker_dataset_service"):
            self.enterContext(
                patch(f"simpletuner.simpletuner_sdk.server.services.{module}.get_job_repository", return_value=jobs)
            )
        now = datetime.now(timezone.utc).isoformat()
        job = UnifiedJob(
            job_id="job-456",
            job_type=JobType.LOCAL,
            provider="worker",
            status="training",
            config_name="remote",
            created_at=now,
            started_at=now,
            user_id=1,
            metadata={
                "worker_id": "lead",
                "worker_ids": ["lead", self.worker.worker_id],
                "worker_names": ["Lead", "Peer"],
            },
        )
        owner = Mock(id=1)
        other_user = Mock(id=2)
        owner.has_permission.return_value = other_user.has_permission.return_value = False

        async def scenario():
            await jobs.add(job)
            self.assertIsNone(await get_worker_dataset_config("remote", other_user))
            self.assertIsNone(await get_worker_dataset_config("local", owner))
            self.assertIn("disconnected", (await get_worker_dataset_config("remote", owner))["error"])

            transport = httpx.ASGITransport(app=self.client.app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test", headers={"X-Worker-Token": self.token}
            ) as client:
                sent = asyncio.Queue()

                async def push(worker_id, event):
                    await sent.put((worker_id, event))
                    return True

                self.addCleanup(dataset_config_workers.discard, "lead")
                dataset_config_workers.add("lead")
                with patch("simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker", side_effect=push) as send:
                    readers = [asyncio.create_task(get_worker_dataset_config("remote", owner)) for _ in range(2)]
                    worker_id, event = await asyncio.wait_for(sent.get(), 1)
                    self.assertEqual(worker_id, "lead")
                    self.assertEqual(event["job_id"], job.job_id)
                    route = f"/api/workers/job/{job.job_id}/datasets"
                    payload = {
                        "request_id": event["request_id"],
                        "dataloader": [{"id": "worker-images", "aws_secret_access_key": "excluded"}],
                    }
                    self.assertEqual((await client.post(route, json=payload)).status_code, 403)
                    with patch(
                        "simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token",
                        return_value=Mock(worker_id="lead"),
                    ):
                        unsolicited = {**payload, "request_id": "00000000-0000-0000-0000-000000000000"}
                        self.assertEqual((await client.post(route, json=unsolicited)).status_code, 404)
                        (await client.post(route, json=payload)).raise_for_status()
                        for result in await asyncio.gather(*readers):
                            self.assertEqual(result["datasets"], [{"id": "worker-images"}])
                        self.assertEqual((await client.post(route, json=payload)).status_code, 404)
                    send.assert_awaited_once()

                with (
                    patch("simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker", return_value=True),
                    patch("simpletuner.simpletuner_sdk.server.services.worker_dataset_service._REQUEST_TIMEOUT", 0.01),
                ):
                    self.assertIn("did not respond", (await get_worker_dataset_config("remote", owner))["error"])

            dataset_config_workers.discard("lead")
            await jobs.update(job.job_id, {"metadata": {"dataloader": [{"id": "bundled-images", "hf_token": "excluded"}]}})
            offline = await get_worker_dataset_config("remote", owner)
            self.assertEqual(offline["datasets"], [{"id": "worker-images"}])
            self.assertEqual(offline["source"], "snapshot")

            await jobs.update(job.job_id, {"status": "completed"})
            newer_job = replace(job, job_id="newer-job", started_at="2099-01-01T00:00:00+00:00")
            await jobs.add(newer_job)
            self.assertEqual((await get_worker_dataset_config("remote", owner))["job_id"], newer_job.job_id)
            postmortem = await get_worker_dataset_config("remote", owner, job.job_id)
            self.assertEqual(postmortem["status"], "completed")
            self.assertEqual(postmortem["source"], "snapshot")
            self.assertEqual(postmortem["datasets"], [{"id": "worker-images"}])
            self.assertIsNone(await get_worker_dataset_config("remote", other_user, job.job_id))
            self.assertIsNone(await get_worker_dataset_config("wrong-env", owner, job.job_id))

            await jobs.delete(newer_job.job_id)
            self.assertIsNone(await get_worker_dataset_config("remote", owner, active_only=True))
            self.assertEqual((await get_worker_dataset_config("remote", owner))["job_id"], job.job_id)
            await jobs.update(job.job_id, {"started_at": "2099-01-01T00:00:00+00:00"})
            legacy = await get_worker_dataset_config("remote", owner)
            self.assertEqual(legacy["datasets"], [{"id": "bundled-images"}])
            self.assertEqual(legacy["source"], "launch")

        run_async(scenario())

    @patch.dict(BaseSQLiteStore._instances, clear=True)
    def test_environment_checkpoints_follow_visible_training_and_accept_only_the_lead(self):
        from dataclasses import replace

        import httpx

        from simpletuner.simpletuner_sdk.server.routes.checkpoints import router as checkpoints_router
        from simpletuner.simpletuner_sdk.server.routes.workers import checkpoint_browsing_workers
        from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import get_current_user
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        jobs = JobRepository(directory / "jobs.db")
        self.client.app.include_router(checkpoints_router)
        user = Mock(id=1)
        user.has_permission.return_value = False
        self.client.app.dependency_overrides[get_current_user] = lambda: user
        self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token", return_value=self.worker)
        )
        for module in ("cloud.storage.job_repository", "worker_checkpoint_service", "agents.validation_review"):
            self.enterContext(
                patch(f"simpletuner.simpletuner_sdk.server.services.{module}.get_job_repository", return_value=jobs)
            )
        local_list = self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.routes.checkpoints.CHECKPOINTS_SERVICE.list_checkpoints",
                return_value={"checkpoints": []},
            )
        )
        now = datetime.now(timezone.utc).isoformat()
        job = UnifiedJob(
            job_id="job-456",
            job_type=JobType.LOCAL,
            provider="worker",
            status="completed",
            config_name="remote",
            created_at=now,
            started_at=now,
            user_id=1,
            metadata={"worker_id": "lead", "worker_ids": ["lead", self.worker.worker_id]},
        )

        async def scenario():
            await jobs.add(job)
            transport = httpx.ASGITransport(app=self.client.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                path = "/api/checkpoints?environment=remote"
                exact = f"{path}&job_id={job.job_id}"
                resume_path = "/api/checkpoints/for-resume?environment=remote"
                user.id = 2
                self.assertEqual((await client.get(exact)).status_code, 404)
                self.assertEqual((await client.get(path)).json(), {"checkpoints": []})
                local_list.assert_called_once_with("remote", "step-desc")

                user.id = 1
                local = replace(job, job_id="local-run", provider="local", status="running", metadata={})
                await jobs.add(local)
                self.assertEqual((await client.get(path)).json(), {"checkpoints": []})
                self.assertEqual((await client.get(exact)).status_code, 409)
                self.assertEqual(
                    (await client.get(f"/api/checkpoints?environment=wrong&job_id={job.job_id}")).status_code, 404
                )
                output_dir = directory / "recorded-output"
                for name, size in (("checkpoint-3", 10), ("checkpoint-8", 2), ("checkpoint-9-tmp", 20)):
                    checkpoint = output_dir / name
                    checkpoint.mkdir(parents=True)
                    (checkpoint / "adapter.safetensors").write_bytes(b"x" * size)
                await jobs.update(local.job_id, {"metadata": {"runtime_config": {"--output_dir": str(output_dir)}}})
                local_exact = f"{path}&job_id={local.job_id}&sort_by=size-desc"
                inventory = (await client.get(local_exact)).json()
                self.assertEqual(inventory["source"], "local")
                self.assertEqual(inventory["scope"], "output-directory")
                self.assertEqual(inventory["job_id"], local.job_id)
                self.assertEqual(
                    [checkpoint["name"] for checkpoint in inventory["checkpoints"]], ["checkpoint-3", "checkpoint-8"]
                )
                self.assertEqual([checkpoint["size_bytes"] for checkpoint in inventory["checkpoints"]], [10, 2])
                assets = output_dir / "checkpoint-3" / "assets"
                assets.mkdir()
                (assets / "sample.png").write_bytes(b"0123456789")
                gallery = "/api/checkpoints/checkpoint-3/assets?environment=remote"
                local_page = (await client.get(f"{gallery}&job_id={local.job_id}")).json()
                [image] = local_page["assets"]
                self.assertEqual(image["mime"], "image/png")
                partial = await client.get(image["url"], headers={"Range": "bytes=2-5"})
                self.assertEqual(partial.status_code, 206)
                self.assertEqual(partial.content, b"2345")
                self.assertEqual(partial.headers["Content-Range"], "bytes 2-5/10")
                user.id = 2
                self.assertEqual((await client.get(image["url"])).status_code, 404)
                user.id = 1
                (output_dir / "checkpoint-500").touch()
                (output_dir / "checkpoint-600").symlink_to(output_dir / "checkpoint-8", target_is_directory=True)
                with patch("os.walk", side_effect=AssertionError("The names listing must not scan checkpoint files")):
                    names = await client.get(f"{path}&job_id={local.job_id}&names_only=true")
                self.assertEqual(
                    names.json()["checkpoints"],
                    [{"name": "checkpoint-8", "step": 8}, {"name": "checkpoint-3", "step": 3}],
                )
                self.assertEqual(local_list.call_count, 2)
                user.id = 2
                self.assertEqual((await client.get(local_exact)).status_code, 404)
                user.id = 1
                await jobs.add(replace(local, job_id="legacy", output_url=str(output_dir)))
                self.assertEqual((await client.get(f"{path}&job_id=legacy")).json()["count"], 2)
                await jobs.add(replace(local, job_id="cloud-run", job_type=JobType.CLOUD, provider="replicate"))
                unavailable = await client.get(f"{path}&job_id=cloud-run")
                self.assertEqual(unavailable.status_code, 409)
                self.assertIn("unavailable", unavailable.json()["detail"])
                await jobs.delete(local.job_id)
                await jobs.delete("legacy")
                self.assertIn("disconnected", (await client.get(path)).json()["detail"])
                self.assertEqual((await client.get(resume_path)).status_code, 409)

                self.enterContext(patch.dict(worker_streams, {"lead": asyncio.Queue()}))
                self.assertIn("Update", (await client.get(path)).json()["detail"])
                self.addCleanup(checkpoint_browsing_workers.discard, "lead")
                checkpoint_browsing_workers.add("lead")
                remote_gallery = f"/api/checkpoints/checkpoint-9/assets?environment=remote&job_id={job.job_id}"
                legacy_gallery = await client.get(remote_gallery)
                self.assertEqual(legacy_gallery.status_code, 409)
                self.assertIn("Update", legacy_gallery.json()["detail"])

                request = asyncio.create_task(client.get(exact))
                event = await asyncio.wait_for(worker_streams["lead"].get(), 2)
                self.assertEqual(event["type"], "job_checkpoints")
                self.assertEqual(event["job_id"], job.job_id)
                self.assertTrue(event["distributed"])
                route = f"/api/workers/job/{job.job_id}/checkpoints"
                checkpoints = [
                    {
                        "name": "checkpoint-9",
                        "step": 9,
                        "path": "/worker/output/checkpoint-9",
                        "modified_at": 1.0,
                        "size_bytes": 4,
                        "files": ["model.safetensors"],
                        "file_count": 1,
                    }
                ]
                payload = {"request_id": event["request_id"], "checkpoints": [{**checkpoints[0], "size": 4}]}
                headers = {"X-Worker-Token": self.token}
                self.assertEqual((await client.post(route, json=payload, headers=headers)).status_code, 403)
                with patch(
                    "simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token",
                    return_value=Mock(worker_id="lead"),
                ):
                    (await client.post(route, json=payload, headers=headers)).raise_for_status()
                    listed = (await request).json()
                    self.assertEqual(listed["source"], "worker")
                    self.assertEqual(listed["job_id"], job.job_id)
                    self.assertEqual(listed["checkpoints"], checkpoints)
                    self.assertEqual((await client.post(route, json=payload, headers=headers)).status_code, 404)

                    worker_streams["lead"].checkpoint_gallery = True
                    gallery_route = f"/api/workers/job/{job.job_id}/checkpoint-gallery"
                    request = asyncio.create_task(client.get(f"{remote_gallery}&offset=4"))
                    event = await asyncio.wait_for(worker_streams["lead"].get(), 2)
                    self.assertEqual(event["type"], "job_checkpoint_gallery")
                    self.assertEqual(event["offset"], 4)
                    self.assertEqual(event["checkpoint_name"], "checkpoint-9")
                    result = {
                        "request_id": event["request_id"],
                        "page": {
                            "assets": [{"name": "image-5.png", "mime": "image/png", "size": 5}],
                            "next_offset": None,
                        },
                    }
                    (await client.post(gallery_route, json=result, headers=headers)).raise_for_status()
                    [asset] = (await request).json()["assets"]
                    request = asyncio.create_task(client.get(asset["url"]))
                    event = await asyncio.wait_for(worker_streams["lead"].get(), 2)
                    self.assertEqual(event["name"], "image-5.png")
                    self.assertEqual(event["offset"], 0)
                    wrong = {"request_id": event["request_id"], "page": None}
                    self.assertEqual((await client.post(gallery_route, json=wrong, headers=headers)).status_code, 404)
                    result = {
                        "request_id": event["request_id"],
                        "chunk": {"data": "aW1hZ2U=", "mime": "image/png", "size": 5},
                    }
                    (await client.post(gallery_route, json=result, headers=headers)).raise_for_status()
                    self.assertEqual((await request).content, b"image")
                    import base64
                    from io import BytesIO

                    from PIL import Image

                    from simpletuner.simpletuner_sdk.server.services.agents.validation_review import (
                        validation_page,
                        write_review_sheet,
                    )

                    action = {
                        "type": "review_validation_images",
                        "job_id": job.job_id,
                        "checkpoint": "checkpoint-9",
                        "offset": 4,
                    }
                    review = asyncio.create_task(validation_page(action, None, user))
                    event = await asyncio.wait_for(worker_streams["lead"].get(), 2)
                    self.assertTrue(event["images_only"])
                    self.assertEqual((event["checkpoint_name"], event["offset"]), ("checkpoint-9", 4))
                    thumb = BytesIO()
                    Image.new("RGB", (16, 16), "teal").save(thumb, format="JPEG")
                    samples = [
                        {
                            "name": "image-5.png",
                            "size": 123,
                            "mime": "image/jpeg",
                            "data": "data:image/jpeg;base64," + base64.b64encode(thumb.getvalue()).decode(),
                        },
                        {"name": "image-6.jxl", "size": 123, "mime": "image/jxl"},
                    ]
                    (
                        await client.post(
                            gallery_route,
                            json={"request_id": event["request_id"], "page": {"assets": samples, "next_offset": None}},
                            headers=headers,
                        )
                    ).raise_for_status()
                    target = directory / "sheet.jpg"
                    report = write_review_sheet(await review, target)
                    self.assertIn("1. image-5.png", report)
                    self.assertIn("Preview unavailable for: image-6.jxl", report)
                    self.assertTrue(target.is_file())
                    await jobs.update(job.job_id, {"started_at": "2026-01-01T00:00:00+00:00"})
                    self.assertEqual((await client.get(asset["url"])).status_code, 409)
                    await jobs.update(job.job_id, {"started_at": now})

                    request = asyncio.create_task(client.get(f"{exact}&names_only=true"))
                    event = await asyncio.wait_for(worker_streams["lead"].get(), 2)
                    self.assertTrue(event["names_only"])
                    names = [{"name": "checkpoint-9", "step": 9}]
                    response = {"request_id": event["request_id"], "checkpoints": names}
                    (await client.post(route, json=response, headers=headers)).raise_for_status()
                    self.assertEqual((await request).json()["checkpoints"], names)

                    request = asyncio.create_task(client.get(resume_path))
                    event = await asyncio.wait_for(worker_streams["lead"].get(), 2)
                    self.assertTrue(event["names_only"])
                    older_agent_entries = [
                        payload["checkpoints"][0],
                        {**payload["checkpoints"][0], "name": "checkpoint-10", "step": 10},
                    ]
                    response = {"request_id": event["request_id"], "checkpoints": older_agent_entries}
                    (await client.post(route, json=response, headers=headers)).raise_for_status()
                    self.assertEqual(
                        (await request).json()["checkpoints"],
                        [
                            {"name": "checkpoint-10", "step": 10, "label": "checkpoint-10 (step 10)"},
                            {"name": "checkpoint-9", "step": 9, "label": "checkpoint-9 (step 9)"},
                        ],
                    )

                with patch("simpletuner.simpletuner_sdk.server.services.worker_checkpoint_service._REQUEST_TIMEOUT", 0.01):
                    self.assertEqual((await client.get(path)).status_code, 504)

        run_async(scenario())

    @patch.dict(BaseSQLiteStore._instances, clear=True)
    def test_group_member_failure_cancels_leader_and_late_completion_preserves_error(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        jobs = JobRepository(directory / "jobs.db")
        self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token", return_value=self.worker)
        )
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=jobs,
            )
        )
        job = UnifiedJob(
            job_id="job-group",
            job_type=JobType.LOCAL,
            provider="worker",
            status="running",
            created_at=datetime.now(timezone.utc).isoformat(),
            config_name="distributed",
            metadata={
                "worker_id": "leader",
                "worker_ids": ["leader", self.worker.worker_id],
                "worker_names": ["node one", self.worker.name],
            },
        )
        run_async(jobs.add(job))
        leader_queue = asyncio.Queue()
        with patch.dict(worker_streams, {"leader": leader_queue}):
            for status in ("failed", "completed"):
                response = self.client.post(
                    "/api/workers/job/job-group/status",
                    json={"status": status, "error": "lost GPU"},
                    headers={"X-Worker-Token": self.token},
                )
                response.raise_for_status()
        self.assertEqual(leader_queue.get_nowait(), {"type": "job_cancel", "job_id": "job-group"})
        self.assertTrue(leader_queue.empty())
        stored = run_async(jobs.get(job.job_id))
        self.assertEqual((stored.status, stored.error_message), ("failed", "lost GPU"))

    @patch.dict(BaseSQLiteStore._instances, clear=True)
    def test_single_worker_cannot_overwrite_accepted_cancellation(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        jobs = JobRepository(directory / "jobs.db")
        now = datetime.now(timezone.utc).isoformat()
        job = UnifiedJob(
            job_id="job-cancelled",
            config_name="training",
            job_type=JobType.LOCAL,
            provider="worker",
            status="running",
            created_at=now,
            metadata={"worker_id": self.worker.worker_id},
        )
        run_async(jobs.add(job))
        run_async(jobs.update(job.job_id, {"status": "cancelled", "completed_at": now}))
        with (
            patch("simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token", return_value=self.worker),
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=jobs,
            ),
        ):
            for status in ("failed", "training", "completed"):
                with self.subTest(status=status):
                    response = self.client.post(
                        f"/api/workers/job/{job.job_id}/status",
                        json={"status": status},
                        headers={"X-Worker-Token": self.token},
                    )
                    self.assertEqual(response.status_code, 409)
                    stored = run_async(jobs.get(job.job_id))
                    self.assertEqual((stored.status, stored.completed_at), ("cancelled", now))

    def test_update_job_status_success(self) -> None:
        """Test successful job status update."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository"
            ) as mock_job_repo,
            patch("simpletuner.simpletuner_sdk.server.services.sse_manager.get_sse_manager") as mock_sse,
        ):

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            mock_job = Mock()
            mock_job.job_id = "job-456"
            mock_job.status = "running"
            mock_job.metadata = {"worker_id": "worker-123"}

            mock_job_repo_instance = AsyncMock()
            mock_job_repo_instance.get = AsyncMock(return_value=mock_job)
            mock_job_repo_instance.update = AsyncMock()
            mock_job_repo.return_value = mock_job_repo_instance

            mock_sse_instance = AsyncMock()
            mock_sse_instance.broadcast = AsyncMock()
            mock_sse.return_value = mock_sse_instance

            response = self.client.post(
                "/api/workers/job/job-456/status",
                json={
                    "status": "completed",
                    "progress": {"step": 1000},
                },
                headers={"X-Worker-Token": self.token},
            )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertTrue(data["success"])

            # Verify job was updated
            mock_job_repo_instance.update.assert_called_once()

    def test_update_job_status_job_not_found(self) -> None:
        """Test job status update for non-existent job returns 404."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository"
            ) as mock_job_repo,
        ):

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            mock_job_repo_instance = AsyncMock()
            mock_job_repo_instance.get = AsyncMock(return_value=None)
            mock_job_repo.return_value = mock_job_repo_instance

            response = self.client.post(
                "/api/workers/job/job-999/status",
                json={"status": "completed"},
                headers={"X-Worker-Token": self.token},
            )

            self.assertEqual(response.status_code, 404)
            self.assertIn("Job not found", response.json()["detail"])

    def test_update_job_status_wrong_worker(self) -> None:
        """Test job status update from wrong worker returns 403."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository"
            ) as mock_job_repo,
        ):

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            # Job assigned to different worker
            mock_job = Mock()
            mock_job.job_id = "job-456"
            mock_job.metadata = {"worker_id": "worker-999"}

            mock_job_repo_instance = AsyncMock()
            mock_job_repo_instance.get = AsyncMock(return_value=mock_job)
            mock_job_repo.return_value = mock_job_repo_instance

            response = self.client.post(
                "/api/workers/job/job-456/status",
                json={"status": "completed"},
                headers={"X-Worker-Token": self.token},
            )

            self.assertEqual(response.status_code, 403)
            self.assertIn("Worker not assigned", response.json()["detail"])

    def test_update_job_status_with_error(self) -> None:
        """Test job status update with error message."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository"
            ) as mock_job_repo,
            patch("simpletuner.simpletuner_sdk.server.services.sse_manager.get_sse_manager") as mock_sse,
        ):

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker_by_token_hash = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            mock_job = Mock()
            mock_job.job_id = "job-456"
            mock_job.metadata = {"worker_id": "worker-123"}

            mock_job_repo_instance = AsyncMock()
            mock_job_repo_instance.get = AsyncMock(return_value=mock_job)
            mock_job_repo_instance.update = AsyncMock()
            mock_job_repo.return_value = mock_job_repo_instance

            mock_sse_instance = AsyncMock()
            mock_sse_instance.broadcast = AsyncMock()
            mock_sse.return_value = mock_sse_instance

            response = self.client.post(
                "/api/workers/job/job-456/status",
                json={
                    "status": "failed",
                    "error": "CUDA out of memory",
                },
                headers={"X-Worker-Token": self.token},
            )

            self.assertEqual(response.status_code, 200)

            # Verify error was included in update
            call_args = mock_job_repo_instance.update.call_args
            updates = call_args[0][1]
            self.assertEqual(updates["error_message"], "CUDA out of memory")


class AdminListWorkersTestCase(APITestCase, unittest.TestCase):
    """Test GET /api/admin/workers endpoint."""

    def setUp(self) -> None:
        super().setUp()
        self.client: TestClient = create_router_client(router, admin_router)

        # Create mock user with admin.workers permission
        self.admin_user = User(
            id=1,
            email="admin@test.com",
            username="admin",
            is_active=True,
            is_admin=True,
        )

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def test_list_workers_success(self) -> None:
        """Test successful worker listing."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
        ):

            mock_user.return_value = self.admin_user

            workers = [
                Worker(
                    worker_id="worker-1",
                    name="Worker 1",
                    worker_type=WorkerType.PERSISTENT,
                    status=WorkerStatus.IDLE,
                    token_hash="hash1",
                    user_id=1,
                    created_at=datetime.now(timezone.utc),
                ),
                Worker(
                    worker_id="worker-2",
                    name="Worker 2",
                    worker_type=WorkerType.EPHEMERAL,
                    status=WorkerStatus.BUSY,
                    token_hash="hash2",
                    user_id=1,
                    created_at=datetime.now(timezone.utc),
                ),
            ]

            mock_repo_instance = AsyncMock()
            mock_repo_instance.list_workers = AsyncMock(return_value=workers)
            mock_repo.return_value = mock_repo_instance

            response = self.client.get("/api/admin/workers")

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["total"], 2)
            self.assertEqual(len(data["workers"]), 2)
            self.assertEqual(data["workers"][0]["worker_id"], "worker-1")
            self.assertEqual(data["workers"][1]["worker_id"], "worker-2")

    def test_connection_age_resets_on_reconnect_and_legacy_agent_age_is_unknown(self):
        from simpletuner.simpletuner_sdk.server.routes import workers as routes

        worker = Worker("reconnect", "GPU", WorkerType.PERSISTENT, WorkerStatus.IDLE, "hash", 1)
        repo = Mock(list_workers=AsyncMock(return_value=[worker]))
        with (
            patch.object(routes, "validate_worker_token", AsyncMock(return_value=worker)),
            patch.object(routes, "time") as clock,
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
                return_value=repo,
            ),
            patch("simpletuner.simpletuner_sdk.server.services.worker_manager.get_worker_manager", return_value=None),
            patch.dict(worker_streams),
        ):
            for started, reported, expected in [(100, 0, 5), (105, 5, 10), (110, None, None)]:
                clock.monotonic.return_value = started
                run_async(routes.worker_stream(worker.worker_id, "token", worker_uptime_seconds=reported))
                clock.monotonic.return_value += 5
                item = self.client.get("/api/admin/workers").json()["workers"][0]
                self.assertEqual(item["connection_uptime_seconds"], 5)
                self.assertEqual(item["worker_uptime_seconds"], expected)
            worker_streams.pop(worker.worker_id)
            offline = self.client.get("/api/admin/workers").json()["workers"][0]
            self.assertIsNone(offline["connection_uptime_seconds"])
            self.assertIsNone(offline["worker_uptime_seconds"])

    def test_list_workers_with_status_filter(self) -> None:
        with patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as repo:
            repo.return_value.list_workers = AsyncMock(return_value=[])
            response = self.client.get("/api/admin/workers?status_filter=draining")
            self.assertEqual(response.status_code, 200)
            repo.return_value.list_workers.assert_awaited_once_with(status=WorkerStatus.DRAINING)

    def test_worker_code_status_and_legacy_checkpoint_gallery(self):
        from simpletuner.code_version import CodeVersion
        from simpletuner.simpletuner_sdk.server.routes.workers import WorkerStream

        workers = [
            Worker("old-release", "GPU", WorkerType.PERSISTENT, WorkerStatus.IDLE, "hash", 1, package_version="4.0"),
            Worker("no-gallery", "GPU", WorkerType.PERSISTENT, WorkerStatus.IDLE, "hash", 1),
            Worker("gallery", "GPU", WorkerType.EPHEMERAL, WorkerStatus.IDLE, "hash", 1),
            Worker("peer", "GPU", WorkerType.PEER, WorkerStatus.IDLE, "hash", 1),
            Worker("offline", "GPU", WorkerType.PERSISTENT, WorkerStatus.OFFLINE, "hash", 1),
            Worker("diagnostic-sha", "GPU", WorkerType.PERSISTENT, WorkerStatus.IDLE, "hash", 1, code_revision="a" * 40),
        ]
        repo = Mock(list_workers=AsyncMock(return_value=workers))
        with (
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
                return_value=repo,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_code.get_code_version",
                return_value=CodeVersion("5.0", source=True, revision="a" * 40, source_dirty=False),
            ),
            patch.dict(
                worker_streams,
                {
                    "no-gallery": WorkerStream(None),
                    "gallery": WorkerStream(None, checkpoint_gallery=True),
                    "peer": WorkerStream(None),
                },
                clear=True,
            ),
        ):
            response = self.client.get("/api/admin/workers")
        self.assertEqual(response.status_code, 200)
        result = response.json()["workers"]
        self.assertEqual(
            [item["code_status"] for item in result],
            ["outdated", "outdated", "unknown", "unknown", "unknown", "current"],
        )
        self.assertEqual(result[0]["worker_code"], "4.0")
        self.assertEqual(result[0]["orchestrator_code"], "5.0")
        self.assertEqual(result[1]["worker_code"], "Checkpoint gallery unsupported")
        self.assertIsNone(result[2]["worker_code"])

    def test_list_workers_invalid_status_filter(self) -> None:
        """Test listing workers with invalid status returns 400."""
        with patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user:
            mock_user.return_value = self.admin_user

            response = self.client.get("/api/admin/workers?status_filter=invalid")

            self.assertEqual(response.status_code, 400)
            self.assertIn("Invalid status", response.json()["detail"])


class AdminCreateWorkerTestCase(APITestCase, unittest.TestCase):
    """Test POST /api/admin/workers endpoint."""

    def setUp(self) -> None:
        super().setUp()
        self.client: TestClient = create_router_client(router, admin_router)

        self.admin_user = User(
            id=1,
            email="admin@test.com",
            username="admin",
            is_active=True,
            is_admin=True,
        )

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def test_create_worker_with_lowercase_persistent_type(self) -> None:
        """Test creating worker with lowercase 'persistent' worker_type.

        This test verifies the API accepts lowercase enum values as sent by
        the frontend (e.g., 'persistent' not 'PERSISTENT').
        """
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
            patch("simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log") as mock_audit,
        ):

            mock_user.return_value = self.admin_user

            mock_repo_instance = AsyncMock()
            mock_repo_instance.create_worker = AsyncMock()
            mock_repo.return_value = mock_repo_instance

            mock_audit.return_value = AsyncMock()

            response = self.client.post(
                "/api/admin/workers",
                json={
                    "name": "test-worker",
                    "worker_type": "persistent",  # lowercase as frontend sends
                    "labels": {"gpu": "nvidia"},
                },
            )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn("token", data)
            self.assertIn("worker_id", data)

    def test_create_worker_with_lowercase_ephemeral_type(self) -> None:
        """Test creating worker with lowercase 'ephemeral' worker_type."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
            patch("simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log") as mock_audit,
        ):

            mock_user.return_value = self.admin_user

            mock_repo_instance = AsyncMock()
            mock_repo_instance.create_worker = AsyncMock()
            mock_repo.return_value = mock_repo_instance

            mock_audit.return_value = AsyncMock()

            response = self.client.post(
                "/api/admin/workers",
                json={
                    "name": "ephemeral-worker",
                    "worker_type": "ephemeral",  # lowercase as frontend sends
                },
            )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn("token", data)

    def test_create_worker_invalid_type(self) -> None:
        """Test creating worker with invalid worker_type returns 422."""
        with patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user:
            mock_user.return_value = self.admin_user

            response = self.client.post(
                "/api/admin/workers",
                json={
                    "name": "test-worker",
                    "worker_type": "invalid_type",
                },
            )

            self.assertEqual(response.status_code, 422)

    def test_create_worker_missing_name(self) -> None:
        """Test creating worker without name returns 422."""
        with patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user:
            mock_user.return_value = self.admin_user

            response = self.client.post(
                "/api/admin/workers",
                json={
                    "worker_type": "persistent",
                },
            )

            self.assertEqual(response.status_code, 422)


class ConfigureWorkerTestCase(APITestCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        from simpletuner.simpletuner_sdk.server.services.cloud.auth import get_optional_user
        from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository

        self.enterContext(patch.dict(BaseSQLiteStore._instances, clear=True))
        self.repo = WorkerRepository(self.tmp_path / "workers.db")
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
                return_value=self.repo,
            )
        )
        self.client = self.enterContext(create_router_client(router, admin_router))
        self.user = User(id=1, email="admin@example.com", username="admin", is_active=True, is_admin=True)
        self.client.app.dependency_overrides[get_optional_user] = lambda: self.user
        self.worker = Worker("node", "Node", WorkerType.PERSISTENT, WorkerStatus.IDLE, hash_token("node-token"), 1)
        run_async(self.repo.create_worker(self.worker))
        self.url = "/api/admin/workers/node"

    def test_registration_refreshes_code_indicator_without_granting_source_update_access(self):
        from simpletuner.code_version import CodeVersion

        def register(**report):
            response = self.client.post(
                "/api/workers/register",
                headers={"X-Worker-Token": "node-token"},
                json={"name": "node", "persistent": True, **report},
            )
            self.assertEqual(response.status_code, 200, response.text)
            return self.client.get("/api/admin/workers").json()["workers"][0]

        with patch(
            "simpletuner.simpletuner_sdk.server.services.worker_code.get_code_version",
            return_value=CodeVersion("5.1", source=False),
        ):
            self.assertEqual(register(package_version="5.0")["code_status"], "outdated")
            self.assertEqual(register(package_version="5.1")["code_status"], "current")
            self.assertEqual(register(package_version="5.1", code_revision="a" * 40)["code_status"], "unknown")
            worker = run_async(self.repo.get_worker(self.worker.worker_id))
            self.assertEqual(worker.code_revision, "a" * 40)
            self.assertIsNone(worker.revision)
            self.assertFalse(worker.update_enabled)
            legacy = register()
            self.assertEqual(legacy["code_status"], "unknown")
            self.assertIsNone(legacy["worker_code"])

    def test_override_persists_on_agent_registration_and_clears_to_latest_report(self):
        def register(address):
            response = self.client.post(
                "/api/workers/register",
                headers={"X-Worker-Token": "node-token"},
                json={"name": "node", "persistent": True, "gpu_info": {"distributed_address": address}},
            )
            self.assertEqual(response.status_code, 200)

        register("node-old")
        for address in ("node-1.cluster.internal", "192.0.2.1", "2001:db8::1"):
            with self.subTest(address=address):
                result = self.client.patch(self.url, json={"distributed_address_override": address})
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(run_async(self.repo.get_worker("node")).distributed_address, address)

        register("node-new")
        item = self.client.get("/api/admin/workers").json()["workers"][0]
        self.assertEqual(item["distributed_address_override"], "2001:db8::1")
        self.assertEqual(item["gpu_info"]["distributed_address"], "node-new")
        self.assertEqual(self.client.patch(self.url, json={"distributed_address_override": None}).status_code, 200)
        self.assertEqual(run_async(self.repo.get_worker("node")).distributed_address, "node-new")

    def test_gpu_assignment_round_trip_and_partial_updates(self):
        info = {"devices": [{"index": i, "name": "GPU"} for i in range(4)]}
        run_async(self.repo.update_worker("node", {"gpu_info": info}))
        for ids in ([True], ["1"], [-1], [4], [1, 1], []):
            with self.subTest(ids=ids):
                self.assertEqual(self.client.patch(self.url, json={"gpu_ids": ids}).status_code, 422)
        self.assertEqual(self.client.patch(self.url, json={"gpu_ids": [3, 1]}).status_code, 200)
        response = self.client.patch(self.url, json={"distributed_address_override": "leader"})
        self.assertEqual(response.json()["gpu_ids"], [3, 1])
        run_async(self.repo.update_worker("node", {"gpu_info": {}}))
        self.assertEqual(self.client.get("/api/admin/workers").json()["workers"][0]["gpu_ids"], [3, 1])
        response = self.client.patch(self.url, json={"gpu_ids": None})
        self.assertIsNone(response.json()["gpu_ids"])
        self.assertEqual(response.json()["distributed_address_override"], "leader")

    def test_vast_cleanup_for_existing_stopped_worker(self):
        import time

        from simpletuner.simpletuner_sdk.server.services.cloud.pool_providers import VastPoolProvider

        def listed():
            return self.client.get("/api/admin/workers").json()["workers"][0]["delete_stopped"]

        def rental():
            return run_async(self.repo.get_worker("node")).vast_rental

        body = {"delete_stopped": True}
        self.assertIsNone(listed())
        self.assertEqual(self.client.patch(self.url, json=body).status_code, 403)
        labels = {"vast_instance": "42"}
        run_async(self.repo.update_worker("node", {"provider": "vast", "labels": labels, "status": "offline"}))
        self.assertFalse(listed())
        for invalid in (1, "true", None):
            self.assertEqual(self.client.patch(self.url, json={"delete_stopped": invalid}).status_code, 422)
        client = AsyncMock()
        client.worker_instance.return_value = dict(
            id=42,
            label="node",
            cur_state="stopped",
            intended_status="stopped",
            next_state="stopped",
            actual_status="loading",
        )
        with patch.object(VastPoolProvider, "client", return_value=client):
            before = time.time()
            response = self.client.patch(self.url, json=body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(response.json()["delete_stopped"])
            self.assertTrue(listed())
            deadline = rental()["delete_at"]
            self.assertGreaterEqual(deadline, before + 900)
            self.assertLessEqual(deadline, time.time() + 900)
            self.assertEqual(self.client.patch(self.url, json={"gpu_slowdown_polls": 2}).status_code, 200)
            self.assertEqual(rental()["delete_at"], deadline)
            self.assertEqual(self.client.patch(self.url, json={"delete_stopped": False}).status_code, 200)
            self.assertEqual(rental(), {"delete_stopped": False})
            client.worker_instance.assert_awaited_once_with(42, "node")

    def test_only_owner_of_standalone_vast_worker_can_change_cleanup(self):
        labels = {"vast_instance": "42"}
        for owner, provider, tags in (
            (2, "vast", labels),
            (1, "replicate", labels),
            (1, "vast", {**labels, "worker_pool": "shared"}),
            (1, "vast", {}),
        ):
            run_async(self.repo.update_worker("node", {"provider": provider, "user_id": owner, "labels": tags}))
            response = self.client.patch(self.url, json={"delete_stopped": True, "gpu_slowdown_polls": 2})
            self.assertEqual(response.status_code, 403)
            item = self.client.get("/api/admin/workers").json()["workers"][0]
            self.assertIsNone(item["delete_stopped"])
            self.assertEqual(item["gpu_slowdown_polls"], 1)

    def test_gpu_breaker_settings_round_trip_and_partial_updates(self):
        for changes in (
            {"gpu_slowdown_polls": 0},
            {"gpu_slowdown_polls": 1.5},
            {"gpu_slowdown_polls": True},
            {"gpu_circuit_breaker_enabled": "false"},
            {"gpu_circuit_breaker_enabled": None},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(self.client.patch(self.url, json=changes).status_code, 422)
        self.assertEqual(self.client.patch(self.url, json={"gpu_slowdown_polls": 3}).status_code, 200)
        response = self.client.patch(self.url, json={"gpu_circuit_breaker_enabled": False})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["gpu_circuit_breaker_enabled"])
        self.assertEqual(response.json()["gpu_slowdown_polls"], 3)
        worker = self.client.get("/api/admin/workers").json()["workers"][0]
        self.assertFalse(worker["gpu_circuit_breaker_enabled"])
        self.assertEqual(worker["gpu_slowdown_polls"], 3)

    def test_invalid_address_permissions_and_unavailable_worker(self):
        for value in ("https://node", "node:1234", "node/path", "999.0.0.1", "a..b"):
            with self.subTest(value=value):
                self.assertEqual(self.client.patch(self.url, json={"distributed_address_override": value}).status_code, 422)
        self.assertEqual(self.client.patch(self.url, json={"status": "idle"}).status_code, 422)
        body = {"distributed_address_override": "node.example"}
        self.assertEqual(self.client.patch("/api/admin/workers/unknown", json=body).status_code, 404)
        run_async(self.repo.update_worker("node", {"worker_type": WorkerType.PEER}))
        self.assertEqual(self.client.patch(self.url, json=body).status_code, 409)
        run_async(self.repo.update_worker("node", {"worker_type": WorkerType.EPHEMERAL, "provider": "kubeflow"}))
        self.assertEqual(self.client.patch(self.url, json=body).status_code, 200)
        run_async(self.repo.update_worker("node", {"current_job_id": "bound", "bound_job_id": "bound"}))
        self.assertEqual(self.client.patch(self.url, json=body).status_code, 409)
        self.user.is_admin = False
        self.assertEqual(self.client.patch(self.url, json=body).status_code, 403)


class AdminDeleteWorkerTestCase(APITestCase, unittest.TestCase):
    """Test DELETE /api/admin/workers/{worker_id} endpoint."""

    def setUp(self) -> None:
        super().setUp()
        self.client: TestClient = create_router_client(router, admin_router)

        self.admin_user = User(
            id=1,
            email="admin@test.com",
            username="admin",
            is_active=True,
            is_admin=True,
        )

        self.worker = Worker(
            worker_id="worker-123",
            name="Test Worker",
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.IDLE,
            token_hash="hash123",
            user_id=1,
        )

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def test_reviewed_removal_rechecks_saved_environments_and_group_jobs(self) -> None:
        url = "/api/admin/workers/worker-123"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(BaseSQLiteStore._instances, clear=True):
            root = Path(tmp)
            workers = WorkerRepository(root / "workers.db")
            jobs = JobRepository(root / "jobs.db")
            configs = ConfigStore(config_dir=root / "configs")
            run_async(workers.create_worker(self.worker))
            configs.save_trainer_config("training", {"model_family": "flux"})
            configs.save_worker_defaults("training", ["lead", self.worker.worker_id])

            with (
                patch(
                    "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
                    return_value=workers,
                ),
                patch(
                    "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                    return_value=jobs,
                ),
                patch(
                    "simpletuner.simpletuner_sdk.server.services.training_service.get_config_store",
                    return_value=configs,
                ),
                patch("simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log", new_callable=AsyncMock),
            ):
                preview = self.client.get(f"{url}/removal-impact")
                self.assertEqual(preview.status_code, 200, preview.text)
                impact = preview.json()
                self.assertEqual(impact["environments"], ["training"])
                self.assertEqual(impact["active_jobs"], [])
                self.assertEqual(
                    self.client.request("DELETE", url, json={"impact": impact, "confirmation": "acknowledged"}).status_code,
                    422,
                )

                job = UnifiedJob(
                    job_id="group-job",
                    job_type=JobType.LOCAL,
                    provider="worker",
                    status="running",
                    config_name="training",
                    created_at=datetime.now(timezone.utc).isoformat(),
                    metadata={"worker_id": "lead", "worker_ids": ["lead", self.worker.worker_id]},
                )
                run_async(jobs.add(job))

                stale = self.client.request("DELETE", url, json={"impact": impact, "confirmation": "DELETE"})
                self.assertEqual(stale.status_code, 409, stale.text)
                self.assertIsNotNone(run_async(workers.get_worker(self.worker.worker_id)))

                impact = self.client.get(f"{url}/removal-impact").json()
                self.assertEqual(impact["active_jobs"], [{"job_id": "group-job", "environment": "training"}])
                self.assertEqual(
                    self.client.request("DELETE", url, json={"impact": impact, "confirmation": "delete"}).status_code,
                    422,
                )
                removal = self.client.request("DELETE", url, json={"impact": impact, "confirmation": "DELETE"})
                self.assertEqual(removal.status_code, 200, removal.text)
                self.assertIsNone(run_async(workers.get_worker(self.worker.worker_id)))
                training = next(config for config in configs.list_configs() if config["name"] == "training")
                self.assertEqual(training["default_worker_ids"], ["lead", self.worker.worker_id])

    def test_delete_worker_success(self) -> None:
        """Test successful worker deletion."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
            patch("simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log") as mock_audit,
        ):

            mock_user.return_value = self.admin_user

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker = AsyncMock(return_value=self.worker)
            mock_repo_instance.delete_worker = AsyncMock(return_value=True)
            mock_repo.return_value = mock_repo_instance

            mock_audit.return_value = AsyncMock()

            response = self.client.delete("/api/admin/workers/worker-123")

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertTrue(data["success"])
            self.assertEqual(data["worker_id"], "worker-123")

    def test_delete_worker_not_found(self) -> None:
        """Test deleting non-existent worker returns 404."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
        ):

            mock_user.return_value = self.admin_user

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker = AsyncMock(return_value=None)
            mock_repo.return_value = mock_repo_instance

            response = self.client.delete("/api/admin/workers/worker-999")

            self.assertEqual(response.status_code, 404)

    def test_delete_worker_with_active_job(self) -> None:
        """Test deleting worker with active job without force returns 400."""
        worker_with_job = Worker(
            worker_id="worker-123",
            name="Test Worker",
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.BUSY,
            token_hash="hash123",
            user_id=1,
            current_job_id="job-456",
        )

        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
        ):

            mock_user.return_value = self.admin_user

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker = AsyncMock(return_value=worker_with_job)
            mock_repo.return_value = mock_repo_instance

            response = self.client.delete("/api/admin/workers/worker-123")

            self.assertEqual(response.status_code, 400)
            self.assertIn("active job", response.json()["detail"])

    def test_delete_worker_with_active_job_force(self) -> None:
        """Test deleting worker with active job using force succeeds."""
        worker_with_job = Worker(
            worker_id="worker-123",
            name="Test Worker",
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.BUSY,
            token_hash="hash123",
            user_id=1,
            current_job_id="job-456",
        )

        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
            patch("simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log") as mock_audit,
        ):

            mock_user.return_value = self.admin_user

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker = AsyncMock(return_value=worker_with_job)
            mock_repo_instance.delete_worker = AsyncMock(return_value=True)
            mock_repo.return_value = mock_repo_instance

            mock_audit.return_value = AsyncMock()

            response = self.client.delete("/api/admin/workers/worker-123?force=true")

            self.assertEqual(response.status_code, 200)


class AdminDrainWorkerTestCase(APITestCase, unittest.TestCase):
    """Test POST /api/admin/workers/{worker_id}/drain endpoint."""

    def setUp(self) -> None:
        super().setUp()
        self.client: TestClient = create_router_client(router, admin_router)

        self.admin_user = User(
            id=1,
            email="admin@test.com",
            username="admin",
            is_active=True,
            is_admin=True,
        )

        self.worker = Worker(
            worker_id="worker-123",
            name="Test Worker",
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.IDLE,
            token_hash="hash123",
            user_id=1,
        )

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def test_drain_worker_success(self) -> None:
        """Test successful worker draining."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
            patch("simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log") as mock_audit,
        ):

            mock_user.return_value = self.admin_user

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker = AsyncMock(return_value=self.worker)
            self.worker.drain_requested = True
            mock_repo_instance.update_worker = AsyncMock(return_value=self.worker)
            mock_repo.return_value = mock_repo_instance

            mock_audit.return_value = AsyncMock()

            response = self.client.post("/api/admin/workers/worker-123/drain")

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertTrue(data["success"])
            self.assertEqual(data["status"], "draining")

    @patch.dict(BaseSQLiteStore._instances, clear=True)
    def test_draining_group_member_reconnects_and_requires_resume_after_completion(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
        from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        workers = WorkerRepository(directory / "workers.db")
        jobs = JobRepository(directory / "jobs.db")
        for symbol, replacement in (
            ("worker_repository.get_worker_repository", workers),
            ("cloud.storage.job_repository.get_job_repository", jobs),
            ("worker_manager.get_worker_manager", None),
        ):
            self.enterContext(patch(f"simpletuner.simpletuner_sdk.server.services.{symbol}", return_value=replacement))
        self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user", return_value=self.admin_user)
        )
        self.enterContext(patch("simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log"))
        ids = ["lead", "member"]
        for worker_id in ids:
            run_async(
                workers.create_worker(
                    Worker(worker_id, worker_id, WorkerType.PERSISTENT, WorkerStatus.IDLE, hash_token(worker_id), 1)
                )
            )
        job = UnifiedJob(
            job_id="group",
            job_type=JobType.LOCAL,
            provider="worker",
            status="running",
            created_at=datetime.now(timezone.utc).isoformat(),
            config_name="distributed",
            metadata={"worker_id": "lead", "worker_ids": ids, "worker_names": ids},
        )
        run_async(jobs.add(job))
        self.assertTrue(run_async(workers.reserve_group(ids, job.job_id)))

        def worker_post(worker_id, route, payload):
            response = self.client.post(f"/api/workers/{route}", json=payload, headers={"X-Worker-Token": worker_id})
            response.raise_for_status()
            return response.json()

        response = self.client.post("/api/admin/workers/member/drain")
        response.raise_for_status()
        self.assertEqual(response.json()["status"], "draining")
        worker_post("member", "heartbeat", {"worker_id": "member", "status": "busy", "current_job_id": job.job_id})
        registration = worker_post(
            "member", "register", {"name": "member", "gpu_info": {}, "persistent": True, "current_job_id": job.job_id}
        )
        self.assertEqual(registration["resume_job"]["job_id"], job.job_id)
        self.assertEqual(run_async(workers.get_worker("member")).scheduling_status, WorkerStatus.DRAINING)

        for worker_id in ids:
            worker_post(worker_id, "job/group/status", {"status": "completed"})
        self.assertEqual(run_async(jobs.get(job.job_id)).status, "completed")
        for worker_id in ids:
            worker_post(worker_id, "heartbeat", {"worker_id": worker_id, "status": "idle"})
            self.assertIsNone(run_async(workers.get_worker(worker_id)).current_job_id)
        self.assertFalse(run_async(workers.reserve_group(ids, "next")))
        self.assertIsNone(run_async(workers.get_worker("lead")).current_job_id)

        response = self.client.post("/api/admin/workers/member/resume")
        response.raise_for_status()
        self.assertEqual(response.json()["status"], "idle")
        self.assertTrue(run_async(workers.reserve_group(ids, "next")))

    def test_drain_worker_not_found(self) -> None:
        """Test draining non-existent worker returns 404."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
        ):

            mock_user.return_value = self.admin_user

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker = AsyncMock(return_value=None)
            mock_repo.return_value = mock_repo_instance

            response = self.client.post("/api/admin/workers/worker-999/drain")

            self.assertEqual(response.status_code, 404)


class AdminRotateTokenTestCase(APITestCase, unittest.TestCase):
    """Test POST /api/admin/workers/{worker_id}/token endpoint."""

    def setUp(self) -> None:
        super().setUp()
        self.client: TestClient = create_router_client(router, admin_router)

        self.admin_user = User(
            id=1,
            email="admin@test.com",
            username="admin",
            is_active=True,
            is_admin=True,
        )

        self.worker = Worker(
            worker_id="worker-123",
            name="Test Worker",
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.IDLE,
            token_hash="old-hash",
            user_id=1,
        )

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def test_rotate_token_success(self) -> None:
        """Test successful token rotation."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
            patch("simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log") as mock_audit,
        ):

            mock_user.return_value = self.admin_user

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker = AsyncMock(return_value=self.worker)
            mock_repo_instance.update_worker = AsyncMock()
            mock_repo.return_value = mock_repo_instance

            mock_audit.return_value = AsyncMock()

            response = self.client.post("/api/admin/workers/worker-123/token")

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["worker_id"], "worker-123")
            self.assertIsInstance(data["token"], str)
            self.assertIn("simpletuner worker", data["connection_command"])
            self.assertIn("--orchestrator-url", data["connection_command"])
            self.assertIn(f"--worker-token={data['token']}", data["connection_command"])

            # Verify token_hash was updated
            call_args = mock_repo_instance.update_worker.call_args
            updates = call_args[0][1]
            self.assertIn("token_hash", updates)
            self.assertNotEqual(updates["token_hash"], "old-hash")

    def test_rotate_token_not_found(self) -> None:
        """Test rotating token for non-existent worker returns 404."""
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository") as mock_repo,
            patch("simpletuner.simpletuner_sdk.server.routes.workers.get_optional_user") as mock_user,
        ):

            mock_user.return_value = self.admin_user

            mock_repo_instance = AsyncMock()
            mock_repo_instance.get_worker = AsyncMock(return_value=None)
            mock_repo.return_value = mock_repo_instance

            response = self.client.post("/api/admin/workers/worker-999/token")

            self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
