"""Tests for queue routes.

Tests cover:
- Queue stats endpoint with local GPU info
- Local GPU stats population from GPU allocator
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from simpletuner.simpletuner_sdk.server.routes import queue
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.queue import JobRepoQueueAdapter, QueueScheduler, QueueStatus
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
from simpletuner.simpletuner_sdk.server.services.config_store import config_revision
from tests.unittest_support import AsyncAPITestCase


class TestQueueApprovalFilter(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        JobRepository.reset_instance()
        self.addCleanup(JobRepository.reset_instance)
        temp_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.repo = JobRepository(Path(temp_dir) / "jobs.db")
        self.adapter = JobRepoQueueAdapter(self.repo)
        self.enterContext(patch.object(queue, "QueueStore", return_value=self.adapter))
        self.sequence = 0

    async def add_job(self, job_id, status, *, approval=False, user_id=1, local=False):
        self.sequence += 1
        timestamp = f"2026-01-01T00:00:{self.sequence:02d}+00:00"
        await self.repo.add(
            UnifiedJob(
                job_id=job_id,
                config_name="fixture",
                job_type=JobType.LOCAL if local else JobType.CLOUD,
                provider="local" if local else "cloud",
                status=status,
                created_at=timestamp,
                queued_at=timestamp,
                requires_approval=approval,
                user_id=user_id,
            )
        )

    async def test_blocked_filter_excludes_running_and_completed_jobs(self):
        await self.add_job("finished", "completed")
        await self.add_job("running-one", "running")
        await self.add_job("running-two", "running", approval=True)
        result = await queue.list_queue(status_filter="blocked", limit=100, offset=0, user=None)
        self.assertEqual(result.entries, [])
        self.assertEqual(result.total_running, 2)

    async def test_blocked_filter_is_applied_before_pagination_and_preserves_user_scope(self):
        await self.add_job("local-blocked", "pending", approval=True, local=True)
        await self.add_job("cloud-blocked", "queued", approval=True)
        await self.add_job("other-users-blocked", "queued", approval=True, user_id=2)
        await self.add_job("complete", "completed", approval=True)
        await self.add_job("pending", "queued")
        user = MagicMock(id=1)
        user.has_permission.return_value = False

        result = await queue.list_queue(status_filter="blocked", limit=1, offset=1, user=user)
        self.assertEqual(
            [(job.job_id, job.status, job.requires_approval) for job in result.entries], [("local-blocked", "blocked", True)]
        )
        result = await queue.list_queue(status_filter="pending", limit=100, offset=0, user=user)
        self.assertEqual([job.job_id for job in result.entries], ["pending"])
        stats = await self.adapter.get_queue_stats()
        self.assertEqual(stats["queue_depth"], 1)
        self.assertEqual(stats["by_status"], {"blocked": 3, "completed": 1, "queued": 1})
        self.assertEqual(await self.repo.recalculate_queue_positions(), 1)

    async def test_jobs_wait_for_approval_before_either_scheduler_can_dispatch_them(self):
        await self.add_job("local-blocked", "pending", approval=True, local=True)
        await self.add_job("cloud-blocked", "queued", approval=True)
        await self.add_job("cloud-to-approve", "queued", approval=True)
        await self.add_job("running", "running", approval=True)
        scheduler = QueueScheduler(self.adapter)

        self.assertEqual(await self.repo.get_pending_local_jobs(), [])
        self.assertEqual(await self.adapter.list_pending_by_priority(), [])
        self.assertFalse(await scheduler.approve_job("running", approval_id=5))
        self.assertTrue(await scheduler.approve_job("local-blocked", approval_id=5))
        self.assertEqual([job.job_id for job in await self.repo.get_pending_local_jobs()], ["local-blocked"])
        self.assertTrue(await scheduler.approve_job("cloud-to-approve", approval_id=5))
        self.assertEqual([job.job_id for job in await self.adapter.list_pending_by_priority()], ["cloud-to-approve"])
        self.assertTrue(await scheduler.reject_job("cloud-blocked", "Denied"))
        self.assertEqual(await self.adapter.list_entries(status=QueueStatus.BLOCKED), [])
        self.assertEqual((await self.repo.get("cloud-blocked")).status, "failed")


class TestQueueStatsEndpoint(AsyncAPITestCase, unittest.IsolatedAsyncioTestCase):
    """Tests for GET /api/queue/stats endpoint."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        await super().asyncSetUp()

        # Reset GPU allocator singleton
        from simpletuner.simpletuner_sdk.server.services import local_gpu_allocator

        local_gpu_allocator._allocator_instance = None

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        # Reset GPU allocator singleton
        from simpletuner.simpletuner_sdk.server.services import local_gpu_allocator

        local_gpu_allocator._allocator_instance = None

        await super().asyncTearDown()

    async def test_queue_stats_includes_local_gpu_info(self) -> None:
        """Test that queue stats endpoint returns local GPU allocation info.

        This test verifies the fix for the bug where local_stats was None
        because the code referenced allocator._queue_store instead of
        allocator._get_job_repo().
        """
        from simpletuner.simpletuner_sdk.server.routes.queue import LocalGPUStats, QueueStatsResponse, get_queue_stats
        from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User

        # Mock the dependencies
        mock_scheduler = MagicMock()
        mock_scheduler.get_queue_overview = AsyncMock(
            return_value={
                "by_status": {"pending": 2, "running": 1},
                "by_user": {1: 2, 2: 1},
                "queue_depth": 2,
                "running": 1,
                "max_concurrent": 5,
                "user_max_concurrent": 2,
                "team_max_concurrent": 10,
                "enable_fair_share": False,
            }
        )

        # Mock GPU allocator to return status
        mock_gpu_status = {
            "total_gpus": 4,
            "allocated_gpus": [0, 1],
            "available_gpus": [2, 3],
            "running_local_jobs": 1,
            "backend": "cuda",
            "devices": [
                {"index": 0, "name": "GPU 0", "memory_gb": 24, "allocated": True, "job_id": "job-123"},
                {"index": 1, "name": "GPU 1", "memory_gb": 24, "allocated": True, "job_id": "job-123"},
                {"index": 2, "name": "GPU 2", "memory_gb": 24, "allocated": False, "job_id": None},
                {"index": 3, "name": "GPU 3", "memory_gb": 24, "allocated": False, "job_id": None},
            ],
        }

        mock_allocator = MagicMock()
        mock_allocator.get_gpu_status = AsyncMock(return_value=mock_gpu_status)

        # Mock job repo for pending jobs
        mock_job_repo = MagicMock()
        mock_job_repo.get_pending_local_jobs = AsyncMock(return_value=[])
        mock_allocator._get_job_repo = MagicMock(return_value=mock_job_repo)

        # Mock WebUIStateStore defaults
        mock_defaults = MagicMock()
        mock_defaults.local_gpu_max_concurrent = 6
        mock_defaults.local_job_max_concurrent = 2

        mock_state_store = MagicMock()
        mock_state_store.load_defaults = MagicMock(return_value=mock_defaults)

        # Mock user with queue.view permission
        mock_user = MagicMock(spec=User)
        mock_user.has_permission = MagicMock(return_value=True)

        with (
            patch(
                "simpletuner.simpletuner_sdk.server.routes.queue.get_scheduler",
                return_value=mock_scheduler,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.local_gpu_allocator.get_gpu_allocator",
                return_value=mock_allocator,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.webui_state.WebUIStateStore",
                return_value=mock_state_store,
            ),
        ):
            result = await get_queue_stats(user=mock_user)

        # Verify the response contains local GPU stats
        self.assertIsInstance(result, QueueStatsResponse)
        self.assertIsNotNone(result.local, "local GPU stats should not be None")
        self.assertIsInstance(result.local, LocalGPUStats)

        # Verify local GPU stats values
        self.assertEqual(result.local.running_jobs, 1)
        self.assertEqual(result.local.pending_jobs, 0)
        self.assertEqual(result.local.allocated_gpus, [0, 1])
        self.assertEqual(result.local.available_gpus, [2, 3])
        self.assertEqual(result.local.total_gpus, 4)
        self.assertEqual(result.local.max_concurrent_gpus, 6)
        self.assertEqual(result.local.max_concurrent_jobs, 2)

        # Verify top-level stats
        self.assertEqual(result.queue_depth, 2)
        self.assertEqual(result.running, 1)
        self.assertEqual(result.local_gpu_max_concurrent, 6)
        self.assertEqual(result.local_job_max_concurrent, 2)

    async def test_queue_stats_handles_allocator_exception(self) -> None:
        """Test that queue stats endpoint handles GPU allocator errors gracefully.

        When GPU allocator fails, local should be None but other stats should
        still be returned.
        """
        from simpletuner.simpletuner_sdk.server.routes.queue import QueueStatsResponse, get_queue_stats
        from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User

        mock_scheduler = MagicMock()
        mock_scheduler.get_queue_overview = AsyncMock(
            return_value={
                "by_status": {},
                "by_user": {},
                "queue_depth": 0,
                "running": 0,
                "max_concurrent": 5,
                "user_max_concurrent": 2,
                "team_max_concurrent": 10,
                "enable_fair_share": False,
            }
        )

        # Mock allocator that raises an exception
        def raise_error():
            raise RuntimeError("GPU error")

        mock_user = MagicMock(spec=User)
        mock_user.has_permission = MagicMock(return_value=True)

        with (
            patch(
                "simpletuner.simpletuner_sdk.server.routes.queue.get_scheduler",
                return_value=mock_scheduler,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.local_gpu_allocator.get_gpu_allocator",
                side_effect=raise_error,
            ),
        ):
            result = await get_queue_stats(user=mock_user)

        # Should still return a valid response
        self.assertIsInstance(result, QueueStatsResponse)
        # local should be None when allocator fails
        self.assertIsNone(result.local)
        # Other stats should still be populated
        self.assertEqual(result.queue_depth, 0)
        self.assertEqual(result.running, 0)

    async def test_queue_stats_with_pending_local_jobs(self) -> None:
        """Test that pending_jobs count is correctly populated from job repo."""
        from simpletuner.simpletuner_sdk.server.routes.queue import LocalGPUStats, QueueStatsResponse, get_queue_stats
        from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
        from simpletuner.simpletuner_sdk.server.services.cloud.base import UnifiedJob

        mock_scheduler = MagicMock()
        mock_scheduler.get_queue_overview = AsyncMock(
            return_value={
                "by_status": {},
                "by_user": {},
                "queue_depth": 0,
                "running": 0,
                "max_concurrent": 5,
                "user_max_concurrent": 2,
                "team_max_concurrent": 10,
                "enable_fair_share": False,
            }
        )

        mock_gpu_status = {
            "total_gpus": 2,
            "allocated_gpus": [0, 1],
            "available_gpus": [],
            "running_local_jobs": 1,
            "backend": "cuda",
            "devices": [],
        }

        # Create mock pending jobs
        mock_pending_job_1 = MagicMock(spec=UnifiedJob)
        mock_pending_job_2 = MagicMock(spec=UnifiedJob)
        mock_pending_jobs = [mock_pending_job_1, mock_pending_job_2]

        mock_job_repo = MagicMock()
        mock_job_repo.get_pending_local_jobs = AsyncMock(return_value=mock_pending_jobs)

        mock_allocator = MagicMock()
        mock_allocator.get_gpu_status = AsyncMock(return_value=mock_gpu_status)
        mock_allocator._get_job_repo = MagicMock(return_value=mock_job_repo)

        mock_defaults = MagicMock()
        mock_defaults.local_gpu_max_concurrent = None
        mock_defaults.local_job_max_concurrent = 1

        mock_state_store = MagicMock()
        mock_state_store.load_defaults = MagicMock(return_value=mock_defaults)

        mock_user = MagicMock(spec=User)
        mock_user.has_permission = MagicMock(return_value=True)

        with (
            patch(
                "simpletuner.simpletuner_sdk.server.routes.queue.get_scheduler",
                return_value=mock_scheduler,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.local_gpu_allocator.get_gpu_allocator",
                return_value=mock_allocator,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.webui_state.WebUIStateStore",
                return_value=mock_state_store,
            ),
        ):
            result = await get_queue_stats(user=mock_user)

        self.assertIsNotNone(result.local)
        # Verify pending_jobs reflects the mocked pending jobs count
        self.assertEqual(result.local.pending_jobs, 2)
        self.assertEqual(result.local.running_jobs, 1)


class TestSubmitLocalJob(AsyncAPITestCase, unittest.IsolatedAsyncioTestCase):
    """Tests for POST /api/queue/submit endpoint."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        await super().asyncSetUp()

        # Reset singletons
        from simpletuner.simpletuner_sdk.server.services import local_gpu_allocator, worker_repository

        local_gpu_allocator._allocator_instance = None
        worker_repository._worker_repository = None

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        from simpletuner.simpletuner_sdk.server.services import local_gpu_allocator, worker_repository

        local_gpu_allocator._allocator_instance = None
        worker_repository._worker_repository = None

        await super().asyncTearDown()

    async def test_selected_workers_override_saved_order_and_preview_without_dispatch(self):
        from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
        from simpletuner.simpletuner_sdk.server.routes.queue import LocalJobSubmitRequest, submit_local_job

        hosts = [
            Worker(
                id_,
                id_,
                WorkerType.PERSISTENT,
                WorkerStatus.IDLE,
                "",
                1,
                gpu_info={"count": 2, "accelerator": "cuda", "name": "H200", "distributed_address": id_},
            )
            for id_ in ["a", "b"]
        ]
        config = {"model_family": "flux"}
        metadata = MagicMock(default_worker_ids=["a"], allow_mixed_gpu_models=False)
        with (
            patch("simpletuner.simpletuner_sdk.server.services.webui_state.WebUIStateStore") as defaults,
            patch("simpletuner.simpletuner_sdk.server.services.config_store.ConfigStore") as stores,
            patch("simpletuner.simpletuner_sdk.server.services.worker_groups.launch_inventory", return_value=hosts),
            patch("simpletuner.simpletuner_sdk.server.routes.queue.submit_selected_worker_job") as submit,
        ):
            defaults.return_value.load_defaults.return_value.configs_dir = "/configs"
            stores.return_value.load_config.return_value = config, metadata
            user = MagicMock()
            req = LocalJobSubmitRequest(config_name="env", worker_ids=["b", "a"], preview_workers=True)
            result = await submit_local_job(req, user)
            self.assertEqual(result.status, "idle")
            self.assertIn("rank 0: b", result.reason)
            submit.assert_not_awaited()
            req.preview_workers = False
            await submit_local_job(req, user)
            submit.assert_awaited_once_with(
                "env",
                config,
                stores.return_value,
                user,
                ["b", "a"],
                on_demand_instance=None,
                allow_mixed_gpu_models=False,
                saved_config_revision=config_revision(config),
            )
            self.assertEqual(metadata.default_worker_ids, ["a"])

    async def test_submit_local_job_initializes_worker_repo(self) -> None:
        """Test that submit_local_job initializes worker repo for all targets.

        This verifies the fix for an issue where --target=local would fail
        but --target=auto would work, because the worker repository
        initialization was only happening for auto/worker targets.
        """
        from simpletuner.simpletuner_sdk.server.routes.queue import LocalJobSubmitRequest, submit_local_job

        # Mock dependencies
        mock_config = {"model_family": "flux", "output_dir": "/output"}
        mock_config_store = MagicMock()
        mock_config_store.load_config = MagicMock(
            return_value=(mock_config, MagicMock(default_worker_ids=[], local_gpu_selection=None))
        )

        mock_defaults = MagicMock()
        mock_defaults.configs_dir = "/configs"
        mock_defaults.accelerate_overrides = {"mode": "manual", "device_ids": [1, 3]}

        mock_state_store = MagicMock()
        mock_state_store.load_defaults = MagicMock(return_value=mock_defaults)

        mock_training_result = MagicMock()
        mock_training_result.status = "running"
        mock_training_result.job_id = "test-job-123"
        mock_training_result.allocated_gpus = [0]
        mock_training_result.queue_position = None
        mock_training_result.reason = None

        # Track if worker repository was initialized
        worker_repo_initialized = {"called": False}

        def mock_get_worker_repo():
            worker_repo_initialized["called"] = True
            mock_repo = MagicMock()
            mock_repo.get_idle_worker_for_job = AsyncMock(return_value=None)
            return mock_repo

        with (
            patch(
                "simpletuner.simpletuner_sdk.server.services.webui_state.WebUIStateStore",
                return_value=mock_state_store,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.config_store.ConfigStore",
                return_value=mock_config_store,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.training_service.start_training_job",
                return_value=mock_training_result,
            ) as start,
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
                side_effect=mock_get_worker_repo,
            ),
        ):
            # Submit with target=local
            request = LocalJobSubmitRequest(config_name="test-config", target="local")
            result = await submit_local_job(request, user=None)
            self.assertEqual(start.call_args.args[0]["accelerate_visible_devices"], [1, 3])
            self.assertEqual(start.call_args.args[0]["--num_processes"], 2)

        # Verify worker repository was initialized even for target=local
        self.assertTrue(
            worker_repo_initialized["called"],
            "Worker repository should be initialized for target=local",
        )
        self.assertTrue(result.success)
        self.assertEqual(result.job_id, "test-job-123")

    async def test_disconnected_idle_worker_keeps_auto_local_and_explicit_worker_queued(self) -> None:
        from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
        from simpletuner.simpletuner_sdk.server.routes.queue import LocalJobSubmitRequest, submit_local_job
        from simpletuner.simpletuner_sdk.server.routes.workers import worker_streams
        from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository, get_worker_repository

        mock_config = {"model_family": "flux", "output_dir": "/output"}
        mock_config_store = MagicMock()
        mock_config_store.load_config = MagicMock(
            return_value=(mock_config, MagicMock(default_worker_ids=[], local_gpu_selection=None))
        )

        mock_defaults = MagicMock()
        mock_defaults.configs_dir = "/configs"
        mock_defaults.accelerate_overrides = {"mode": "manual", "device_ids": [1, 3]}

        mock_state_store = MagicMock()
        mock_state_store.load_defaults = MagicMock(return_value=mock_defaults)

        mock_training_result = MagicMock()
        mock_training_result.status = "running"
        mock_training_result.job_id = "test-job-456"
        mock_training_result.allocated_gpus = [0, 1]
        mock_training_result.queue_position = None
        mock_training_result.reason = None

        with (
            patch(
                "simpletuner.simpletuner_sdk.server.services.webui_state.WebUIStateStore",
                return_value=mock_state_store,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.config_store.ConfigStore",
                return_value=mock_config_store,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.training_service.start_training_job",
                return_value=mock_training_result,
            ),
            patch("simpletuner.simpletuner_sdk.server.routes.queue.submit_worker_job") as submit_remote,
            patch.dict(WorkerRepository._instances, clear=True),
            patch.dict(worker_streams, clear=True),
        ):
            repository = get_worker_repository()
            await repository.create_worker(
                Worker(
                    worker_id="disconnected",
                    name="worker",
                    worker_type=WorkerType.PERSISTENT,
                    status=WorkerStatus.IDLE,
                    token_hash=repository.hash_token("token"),
                    user_id=1,
                )
            )
            request = LocalJobSubmitRequest(config_name="test-config", target="auto")
            result = await submit_local_job(request, user=None)
            submit_remote.assert_not_awaited()
            await submit_local_job(LocalJobSubmitRequest(config_name="test-config", target="worker"), user=None)
            submit_remote.assert_awaited_once_with(
                "test-config", mock_config, None, dataloader=None, saved_config_revision=config_revision(mock_config)
            )

        # Should fall through to local execution
        self.assertTrue(result.success)
        self.assertEqual(result.job_id, "test-job-456")
        self.assertEqual(result.allocated_gpus, [0, 1])


if __name__ == "__main__":
    unittest.main()
