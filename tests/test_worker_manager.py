import asyncio
import unittest
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.routes.workers import is_worker_connected, worker_streams
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.worker_manager import WorkerManager


class TestWorkerManager(unittest.IsolatedAsyncioTestCase):
    """Test cases for WorkerManager."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.mock_worker_repository = AsyncMock()
        self.mock_job_store = AsyncMock()
        self.mock_job_store.spending.authorize = Mock(return_value=nullcontext(Mock(warning=None)))
        self.mock_sse_manager = AsyncMock()

        self.worker_manager = WorkerManager(
            worker_repository=self.mock_worker_repository,
            job_store=self.mock_job_store,
            sse_manager=self.mock_sse_manager,
            check_interval=1,
            heartbeat_timeout=120,
            connecting_timeout=300,
            ephemeral_cleanup_timeout=3600,
        )

    def tearDown(self) -> None:
        """Clean up test fixtures."""
        pass

    def _create_worker(
        self,
        worker_id: str = "worker-1",
        status: WorkerStatus = WorkerStatus.IDLE,
        worker_type: WorkerType = WorkerType.PERSISTENT,
        provider: str = None,
        current_job_id: str = None,
        bound_job_id: str = None,
        last_heartbeat: datetime = None,
        created_at: datetime = None,
    ) -> Worker:
        """Helper to create a test worker.

        Args:
            worker_id: Worker ID
            status: Worker status
            worker_type: Worker type
            provider: Infrastructure provider
            current_job_id: Current job ID
            bound_job_id: Server-owned job binding
            last_heartbeat: Last heartbeat timestamp
            created_at: Creation timestamp

        Returns:
            Worker instance
        """
        if created_at is None:
            created_at = datetime.now(timezone.utc)

        return Worker(
            worker_id=worker_id,
            name=f"Test Worker {worker_id}",
            worker_type=worker_type,
            status=status,
            token_hash="test-token-hash",
            user_id=1,
            gpu_info={"name": "A100", "vram_gb": 80, "count": 1},
            provider=provider,
            labels={},
            current_job_id=current_job_id,
            bound_job_id=bound_job_id,
            last_heartbeat=last_heartbeat,
            created_at=created_at,
        )

    def _create_job(
        self,
        job_id: str = "job-1",
        status: str = "pending",
        provider: str = "worker",
        metadata: dict = None,
        config: dict = None,
    ) -> UnifiedJob:
        """Helper to create a test job.

        Args:
            job_id: Job ID
            status: Job status
            provider: Job provider
            metadata: Job metadata
            config: Job config

        Returns:
            UnifiedJob instance
        """
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.LOCAL,
            provider=provider,
            status=status,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        job.metadata = metadata or {}
        job.config = config or {}
        job.dataloader_config = None
        job.upload_token = "test-upload-token"
        return job

    async def test_group_dispatch_sends_shared_process_count_and_machine_ranks(self):
        ids = ["lead", "peer"]
        job = self._create_job(metadata={"target_worker_ids": ids})
        workers = [self._create_worker(worker_id=key) for key in ids]
        for worker, count in zip(workers, [4, 2], strict=True):
            worker.gpu_info.update(accelerator="cuda", count=count, distributed_address=worker.worker_id)
        with (
            patch.object(self.worker_manager, "_resolve_selected_workers", new=AsyncMock(return_value=workers)),
            patch.object(self.worker_manager, "_submit_event", new=AsyncMock(return_value={"config": {}})),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", return_value=True),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.push_group_commands", return_value=True) as push,
        ):
            await self.worker_manager._dispatch_group(job)

        commands = push.call_args.args[0]
        for rank, key in enumerate(ids):
            self.assertEqual(
                commands[key]["distributed"],
                {
                    "nnodes": 2,
                    "nproc_per_node": 2,
                    "node_rank": rank,
                    "master_addr": "lead",
                    "master_port": 29500,
                },
            )

    async def test_group_maps_volume_caches_only_for_the_opted_in_rank(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_volume import VAST_DATA

        worker = self._create_worker(worker_id="lead", provider="vast")
        worker.vast_rental = {"volume_data": True, "volume_id": 12}
        workers = [worker, self._create_worker(worker_id="peer")]
        for host in workers:
            host.gpu_info.update(accelerator="cuda", distributed_address=host.worker_id)
        job = self._create_job(metadata={"target_worker_ids": ["lead", "peer"]})
        job.user_id = worker.user_id
        event = {"config": {"output_dir": "run"}, "dataloader": [{"id": "main", "instance_data_dir": "data"}]}
        with (
            patch.object(self.worker_manager, "_resolve_selected_workers", return_value=workers),
            patch.object(self.worker_manager, "_submit_event", return_value=event),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", return_value=True),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.push_group_commands", return_value=True) as push,
        ):
            await self.worker_manager._dispatch_group(job)
        commands = push.call_args.args[0]
        self.assertEqual(
            self.mock_job_store.update_job.await_args.args[1]["metadata"]["worker_providers"], ["vast", "worker"]
        )
        main, text = commands["lead"]["dataloader"]
        self.assertTrue(Path(main["cache_dir_vae"]).is_relative_to(VAST_DATA))
        self.assertTrue(Path(text["cache_dir"]).is_relative_to(VAST_DATA))
        self.assertEqual(commands["lead"]["config"]["output_dir"], "run")
        self.assertNotIn("dataset_copy", commands["lead"])
        self.assertEqual(commands["peer"]["dataloader"], [{"id": "main", "instance_data_dir": "data"}])
        self.assertEqual(commands["peer"]["config"], {"output_dir": "run"})

    async def test_group_rechecks_submit_permission_before_reserving_hosts(self):
        job = self._create_job(metadata={"target_worker_ids": ["a", "b"]})
        with patch(
            "simpletuner.simpletuner_sdk.server.services.cloud.auth.user_store.UserStore.get_user",
            new=AsyncMock(return_value=None),
        ):
            await self.worker_manager._dispatch_group(job)
        self.mock_worker_repository.reserve_group.assert_not_awaited()
        updates = self.mock_job_store.update_job.await_args.args[1]
        self.assertEqual(updates["status"], "failed")
        self.assertIn("rank 0", updates["error_message"])

    async def test_pinned_worker_rechecks_submit_permission_before_reserving_host(self):
        job = self._create_job(metadata={"target_worker_id": "worker-1"})
        self.mock_job_store.list_jobs.return_value = [job]
        user = Mock(is_active=True)
        user.has_permission.return_value = False
        with patch(
            "simpletuner.simpletuner_sdk.server.services.cloud.auth.user_store.UserStore.get_user",
            new=AsyncMock(return_value=user),
        ):
            await self.worker_manager.dispatch_pending_jobs()

        self.mock_worker_repository.reserve_group.assert_not_awaited()
        self.mock_job_store.update_job.assert_awaited_once_with(
            job.job_id,
            {
                "status": "failed",
                "error_message": "The selected worker is unavailable at rank 0. Retry or change workers for this run.",
            },
            expected_status="pending",
        )

    async def test_group_dispatch_sends_each_workers_breaker_settings(self):
        job = self._create_job(metadata={"target_worker_ids": ["a", "b"]})
        workers = [self._create_worker(worker_id=worker_id) for worker_id in ("a", "b")]
        for worker in workers:
            worker.gpu_info = {
                "accelerator": "cuda",
                "name": "Test GPU",
                "count": 2,
                "distributed_address": worker.worker_id,
            }
        workers[1].gpu_circuit_breaker_enabled = False
        workers[1].gpu_slowdown_polls = 3
        workers_module = "simpletuner.simpletuner_sdk.server.routes.workers"
        services = "simpletuner.simpletuner_sdk.server.services"
        with (
            patch(f"{services}.cloud.auth.user_store.UserStore.get_user", new=AsyncMock()),
            patch(f"{services}.worker_groups.launch_inventory", return_value=workers),
            patch(f"{workers_module}.is_worker_connected", return_value=True),
            patch(f"{workers_module}.push_group_commands", return_value=True) as send,
        ):
            await self.worker_manager._dispatch_group(job)
        payloads = send.call_args.args[0]
        self.assertEqual(payloads["a"]["distributed"]["node_rank"], 0)
        self.assertEqual(payloads["b"]["distributed"]["node_rank"], 1)
        self.assertTrue(payloads["a"]["gpu_circuit_breaker_enabled"])
        self.assertEqual(payloads["a"]["gpu_slowdown_polls"], 1)
        self.assertFalse(payloads["b"]["gpu_circuit_breaker_enabled"])
        self.assertEqual(payloads["b"]["gpu_slowdown_polls"], 3)

    async def test_start_and_stop(self) -> None:
        """Test starting and stopping the worker manager."""
        await self.worker_manager.start()
        self.assertIsNotNone(self.worker_manager._task)
        self.assertFalse(self.worker_manager._stop_event.is_set())

        await self.worker_manager.stop()
        self.assertTrue(self.worker_manager._stop_event.is_set())

    async def test_health_check_loop_runs_until_stopped(self) -> None:
        """Test that health check loop continues until stopped."""
        self.mock_worker_repository.list_workers.return_value = []

        await self.worker_manager.start()

        await asyncio.sleep(0.1)
        self.assertTrue(self.mock_worker_repository.list_workers.called)

        await self.worker_manager.stop()

    async def test_health_check_loop_handles_exceptions(self) -> None:
        """Test that health check loop continues after exceptions."""
        self.mock_worker_repository.list_workers.side_effect = [
            Exception("Test error"),
            [],
        ]

        await self.worker_manager.start()

        await asyncio.sleep(0.1)

        await self.worker_manager.stop()

    async def test_check_worker_connecting_timeout(self) -> None:
        """Test worker in CONNECTING state that times out."""
        now = datetime.now(timezone.utc)
        created_at = now - timedelta(seconds=400)
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.CONNECTING,
            created_at=created_at,
        )

        await self.worker_manager._check_worker(worker, now)

        self.mock_worker_repository.update_worker.assert_called_once_with(
            "worker-1",
            {"status": WorkerStatus.OFFLINE},
        )

    async def test_pool_worker_uses_its_own_startup_deadline(self):
        now = datetime.now(timezone.utc)
        worker = self._create_worker(
            worker_type=WorkerType.EPHEMERAL, status=WorkerStatus.CONNECTING, created_at=now - timedelta(minutes=8)
        )
        worker.labels["worker_pool"] = "shared"
        await self.worker_manager._check_worker(worker, now)
        self.mock_worker_repository.delete_worker.assert_not_called()

    async def test_check_worker_connecting_not_timed_out(self) -> None:
        """Test worker in CONNECTING state that has not timed out."""
        now = datetime.now(timezone.utc)
        created_at = now - timedelta(seconds=100)
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.CONNECTING,
            created_at=created_at,
        )

        await self.worker_manager._check_worker(worker, now)

        self.mock_worker_repository.update_worker.assert_not_called()

    async def test_check_worker_heartbeat_timeout(self) -> None:
        """Test worker that stopped sending heartbeats."""
        now = datetime.now(timezone.utc)
        last_heartbeat = now - timedelta(seconds=200)
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.IDLE,
            last_heartbeat=last_heartbeat,
        )

        await self.worker_manager._check_worker(worker, now)

        self.mock_worker_repository.update_worker.assert_called_once_with(
            "worker-1",
            {"status": WorkerStatus.OFFLINE},
        )
        self.mock_sse_manager.broadcast.assert_called_once()

    async def test_check_worker_heartbeat_not_timed_out(self) -> None:
        """Test worker with recent heartbeat."""
        now = datetime.now(timezone.utc)
        last_heartbeat = now - timedelta(seconds=60)
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.IDLE,
            last_heartbeat=last_heartbeat,
        )

        await self.worker_manager._check_worker(worker, now)

        self.mock_worker_repository.update_worker.assert_not_called()

    async def test_active_worker_does_not_cancel_group_during_tunnel_recovery(self) -> None:
        now = datetime.now(timezone.utc)
        worker = self._create_worker(status=WorkerStatus.BUSY, current_job_id="job-1", last_heartbeat=now)
        job = self._create_job(status="running", metadata={"worker_ids": ["worker-1", "worker-2"], "group_check": True})
        self.mock_job_store.get_job.return_value = job
        self.mock_job_store.finish_group_member.return_value = True
        manager = self.worker_manager
        with patch("simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker", new_callable=AsyncMock) as push:
            await manager._check_worker(worker, now + timedelta(minutes=17))
            self.mock_worker_repository.update_worker.assert_not_awaited()
            self.mock_job_store.finish_group_member.assert_not_awaited()
            push.assert_not_awaited()

            await manager._check_worker(worker, now + timedelta(minutes=20))
            self.mock_worker_repository.update_worker.assert_awaited_once_with(
                worker.worker_id, {"status": WorkerStatus.OFFLINE}
            )
            self.mock_job_store.finish_group_member.assert_awaited_once_with(
                job.job_id, worker.worker_id, "failed", f"Worker {worker.name} went offline during training", None
            )
            self.assertEqual(
                [call.args for call in push.await_args_list],
                [(worker_id, {"type": "job_cancel", "job_id": job.job_id}) for worker_id in job.metadata["worker_ids"]],
            )

    async def test_ephemeral_job_worker_keeps_normal_heartbeat_timeout(self) -> None:
        now = datetime.now(timezone.utc)
        worker = self._create_worker(
            status=WorkerStatus.BUSY,
            worker_type=WorkerType.EPHEMERAL,
            current_job_id="job-1",
            last_heartbeat=now - timedelta(seconds=121),
        )
        self.mock_job_store.get_job.return_value = None
        await self.worker_manager._check_worker(worker, now)
        self.mock_worker_repository.update_worker.assert_awaited_once_with(
            worker.worker_id, {"status": WorkerStatus.OFFLINE}
        )

    async def test_check_worker_ephemeral_cleanup(self) -> None:
        """Test cleanup of offline ephemeral worker."""
        now = datetime.now(timezone.utc)
        last_heartbeat = now - timedelta(seconds=4000)
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.OFFLINE,
            worker_type=WorkerType.EPHEMERAL,
            last_heartbeat=last_heartbeat,
        )

        await self.worker_manager._check_worker(worker, now)

        self.mock_worker_repository.delete_worker.assert_called_once_with("worker-1")

    async def test_check_worker_ephemeral_not_ready_for_cleanup(self) -> None:
        """Test ephemeral worker not yet ready for cleanup."""
        now = datetime.now(timezone.utc)
        last_heartbeat = now - timedelta(seconds=1800)
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.OFFLINE,
            worker_type=WorkerType.EPHEMERAL,
            last_heartbeat=last_heartbeat,
        )

        await self.worker_manager._check_worker(worker, now)

        self.mock_worker_repository.delete_worker.assert_not_called()

    async def test_check_worker_persistent_no_cleanup(self) -> None:
        """Test persistent worker is never cleaned up."""
        now = datetime.now(timezone.utc)
        last_heartbeat = now - timedelta(seconds=10000)
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.OFFLINE,
            worker_type=WorkerType.PERSISTENT,
            last_heartbeat=last_heartbeat,
        )

        await self.worker_manager._check_worker(worker, now)

        self.mock_worker_repository.delete_worker.assert_not_called()

    async def test_handle_failed_launch_persistent_worker(self) -> None:
        """Test handling worker that never registered - persistent."""
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.CONNECTING,
            worker_type=WorkerType.PERSISTENT,
        )

        await self.worker_manager._handle_failed_launch(worker)

        self.mock_worker_repository.update_worker.assert_called_once_with(
            "worker-1",
            {"status": WorkerStatus.OFFLINE},
        )
        self.mock_worker_repository.delete_worker.assert_not_called()

    async def test_handle_failed_launch_ephemeral_worker(self) -> None:
        """Test handling worker that never registered - ephemeral."""
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.CONNECTING,
            worker_type=WorkerType.EPHEMERAL,
        )

        await self.worker_manager._handle_failed_launch(worker)

        self.mock_worker_repository.delete_worker.assert_called_once_with("worker-1")
        self.mock_worker_repository.update_worker.assert_not_called()

    async def test_handle_failed_launch_with_job(self) -> None:
        """Test handling failed launch when worker had a job."""
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.CONNECTING,
            current_job_id="job-1",
        )
        job = self._create_job(job_id="job-1", status="running")
        self.mock_job_store.get_job.return_value = job

        await self.worker_manager._handle_failed_launch(worker)

        self.mock_job_store.get_job.assert_called_once_with("job-1")
        self.mock_job_store.update_job.assert_called()

    async def test_handle_worker_offline(self) -> None:
        """Test handling worker that went offline."""
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.IDLE,
        )

        await self.worker_manager._handle_worker_offline(worker)

        self.mock_worker_repository.update_worker.assert_called_once_with(
            "worker-1",
            {"status": WorkerStatus.OFFLINE},
        )
        self.mock_sse_manager.broadcast.assert_called_once_with(
            data={
                "type": "worker.status",
                "worker_id": "worker-1",
                "status": "offline",
            },
            event_type="worker.status",
        )

    async def test_peer_disconnect_and_failed_launch_leave_primary_job_running(self):
        peer = self._create_worker(worker_type=WorkerType.PEER, current_job_id="primary-job")
        await self.worker_manager._handle_worker_offline(peer)
        await self.worker_manager._handle_failed_launch(peer)
        self.mock_job_store.get_job.assert_not_awaited()
        self.mock_job_store.update_job.assert_not_awaited()

    async def test_handle_worker_offline_with_job(self) -> None:
        """Test handling worker offline with active job."""
        worker = self._create_worker(
            worker_id="worker-1",
            status=WorkerStatus.BUSY,
            current_job_id="job-1",
        )
        job = self._create_job(job_id="job-1", status="running")
        self.mock_job_store.get_job.return_value = job

        await self.worker_manager._handle_worker_offline(worker)

        self.mock_job_store.get_job.assert_called_once_with("job-1")
        self.mock_worker_repository.update_worker.assert_called_once()
        self.mock_sse_manager.broadcast.assert_called_once()

    async def test_handle_orphaned_job_completed(self) -> None:
        """Test orphaned job that already completed."""
        worker = self._create_worker(worker_id="worker-1")
        job = self._create_job(job_id="job-1", status="running")
        self.mock_job_store.get_job.return_value = job

        with patch.object(self.worker_manager, "_check_job_outputs_exist", return_value=True):
            await self.worker_manager._handle_orphaned_job("job-1", worker)

        self.mock_job_store.update_job.assert_called_once_with(
            "job-1",
            {"status": "completed"},
        )

    async def test_handle_orphaned_job_requeue(self) -> None:
        """Test orphaned job that should be requeued."""
        worker = self._create_worker(worker_id="worker-1")
        job = self._create_job(
            job_id="job-1",
            status="running",
            metadata={"retry_count": 0, "max_retries": 2},
        )
        self.mock_job_store.get_job.return_value = job
        self.mock_job_store.list_jobs.return_value = []

        with patch.object(self.worker_manager, "_check_job_outputs_exist", return_value=False):
            await self.worker_manager._handle_orphaned_job("job-1", worker)

        calls = self.mock_job_store.update_job.call_args_list
        self.assertEqual(len(calls), 1)
        job_id, updates = calls[0][0]
        self.assertEqual(job_id, "job-1")
        self.assertEqual(updates["status"], "pending")
        self.assertEqual(updates["metadata"]["retry_count"], 1)

    async def test_handle_orphaned_job_max_retries(self) -> None:
        """Test orphaned job that exceeded max retries."""
        worker = self._create_worker(worker_id="worker-1")
        job = self._create_job(
            job_id="job-1",
            status="running",
            metadata={"retry_count": 2, "max_retries": 2},
        )
        self.mock_job_store.get_job.return_value = job

        with patch.object(self.worker_manager, "_check_job_outputs_exist", return_value=False):
            await self.worker_manager._handle_orphaned_job("job-1", worker)

        self.mock_job_store.update_job.assert_called_once()
        job_id, updates = self.mock_job_store.update_job.call_args[0]
        self.assertEqual(updates["status"], "failed")
        self.assertIn("went offline", updates["error"])

    async def test_handle_orphaned_job_not_found(self) -> None:
        """Test orphaned job that doesn't exist."""
        worker = self._create_worker(worker_id="worker-1")
        self.mock_job_store.get_job.return_value = None

        await self.worker_manager._handle_orphaned_job("job-1", worker)

        self.mock_job_store.update_job.assert_not_called()

    async def test_requeue_job(self) -> None:
        """Test requeueing a job."""
        job = self._create_job(
            job_id="job-1",
            status="running",
            metadata={"some_key": "some_value"},
        )
        self.mock_job_store.list_jobs.return_value = []

        await self.worker_manager._requeue_job(job, retry_count=2)

        self.mock_job_store.update_job.assert_called_once()
        job_id, updates = self.mock_job_store.update_job.call_args[0]
        self.assertEqual(job_id, "job-1")
        self.assertEqual(updates["status"], "pending")
        self.assertEqual(updates["metadata"]["retry_count"], 2)
        self.assertEqual(updates["metadata"]["some_key"], "some_value")

    async def test_disabled_output_return_is_omitted_from_worker_configs(self):
        for key in ("return_worker_outputs", "--return_worker_outputs"):
            for value in (False, "false", True):
                config = {key: value, "model_family": "sdxl"}
                job = self._create_job(metadata={"config": config})
                event = await self.worker_manager._submit_event(job)
                self.assertEqual(event["config"], config if value is True else {"model_family": "sdxl"})
                self.assertIn(key, job.metadata["config"])

    async def test_dispatch_pending_jobs(self) -> None:
        """Test dispatching pending jobs to workers."""
        job = self._create_job(job_id="job-1", status="pending", provider="worker")
        worker = self._create_worker(worker_id="worker-1", status=WorkerStatus.IDLE)

        self.mock_job_store.list_jobs.return_value = [job]
        self.mock_worker_repository.get_idle_worker_for_job.return_value = worker

        with patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", return_value=True):
            with patch(
                "simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker", new_callable=AsyncMock
            ) as mock_push:
                mock_push.return_value = True
                await self.worker_manager.dispatch_pending_jobs()

        self.mock_job_store.list_jobs.assert_called_once()
        self.mock_worker_repository.get_idle_worker_for_job.assert_called_once()

    async def test_dispatch_skips_disconnected_idle_worker(self):
        from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository

        with TemporaryDirectory() as directory, patch.dict(WorkerRepository._instances, clear=True):
            repository = WorkerRepository(Path(directory) / "workers.db")
            self.worker_manager.worker_repository = repository
            for worker_id in ("first", "second"):
                worker = self._create_worker(worker_id=worker_id)
                worker.token_hash = repository.hash_token(worker_id)
                await repository.create_worker(worker)

            first = await repository.get_idle_worker_for_job()
            connected_id = "second" if first.worker_id == "first" else "first"
            stream = asyncio.Queue()
            job = self._create_job()
            self.mock_job_store.list_jobs.return_value = [job]

            with patch.dict(worker_streams, {connected_id: stream}, clear=True):
                await self.worker_manager.dispatch_pending_jobs()

            self.assertFalse(stream.empty(), "The connected worker should receive the job on the first dispatch")
            self.assertEqual(stream.get_nowait()["job_id"], job.job_id)
            self.assertEqual((await repository.get_worker(connected_id)).current_job_id, job.job_id)
            self.assertEqual((await repository.get_worker(first.worker_id)).status, WorkerStatus.IDLE)

    async def test_dataset_credentials_limit_automatic_dispatch_to_job_owner(self):
        job = self._create_job()
        job.user_id = 17
        job.metadata = {"config": {"hf_dataset_token_names": ["seat"]}}
        await self.worker_manager._find_available_worker(job)
        self.mock_worker_repository.get_idle_worker_for_job.assert_awaited_once_with(
            gpu_requirements={}, labels={}, user_id=17, is_connected=is_worker_connected
        )

    async def test_dispatch_pending_jobs_no_workers(self) -> None:
        """Test dispatching when no workers available."""
        job = self._create_job(job_id="job-1", status="pending", provider="worker")

        self.mock_job_store.list_jobs.return_value = [job]
        self.mock_worker_repository.get_idle_worker_for_job.return_value = None

        await self.worker_manager.dispatch_pending_jobs()

        self.mock_job_store.update_job.assert_not_called()

    async def test_dispatch_pending_jobs_provider_filter_with_provider_param(self) -> None:
        """Test job filtering with provider parameter."""
        job1 = self._create_job(job_id="job-1", status="pending", provider="worker")

        self.mock_job_store.list_jobs.return_value = [job1]

        await self.worker_manager.dispatch_pending_jobs()

        call_args = self.mock_job_store.list_jobs.call_args
        self.assertIn("status", call_args[1])
        self.assertEqual(call_args[1]["status"], "pending")

    async def test_dispatch_pending_jobs_provider_filter_fallback(self) -> None:
        """Test job filtering fallback when provider param not supported."""
        job1 = self._create_job(job_id="job-1", status="pending", provider="worker")
        job2 = self._create_job(job_id="job-2", status="pending", provider="other")

        self.mock_job_store.list_jobs.side_effect = [TypeError("provider not supported"), [job1, job2]]

        await self.worker_manager.dispatch_pending_jobs()

        self.assertEqual(self.mock_job_store.list_jobs.call_count, 2)

    async def test_busy_selected_worker_cannot_be_replaced_by_an_idle_peer(self) -> None:
        job = self._create_job(metadata={"target_worker_id": "h200"}, provider="worker")
        self.mock_job_store.list_jobs.return_value = [job]
        self.mock_worker_repository.list_workers.return_value = [
            self._create_worker(worker_id="h200", status=WorkerStatus.BUSY)
        ]
        self.mock_worker_repository.get_idle_worker_for_job.return_value = self._create_worker(worker_id="l40s")
        user = Mock(id=1, is_active=True)
        user.has_permission.side_effect = lambda permission: permission == "job.submit"
        with (
            patch.object(self.worker_manager, "_dispatch_job_to_worker", new_callable=AsyncMock) as dispatch,
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.auth.user_store.UserStore.get_user",
                new=AsyncMock(return_value=user),
            ),
        ):
            await self.worker_manager.dispatch_pending_jobs()
            dispatch.assert_not_awaited()
            idle = self._create_worker(worker_id="h200")
            self.mock_worker_repository.list_workers.return_value = [idle]
            await self.worker_manager.dispatch_pending_jobs()
            dispatch.assert_awaited_once_with(job, idle)
            self.mock_worker_repository.list_workers.assert_awaited_with(user_id=1, limit=-1)
        self.mock_worker_repository.get_idle_worker_for_job.assert_not_awaited()

    async def test_find_available_worker(self) -> None:
        """Test finding available worker for job."""
        job = self._create_job(
            job_id="job-1",
            metadata={
                "required_gpu": {"vram_gb": 40},
                "required_labels": {"env": "prod"},
            },
        )
        worker = self._create_worker(worker_id="worker-1")
        self.mock_worker_repository.get_idle_worker_for_job.return_value = worker

        result = await self.worker_manager._find_available_worker(job)

        self.assertEqual(result, worker)
        self.mock_worker_repository.get_idle_worker_for_job.assert_called_once_with(
            gpu_requirements={"vram_gb": 40},
            labels={"env": "prod"},
            is_connected=is_worker_connected,
        )

    async def test_find_available_worker_no_metadata(self) -> None:
        """Test finding available worker when job has no metadata."""
        job = self._create_job(job_id="job-1", metadata=None)
        worker = self._create_worker(worker_id="worker-1")
        self.mock_worker_repository.get_idle_worker_for_job.return_value = worker

        result = await self.worker_manager._find_available_worker(job)

        self.assertEqual(result, worker)
        self.mock_worker_repository.get_idle_worker_for_job.assert_called_once_with(
            gpu_requirements={},
            labels={},
            is_connected=is_worker_connected,
        )

    async def test_dispatch_job_to_worker_success(self) -> None:
        """Test successfully dispatching job to worker."""
        job = self._create_job(
            job_id="job-1",
            status="pending",
            metadata={"hf_token": "test-token"},
        )
        worker = self._create_worker(worker_id="worker-1", status=WorkerStatus.IDLE)

        worker.gpu_ids = [2]
        worker.gpu_slowdown_polls = 3
        worker.gpu_info = {"devices": [{"index": 2, "name": "GPU"}]}
        with patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", return_value=True):
            with patch(
                "simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker", new_callable=AsyncMock
            ) as mock_push:
                mock_push.return_value = True
                await self.worker_manager._dispatch_job_to_worker(job, worker)

        self.mock_worker_repository.reserve_group.assert_awaited_once_with(["worker-1"], "job-1")
        # Verify job update was called with correct structure
        self.mock_job_store.update_job.assert_called_once()
        call_args = self.mock_job_store.update_job.call_args
        self.assertEqual(call_args[0][0], "job-1")
        updates = call_args[0][1]
        self.assertEqual(updates["status"], "running")
        self.assertIn("started_at", updates)
        self.assertIn("metadata", updates)
        self.assertEqual(updates["metadata"]["worker_id"], "worker-1")
        self.assertEqual(updates["metadata"]["worker_providers"], ["worker"])
        payload = mock_push.call_args.args[1]
        self.assertEqual(payload["gpu_ids"], [2])
        self.assertTrue(payload["gpu_circuit_breaker_enabled"])
        self.assertEqual(payload["gpu_slowdown_polls"], 3)

    async def test_vast_volume_dispatch_preserves_the_saved_config_and_external_paths(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_volume import VAST_DATA, volume_event

        worker = self._create_worker(provider="vast")
        worker.vast_rental = {"volume_data": True, "volume_id": 12}
        worker.gpu_info["dataset_copy"] = True
        rows = [
            {"id": "media", "instance_data_dir": "photos", "cache_dir_vae": "relative/latents"},
            {"id": "text", "dataset_type": "text_embeds", "cache_dir": "/shared/text"},
            {"id": "remote", "type": "aws", "cache_dir_vae": "bucket-prefix"},
            {"id": "manual", "cache_dir_vae": "{env:SSD}/vae"},
            {"id": "stream", "type": "webshart", "webshart": {"metadata_cache_dir": "meta", "shard_cache_dir": "/ssd"}},
            {"id": "hf", "type": "huggingface", "huggingface": {"cache_dir": "downloads"}},
        ]
        event = {"config": {"cache_dir": "run-cache"}, "dataloader": rows, "dataset_copy": {"fingerprint": "abc"}}
        job = self._create_job(metadata={**event, "output_destination": {"kind": "return"}, "hf_token": "fixture"})
        job.user_id = worker.user_id
        with (
            patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", return_value=True),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker", return_value=True) as push,
        ):
            self.assertTrue(await self.worker_manager._dispatch_job_to_worker(job, worker))
        sent = push.await_args.args[1]
        root = Path(sent["config"]["cache_dir"]).parent
        self.assertTrue(root.is_relative_to(VAST_DATA))
        self.assertEqual(sent["dataset_copy"]["owner"], worker.user_id)
        mapped = sent["dataloader"]
        self.assertEqual(mapped[0]["instance_data_dir"], "photos")
        self.assertEqual(mapped[0]["cache_dir_vae"], str(root / "relative/latents"))
        self.assertEqual(mapped[1:4], rows[1:4])
        self.assertEqual(mapped[4]["webshart"]["metadata_cache_dir"], str(root / "meta"))
        self.assertEqual(mapped[4]["webshart"]["shard_cache_dir"], "/ssd")
        self.assertEqual(mapped[5]["huggingface"]["cache_dir"], str(root / "downloads"))
        self.assertEqual(rows[0]["cache_dir_vae"], "relative/latents")
        self.assertEqual(job.metadata["config"]["cache_dir"], "run-cache")
        self.assertIs(volume_event(worker, event, 92, job.config_name), event)
        self.assertEqual(volume_event(worker, event, worker.user_id, job.config_name)["dataloader"], mapped)
        changed = {**event, "dataset_copy": {"fingerprint": "changed"}}
        self.assertNotEqual(volume_event(worker, changed, worker.user_id, job.config_name)["dataloader"], mapped)

    async def test_vast_job_gets_hub_login_at_dispatch_without_persisting_it(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.credential_resolver import CredentialResolver

        job = self._create_job(metadata={"config": {"model_family": "cosmos2"}, "output_destination": {"kind": "return"}})
        job.user_id = 1
        worker = self._create_worker(provider="vast")
        users = AsyncMock()
        users.get_user.return_value = Mock(is_admin=True, is_active=True)
        users.get_provider_credential.return_value = None
        resolver = CredentialResolver(users)
        with (
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.credential_resolver.get_credential_resolver",
                return_value=resolver,
            ),
            patch.object(resolver, "_get_secrets_manager") as secrets,
            patch("huggingface_hub.get_token", return_value="fixture-hub-login"),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", return_value=True),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker", return_value=True) as push,
        ):
            secrets.return_value.get.return_value = None
            self.assertTrue(await self.worker_manager._dispatch_job_to_worker(job, worker))
        payload = push.await_args.args[1]
        self.assertEqual(payload.pop("hf_token"), "fixture-hub-login")
        self.assertEqual(self.mock_job_store.update_job.await_args.args[1]["metadata"]["worker_providers"], ["vast"])
        self.assertNotIn("fixture-hub-login", repr(payload))
        self.assertNotIn("fixture-hub-login", repr(job.metadata))
        self.assertNotIn("fixture-hub-login", repr(self.mock_job_store.update_job.await_args))

    async def test_worker_hub_login_is_scoped_to_the_submitter(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.credential_resolver import CredentialResolver

        users = AsyncMock()
        users.get_user.return_value = Mock(is_admin=False, is_active=True)
        resolver = CredentialResolver(users)
        with (
            patch.object(resolver, "_get_secrets_manager") as secrets,
            patch("huggingface_hub.get_token") as login,
        ):
            users.get_provider_credential.return_value = None
            self.assertIsNone(await resolver.get_worker_hf_token(2))
            users.get_provider_credential.return_value = "personal"
            self.assertEqual(await resolver.get_worker_hf_token(2), "personal")
            users.get_provider_credential.assert_awaited_with(user_id=2, provider="huggingface", credential_name="api_token")
            users.get_user.return_value.is_active = False
            self.assertIsNone(await resolver.get_worker_hf_token(2))
            secrets.assert_not_called()
            login.assert_not_called()

    async def test_worker_hub_login_respects_worker_ownership_and_publishing_tokens(self):
        job = self._create_job(metadata={"output_destination": {"kind": "return"}})
        job.user_id = 1
        workers = [self._create_worker(provider="vast"), self._create_worker(provider="replicate", worker_id="peer")]
        with patch(
            "simpletuner.simpletuner_sdk.server.services.cloud.credential_resolver.get_credential_resolver"
        ) as resolver:
            login = AsyncMock(return_value="download")
            resolver.return_value.get_worker_hf_token = login
            event = await self.worker_manager._submit_event(job, workers)
            self.assertEqual(event["hf_token"], "download")
            login.assert_awaited_once_with(1)
            login.reset_mock()
            job.metadata["group_check"] = True
            self.assertIsNone((await self.worker_manager._submit_event(job, workers))["hf_token"])
            del job.metadata["group_check"]
            workers[1].user_id = 2
            self.assertIsNone((await self.worker_manager._submit_event(job, workers))["hf_token"])
            workers[1].user_id = 1
            workers[1].provider = None
            self.assertIsNone((await self.worker_manager._submit_event(job, workers))["hf_token"])
            with patch(
                "simpletuner.simpletuner_sdk.server.services.worker_manager.worker_delivery",
                return_value={"hf_token": "publish"},
            ):
                self.assertEqual((await self.worker_manager._submit_event(job, workers[:1]))["hf_token"], "publish")
            login.assert_not_awaited()

    async def test_dispatch_skips_job_reclaimed_by_original_worker(self) -> None:
        job = self._create_job(job_id="job-1", status="pending")
        worker = self._create_worker(worker_id="idle-worker")
        self.mock_job_store.update_job.return_value = False
        with (
            patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", return_value=True),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker") as push,
        ):
            self.assertFalse(await self.worker_manager._dispatch_job_to_worker(job, worker))
        self.assertEqual(self.mock_job_store.update_job.await_args.kwargs["expected_status"], "pending")
        self.mock_worker_repository.update_worker.assert_awaited_once_with(
            "idle-worker", {"status": WorkerStatus.IDLE, "current_job_id": None}, expected_job_id="job-1"
        )
        push.assert_not_awaited()

    async def test_dispatch_job_to_worker_not_connected(self) -> None:
        """Test dispatching when worker not connected."""
        job = self._create_job(job_id="job-1", status="pending")
        worker = self._create_worker(worker_id="worker-1", status=WorkerStatus.IDLE)

        with patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", return_value=False):
            await self.worker_manager._dispatch_job_to_worker(job, worker)

        self.mock_worker_repository.update_worker.assert_not_called()
        self.mock_job_store.update_job.assert_not_called()

    async def test_dispatch_job_to_worker_push_failed(self) -> None:
        """Test dispatching when push to worker fails."""
        job = self._create_job(job_id="job-1", status="pending")
        worker = self._create_worker(worker_id="worker-1", status=WorkerStatus.IDLE)

        with patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", return_value=True):
            with patch(
                "simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker", new_callable=AsyncMock
            ) as mock_push:
                mock_push.return_value = False
                await self.worker_manager._dispatch_job_to_worker(job, worker)

        update_calls = self.mock_worker_repository.update_worker.call_args_list
        self.assertEqual(len(update_calls), 1)
        self.assertEqual(update_calls[0][0][1]["status"], WorkerStatus.IDLE)
        self.assertIsNone(update_calls[0][0][1]["current_job_id"])

        job_update_calls = self.mock_job_store.update_job.call_args_list
        self.assertEqual(len(job_update_calls), 2)
        self.assertEqual(job_update_calls[1][0][1]["status"], "pending")
        # Verify worker_id is removed from metadata on failure
        self.assertIsNone(job_update_calls[1][0][1]["metadata"]["worker_id"])

    async def test_dispatch_does_not_send_a_job_to_a_removed_worker(self) -> None:
        job = self._create_job(job_id="job-1", status="pending")
        worker = self._create_worker(worker_id="worker-1", status=WorkerStatus.IDLE)
        self.mock_worker_repository.reserve_group.return_value = False

        with (
            patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", return_value=True),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker", new_callable=AsyncMock) as push,
        ):
            self.assertFalse(await self.worker_manager._dispatch_job_to_worker(job, worker))

        push.assert_not_awaited()
        self.mock_job_store.update_job.assert_not_awaited()

    async def test_dispatch_job_to_worker_routes_not_available(self) -> None:
        """Test dispatching when worker routes not importable."""
        job = self._create_job(job_id="job-1", status="pending")
        worker = self._create_worker(worker_id="worker-1", status=WorkerStatus.IDLE)

        with patch.dict("sys.modules", {"simpletuner.simpletuner_sdk.server.routes.workers": None}):
            await self.worker_manager._dispatch_job_to_worker(job, worker)

        self.mock_worker_repository.update_worker.assert_not_called()
        self.mock_job_store.update_job.assert_not_called()

    async def test_reconcile_on_startup(self) -> None:
        """Test reconciliation on server startup."""
        worker1 = self._create_worker(worker_id="worker-1", status=WorkerStatus.IDLE)
        worker2 = self._create_worker(worker_id="worker-2", status=WorkerStatus.BUSY)
        worker3 = self._create_worker(worker_id="worker-3", status=WorkerStatus.OFFLINE)

        job1 = self._create_job(job_id="job-1", status="running", provider="worker")
        job2 = self._create_job(job_id="job-2", status="running", provider="worker")

        self.mock_worker_repository.list_workers.return_value = [worker1, worker2, worker3]
        self.mock_job_store.list_jobs.return_value = [job1, job2]

        await self.worker_manager.reconcile_on_startup()

        update_calls = self.mock_worker_repository.update_worker.call_args_list
        self.assertEqual(len(update_calls), 2)

        job_update_calls = self.mock_job_store.update_job.call_args_list
        self.assertEqual(len(job_update_calls), 2)
        for call in job_update_calls:
            job_id, updates = call[0]
            self.assertTrue(updates["metadata"]["needs_reconciliation"])

    async def test_startup_closes_only_the_detached_run_on_a_reused_worker(self):
        worker = self._create_worker(status=WorkerStatus.BUSY, current_job_id="new")
        self.mock_worker_repository.list_workers.return_value = [worker]
        assigned = {"worker_id": worker.worker_id}
        active = self._create_job("new", "running", metadata=assigned)
        self.mock_job_store.get_job.return_value = active
        self.mock_job_store.list_jobs.return_value = [
            active,
            self._create_job("old", "running", metadata=assigned),
            self._create_job("group", "running", metadata={**assigned, "worker_ids": [worker.worker_id, "other"]}),
        ]
        with patch("simpletuner.simpletuner_sdk.server.routes.workers._record_worker_stats") as record:
            await self.worker_manager.reconcile_on_startup()
        record.assert_awaited_once_with(self.mock_job_store.list_jobs.return_value[1], worker, "failed", None)
        updates = {call.args[0]: call.args[1] for call in self.mock_job_store.update_job.await_args_list}
        self.assertEqual(updates["old"]["status"], "failed")
        self.assertIn("final status", updates["old"]["error_message"])
        self.assertTrue(updates["old"]["completed_at"])
        self.assertNotIn("status", updates["new"])
        self.assertNotIn("status", updates["group"])
        self.assertFalse(self.mock_job_store.add_job.called)

    async def test_released_job_recovers_archive_only_for_the_original_active_attempt(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore

        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        store = AsyncJobStore(Path(self.enterContext(TemporaryDirectory())))
        await store._ensure_initialized()
        self.addAsyncCleanup(store.close)
        manager = WorkerManager(self.mock_worker_repository, store, self.mock_sse_manager)
        worker = self._create_worker()
        with (
            patch.object(manager, "_check_job_outputs_exist", return_value=True),
            patch("simpletuner.simpletuner_sdk.server.routes.workers._record_worker_stats") as record,
        ):
            for job_id, change in (
                ("archived", {}),
                ("cancelled", {"status": "cancelled"}),
                ("reassigned", {"metadata": {"worker_id": "other"}}),
                ("retried", {"attempt": 2}),
            ):
                with self.subTest(job_id=job_id):
                    job = self._create_job(job_id, "running", metadata={"worker_id": worker.worker_id})
                    await store.add_job(job)
                    if change:
                        await store.update_job(job_id, change)
                    await manager.reconcile_released_job(job, worker)
                    saved = await store.get_job(job_id)
                    self.assertEqual(saved.status, change.get("status", "running") if change else "completed")
                    self.assertEqual(bool(saved.completed_at), not change)
        record.assert_awaited_once()
        self.assertEqual(record.await_args.args[0].job_id, "archived")

    async def test_startup_releases_worker_reservation_when_the_job_was_never_claimed(self):
        worker = self._create_worker(worker_id="drained", status=WorkerStatus.BUSY, current_job_id="queued")
        worker.drain_requested = True
        self.mock_worker_repository.list_workers.return_value = [worker]
        self.mock_job_store.get_job.return_value = self._create_job(
            job_id="queued", status="pending", metadata={"worker_id": worker.worker_id}
        )
        self.mock_job_store.list_jobs.return_value = []
        await self.worker_manager.reconcile_on_startup()
        self.mock_worker_repository.update_worker.assert_awaited_once_with(
            worker.worker_id, {"status": WorkerStatus.OFFLINE, "current_job_id": None}, expected_job_id="queued"
        )

    async def test_primary_worker_keeps_running_assignment_on_restart(self):
        worker = self._create_worker(worker_id="solo", status=WorkerStatus.BUSY, current_job_id="job")
        self.mock_worker_repository.list_workers.return_value = [worker]
        self.mock_job_store.get_job.return_value = self._create_job(
            job_id="job", status="running", provider="worker", metadata={"worker_id": "solo"}
        )
        await self.worker_manager.reconcile_on_startup()
        worker_id, update = self.mock_worker_repository.update_worker.await_args.args
        self.assertEqual(worker_id, "solo")
        self.assertEqual(set(update), {"last_heartbeat"})

    async def test_reconcile_on_startup_provider_filter_fallback(self) -> None:
        """Test reconciliation fallback when provider param not supported."""
        worker1 = self._create_worker(worker_id="worker-1", status=WorkerStatus.IDLE)
        job1 = self._create_job(job_id="job-1", status="running", provider="worker")
        job2 = self._create_job(job_id="job-2", status="running", provider="other")

        self.mock_worker_repository.list_workers.return_value = [worker1]
        self.mock_job_store.list_jobs.side_effect = [TypeError("provider not supported"), [job1, job2]]

        await self.worker_manager.reconcile_on_startup()

        self.assertEqual(self.mock_job_store.list_jobs.call_count, 2)

    async def test_check_job_outputs_exist(self) -> None:
        """Test checking if job outputs exist."""
        job = self._create_job(job_id="job-1")

        result = await self.worker_manager._check_job_outputs_exist(job)

        self.assertFalse(result)

    async def test_cleanup_ephemeral_worker(self) -> None:
        """Test cleanup of ephemeral worker."""
        worker = self._create_worker(
            worker_id="worker-1",
            worker_type=WorkerType.EPHEMERAL,
        )

        await self.worker_manager._cleanup_ephemeral_worker(worker)

        self.mock_worker_repository.delete_worker.assert_called_once_with("worker-1")

    async def test_check_all_workers(self) -> None:
        """Test checking all workers."""
        now = datetime.now(timezone.utc)
        worker1 = self._create_worker(worker_id="worker-1", status=WorkerStatus.IDLE, last_heartbeat=now)
        worker2 = self._create_worker(worker_id="worker-2", status=WorkerStatus.BUSY, last_heartbeat=now)

        self.mock_worker_repository.list_workers.return_value = [worker1, worker2]

        await self.worker_manager._check_all_workers()

        self.mock_worker_repository.list_workers.assert_called_once()

    async def test_workers_can_reconnect_after_orchestrator_suspend(self) -> None:
        before = datetime.now(timezone.utc)
        wake = before + timedelta(hours=1)
        first = self._create_worker(status=WorkerStatus.BUSY, last_heartbeat=before)
        second = self._create_worker(worker_id="worker-2", status=WorkerStatus.BUSY, last_heartbeat=before)
        self.mock_worker_repository.list_workers.return_value = [first, second]
        manager = self.worker_manager
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_manager.datetime") as clock,
            patch.object(manager, "_handle_worker_offline", new_callable=AsyncMock) as offline,
        ):
            clock.now.side_effect = [before, wake, wake + timedelta(seconds=60), wake + timedelta(seconds=120)]
            await manager._check_all_workers()
            await manager._check_all_workers()
            first.last_heartbeat = wake + timedelta(seconds=30)
            await manager._check_all_workers()
            offline.assert_not_awaited()
            await manager._check_all_workers()
            offline.assert_awaited_once_with(second)

    async def test_active_workers_get_reconnect_window_from_wake(self) -> None:
        before = datetime.now(timezone.utc)
        wake = before + timedelta(hours=8)
        recovered = self._create_worker(status=WorkerStatus.BUSY, current_job_id="job-1", last_heartbeat=before)
        missing = self._create_worker(
            worker_id="worker-2", status=WorkerStatus.BUSY, current_job_id="job-1", last_heartbeat=before
        )
        self.mock_worker_repository.list_workers.return_value = [recovered, missing]
        manager = self.worker_manager
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_manager.datetime") as clock,
            patch.object(manager, "_handle_worker_offline", new_callable=AsyncMock) as offline,
        ):
            clock.now.return_value = before
            await manager._check_all_workers()
            for minute in range(20):
                clock.now.return_value = wake + timedelta(minutes=minute)
                if minute == 17:
                    recovered.last_heartbeat = clock.now.return_value
                await manager._check_all_workers()
            offline.assert_not_awaited()

            clock.now.return_value = wake + timedelta(minutes=20)
            await manager._check_all_workers()
            offline.assert_awaited_once_with(missing)

    async def test_health_check_loop_stop_event(self) -> None:
        """Test health check loop respects stop event."""
        self.mock_worker_repository.list_workers.return_value = []

        await self.worker_manager.start()

        await asyncio.sleep(0.05)

        self.worker_manager._stop_event.set()

        await asyncio.sleep(0.1)

        await self.worker_manager.stop()

    async def test_bound_kubeflow_worker_skips_generic_health_recovery(self) -> None:
        """Verify Kubernetes reconciliation owns provisioned Worker failures."""
        worker = self._create_worker(
            status=WorkerStatus.CONNECTING,
            worker_type=WorkerType.EPHEMERAL,
            provider="kubeflow",
            current_job_id="job-1",
            bound_job_id="job-1",
            created_at=datetime.now(timezone.utc) - timedelta(seconds=600),
        )

        await self.worker_manager._check_worker(worker, datetime.now(timezone.utc))

        self.assertTrue(worker.is_job_bound)
        self.mock_worker_repository.update_worker.assert_not_called()
        self.mock_worker_repository.delete_worker.assert_not_called()
        self.mock_job_store.update_job.assert_not_called()

    async def test_dispatch_bound_job_never_selects_idle_worker(self) -> None:
        """Verify a provisioned Worker receives only its preassigned job."""
        worker = self._create_worker(
            status=WorkerStatus.CONNECTING,
            worker_type=WorkerType.EPHEMERAL,
            provider="test-provider",
            current_job_id="job-1",
            bound_job_id="job-1",
        )
        job = self._create_job(
            job_id="job-1",
            status="queued",
            provider="test-provider",
            metadata={
                "config": {"model_family": "sdxl"},
                "worker_id": "worker-1",
            },
        )
        self.mock_worker_repository.get_worker.return_value = worker
        self.mock_job_store.get_job.return_value = job

        with (
            patch(
                "simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected",
                return_value=True,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.routes.workers.push_to_worker",
                new_callable=AsyncMock,
                return_value=True,
            ) as push,
        ):
            dispatched = await self.worker_manager.dispatch_bound_job("worker-1")

        self.assertTrue(dispatched)
        self.mock_worker_repository.get_idle_worker_for_job.assert_not_called()
        self.assertEqual(push.await_args.args[0], "worker-1")
        self.assertEqual(push.await_args.args[1]["job_id"], "job-1")
        self.assertEqual(push.await_args.args[1]["provider"], "test-provider")


if __name__ == "__main__":
    unittest.main()
