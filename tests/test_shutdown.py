import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from simpletuner.simpletuner_sdk import process_keeper
from simpletuner.simpletuner_sdk.api_state import APIState
from simpletuner.simpletuner_sdk.server.app import _autostart_training
from simpletuner.simpletuner_sdk.server.routes import system, training
from simpletuner.simpletuner_sdk.server.routes.workers import worker_streams
from simpletuner.simpletuner_sdk.server.services import (
    callback_service,
    kubeflow_job_service,
    training_service,
    worker_manager,
)
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.job_logs import fetch_job_logs
from simpletuner.simpletuner_sdk.server.services.cloud.storage import job_repository
from simpletuner.simpletuner_sdk.server.services.event_store import EventStore
from simpletuner.simpletuner_sdk.server.services.local_gpu_allocator import LocalGPUAllocator
from tests.unittest_support import create_router_client


class ShutdownOptionsTestCase(unittest.TestCase):
    def test_job_options_are_independent_and_default_to_stopping_local_jobs(self):
        with create_router_client(system.router) as client:
            client.app.dependency_overrides[system.get_current_user] = lambda: Mock(has_permission=Mock(return_value=True))
            for options, stop_worker, stop_local in (
                (None, False, True),
                ({"stop_worker_jobs": True}, True, True),
                ({"stop_local_jobs": False}, False, False),
                ({"stop_worker_jobs": True, "stop_local_jobs": False}, True, False),
            ):
                with (
                    self.subTest(options=options),
                    patch.object(system, "_SHUTDOWN_IN_PROGRESS", False),
                    patch.object(system, "_signal_process_exit") as signal_exit,
                    patch.object(system, "terminate_local_jobs_for_shutdown") as terminate,
                    patch.object(process_keeper, "detach_training_processes") as detach,
                    patch.object(worker_manager, "cancel_worker_jobs_for_shutdown") as cancel_workers,
                ):
                    response = client.post("/api/system/shutdown", **({"json": options} if options is not None else {}))
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(cancel_workers.await_count, int(stop_worker))
                    self.assertEqual(terminate.await_count, int(stop_local))
                    self.assertEqual(detach.call_count, int(not stop_local))
                    signal_exit.assert_called_once()

    def test_unavailable_worker_leaves_the_server_running(self):
        with (
            create_router_client(system.router) as client,
            patch.object(system, "_SHUTDOWN_IN_PROGRESS", False),
            patch.object(system, "_signal_process_exit") as signal_exit,
            patch.object(
                worker_manager, "cancel_worker_jobs_for_shutdown", side_effect=worker_manager.WorkerShutdownError("Offline")
            ),
        ):
            client.app.dependency_overrides[system.get_current_user] = lambda: Mock(has_permission=Mock(return_value=True))
            response = client.post("/api/system/shutdown", json={"stop_worker_jobs": True})
            self.assertEqual(response.status_code, 409, response.text)
            self.assertFalse(system._SHUTDOWN_IN_PROGRESS)
            signal_exit.assert_not_called()


class ShutdownLocalJobsTestCase(unittest.IsolatedAsyncioTestCase):
    async def test_stopped_trainer_is_not_reported_as_a_crash_on_restart(self):
        def train(config):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and not config.should_abort():
                time.sleep(0.02)

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"SIMPLETUNER_STATE_DIR": str(root)}))
        self.enterContext(patch.dict(job_repository.JobRepository._instances, clear=True))
        self.enterContext(patch.dict(process_keeper.process_registry, clear=True))
        repo = job_repository.JobRepository(root / "jobs.db")
        self.enterContext(patch.object(job_repository, "get_job_repository", return_value=repo))
        trainer = process_keeper.submit_job("local", train, {"output_dir": str(root)})
        self.addCleanup(process_keeper.terminate_process, trainer.job_id)
        child = trainer.process
        await repo.add(
            UnifiedJob(
                job_id=trainer.job_id,
                job_type=JobType.LOCAL,
                provider="local",
                status="running",
                config_name="test",
                created_at=datetime.now(timezone.utc).isoformat(),
                metadata={"pid": child.pid},
                allocated_gpus=[0],
            )
        )

        with patch.object(system, "_signal_process_exit"):
            await system._initiate_shutdown_sequence(system.ShutdownOptions(), delay_seconds=0)
        self.assertIsNotNone(child.poll())
        stats = await LocalGPUAllocator().reconcile_on_startup()
        job = await repo.get(trainer.job_id)
        self.assertEqual(job.status, "cancelled", job.error_message)
        self.assertIsNone(job.error_message)
        self.assertIsNotNone(job.completed_at)
        self.assertIsNone(job.allocated_gpus)
        self.assertEqual(stats["orphaned"], 0)

    async def test_only_successful_stops_can_cancel_running_jobs(self):
        detached = Mock(keep_running_on_shutdown=True)
        exited = Mock(keep_running_on_shutdown=False, is_alive=Mock(return_value=False))
        running = Mock(keep_running_on_shutdown=False, is_alive=Mock(return_value=True))
        registry = {
            "detached": {"process": detached},
            "exited": {"process": exited},
            "failed-stop": {"process": running},
            "stopped": {"process": running},
        }
        repo = AsyncMock()
        with (
            patch.dict(process_keeper.process_registry, registry, clear=True),
            patch.object(process_keeper, "terminate_process", side_effect=lambda job_id: job_id == "stopped") as stop,
            patch.object(job_repository, "get_job_repository", return_value=repo),
        ):
            await system.terminate_local_jobs_for_shutdown()

        self.assertEqual([call.args[0] for call in stop.call_args_list], ["failed-stop", "stopped"])
        repo.update.assert_awaited_once()
        self.assertEqual(repo.update.await_args.args[0], "stopped")
        self.assertEqual(repo.update.await_args.kwargs["expected_status"], "running")


class ShutdownWorkerJobsTestCase(unittest.IsolatedAsyncioTestCase):
    async def test_shutdown_cancels_worker_groups_and_kubeflow_jobs(self):
        group = SimpleNamespace(
            job_id="group", provider="worker", status="training", metadata={"worker_ids": ["leader", "peer"]}
        )
        kubeflow_job = SimpleNamespace(job_id="kubeflow", provider="kubeflow")
        local = SimpleNamespace(job_id="local", provider="local")
        repo = AsyncMock()
        repo.list_active_training_jobs.return_value = [group, kubeflow_job, local]
        kubeflow = AsyncMock()
        leader, peer = asyncio.Queue(), asyncio.Queue()
        with (
            patch.object(job_repository, "get_job_repository", return_value=repo),
            patch.object(kubeflow_job_service, "get_kubeflow_job_service", return_value=kubeflow),
            patch.dict(worker_streams, {"leader": leader}, clear=True),
        ):
            with self.assertRaises(worker_manager.WorkerShutdownError):
                await worker_manager.cancel_worker_jobs_for_shutdown()
            repo.update.assert_not_awaited()
            kubeflow.cancel.assert_not_awaited()
            self.assertTrue(leader.empty())

            worker_streams["peer"] = peer
            await worker_manager.cancel_worker_jobs_for_shutdown()

        for queue in (leader, peer):
            self.assertEqual(queue.get_nowait(), {"type": "job_cancel", "job_id": "group"})
        repo.update.assert_awaited_once()
        self.assertEqual(repo.update.await_args.args[0], "group")
        self.assertEqual(repo.update.await_args.args[1]["status"], "cancelled")
        self.assertEqual(repo.update.await_args.kwargs["expected_status"], "training")
        kubeflow.cancel.assert_awaited_once_with("kubeflow")


class ReattachLocalJobTestCase(unittest.TestCase):
    def test_second_server_controls_the_same_trainer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    """
import os
import sys
import time
from pathlib import Path
from simpletuner.simpletuner_sdk.process_keeper import detach_training_processes, submit_job

def train(config):
    root = Path(config.output_dir)
    (root / "ready").touch()
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline and not config.should_abort():
        if config.consume_manual_checkpoint_request():
            print("Recovered checkpoint request", flush=True)
            (root / "checkpoint").touch()
        if config.consume_manual_validation_request():
            (root / "validation").touch()
        time.sleep(0.02)

root = Path(sys.argv[1])
submit_job("reattach-job", train, {"output_dir": str(root)})
deadline = time.monotonic() + 5
while not (root / "ready").exists():
    if time.monotonic() >= deadline:
        raise RuntimeError("trainer did not start")
    time.sleep(0.02)
detach_training_processes(root / "detached-training.json")
os._exit(0)
""",
                    directory,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            pid = json.loads((root / "detached-training.json").read_text())["reattach-job"]["pid"]
            self._verify_restarted_server(root, pid)

    def _verify_restarted_server(self, root: Path, pid: int):
        callback = callback_service.CallbackService(EventStore())
        callback_service._job_context.cache_clear()
        self.addCleanup(callback_service._job_context.cache_clear)
        with (
            patch.dict(os.environ, {"SIMPLETUNER_STATE_DIR": str(root)}),
            patch.dict(job_repository.JobRepository._instances, clear=True),
            patch.object(APIState, "state", {}),
            patch.object(APIState, "state_file", str(root / "api_state.json")),
            patch.object(APIState, "_state_file_initialised", True),
            patch.object(callback_service, "_default_service", callback),
        ):
            repo = job_repository.JobRepository(root / "cloud" / "jobs.db")
            job = UnifiedJob(
                job_id="reattach-job",
                job_type=JobType.LOCAL,
                provider="local",
                status="running",
                config_name="test",
                created_at=datetime.now(timezone.utc).isoformat(),
                metadata={"pid": pid, "orphaned": True},
            )
            allocator = LocalGPUAllocator()
            allocator._job_repo = repo
            asyncio.run(repo.add(job))
            with (
                patch.object(job_repository, "get_job_repository", return_value=repo),
                patch.object(
                    training_service, "_get_job_store", return_value=Mock(update_job=AsyncMock(side_effect=repo.update))
                ),
                create_router_client(training.router) as client,
            ):
                user = Mock(id=1, has_permission=Mock(return_value=True))
                client.app.dependency_overrides[training.get_current_user] = lambda: user
                try:
                    self.assertEqual(asyncio.run(allocator.reconcile_on_startup())["reattached"], 1)
                    self.assertEqual(process_keeper.get_process_pid(job.job_id), pid)
                    self.assertIn(job.job_id, process_keeper.list_processes(include_detached=False))
                    self.assertNotIn("orphaned", asyncio.run(repo.get(job.job_id)).metadata)
                    self.assertEqual(client.get("/api/training/status").json()["job_id"], job.job_id)
                    with patch.object(training_service, "start_training_job") as start_job:
                        asyncio.run(_autostart_training(job.config_name))
                        start_job.assert_not_called()

                    callback.handle_incoming(
                        {"type": "training.progress", "job_id": job.job_id, "progress": {"current": 42, "total": 100}}
                    )
                    _, runs = asyncio.run(callback.training_progress_since(-1, user))
                    self.assertEqual(runs[0]["progress"]["step"], 42)
                    self.assertTrue(runs[0]["is_local"])

                    for action in ("checkpoint", "validation"):
                        response = client.post(f"/api/training/{action}/run", params={"job_id": job.job_id})
                        self.assertEqual(response.status_code, 200, response.text)
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline and not all(
                        (root / action).exists() for action in ("checkpoint", "validation")
                    ):
                        time.sleep(0.05)
                    self.assertTrue((root / "checkpoint").exists())
                    self.assertTrue((root / "validation").exists())
                    self.assertIn("Recovered checkpoint request", asyncio.run(fetch_job_logs(job)))

                    response = client.post("/api/training/cancel", data={"job_id": job.job_id})
                    self.assertIn("data-local-training-cancelled", response.text)
                    self.assertFalse(process_keeper.list_processes()[job.job_id]["alive"])
                finally:
                    if process_keeper.list_processes().get(job.job_id, {}).get("alive"):
                        process_keeper.terminate_process(job.job_id)
                    with process_keeper.lock:
                        process_keeper.process_registry.pop(job.job_id, None)

    def test_reused_pid_is_not_attached(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "keep_running").touch()
            (root / "events.json").write_text(
                json.dumps([{"type": "state", "data": {"status": "completed"}}]), encoding="utf-8"
            )
            record = {"pid": os.getpid(), "created_at": 0, "ipc_dir": str(root)}
            self.assertEqual(process_keeper.reattach_training_process("reused-pid", record, lambda: None), "completed")
            self.assertNotIn("reused-pid", process_keeper.list_processes())
