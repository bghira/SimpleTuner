import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from simpletuner.simpletuner_sdk import process_keeper
from simpletuner.simpletuner_sdk.server.routes import system
from simpletuner.simpletuner_sdk.server.routes.workers import worker_streams
from simpletuner.simpletuner_sdk.server.services import kubeflow_job_service, worker_manager
from simpletuner.simpletuner_sdk.server.services.cloud.storage import job_repository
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
                    patch.object(system, "_terminate_training_processes", return_value=1) as terminate,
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
