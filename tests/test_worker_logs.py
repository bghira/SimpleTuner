import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.services import worker_logs
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VastClient


class WorkerLogsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.jobs = JobRepository(directory / "jobs.db")
        self.enterContext(patch.object(worker_logs, "get_job_repository", return_value=self.jobs))
        self.worker = Worker("node", "GPU", WorkerType.PERSISTENT, WorkerStatus.OFFLINE, "", 7)
        self.user = User(7, "operator@example.org", "operator")
        self.worker.provider = "vast"
        self.worker.labels = {"vast_instance": "123"}

    async def add_job(self, job_id, owner, day, lead, tail, reporting_worker=None):
        await self.jobs.add(
            UnifiedJob(
                job_id,
                JobType.LOCAL,
                "worker",
                "completed",
                "train",
                f"2026-11-{day}T12:00:00Z",
                user_id=owner,
                metadata={"worker_id": lead},
            )
        )
        await self.jobs.update(job_id, {"status": "completed"}, worker_log_tail=tail, worker_id=reporting_worker)

    async def test_provider_then_latest_visible_submitted_snapshot(self):
        await self.add_job("legacy", 7, 10, "node", "old snapshot")
        await self.add_job("latest", 7, 11, "node", "submitted", "node")
        await self.add_job("different-node", 7, 12, "second", "another node", "second")
        await self.add_job("different-owner", 8, 13, "node", "private", "node")
        self.assertEqual(await self.jobs.latest_worker_log("second", 7), ("different-node", "another node"))
        self.assertEqual(await self.jobs.latest_worker_log("node", 8), ("different-owner", "private"))
        with patch.object(worker_logs.VastPoolProvider, "client", return_value=AsyncMock()) as factory:
            upstream = factory.return_value.worker_logs
            upstream.side_effect = ["provider", "", httpx.ReadTimeout("unavailable")]
            self.assertEqual((await worker_logs.get_worker_logs(self.worker, self.user))["logs"], "provider")
            for _ in range(2):
                self.assertEqual(
                    await worker_logs.get_worker_logs(self.worker, self.user),
                    {"source": "submitted", "logs": "submitted", "job_id": "latest"},
                )
            self.user.id = 8
            self.assertEqual((await worker_logs.get_worker_logs(self.worker, self.user))["logs"], "private")
            self.assertEqual(upstream.await_count, 3)
            upstream.assert_awaited_with(123, "node")
        await self.jobs.delete("latest")
        self.assertEqual(await self.jobs.latest_worker_log("node", 7), ("legacy", "old snapshot"))

    async def test_kubeflow_uses_bound_pod_and_submitted_logs(self):
        self.worker.provider = "kubeflow"
        self.worker.worker_type = WorkerType.EPHEMERAL
        self.worker.bound_job_id = "pod-job"
        job = UnifiedJob(
            "pod-job",
            JobType.LOCAL,
            "kubeflow",
            "running",
            "train",
            "2026-11-01T12:00:00Z",
            user_id=7,
            metadata={"worker_id": "node"},
        )
        await self.jobs.add(job)
        await self.jobs.record_worker_heartbeat("pod-job", "node", "heartbeat tail")
        service = AsyncMock()
        service.get_managed_job.return_value = job
        service.get_logs.side_effect = ["pod logs", ""]
        with patch.object(worker_logs, "get_kubeflow_job_service", return_value=service):
            self.assertEqual((await worker_logs.get_worker_logs(self.worker, self.user))["source"], "kubeflow")
            self.assertEqual((await worker_logs.get_worker_logs(self.worker, self.user))["logs"], "heartbeat tail")
            job.metadata["worker_id"] = "different-node"
            self.assertEqual((await worker_logs.get_worker_logs(self.worker, self.user))["source"], "submitted")
            service.get_managed_job.assert_awaited_with("pod-job")
            self.assertEqual(service.get_logs.await_count, 2)

    async def test_missing_vast_container_explains_instance_state_without_hiding_logs(self):
        instance = {
            "id": 123,
            "label": "node",
            "cur_state": "stopped",
            "intended_status": "stopped",
            "actual_status": "loading",
        }
        missing = "Error response from daemon: No such container: C.123"
        output = missing + "\n"

        def handler(request):
            if request.url.path == "/api/v1/instances/":
                return httpx.Response(200, json={"success": True, "instances": [instance], "next_token": None})
            if request.url.path == "/api/v0/instances/request_logs/123/":
                return httpx.Response(200, json={"success": True, "result_url": "https://example.test/log"})
            self.assertEqual(str(request.url), "https://example.test/log")
            return httpx.Response(206, text=output)

        client = httpx.AsyncClient
        with (
            patch.object(worker_logs.VastPoolProvider, "client", return_value=VastClient("test-token")),
            patch.object(
                httpx, "AsyncClient", side_effect=lambda **kw: client(transport=httpx.MockTransport(handler), **kw)
            ),
        ):
            result = await worker_logs.get_worker_logs(self.worker, self.user)
            self.assertIn("instance #123 is stopped", result["notice"])
            self.assertEqual(result["logs"], "")
            await self.add_job("last", 7, 11, "node", "saved output")
            result = await worker_logs.get_worker_logs(self.worker, self.user)
            self.assertEqual((result["source"], result["job_id"], result["logs"]), ("submitted", "last", "saved output"))
            self.assertIn("stopped", result["notice"])
            instance["intended_status"] = "running"
            self.assertIn("starting", (await worker_logs.get_worker_logs(self.worker, self.user))["notice"])
            instance.update(cur_state="running", actual_status="running")
            self.assertIn("Docker could not find", (await worker_logs.get_worker_logs(self.worker, self.user))["notice"])
            for output in (missing + "4", "trainer output\n" + missing):
                result = await worker_logs.get_worker_logs(self.worker, self.user)
                self.assertEqual(result, {"source": "vast", "logs": output, "job_id": None})

    async def test_vast_download_waits_for_container_output_without_forwarding_token(self):
        url = "https://s3.amazonaws.com/vast.ai/instance_logs/demo.log"
        downloads = iter([404, 206])

        def handler(request):
            if str(request.url) == url:
                self.assertNotIn("Authorization", request.headers)
                self.assertEqual(request.headers["Range"], "bytes=-50000")
                return httpx.Response(next(downloads), text="container output")
            self.assertEqual(request.headers["Authorization"], "Bearer test-token")
            if request.method == "GET":
                self.assertEqual(request.url.path, "/api/v1/instances/")
                return httpx.Response(
                    200, json={"success": True, "instances": [{"id": 123, "label": "node"}], "next_token": None}
                )
            self.assertEqual(request.url.path, "/api/v0/instances/request_logs/123/")
            self.assertEqual(json.loads(request.content), {"tail": "1000"})
            return httpx.Response(200, json={"success": True, "result_url": url})

        client = httpx.AsyncClient
        with patch.object(
            httpx, "AsyncClient", side_effect=lambda **kw: client(transport=httpx.MockTransport(handler), **kw)
        ):
            vast = VastClient("test-token")
            self.assertEqual(await vast.worker_logs(123, "node"), "container output")
            with self.assertRaisesRegex(ValueError, "matches this worker"):
                await vast.worker_logs(123, "another-node")
