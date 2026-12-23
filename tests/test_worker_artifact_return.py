import io
import tarfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException

from simpletuner.simpletuner_sdk.server.middleware.remote_access import RemoteAccessGate
from simpletuner.simpletuner_sdk.server.routes import workers
from simpletuner.simpletuner_sdk.server.routes.cloud import jobs
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
from simpletuner.simpletuner_sdk.server.services.worker_artifact_store import ArchiveConflict, install_worker_output
from simpletuner.worker_agent import WorkerAgent, WorkerConfig
from simpletuner.worker_artifacts import ARTIFACT_CHUNK_BYTES, return_worker_outputs


class WorkerOutputArchiveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.repository = JobRepository(self.root / "jobs.sqlite")
        self.job = UnifiedJob(
            job_id="job-archive",
            job_type=JobType.LOCAL,
            provider="worker",
            status="running",
            config_name="test",
            created_at=datetime.now(timezone.utc).isoformat(),
            user_id=7,
            metadata={"worker_id": "lead", "worker_ids": ["lead", "rank-1"], "config": {"return_worker_outputs": True}},
        )
        self.job.metadata["output_destination"] = {"kind": "return", "return_root": str(self.root.resolve() / "returned")}
        await self.repository.add(self.job)

        async def worker_for_token(token):
            if token not in {"lead", "rank-1"}:
                raise HTTPException(status_code=401)
            return SimpleNamespace(worker_id=token)

        self.enterContext(patch.object(workers, "validate_worker_token", side_effect=worker_for_token))
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=self.repository,
            )
        )
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_artifact_store.get_default_config_dir",
                return_value=self.root,
            )
        )
        self.enterContext(patch.object(jobs, "get_job_store", return_value=SimpleNamespace(get_job=self.repository.get)))
        self.app = FastAPI()
        self.app.state.remote_access_auth_required = True
        self.app.add_middleware(RemoteAccessGate)
        self.app.include_router(workers.router)
        self.app.include_router(jobs.router, prefix="/api/cloud")
        self.app.dependency_overrides[jobs.get_current_user] = lambda: SimpleNamespace(id=7)
        self.base_url = "http://orchestrator"
        self.transfer = f"/api/workers/job/{self.job.job_id}/output-archive/{uuid4().hex}"
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url=self.base_url)
        )

    async def test_streams_checkpoint_and_final_model_over_the_worker_connection(self):
        source = self.root / "outputs"
        checkpoint = source / "checkpoint-4"
        checkpoint.mkdir(parents=True)
        optimizer = b"weights" * (ARTIFACT_CHUNK_BYTES // 6)
        (checkpoint / "optimizer.bin").write_bytes(optimizer)
        (source / "model.safetensors").write_bytes(b"final model")
        (source / "link").symlink_to(self.root / "jobs.sqlite")
        chunks = []
        app = self.app

        class DropFirstAcknowledgement(httpx.ASGITransport):
            async def handle_async_request(self, request):
                response = await super().handle_async_request(request)
                if request.method == "PUT":
                    chunks.append(len(request.content))
                    if len(chunks) == 1:
                        await response.aclose()
                        raise httpx.ReadError("simulated lost acknowledgement", request=request)
                return response

        async_client = httpx.AsyncClient
        with patch(
            "simpletuner.worker_artifacts.httpx.AsyncClient",
            side_effect=lambda **kwargs: async_client(transport=DropFirstAcknowledgement(app=app), **kwargs),
        ):
            await return_worker_outputs(
                source, orchestrator=self.base_url, worker_token="lead", job_id=self.job.job_id, still_assigned=lambda: True
            )
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[:2], [ARTIFACT_CHUNK_BYTES, ARTIFACT_CHUNK_BYTES])
        self.assertTrue(all(chunk <= ARTIFACT_CHUNK_BYTES for chunk in chunks))

        self.app.state.remote_access_auth_required = False
        response = await self.client.get(f"/api/cloud/jobs/{self.job.job_id}/output-archive")
        self.assertEqual(response.status_code, 200)
        with tarfile.open(fileobj=io.BytesIO(response.content)) as archive:
            self.assertEqual(sorted(archive.getnames()), ["checkpoint-4/optimizer.bin", "model.safetensors"])
            self.assertEqual(archive.extractfile("checkpoint-4/optimizer.bin").read(), optimizer)
            self.assertEqual(archive.extractfile("model.safetensors").read(), b"final model")

        from simpletuner.simpletuner_sdk.server.routes.checkpoints import _list_checkpoints
        from simpletuner.simpletuner_sdk.server.services import worker_checkpoint_service

        output = self.root / "returned" / self.job.job_id
        self.assertEqual((output / "checkpoint-4" / "optimizer.bin").read_bytes(), optimizer)
        self.assertEqual((output / "model.safetensors").read_bytes(), b"final model")
        with patch.object(worker_checkpoint_service, "get_job_repository", return_value=self.repository):
            user = SimpleNamespace(id=7, has_permission=lambda _: False)
            listing = await _list_checkpoints("test", "step-desc", user, job_id=self.job.job_id, names_only=True)
            self.assertEqual(listing["source"], "returned")
            self.assertEqual(listing["checkpoints"], [{"name": "checkpoint-4", "step": 4}])

    def test_rejects_unsafe_archives_without_publishing_partial_files(self):
        output = self.root.resolve() / "returned"
        archive = self.root / "results.tar"
        for unsafe in ("../outside", "/absolute", "duplicate", "link"):
            with self.subTest(unsafe=unsafe):
                with tarfile.open(archive, "w") as files:
                    files.addfile(tarfile.TarInfo("duplicate"))
                    member = tarfile.TarInfo(unsafe)
                    if unsafe == "link":
                        member.type = tarfile.SYMTYPE
                        member.linkname = "../outside"
                    files.addfile(member)
                with self.assertRaises(ArchiveConflict):
                    install_worker_output(archive, output, self.job.job_id)
                self.assertFalse(list(output.iterdir()))

    async def test_cloudflare_archive_uses_signed_parts_and_the_same_receipt(self):
        from simpletuner.simpletuner_sdk.server.services import cloudflare_media
        from simpletuner.simpletuner_sdk.server.services.cloudflare_relay_bridge import CloudflareRelayBridge

        bridge = CloudflareRelayBridge()
        source = self.root / "model"
        source.mkdir()
        (source / "weights.bin").write_bytes(b"learned" * 700000)
        storage = Mock()
        storage.generate_presigned_url.return_value = "https://objects.test/blob"

        async def handle(request):
            if request.url.host == "objects.test":
                self.assertNotIn("X-Worker-Token", request.headers)
                self.assertNotIn("X-Relay-Token", request.headers)
                storage.get_object.return_value = {"Body": io.BytesIO(request.content)}
                return httpx.Response(200)
            self.assertEqual(request.headers["X-Relay-Token"], "relay")
            self.assertLess(len(request.content), 256)
            import json

            status, reply = await bridge._worker_request(
                {
                    "path": request.url.path.removeprefix("/api/workers/"),
                    "body": json.loads(request.content),
                    "worker_token": request.headers["X-Worker-Token"],
                }
            )
            return httpx.Response(status, json=reply)

        client = httpx.AsyncClient
        with (
            patch.object(cloudflare_media, "relay_bucket", return_value=(storage, "bound")),
            patch("httpx.AsyncClient", side_effect=lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs)),
        ):
            await return_worker_outputs(
                source,
                orchestrator="https://relay.test",
                worker_token="lead",
                relay_headers={"X-Relay-Token": "relay"},
                job_id=self.job.job_id,
                still_assigned=lambda: True,
            )
        result = await self.repository.get(self.job.job_id)
        self.assertEqual(
            (Path(result.metadata["output_directory"]) / "weights.bin").read_bytes(), (source / "weights.bin").read_bytes()
        )
        self.assertEqual(storage.delete_object.call_count, 2)

    async def test_private_incomplete_archive_cannot_finish_or_publish(self):
        lead = {"X-Worker-Token": "lead"}
        peer = {"X-Worker-Token": "rank-1"}
        self.assertEqual((await self.client.put(self.transfer, params={"offset": 0}, content=b"a")).status_code, 422)
        self.assertEqual(
            (await self.client.put(self.transfer, params={"offset": 0}, headers=peer, content=b"a")).status_code, 403
        )
        self.assertEqual(
            (await self.client.put(self.transfer, params={"offset": 0}, headers=lead, content=b"a")).status_code, 204
        )
        self.assertEqual(
            (await self.client.put(self.transfer, params={"offset": 0}, headers=lead, content=b"b")).status_code, 409
        )
        self.assertEqual((await self.client.post(self.transfer, headers=lead, json={"size": 2})).status_code, 409)
        completed = await self.client.post(
            f"/api/workers/job/{self.job.job_id}/status", headers=lead, json={"status": "completed"}
        )
        self.assertEqual(completed.status_code, 409)
        self.assertNotIn("worker_output_archive", (await self.repository.get(self.job.job_id)).metadata)
        self.assertEqual((await self.client.delete(self.transfer, headers=lead)).status_code, 204)
        self.assertFalse(list(self.root.rglob("*.part")))

    async def test_rejects_oversized_chunks_and_a_cancelled_job(self):
        lead = {"X-Worker-Token": "lead"}
        response = await self.client.put(
            self.transfer, params={"offset": 0}, headers=lead, content=bytes(ARTIFACT_CHUNK_BYTES + 1)
        )
        self.assertEqual(response.status_code, 413)
        await self.repository.update(self.job.job_id, {"status": "cancelled"})
        response = await self.client.put(self.transfer, params={"offset": 0}, headers=lead, content=b"bytes")
        self.assertEqual(response.status_code, 409)


class WorkerOutputMonitorTests(unittest.IsolatedAsyncioTestCase):
    async def test_archive_upload_precedes_completed_status_and_does_not_run_on_secondary_rank(self):
        for rank, should_upload in ((0, True), (1, False)):
            with self.subTest(rank=rank), TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "config.json").write_text('{"output_dir": "output"}')
                worker = WorkerAgent(WorkerConfig("https://orchestrator", "token", "worker", persistent=True))
                worker.current_job = {
                    "job_id": "test",
                    "config": {"return_worker_outputs": True},
                    "distributed": {"node_rank": rank},
                }
                worker.training_process = Mock(stdout=None, wait=Mock(return_value=0))
                worker._is_async_process = Mock(return_value=False)
                reported = []
                worker._report_job_status = AsyncMock(side_effect=lambda status, **_: reported.append(status))

                async def upload(*args, **kwargs):
                    self.assertTrue(kwargs["still_assigned"]())
                    reported.append("archived")

                with patch("simpletuner.worker_agent.return_worker_outputs", side_effect=upload):
                    await worker._monitor_training(root)
                self.assertEqual(reported, ["training", *(["archived"] if should_upload else []), "completed"])
