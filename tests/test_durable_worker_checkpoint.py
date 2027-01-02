"""Check the durable worker checkpoint handoff from request through restore."""

import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import uuid4

import httpx
from fastapi import HTTPException

from simpletuner.helpers.publishing.providers.s3 import S3PublishingProvider
from simpletuner.helpers.utils.checkpoint_manager import CHECKPOINT_MANIFEST_FILENAME, CheckpointManager
from simpletuner.simpletuner_sdk.server.routes import workers
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
from simpletuner.simpletuner_sdk.server.services.worker_checkpoint_service import request_durable_worker_checkpoint
from simpletuner.train import _configure_manual_triggers
from simpletuner.worker_agent import WorkerAgent, WorkerConfig
from simpletuner.worker_checkpoint import checkpoint_receipt_path


class DurableWorkerCheckpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.jobs = JobRepository(self.root / "jobs.db")
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_checkpoint_service.get_job_repository",
                return_value=self.jobs,
            )
        )
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=self.jobs,
            )
        )
        self.worker = SimpleNamespace(
            worker_id="worker-1", session_id=uuid4().hex, gpu_info={"durable_worker_checkpoints": True}
        )
        self.enterContext(patch.object(workers, "validate_worker_token", new=AsyncMock(return_value=self.worker)))
        self.job = UnifiedJob(
            "job-1",
            JobType.LOCAL,
            "worker",
            "running",
            "test",
            datetime.now(timezone.utc).isoformat(),
            metadata={"worker_id": self.worker.worker_id},
        )
        self.signal = self.root / "triggers.json"
        self.signal.write_text("{}")

    async def test_request_through_trainer_and_agent_can_restore_on_another_worker(self):
        await self._exercise_handoff(managed=False)

    async def test_managed_handoff_reuses_one_verified_upload(self):
        await self._exercise_handoff(managed=True)

    async def _exercise_handoff(self, *, managed):
        root = "s3://checkpoints/runs/job-1"
        if managed:
            self.job.metadata["output_destination"] = {"kind": "s3", "checkpoints": True, "uri": root}
        await self.jobs.add(self.job)
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example", "worker-token", "worker-1", persistent=True))
        agent.current_job = {"job_id": self.job.job_id}
        agent.training_process = Mock()
        agent.training_process.poll.return_value = None
        agent._signal_file = self.signal

        async def deliver(_worker_id, event):
            await agent._handle_sse_line(f"data: {json.dumps(event)}")
            return True

        with (
            patch.object(workers, "push_to_worker", side_effect=deliver),
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
                return_value=SimpleNamespace(get_worker=AsyncMock(return_value=self.worker)),
            ),
        ):
            request_id = await request_durable_worker_checkpoint(self.job.job_id, self.worker.worker_id)
            self.assertEqual(await request_durable_worker_checkpoint(self.job.job_id, self.worker.worker_id), request_id)

        self.assertNotIn("last_durable_checkpoint", (await self.jobs.get(self.job.job_id)).metadata)
        signal = {"durable_checkpoint": request_id}
        if managed:
            signal["checkpoint_base_uri"] = root
        self.assertEqual(json.loads(self.signal.read_text()), signal)

        stored = {}
        boto = MagicMock()
        client = boto.session.Session.return_value.client.return_value
        client.upload_file.side_effect = lambda file, bucket, key: stored.__setitem__((bucket, key), Path(file).read_bytes())
        client.get_object.side_effect = lambda Bucket, Key: {"Body": io.BytesIO(stored[(Bucket, Key)])}
        client.download_file.side_effect = lambda bucket, key, file: Path(file).write_bytes(stored[(bucket, key)])
        client.get_paginator.return_value.paginate.side_effect = lambda Bucket, Prefix: [
            {
                "Contents": [
                    {"Key": k, "Size": len(v)} for (b, k), v in stored.items() if b == Bucket and k.startswith(Prefix)
                ]
            }
        ]
        config = {"bucket": "checkpoints", "provider": "s3"}
        if managed:
            config.update(base_path="runs/job-1", managed_credentials=True, checkpoints=True, endpoint_url="https://r2.test")
        credentials = {"SIMPLETUNER_OUTPUT_ACCESS_KEY": "test", "SIMPLETUNER_OUTPUT_SECRET_KEY": "test"}
        with patch.dict(sys.modules, {"boto3": boto}), patch.dict("os.environ", credentials):
            provider = S3PublishingProvider(config)

        checkpoint = self.root / "checkpoint-5"
        checkpoint.mkdir()
        (checkpoint / "training_state.json").write_text('{"global_step": 5}')
        (checkpoint / "model.safetensors").write_bytes(b"test-weights")
        (checkpoint / "optimizer.bin").write_bytes(b"test-optimizer")
        manager = CheckpointManager(str(self.root))
        manager.write_manifest(str(checkpoint))
        manager.write_guard(str(checkpoint))

        trainer = SimpleNamespace(
            accelerator=SimpleNamespace(is_main_process=True, num_processes=1),
            publishing_manager=SimpleNamespace(providers=[provider]),
            state={"global_step": 5},
        )
        trainer.register_manual_checkpoint_trigger = lambda handler: setattr(trainer, "should_checkpoint", handler)
        trainer.register_manual_validation_trigger = Mock()
        trainer.register_worker_checkpoint_hook = lambda hook: setattr(trainer, "finish_checkpoint", hook)
        with patch.dict(
            "os.environ",
            {
                "SIMPLETUNER_WORKER_STATUS_URL": "https://orchestrator.example",
                "SIMPLETUNER_ACCELERATE_SIGNAL_FILE": str(self.signal),
            },
        ):
            _configure_manual_triggers(trainer)
            self.assertTrue(trainer.should_checkpoint())
            if managed:
                provider.publish(checkpoint, metadata={"artifact_stage": "checkpoint"})
            trainer.finish_checkpoint(str(checkpoint))
            self.assertFalse(trainer.should_checkpoint())

        payload = json.loads(checkpoint_receipt_path(self.signal, request_id).read_text())
        self.assertEqual(payload["step"], 5)
        self.assertEqual(client.upload_file.call_count, 4)
        if managed:
            self.assertEqual(payload["uri"], root + "/checkpoint-5")
            self.assertTrue(all(key.startswith("runs/job-1/checkpoint-5/") for _, key in stored))
        else:
            self.assertIn(f"/worker-checkpoints/{request_id}/", payload["uri"])
        self.assertTrue(next(reversed(stored))[1].endswith(CHECKPOINT_MANIFEST_FILENAME))

        async def report(url, *, headers, json, timeout):
            request = httpx.Request("POST", url)
            self.assertEqual(headers["X-Worker-Token"], "worker-token")
            await workers.return_durable_checkpoint(
                self.job.job_id, workers.DurableCheckpointReceipt(**json), "worker-token"
            )
            return httpx.Response(200, request=request)

        async_client = MagicMock()
        async_client.return_value.__aenter__.return_value.post.side_effect = report
        with patch("simpletuner.worker_agent.httpx.AsyncClient", async_client):
            await agent._report_durable_checkpoint()
        self.assertEqual(json.loads(self.signal.read_text())["accepted_checkpoint"], request_id)

        record = (await self.jobs.get(self.job.job_id)).metadata["last_durable_checkpoint"]
        self.assertEqual(record["receipt"], payload)
        fresh = self.root / "replacement" / checkpoint.name
        key = provider.resolve_key_prefix(payload["uri"])
        provider.download_checkpoint(key_prefix=key, local_dir=fresh, manifest_filename=CHECKPOINT_MANIFEST_FILENAME)
        self.assertEqual(CheckpointManager(str(fresh.parent)).validate_checkpoint(fresh.name), (True, None))
        self.assertEqual((fresh / "optimizer.bin").read_bytes(), b"test-optimizer")

        if managed:
            stored["checkpoints", key + "/optimizer.bin"] = b"short"
            with self.assertRaisesRegex(ValueError, "incomplete member"):
                provider.published_checkpoint_uri(checkpoint, root, 5)
            stored["checkpoints", key + "/" + CHECKPOINT_MANIFEST_FILENAME] = b"{}"
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                provider.published_checkpoint_uri(checkpoint, root, 5)
            with self.assertRaisesRegex(ValueError, "not published"):
                provider.published_checkpoint_uri(checkpoint, root, 6)

    async def test_shared_receipt_requires_exact_managed_job_path_and_active_request(self):
        root = "s3://checkpoints/runs/job-1"
        self.job.metadata["output_destination"] = {"kind": "s3", "uri": root, "checkpoints": True}
        await self.jobs.add(self.job)
        current = uuid4().hex
        await self.jobs.record_worker_checkpoint(self.job.job_id, self.worker.worker_id, 1, current, self.worker.session_id)
        for request_id, target, status in [
            (current, root + "0", 422),
            (current, "s3://another/runs/job-1", 422),
            (uuid4().hex, root, 409),
        ]:
            with self.subTest(target=target), self.assertRaises(HTTPException) as error:
                receipt = workers.DurableCheckpointReceipt(request_id=request_id, uri=target + "/checkpoint-5", step=5)
                await workers.return_durable_checkpoint(self.job.job_id, receipt, "worker-token")
            self.assertEqual(error.exception.status_code, status)
        self.assertNotIn("last_durable_checkpoint", (await self.jobs.get(self.job.job_id)).metadata)

    async def test_accepts_only_the_active_request_and_keeps_last_success_after_failure(self):
        await self.jobs.add(self.job)
        worker_id, session = self.worker.worker_id, self.worker.session_id
        request_id, next_id = uuid4().hex, uuid4().hex
        self.assertTrue(await self.jobs.record_worker_checkpoint(self.job.job_id, worker_id, 1, request_id, session))
        self.assertFalse(await self.jobs.record_worker_checkpoint(self.job.job_id, worker_id, 1, next_id, session))
        uri = f"s3://checkpoints/worker-checkpoints/{request_id}/checkpoint-5"
        receipt = workers.DurableCheckpointReceipt(request_id=request_id, uri=uri, step=5)

        original_session = self.worker.session_id
        self.worker.session_id = uuid4().hex
        with self.assertRaises(HTTPException) as error:
            await workers.return_durable_checkpoint(self.job.job_id, receipt, "worker-token")
        self.assertEqual(error.exception.status_code, 409)
        self.worker.session_id = original_session
        for _ in range(2):
            await workers.return_durable_checkpoint(self.job.job_id, receipt, "worker-token")
        self.assertTrue(await self.jobs.record_worker_checkpoint(self.job.job_id, worker_id, 1, next_id, session))
        await workers.return_durable_checkpoint(
            self.job.job_id, workers.DurableCheckpointReceipt(request_id=next_id, error="ConnectionError"), "worker-token"
        )
        state = (await self.jobs.get(self.job.job_id)).metadata
        self.assertEqual(state["last_durable_checkpoint"]["receipt"], {"uri": uri, "step": 5})
        self.assertEqual(state["durable_checkpoint"]["receipt"], {"error": "ConnectionError"})
        await self.jobs.update(self.job.job_id, {"status": "cancelled"})
        with self.assertRaises(HTTPException):
            await workers.return_durable_checkpoint(self.job.job_id, receipt, "worker-token")

    def test_checkpoint_publish_failure_does_not_write_remote_manifest(self):
        checkpoint = self.root / "checkpoint-1"
        checkpoint.mkdir()
        (checkpoint / "training_state.json").write_text('{"global_step": 1}')
        (checkpoint / "model.safetensors").write_bytes(b"test-weights")
        manager = CheckpointManager(str(self.root))
        manager.write_manifest(str(checkpoint))
        manager.write_guard(str(checkpoint))
        boto = MagicMock()
        client = boto.session.Session.return_value.client.return_value
        client.upload_file.side_effect = OSError("unavailable")
        with patch.dict(sys.modules, {"boto3": boto}):
            provider = S3PublishingProvider({"bucket": "checkpoints"})
            with self.assertRaises(OSError):
                provider.publish_checkpoint(checkpoint, request_id=uuid4().hex)
        self.assertFalse(any(CHECKPOINT_MANIFEST_FILENAME in call.args[2] for call in client.upload_file.call_args_list))
