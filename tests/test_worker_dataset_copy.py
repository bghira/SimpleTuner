import asyncio
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import FastAPI
from pydantic import ValidationError

from simpletuner import worker_dataset_copy as cache
from simpletuner.simpletuner_sdk.server.middleware.remote_access import RemoteAccessGate
from simpletuner.simpletuner_sdk.server.routes import datasets, workers
from simpletuner.simpletuner_sdk.server.services.cloud.storage import job_repository
from simpletuner.simpletuner_sdk.server.services.output_storage import DatasetCopyChoice, StorageConflict
from simpletuner.simpletuner_sdk.server.services.worker_dataset_copy import DatasetInventory, approved_inventory
from simpletuner.simpletuner_sdk.server.services.worker_disk import WorkerDiskEstimator
from simpletuner.simpletuner_sdk.server.services.worker_manager import WorkerManager
from simpletuner.worker_agent import WorkerAgent, WorkerConfig
from simpletuner.worker_artifacts import tar_chunks


class DatasetCopyTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(datasets, "_dataset_browse_scope", return_value=(str(self.root), False)))
        self.enterContext(patch.object(cache, "cache_root", return_value=self.root / "copies"))
        self.folder = self.root / "media"
        self.folder.mkdir()
        self.image = self.folder / "image.jpg"
        self.image.write_bytes(b"a" * 1048600)
        (self.folder / "image.txt").write_text("caption")
        (self.folder / "unrelated.txt").write_text("private")
        (self.folder / ".secret.jpg").write_bytes(b"secret")
        (self.folder / "settings.json").write_text("{}")
        self.data = [
            {"type": "local", "id": "main", "instance_data_dir": str(self.folder)},
            {"type": "local", "id": "other", "instance_data_dir": str(self.folder)},
            {"type": "aws", "id": "cloud", "instance_data_dir": "s3://bucket/data"},
            {"type": "local", "id": "skip", "disabled": True, "instance_data_dir": "/absent"},
        ]
        self.inventory = DatasetInventory(self.data, self.root)
        self.plan = {**self.inventory.plan(), "hours": 2}
        self.worker = SimpleNamespace(worker_id="worker", user_id=2, provider=None, gpu_info={"dataset_copy": True})
        self.config = WorkerConfig(
            orchestrator_url="https://example.test", worker_token="token", name="example", persistent=True
        )
        self.job = SimpleNamespace(
            job_id="job",
            upload_token=None,
            provider="worker",
            user_id=2,
            status="running",
            metadata={
                "worker_id": "worker",
                "worker_ids": ["worker", "second"],
                "config": {},
                "output_destination": {"kind": "return"},
                "dataloader": self.data,
                "dataset_copy": self.plan,
            },
        )
        self.enterContext(
            patch.object(
                job_repository, "get_job_repository", return_value=SimpleNamespace(get=AsyncMock(return_value=self.job))
            )
        )
        self.enterContext(
            patch.object(
                workers, "validate_worker_token", side_effect=lambda token: SimpleNamespace(worker_id=token, user_id=2)
            )
        )
        app = FastAPI()
        app.include_router(workers.router)
        app.state.remote_access_auth_required = True
        app.add_middleware(RemoteAccessGate)
        self.app = app

    async def fetch(self, worker="worker"):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url=self.config.orchestrator_url
        ) as client:
            return await client.get("/api/workers/job/job/dataset-copy", headers={"X-Worker-Token": worker})

    def lease(self):
        return cache.DatasetCopy(self.config.orchestrator_url, "worker", {**self.plan, "owner": 2})

    async def test_relay_stages_only_reviewed_inputs_and_keeps_tokens_off_storage(self):
        from unittest.mock import Mock

        from simpletuner.simpletuner_sdk.server.services import cloudflare_media
        from simpletuner.simpletuner_sdk.server.services.cloudflare_relay_bridge import CloudflareRelayBridge

        self.job.attempt = 1
        self.worker.session_id = "session"
        self.config.transport = "cloudflare"
        self.config.relay_url = "https://relay.test"
        self.config.relay_token = "relay-secret"
        self.config.worker_token = "worker"
        bridge = CloudflareRelayBridge()
        obj = io.BytesIO()
        storage = Mock()

        def upload(reader, bucket, key):
            self.assertEqual(bucket, "bound")
            self.assertTrue(key.startswith("transfers/job/dataset-copy/"))
            while data := reader.read(8192):
                obj.write(data)

        storage.upload_fileobj.side_effect = upload
        storage.generate_presigned_url.side_effect = ["https://storage.test/input", "https://storage.test/cleanup"]
        message = {"path": "job/job/dataset-copy", "worker_token": "worker"}
        with (
            patch.object(workers, "validate_worker_token", return_value=self.worker),
            patch.object(cloudflare_media, "relay_bucket", return_value=(storage, "bound")) as bucket,
        ):
            self.assertEqual((await bridge._worker_request(message))[0], 202)
            await asyncio.gather(*bridge._staging.values())
            code, signed = await bridge._worker_request(message)
            self.assertEqual(code, 200)
            bucket.assert_awaited_once_with(2, purpose="datasets")
        self.assertNotIn(b"private", obj.getvalue())
        calls = []

        def handler(request):
            calls.append(request.method)
            if request.url.host == "relay.test":
                self.assertEqual(request.headers["X-Relay-Token"], "relay-secret")
                return httpx.Response(200, json=signed)
            self.assertNotIn("X-Worker-Token", request.headers)
            self.assertNotIn("X-Relay-Token", request.headers)
            return httpx.Response(200, content=obj.getvalue() if request.method == "GET" else b"")

        lease = self.lease()
        client = httpx.Client(transport=httpx.MockTransport(handler))
        with patch("httpx.Client", return_value=client):
            result = lease.prepare(self.config, "job", self.data, lambda: False)
        self.assertEqual(calls, ["POST", "GET", "DELETE"])
        self.assertEqual((Path(result[0]["instance_data_dir"]) / "image.jpg").read_bytes(), self.image.read_bytes())
        lease.release()

    def test_budget_deduplicates_paths_and_only_counts_media_and_captions(self):
        estimate = WorkerDiskEstimator({"data_backend_config": self.data}, self.root, self.root).estimate(
            model_gb=20, trainable_millions=1
        )
        self.assertEqual(estimate["copy"]["count"], 2)
        self.assertEqual(estimate["copy"]["bytes"], 1048607)
        self.assertEqual(estimate["copy"]["slots"], {"0": 0, "1": 0})
        self.assertGreater(estimate["copy"]["buffer_bytes"], estimate["buffer_bytes"])
        self.assertEqual(estimate["transfer_bytes"], 0)
        self.assertEqual(estimate["copy"]["transfer_bytes"], self.plan["bytes"])
        self.assertEqual(estimate["copy"]["subtotal_bytes"] - estimate["subtotal_bytes"], self.plan["bytes"])
        for value in [0, -2, 3.5, True, 99999]:
            with self.assertRaises(ValidationError):
                DatasetCopyChoice(fingerprint=self.plan["fingerprint"], hours=value)

    async def test_assignment_owner_and_review_are_required(self):
        self.assertEqual((await self.fetch("outside")).status_code, 403)
        self.assertEqual((await self.fetch("second")).status_code, 200)
        self.job.user_id = 1
        self.assertEqual((await self.fetch()).status_code, 409)
        with self.assertRaisesRegex(StorageConflict, "owned"):
            await WorkerManager._submit_event(self.job, [self.worker])
        self.job.user_id = 2
        self.worker.gpu_info = {}
        with self.assertRaisesRegex(StorageConflict, "Update"):
            await WorkerManager._submit_event(self.job, [self.worker])
        self.job.status = "completed"
        self.assertEqual((await self.fetch()).status_code, 409)
        self.job.status = "running"
        del self.job.metadata["dataset_copy"]
        self.assertEqual((await self.fetch()).status_code, 409)
        self.assertNotIn("dataset_copy", await WorkerManager._submit_event(self.job, [self.worker]))

    async def test_changed_source_or_symlink_blocks_copy(self):
        original = self.plan["fingerprint"]
        self.image.write_bytes(b"changed")
        with self.assertRaises(StorageConflict):
            approved_inventory(self.data, original)
        self.assertEqual((await self.fetch()).status_code, 409)
        with self.assertRaises(OSError):
            b"".join(self.inventory.archive())
        self.image.unlink()
        self.image.symlink_to(self.folder / "image.txt")
        self.assertIsNone(DatasetInventory(self.data, self.root).plan())
        self.assertIsNone(DatasetInventory(self.data, self.root / "different", unrestricted=True).plan())

    def test_decision_copy_validates_targets_and_includes_only_referenced_media(self):
        row = {"state": {"load": 1}, "questions": {"accepted": {"type": "noul"}}, "images": ["image.jpg"]}
        path = self.folder / "decisions.jsonl"
        path.write_text(json.dumps(dict(row, targets={"accepted": False})))
        data = dict(self.data[0], dataset_type="decision")
        inventory = DatasetInventory([data], self.root)
        self.assertEqual(set(inventory.files), {"0/decisions.jsonl", "0/image.jpg"})
        self.assertEqual(inventory.plan()["count"], 2)
        path.write_text(json.dumps(row))
        self.assertIsNone(DatasetInventory([data], self.root).plan())

    def test_text_copy_includes_only_jsonl_and_referenced_media(self):
        shard = self.folder / "records"
        shard.mkdir()
        (self.folder / "unused.jpg").touch()
        (self.folder / "video.mp4").touch()
        row = {
            "prompt": "Describe",
            "completion": "A train",
            "images": ["image.jpg"],
            "videos": ["video.mp4"],
        }
        (shard / "cases.jsonl").write_text(json.dumps(row))
        data = [dict(self.data[0], dataset_type="text")]
        inventory = DatasetInventory(data, self.root)
        self.assertEqual(set(inventory.files), {"0/records/cases.jsonl", "0/image.jpg", "0/video.mp4"})
        self.assertEqual(inventory.plan()["count"], 3)
        self.assertEqual(inventory.media_counts[0], 1)
        destination = self.root / "worker"
        response = httpx.Response(200, content=b"".join(inventory.archive()))
        cache._unpack(response, destination, inventory.plan(), lambda: False)
        copied = DatasetInventory([dict(data[0], instance_data_dir=str(destination / "0"))], destination)
        self.assertEqual(set(copied.files), set(inventory.files))
        self.assertEqual(copied.size, inventory.size)
        self.image.unlink()
        self.assertIsNone(DatasetInventory(data, self.root).plan())
        (shard / "cases.jsonl").write_text(json.dumps({"text": "plain"}))
        self.assertEqual(DatasetInventory(data, self.root).plan()["count"], 1)

    def test_named_text_files_share_only_referenced_inputs(self):
        (self.folder / "other.jsonl").write_text(json.dumps({"text": "private"}))
        row = {
            "messages": [
                {"role": "user", "content": [{"type": "image", "image": "image.jpg"}]},
                {"role": "assistant", "content": "OK"},
            ]
        }
        (self.folder / "train.json").write_text(json.dumps([row]))
        (self.folder / "extra.csv").write_text("text\nlocal\n")
        data = [dict(self.data[0], dataset_type="text", record_file=name) for name in ("train.json", "extra.csv")]
        inventory = DatasetInventory(data, self.root)
        self.assertEqual(set(inventory.files), {"0/train.json", "0/image.jpg", "0/extra.csv"})
        self.assertEqual(inventory.media_counts[0], 2)
        self.assertIsNone(DatasetInventory([dict(data[0], record_file="../train.json")], self.root).plan())

    async def test_agent_downloads_before_start_and_preserves_authored_paths(self):
        event = await WorkerManager._submit_event(self.job, [self.worker])
        response = await self.fetch()
        response.raise_for_status()
        agent = WorkerAgent(self.config)
        agent.worker_id = "worker"
        self.addCleanup(agent._release_inputs)
        with (
            patch.object(agent, "_job_directory", return_value=self.root / "job"),
            patch.object(agent, "_report_job_status", AsyncMock()),
            patch("httpx.stream") as stream,
            patch("simpletuner.worker_agent.subprocess.Popen") as process,
            patch("asyncio.create_task", side_effect=lambda coro: coro.close()),
        ):
            stream.return_value.__enter__.return_value = response
            await agent._start_job(event)
            stream.assert_called_once_with(
                "GET",
                self.config.orchestrator_url + "/api/workers/job/job/dataset-copy",
                headers={"X-Worker-Token": "token"},
                timeout=60,
            )
            process.assert_called_once()
        config = json.loads((self.root / "job" / "config.json").read_text())
        materialized = json.loads(Path(config["data_backend_config"]).read_text())
        local = Path(materialized[0]["instance_data_dir"])
        self.assertNotEqual(local, self.folder)
        self.assertEqual(materialized[1]["instance_data_dir"], str(local))
        self.assertEqual(materialized[2:], self.data[2:])
        self.assertEqual(event["dataloader"][0]["instance_data_dir"], str(self.folder))
        self.assertEqual(agent._reported_datasets(agent.current_job, None), self.data)
        self.assertEqual(agent.current_job["launch_input"], event["launch_input"])
        self.assertEqual(sorted(p.name for p in local.iterdir()), ["image.jpg", "image.txt"])
        self.assertEqual((local / "image.jpg").read_bytes(), self.image.read_bytes())
        cache.expire_dataset_copies()
        self.assertTrue(local.exists())
        agent._release_inputs()
        lease = self.lease()
        with patch("httpx.stream") as stream:
            lease.prepare(self.config, "reuse", self.data, lambda: False)
            stream.assert_not_called()
            lease.release()
        deadline = cache._expires(lease.directory)
        with patch.object(cache.time, "time", return_value=deadline - 1):
            cache.expire_dataset_copies()
            self.assertTrue(local.exists())
        with patch.object(cache.time, "time", return_value=deadline + 1):
            cache.expire_dataset_copies()
        self.assertFalse(local.exists())
        self.assertTrue(self.image.exists())

    async def test_cancel_during_copy_stops_before_training(self):
        event = await WorkerManager._submit_event(self.job, [self.worker])
        agent = WorkerAgent(self.config)
        agent.worker_id = "worker"
        reading = threading.Event()

        def stalled(lease, config, job_id, datasets, cancelled):
            reading.set()
            for _ in range(300):
                if cancelled():
                    raise InterruptedError("Cancelled")
                threading.Event().wait(0.01)
            self.fail("The agent did not process cancellation")

        with (
            patch.object(agent, "_job_directory", return_value=self.root / "job"),
            patch.object(agent, "_report_job_status", AsyncMock()) as status,
            patch.object(cache.DatasetCopy, "prepare", stalled),
            patch("simpletuner.worker_agent.subprocess.Popen") as process,
        ):
            await agent._handle_sse_line("data: " + json.dumps(event))
            self.assertTrue(await asyncio.to_thread(reading.wait, 3))
            await agent._handle_sse_line('data: {"type":"job_cancel","job_id":"job"}')
            process.assert_not_called()
            status.assert_awaited_once_with("cancelled")
        self.assertIsNone(agent.current_job)

    async def test_reuse_resets_expiry_and_worker_changes_force_download(self):
        lease = self.lease()
        response = await self.fetch()
        with patch("httpx.stream") as stream:
            stream.return_value.__enter__.return_value = response
            lease.prepare(self.config, "job", self.data, lambda: False)
            lease.release()
            deadline = cache._expires(lease.directory)
            self.assertAlmostEqual(deadline - cache.time.time(), 7200, delta=5)
            (lease.directory / "0" / "image.txt").write_text("edited on worker")
            lease.prepare(self.config, "job", self.data, lambda: False)
            self.assertEqual(stream.call_count, 2)
            self.assertEqual((lease.directory / "0" / "image.txt").read_text(), "caption")
            with patch.object(cache.time, "time", return_value=deadline + 30):
                cache.expire_dataset_copies()
                self.assertTrue(lease.directory.exists())
                lease.release()
                self.assertAlmostEqual(cache._expires(lease.directory), deadline + 7230, delta=1)

    def test_bad_downloads_never_leave_partial_inputs(self):
        for name in ("../escape", "0/../../escape", "0/short", "/absolute"):
            payload = b"".join(tar_chunks([(name, 1, io.BytesIO(b"x"))]))
            lease = self.lease()
            with patch("httpx.stream") as stream:
                stream.return_value.__enter__.return_value = httpx.Response(
                    200, request=httpx.Request("GET", "https://example.test"), content=payload
                )
                with self.assertRaises(ValueError):
                    lease.prepare(self.config, "job", self.data, lambda: False)
            self.assertFalse(lease.directory.exists())
            self.assertFalse(lease.lock.is_locked)
        self.assertFalse((self.root / "copies" / "escape").exists())
