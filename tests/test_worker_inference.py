"""Exercise the inference handoff without launching a model."""

import asyncio
import hashlib
import io
import os
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import HTTPException

from simpletuner import worker_inference as agent
from simpletuner.helpers.utils.checkpoint_manager import CheckpointManager
from simpletuner.model_cache import CacheAction, model_cache
from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.routes import checkpoints
from simpletuner.simpletuner_sdk.server.routes import worker_inference as remote
from simpletuner.simpletuner_sdk.server.routes import workers
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository


class WorkerInferenceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, HF_HUB_CACHE=str(self.root / "hub")))
        self.enterContext(patch.dict(WorkerRepository._instances, clear=True))
        self.enterContext(patch.dict(remote.active, clear=True))
        self.repo = WorkerRepository(self.root / "workers.db")
        self.enterContext(patch.object(remote, "get_worker_repository", return_value=self.repo))
        self.user = SimpleNamespace(id=1, has_permission=lambda _: True)
        self.stream = workers.WorkerStream(None, checkpoint_inference=True)
        self.enterContext(patch.dict(workers.worker_streams, {"gpu": self.stream}, clear=True))
        self.worker = Worker("gpu", "Test GPU", WorkerType.PERSISTENT, WorkerStatus.IDLE, "hash", self.user.id)
        await self.repo.create_worker(self.worker)
        self.checkpoint = self.root / "checkpoint-50"
        self.checkpoint.mkdir()
        (self.checkpoint / "training_state.json").write_text('{"global_step":50}')
        (self.checkpoint / "model.safetensors").write_bytes(b"weights")
        manager = CheckpointManager(str(self.root))
        manager.write_manifest(str(self.checkpoint))
        manager.write_guard(str(self.checkpoint))
        config = {
            "pretrained_model_name_or_path": "org/base",
            "validation_prompt": "test",
            "validation_resolution": "512",
            "hub_token": "private",
            "publishing_config": {"secret": "private"},
            "data_backend_config": "private",
        }
        self.enterContext(patch.object(remote.service, "_load_environment", return_value=(config, self.root)))
        self.request = checkpoints.StartInferenceRequest(
            environment="test", worker_id="gpu", checkpoint_names=["checkpoint-50"]
        )

    async def check(self, access="cached"):
        task = asyncio.create_task(remote.check(self.user, "gpu", "test"))
        message = await asyncio.wait_for(self.stream.get(), 2)
        reply = remote.ProbeResult(request_id=message["request_id"], access=access, gbps=0.5)
        with self.assertRaises(HTTPException):
            await remote.probe_reply(reply, SimpleNamespace(worker_id="other"))
        await remote.probe_reply(reply, self.worker)
        return await task

    async def test_dispatch_during_local_training_and_reuse_worker_snapshot(self):
        self.assertEqual((await self.check())["gbps"], 0.5)
        with patch.object(remote.service, "local_start_blocker", return_value="busy"):
            state = await checkpoints.start_inference(self.request, self.user)
        session = state["session_id"]
        event = self.stream.get_nowait()
        self.assertEqual(event["job_id"], session)
        self.assertNotIn("private", str(event))
        self.assertEqual(state["status"], "transferring")
        with self.assertRaises(HTTPException) as conflict:
            await checkpoints.start_inference(self.request.model_copy(update={"worker_id": None}), self.user)
        self.assertEqual(conflict.exception.status_code, 409)
        self.assertFalse(await self.repo.reserve_group(["gpu"], "training"))
        assigned = await self.repo.get_worker("gpu")
        with self.assertRaises(HTTPException):
            await remote._assigned(session, SimpleNamespace(worker_id="other", current_job_id=session))
        run = await remote._assigned(session, assigned)
        with self.assertRaises(HTTPException):
            await remote.checkpoint_file(-1, run)

        def serve(request):
            return httpx.Response(200, content=run.files[int(request.url.path.split("/")[-1])].read_bytes())

        with httpx.Client(base_url="http://worker.test", transport=httpx.MockTransport(serve)) as client:

            def install():
                return agent._cache_checkpoint(
                    client,
                    session,
                    self.checkpoint.name,
                    list(enumerate(event["manifest"])),
                    threading.Event(),
                    received.append,
                )

            received = []
            path, hit = await asyncio.to_thread(install)
            self.assertFalse(hit)
            self.assertEqual(sum(received), state["transfer_total"])
            self.assertEqual((path / "model.safetensors").read_bytes(), b"weights")
            received.clear()
            self.assertEqual(await asyncio.to_thread(install), (path, True))
            self.assertFalse(received)
            self.assertEqual(model_cache(CacheAction())["revisions"][0]["model"], "simpletuner-local/checkpoints")
            (path / "model.safetensors").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                await asyncio.to_thread(install)

        await remote.report(remote.Progress(status="returning"), run)
        media = b"example output"
        metadata = dict(filename="test.png", checkpoint=self.checkpoint.name, sha256=hashlib.sha256(media).hexdigest())
        with self.assertRaises(HTTPException):
            remote._save_output(run, io.BytesIO(media), dict(metadata, filename="../test.png"))
        remote._save_output(run, io.BytesIO(media), metadata)
        await remote.report(remote.Progress(status="completed"), run)
        self.assertNotIn(session, remote.active)
        result = remote.service.status("test", session)
        self.assertEqual(result["latest_output"]["filename"], "test.png")
        self.assertEqual(remote.service.history("test", page=1, page_size=24)["total"], 1)

    def test_worker_checks_access_to_the_configured_revision_on_cache_miss(self):
        from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError

        with (
            patch("huggingface_hub.snapshot_download", side_effect=LocalEntryNotFoundError("not cached")),
            patch("huggingface_hub.HfApi") as api,
        ):
            self.assertEqual(agent._access("org/model", "v2"), "accessible")
            api.return_value.auth_check.assert_called_once_with("org/model")
            api.return_value.model_info.assert_called_once_with("org/model", revision="v2", timeout=agent.IO_TIMEOUT)
            denied = httpx.Response(403, request=httpx.Request("GET", "https://hub.test/auth-check"))
            api.return_value.auth_check.side_effect = GatedRepoError("denied", response=denied)
            self.assertEqual(agent._access("org/model", "v2"), "unavailable")

    async def test_scope_busy_and_access_checks(self):
        self.assertEqual(await remote.targets(SimpleNamespace(id=2, has_permission=lambda _: True)), {})
        self.assertEqual(await remote.targets(SimpleNamespace(id=1, has_permission=lambda _: False)), {})
        self.stream.checkpoint_inference = False
        self.assertEqual(await remote.targets(self.user), {})
        self.stream.checkpoint_inference = True
        with self.assertRaises(HTTPException):
            await self.check("unavailable")
        with self.assertRaises(HTTPException):
            await checkpoints.start_inference(self.request, self.user)
        await self.check()
        await self.repo.reserve_group(["gpu"], "other")
        with self.assertRaises(HTTPException):
            await checkpoints.start_inference(self.request, self.user)
        self.assertTrue(self.stream.empty())

    async def test_cancel_is_bound_to_user_environment_and_assignment(self):
        await self.check()
        result = await checkpoints.start_inference(self.request, self.user)
        session = result["session_id"]
        self.stream.get_nowait()
        with self.assertRaises(HTTPException):
            remote.cancel(SimpleNamespace(id=2), "test", session)
        with self.assertRaises(HTTPException):
            remote.cancel(self.user, "other", session)
        self.assertEqual(remote.cancel(self.user, "test", session)["status"], "cancelling")
        self.assertEqual(self.stream.get_nowait(), {"type": "job_cancel", "job_id": session})
        await remote.report(remote.Progress(status="running"), remote.active[session])
        self.assertEqual(remote.current(self.user, "test")["status"], "cancelling")
        await remote.report(remote.Progress(status="cancelled"), remote.active[session])
        self.assertIsNone(remote.current(self.user, "test"))
        self.assertEqual(remote.service.status("test", session)["status"], "cancelled")

    async def test_disconnect_ends_session(self):
        await self.check()
        state = await checkpoints.start_inference(self.request, self.user)
        remote.disconnect(self.stream)
        self.assertIsNone(remote.current(self.user, "test"))
        self.assertEqual(remote.service.status("test", state["session_id"])["status"], "failed")

    async def test_idle_heartbeat_cannot_steal_a_reservation_but_reconciles_a_lost_result(self):
        await self.check()
        state = await checkpoints.start_inference(self.request, self.user)
        worker = await self.repo.get_worker("gpu")
        self.assertTrue(remote.holds_worker(worker, None))
        self.assertTrue(remote.holds_worker(worker, "earlier"))
        self.assertFalse(remote.holds_worker(worker, state["session_id"]))
        self.assertIsNone(remote.current(self.user, "test"))
        self.assertEqual(remote.service.status("test", state["session_id"])["status"], "failed")

    async def test_bad_download_is_not_installed(self):
        _, manifest = remote._plan(self.root, [self.checkpoint.name])
        transport = httpx.MockTransport(lambda _: httpx.Response(200, content=b"wrong"))
        with httpx.Client(base_url="http://worker.test", transport=transport) as client:
            with self.assertRaisesRegex(ValueError, "checksum"):
                await asyncio.to_thread(
                    agent._cache_checkpoint,
                    client,
                    "session",
                    self.checkpoint.name,
                    list(enumerate(manifest)),
                    threading.Event(),
                    lambda _: None,
                )
        self.assertFalse(model_cache(CacheAction())["revisions"])

    async def test_symlink_is_rejected_before_reservation(self):
        await self.check()
        path = self.checkpoint / "model.safetensors"
        path.rename(self.root / "external")
        path.symlink_to(self.root / "external")
        with self.assertRaises(HTTPException):
            await checkpoints.start_inference(self.request, self.user)
        self.assertIsNone((await self.repo.get_worker("gpu")).current_job_id)
