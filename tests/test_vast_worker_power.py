import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.routes import workers
from simpletuner.simpletuner_sdk.server.routes.cloud import vast
from simpletuner.simpletuner_sdk.server.routes.queue import submit_worker_job
from simpletuner.simpletuner_sdk.server.routes.training import list_launch_workers
from simpletuner.simpletuner_sdk.server.services import worker_manager, worker_repository
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth import user_store
from simpletuner.simpletuner_sdk.server.services.cloud.pool_providers import VastPoolProvider
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VAST_IMAGE_PREFIX, VastClient, worker_environment
from simpletuner.simpletuner_sdk.server.services.worker_credentials import hash_token


class VastWorkerPowerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.repo = worker_repository.WorkerRepository(root / "workers.db")
        self.jobs = AsyncJobStore(root)
        await self.jobs._ensure_initialized()
        self.addAsyncCleanup(self.jobs.close)
        self.user = SimpleNamespace(id=7, is_active=True, has_permission=lambda scope: True)
        self.worker = Worker(
            "vast-7-test",
            "Vast #31",
            WorkerType.PERSISTENT,
            WorkerStatus.OFFLINE,
            hash_token("worker-secret"),
            7,
            provider="vast",
            labels={"vast_instance": "42", "vast_host": "31"},
        )
        await self.repo.create_worker(self.worker)
        self.enterContext(patch.dict(workers.worker_streams, {}, clear=True))
        self.enterContext(patch.object(worker_repository, "get_worker_repository", return_value=self.repo))
        users = self.enterContext(patch.object(user_store, "UserStore"))
        users.return_value.get_user = AsyncMock(return_value=self.user)
        self.manager = self.new_manager()
        self.enterContext(patch.object(worker_manager, "get_worker_manager", side_effect=lambda: self.manager))
        self.enterContext(patch.object(VastPoolProvider, "client", return_value=VastClient("test")))
        self.instance = {
            "id": 42,
            "label": self.worker.worker_id,
            "cur_state": "stopped",
            "intended_status": "stopped",
            "actual_status": "loading",
            "extra_env": list(worker_environment(self.worker.worker_id, "worker-secret", "https://example.test").items()),
            "image_uuid": VAST_IMAGE_PREFIX + "5.1.0-cu132-vast.1",
        }
        self.actions = []
        self.decline = False
        self.refusal = None
        self.http_client = client = httpx.AsyncClient
        self.enterContext(
            patch.object(
                httpx, "AsyncClient", side_effect=lambda **kw: client(transport=httpx.MockTransport(self.vast), **kw)
            )
        )

    def new_manager(self):
        manager = worker_manager.WorkerManager(self.repo, self.jobs, AsyncMock())
        manager.remote_access = SimpleNamespace(advertised_url="https://example.test", awaiting_reconnect=lambda *_: False)
        return manager

    def vast(self, request):
        self.assertEqual(request.url.path, "/api/v0/instances/42/")
        if request.method == "GET":
            return httpx.Response(200, json={"instances": self.instance})
        self.assertEqual(request.method, "PUT")
        state = json.loads(request.content)["state"]
        self.actions.append(state)
        if self.refusal is not None:
            return self.refusal
        if self.decline:
            return httpx.Response(200, json={"success": False})
        self.instance.update(cur_state=state, intended_status=state)
        return httpx.Response(200, json={"success": True})

    async def submit(self, name="sdxl-test"):
        return await submit_worker_job(name, {}, self.user, target_worker_id=self.worker.worker_id, on_demand_instance="42")

    def image_api(self, update):
        from fastapi import FastAPI

        app = FastAPI()
        app.include_router(vast.router)
        app.state.remote_access = self.manager.remote_access
        app.dependency_overrides[vast.manage_workers] = lambda: self.user
        app.dependency_overrides[vast.check_vast_access] = lambda: self.user
        self.enterContext(patch.object(vast, "get_worker_repository", return_value=self.repo))
        self.enterContext(patch.object(vast, "get_vast_client", return_value=VastClient("test")))
        self.enterContext(patch.object(vast, "_worker_tags", return_value=["5.1.0-cu132-vast.1", "5.1.1-cu132-vast.1"]))

        async def handler(request):
            if request.url.path != "/api/v0/instances/update_template/42/":
                return self.vast(request)
            self.assertEqual(request.method, "PUT")
            worker = await self.repo.get_worker(self.worker.worker_id)
            self.assertTrue(worker.drain_requested)
            data = json.loads(request.content)
            self.instance.update(image_uuid=data["image"], extra_env=list(data["env"].items()))
            return await update(data)

        httpx.AsyncClient.side_effect = lambda **kw: self.http_client(transport=httpx.MockTransport(handler), **kw)
        client = self.http_client(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(client.aclose)
        return client, "/providers/vast/workers/vast-7-test/image"

    async def test_stopped_worker_image_update_then_job_submission(self):
        async def update(data):
            self.assertEqual(data["env"]["SIMPLETUNER_WORKER_TOKEN"], "worker-secret")
            return httpx.Response(200, json={"success": True})

        client, path = self.image_api(update)
        result = await client.put(path, json={"current": "5.1.0-cu132-vast.1", "tag": "5.1.1-cu132-vast.1"})
        self.assertEqual(result.status_code, 200)
        self.assertFalse((await self.repo.get_worker(self.worker.worker_id)).drain_requested)
        self.assertEqual(self.actions, [])
        self.assertEqual((await self.submit()).status, "queued")
        self.assertEqual(self.actions, ["running"])

    async def test_repair_missing_connection_after_failed_submission(self):
        self.instance["extra_env"] = [["CONTAINER_RUNTIME", "nvidia"]]
        failed = await self.submit()
        self.assertFalse(failed.success)
        self.assertTrue(failed.vast_repair_required)
        self.assertNotIn("GPU Workers", failed.error)
        self.assertNotIn("different Remote Access URL", failed.error)

        async def update(data):
            self.assertEqual(data["env"]["SIMPLETUNER_WORKER_NAME"], self.worker.worker_id)
            self.assertEqual(data["env"]["SIMPLETUNER_ORCHESTRATOR_URL"], "https://example.test")
            return httpx.Response(200, json={"success": True})

        client, path = self.image_api(update)
        settings = (await client.get(path)).json()
        self.assertIn("missing", settings["connection_error"])
        body = {"current": settings["current"], "tag": settings["current"], "repair": True}
        self.assertEqual((await client.put(path, json={**body, "repair": False})).status_code, 422)
        with patch.dict(self.instance, cur_state="running"):
            self.assertEqual((await client.put(path, json=body)).status_code, 409)
        result = await client.put(path, json=body)
        self.assertEqual(result.status_code, 200)
        worker = await self.repo.get_worker(self.worker.worker_id)
        token = dict(self.instance["extra_env"])["SIMPLETUNER_WORKER_TOKEN"]
        self.assertNotIn(token, result.text)
        self.assertNotIn(token, (await client.get(path)).text)
        self.assertEqual(worker.token_hash, hash_token(token))
        self.assertNotEqual(worker.token_hash, self.worker.token_hash)
        self.assertFalse(worker.drain_requested)
        self.assertEqual(self.actions, [])
        job = await self.submit()
        self.assertEqual(job.status, "queued")
        self.assertEqual(self.actions, ["running"])
        events = workers.worker_streams[worker.worker_id] = asyncio.Queue()
        await self.repo.update_worker(worker.worker_id, {"status": "idle", "last_heartbeat": datetime.now(timezone.utc)})
        await self.manager.dispatch_pending_jobs()
        self.assertEqual(events.get_nowait()["job_id"], job.job_id)

    async def test_repair_cannot_overwrite_a_concurrent_token_rotation(self):
        self.instance["extra_env"] = []
        replacement = hash_token("separately-rotated")

        async def update(data):
            await self.repo.update_worker(self.worker.worker_id, {"token_hash": replacement})
            return httpx.Response(200, json={"success": True})

        client, path = self.image_api(update)
        response = await client.put(
            path, json={"current": "5.1.0-cu132-vast.1", "tag": "5.1.0-cu132-vast.1", "repair": True}
        )
        self.assertEqual(response.status_code, 409)
        worker = await self.repo.get_worker(self.worker.worker_id)
        self.assertEqual(worker.token_hash, replacement)
        self.assertFalse(worker.drain_requested)
        self.assertFalse((await self.submit()).success)
        self.assertEqual(self.actions, [])

    async def test_changed_url_needs_explicit_repair(self):
        self.manager.remote_access.advertised_url = "https://new.example.test"
        failed = await self.submit()
        self.assertIn("different Remote Access URL", failed.error)
        client, path = self.image_api(AsyncMock())
        response = await client.put(path, json={"current": "5.1.0-cu132-vast.1", "tag": "5.1.1-cu132-vast.1"})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.actions, [])

    async def test_failed_readback_preserves_token_and_restores_scheduling(self):
        self.instance["extra_env"] = []

        async def update(data):
            self.instance["extra_env"] = []
            return httpx.Response(200, json={"success": True})

        client, path = self.image_api(update)
        response = await client.put(
            path, json={"current": "5.1.0-cu132-vast.1", "tag": "5.1.0-cu132-vast.1", "repair": True}
        )
        self.assertEqual(response.status_code, 409)
        worker = await self.repo.get_worker(self.worker.worker_id)
        self.assertFalse(worker.drain_requested)
        self.assertEqual(worker.token_hash, self.worker.token_hash)
        self.assertEqual(self.actions, [])

    async def test_training_start_needs_an_explicit_on_demand_choice(self):
        from fastapi import FastAPI

        from simpletuner.simpletuner_sdk.server.routes import training

        app = FastAPI()
        app.include_router(training.router)
        app.dependency_overrides[training.get_current_user] = lambda: self.user
        bundle = SimpleNamespace(
            active_config="sdxl-test",
            config_dict={},
            complete_config={"--model_family": "sdxl"},
            save_config={},
            store=SimpleNamespace(config_dir=Path(".")),
            saved_config_revision=None,
            allow_mixed_gpu_models=False,
        )
        valid = SimpleNamespace(errors=[], raw_validation=SimpleNamespace(is_valid=True))
        with (
            patch.object(training.training_service, "build_config_bundle", return_value=bundle),
            patch.object(training.training_service, "validate_training_config", return_value=valid),
            patch.object(training.training_service, "start_training_job") as local,
        ):
            async with self.http_client(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
                headers = {"X-Training-Destination": self.worker.worker_id}
                stale = await api.post("/api/training/start", headers=headers)
                self.assertIn("unavailable", stale.text)
                self.assertEqual(self.actions, [])
                headers["X-On-Demand-Worker"] = self.worker.worker_id
                with patch.dict(self.instance, extra_env=[]):
                    missing = await api.post("/api/training/start", headers=headers)
                    self.assertIn("Repair worker</button>", missing.text)
                    self.assertIn(f'data-worker-id="{self.worker.worker_id}"', missing.text)
                    self.assertNotIn("GPU Workers", missing.text)
                    self.assertNotIn("Manage Vast instances", missing.text)
                    self.assertEqual(self.actions, [])
                self.refusal = httpx.Response(200, json={"success": False, "msg": "<secret> No available GPUs"})
                refused = await api.post("/api/training/start", headers=headers)
                self.assertIn("Training did not start on Vast #31", refused.text)
                self.assertIn("select another worker", refused.text)
                self.assertNotIn("Repair worker", refused.text)
                self.assertIn("https://console.vast.ai/instances/", refused.text)
                self.assertNotIn("secret", refused.text)
                self.assertEqual(self.actions, ["running"])
                self.refusal = None
                response = await api.post("/api/training/start", headers=headers)
                self.assertIn("is starting on Vast.ai", response.text)
                self.assertIn("queued until the worker connects", response.text)
                self.assertEqual(self.actions, ["running", "running"])
                local.assert_not_called()

    async def test_cli_preview_and_no_wait_leave_the_rental_stopped(self):
        from simpletuner.simpletuner_sdk.server.routes.queue import LocalJobSubmitRequest, submit_local_job
        from simpletuner.simpletuner_sdk.server.services import config_store, webui_state

        with (
            patch.object(webui_state, "WebUIStateStore") as state,
            patch.object(config_store, "ConfigStore") as configs,
        ):
            state.return_value.load_defaults.return_value.configs_dir = "."
            configs.return_value.config_dir = Path(".")
            configs.return_value.load_config.return_value = (
                {"model_family": "sdxl"},
                SimpleNamespace(allow_mixed_gpu_models=False),
            )
            request = LocalJobSubmitRequest(
                config_name="sdxl-test", worker_ids=[self.worker.worker_id], target="worker", preview_workers=True
            )
            preview = await submit_local_job(request, self.user)
            self.assertEqual(preview.status, "on_demand")
            self.assertIn("paid GPU", preview.reason)
            request.preview_workers = False
            request.no_wait = True
            self.assertFalse((await submit_local_job(request, self.user)).success)
            self.assertEqual(self.actions, [])
            request.no_wait = False
            self.assertEqual((await submit_local_job(request, self.user)).status, "queued")
            self.assertEqual(self.actions, ["running"])

    async def test_only_owner_can_wake_a_standalone_rental(self):
        self.assertEqual((await list_launch_workers(self.user))[0]["status"], "on_demand")
        self.assertEqual(self.actions, [])
        self.assertTrue((await workers.list_workers(None, self.user)).workers[0].can_manage_vast_image)
        self.user.id = 8
        self.assertFalse((await workers.list_workers(None, self.user)).workers[0].can_manage_vast_image)
        self.assertEqual(await list_launch_workers(self.user), [])
        self.user.id = 7
        for updates in ({"drain_requested": True}, {"drain_requested": False, "labels": {"vast_host": "31"}}):
            await self.repo.update_worker(self.worker.worker_id, updates)
            self.assertEqual(await list_launch_workers(self.user), [])

    async def test_two_jobs_share_one_start_and_stop_survives_restart(self):
        first = await self.submit()
        self.assertEqual(first.status, "queued")
        inventory = await workers.list_workers(None, self.user, status_filter="starting")
        self.assertEqual(len(inventory.workers), 1)
        self.assertEqual(inventory.workers[0].status, "starting")
        self.assertFalse(inventory.workers[0].connected)
        self.assertFalse((await workers.list_workers(None, self.user, status_filter="offline")).workers)
        self.assertEqual((await list_launch_workers(self.user))[0]["status"], "starting")
        second = await self.submit("other")
        self.assertEqual(self.actions, ["running"])
        ident = self.worker.worker_id
        self.assertFalse(await self.repo.delete_worker(ident))
        self.manager = self.new_manager()
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["running"])
        events = workers.worker_streams[ident] = asyncio.Queue()
        for job in (first, second):
            await self.repo.update_worker(
                ident, {"status": "idle", "current_job_id": None, "last_heartbeat": datetime.now(timezone.utc)}
            )
            await self.manager.dispatch_pending_jobs()
            self.assertEqual(events.get_nowait()["job_id"], job.job_id)
            self.assertEqual((await self.repo.get_worker(ident)).status, WorkerStatus.BUSY)
            await self.manager._check_all_workers()
            self.assertEqual(self.actions, ["running"])
            await self.jobs.update_job(job.job_id, {"status": "completed"})
        await self.repo.update_worker(ident, {"status": "idle", "current_job_id": None})
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["running", "stopped"])
        self.assertFalse(await self.repo.reserve_group([ident], "late"))
        del workers.worker_streams[ident]
        await self.new_manager()._check_all_workers()
        self.assertIsNone((await self.repo.get_worker(ident)).power_session)
        self.assertEqual((await list_launch_workers(self.user))[0]["status"], "on_demand")

    async def test_cancel_during_startup_and_retry_a_declined_stop(self):
        result = await self.submit()
        await self.jobs.update_job(result.job_id, {"status": "cancelled"})
        self.decline = True
        await self.manager._check_all_workers()
        self.assertTrue((await self.repo.get_worker(self.worker.worker_id)).stopping)
        self.decline = False
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["running", "stopped", "stopped"])

    async def test_connect_timeout_fails_the_job_and_stops(self):
        from datetime import timedelta

        self.manager.connecting_timeout = timedelta(0)
        job = await self.submit()
        await self.manager._check_all_workers()
        self.assertEqual((await self.jobs.get_job(job.job_id)).status, "failed")
        self.assertEqual(self.actions, ["running", "stopped"])

    async def test_start_rejections_explain_the_next_step_without_leaking_provider_text(self):
        for status, body, expected in (
            (200, {"success": False}, "doesn't reserve a GPU"),
            (200, {"success": False, "error": "insufficient_credit", "msg": "secret"}, "billing"),
            (400, {"msg": "Insufficient funds secret"}, "billing"),
            (400, {"error": "no_gpus_available", "msg": "secret"}, "no free GPU"),
            (200, {"success": False, "msg": "Not enough free GPUs on this machine"}, "no free GPU"),
            (403, {"error": "secret"}, "permissions"),
            (404, {"msg": "secret"}, "rental could not be found"),
            (429, {"error": "secret"}, "rate limiting"),
            (409, {"msg": "Host offline secret"}, "host is offline"),
        ):
            with self.subTest(status=status, expected=expected):
                self.refusal = httpx.Response(status, json=body)
                result = await self.submit()
                self.assertFalse(result.success)
                self.assertIn(expected, result.error)
                self.assertIn("#42", result.error)
                self.assertNotIn("secret", result.error)
                record = await self.repo.get_worker(self.worker.worker_id)
                self.assertIsNone(record.power_session)
                self.assertEqual(record.status, WorkerStatus.OFFLINE)
                self.assertEqual((await self.jobs.get_job(result.job_id)).error_message, result.error)

    async def test_unknown_start_result_keeps_cleanup_ownership(self):
        self.refusal = httpx.Response(502, text="secret")
        result = await self.submit()
        self.assertFalse(result.success)
        self.assertIn("did not confirm", result.error)
        self.assertNotIn("secret", result.error)
        self.refusal = None
        self.instance.update(cur_state="running", intended_status="running")
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["running", "stopped"])

    async def test_no_takeover_or_replacement(self):
        for field, bad in (("label", "different"), ("intended_status", "running"), ("extra_env", [])):
            with patch.dict(self.instance, {field: bad}):
                self.assertFalse((await self.submit()).success)
        self.assertEqual(self.actions, [])
        self.decline = True
        result = await self.submit()
        self.assertFalse(result.success)
        self.assertIsNone((await self.repo.get_worker(self.worker.worker_id)).power_session)
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["running"])
