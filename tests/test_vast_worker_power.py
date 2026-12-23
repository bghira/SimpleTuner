import asyncio
import json
import tempfile
import time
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
from simpletuner.simpletuner_sdk.server.services.cloud import audit, credential_resolver, worker_power
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth import user_store
from simpletuner.simpletuner_sdk.server.services.cloud.pool_providers import VastPoolProvider
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VAST_IMAGE_PREFIX, VastClient, worker_environment
from simpletuner.simpletuner_sdk.server.services.output_storage import Destination, OutputStore, StorageSettings
from simpletuner.simpletuner_sdk.server.services.worker_credentials import hash_token


class VastWorkerPowerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.enterContext(patch.object(audit, "get_default_config_dir", return_value=root))
        self.enterContext(patch.object(audit.AuditStore, "_instance", None))
        self.enterContext(patch.object(audit, "_audit_store", None))
        self.outputs = OutputStore(root / "storage.db")
        self.outputs.save(7, StorageSettings(vast="@return"))
        self.repo = worker_repository.WorkerRepository(root / "workers.db")
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.auth.quotas.QuotaChecker.get_effective_quotas",
                return_value={},
            )
        )
        self.jobs = AsyncJobStore(root)
        await self.jobs._ensure_initialized()
        self.enterContext(patch.object(AsyncJobStore, "_instance", self.jobs))
        self.addAsyncCleanup(self.jobs.close)
        self.user = SimpleNamespace(id=7, is_active=True, is_admin=False, has_permission=lambda scope: True)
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
        users.return_value.get_provider_credential = AsyncMock(return_value=None)
        resolver = credential_resolver.CredentialResolver(users.return_value)
        self.enterContext(patch.object(credential_resolver, "get_credential_resolver", return_value=resolver))
        self.manager = self.new_manager()
        self.enterContext(patch.object(worker_manager, "get_worker_manager", side_effect=lambda: self.manager))
        self.enterContext(patch.object(VastPoolProvider, "client", return_value=VastClient("test")))
        self.instance = {
            "dph_total": 2,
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
        if request.url.path.endswith("/users/current/"):
            return httpx.Response(200, json={"id": 9})
        if request.url.path == "/api/v1/instances/" and request.method == "GET":
            return httpx.Response(200, json={"success": True, "instances": [self.instance], "next_token": None})
        self.assertEqual(request.url.path, "/api/v0/instances/42/")
        if request.method == "GET":
            return httpx.Response(200, json={"instances": self.instance})
        if request.method == "DELETE":
            self.actions.append("delete")
            return httpx.Response(200, json={"success": True})
        self.assertEqual(request.method, "PUT")
        state = json.loads(request.content)["state"]
        self.actions.append(state)
        if self.refusal is not None:
            return self.refusal
        if self.decline:
            return httpx.Response(200, json={"success": False})
        self.instance.update(cur_state=state, intended_status=state)
        return httpx.Response(200, json={"success": True})

    async def submit(self, name="sdxl-test", *, config=None):
        return await submit_worker_job(
            name, config or {}, self.user, target_worker_id=self.worker.worker_id, on_demand_instance="42"
        )

    def image_api(self, update, *, recycle_accepted=True):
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
            if request.url.path == "/api/v0/instances/recycle/42/":
                self.assertEqual(request.method, "PUT")
                worker = await self.repo.get_worker(self.worker.worker_id)
                self.assertTrue(worker.drain_requested)
                self.assertEqual(worker.token_hash, hash_token(dict(self.instance["extra_env"])["SIMPLETUNER_WORKER_TOKEN"]))
                self.actions.append("recycle")
                return httpx.Response(200, json={"success": recycle_accepted, "msg": "provider-secret"})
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

    async def test_rebuild_stale_container_uses_configured_image_and_valid_token(self):
        update = AsyncMock()
        client, path = self.image_api(update)
        settings = (await client.get(path)).json()
        body = {"current": settings["current"], "tag": settings["current"]}
        self.assertEqual((await client.put(path, json=body)).status_code, 422)
        self.assertEqual((await client.put(path, json={**body, "recycle_instance_id": 43})).status_code, 409)
        self.assertEqual(self.actions, [])
        response = await client.put(path, json={**body, "recycle_instance_id": settings["instance_id"]})
        self.assertEqual(response.status_code, 200)
        update.assert_not_awaited()
        self.assertEqual(self.actions, ["recycle"])
        worker = await self.repo.get_worker(self.worker.worker_id)
        self.assertFalse(worker.drain_requested)
        self.assertEqual(worker.token_hash, self.worker.token_hash)

    async def test_rebuild_requires_ssh_opt_out_before_recycling(self):
        self.instance["extra_env"].remove(("SIMPLETUNER_DISABLE_SSH", "1"))

        async def update(data):
            self.assertEqual(data["env"]["SIMPLETUNER_DISABLE_SSH"], "1")
            self.instance["extra_env"].remove(("SIMPLETUNER_DISABLE_SSH", "1"))
            return httpx.Response(200, json={"success": True})

        client, path = self.image_api(update)
        tag = (await client.get(path)).json()["current"]
        response = await client.put(path, json={"current": tag, "tag": tag, "recycle_instance_id": 42})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.actions, [])

    async def test_declined_rebuild_keeps_repaired_token_and_releases_scheduling(self):
        self.instance["extra_env"] = []
        update = AsyncMock(return_value=httpx.Response(200, json={"success": True}))
        client, path = self.image_api(update, recycle_accepted=False)
        tag = "5.1.0-cu132-vast.1"
        response = await client.put(path, json={"current": tag, "tag": tag, "repair": True, "recycle_instance_id": 42})
        self.assertEqual(response.status_code, 502)
        self.assertIn("not confirmed", response.text)
        self.assertNotIn("provider-secret", response.text)
        self.assertEqual(self.actions, ["recycle"])
        worker = await self.repo.get_worker(self.worker.worker_id)
        self.assertFalse(worker.drain_requested)
        self.assertNotEqual(worker.token_hash, self.worker.token_hash)
        self.assertIsNone((await client.get(path)).json()["connection_error"])

    async def test_old_image_rejects_embedded_files_before_start_but_accepts_worker_paths(self):
        for key in ("lycoris_config", "user_prompt_library"):
            failed = await self.submit(config={key: {"algo": "lokr"}})
            self.assertFalse(failed.success)
            self.assertIn("5.1.1", failed.error)
        self.assertEqual(self.actions, [])
        result = await self.submit(config={"lycoris_config": "config/adapter.json"})
        self.assertEqual(result.status, "queued")
        self.assertEqual(self.actions, ["running"])

    async def test_worker_override_survives_a_provider_change_during_startup(self):
        ident = self.worker.worker_id
        hub = Destination(name="Hub", kind="hub", repo="team/model")
        settings = self.outputs.save(
            7, StorageSettings(revision=1, vast="Hub", destinations=[hub], workers={ident: "@return"})
        )
        result = await self.submit(config={"return_worker_outputs": False, "--push_to_hub": True})
        self.assertEqual(self.actions, ["running"])
        self.assertEqual(result.status, "queued")
        settings.workers.clear()
        self.outputs.save(7, settings)
        events = workers.worker_streams[ident] = asyncio.Queue()
        await self.repo.update_worker(ident, {"status": "idle", "last_heartbeat": datetime.now(timezone.utc)})
        await self.new_manager().dispatch_pending_jobs()
        event = events.get_nowait()
        self.assertEqual(event["job_id"], result.job_id)
        self.assertTrue(event["config"]["--return_worker_outputs"])
        self.assertNotIn("--push_to_hub", event["config"])

    async def test_vast_publishing_precedes_cloud_default(self):
        from cryptography.fernet import Fernet

        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.auth.credential_encryption._get_fernet",
                return_value=Fernet(Fernet.generate_key()),
            )
        )
        target = Destination(name="R2", kind="s3", bucket="outputs", access_key="example-key", secret_key="example-secret")
        self.outputs.save(7, StorageSettings(revision=1, cloud="@return", vast="R2", destinations=[target]))
        ident = self.worker.worker_id
        events = workers.worker_streams[ident] = asyncio.Queue()
        await self.repo.update_worker(ident, {"status": "idle", "last_heartbeat": datetime.now(timezone.utc)})
        result = await submit_worker_job("sdxl-test", {"--return_worker_outputs": True}, self.user, target_worker_id=ident)
        event = events.get_nowait()
        self.assertEqual(event["config"]["--publishing_config"][0]["base_path"], result.job_id)
        self.assertNotIn("--return_worker_outputs", event["config"])
        self.assertEqual(event["output_credentials"]["SIMPLETUNER_OUTPUT_SECRET_KEY"], "example-secret")
        self.assertNotIn("example-secret", str((await self.jobs.get_job(result.job_id)).metadata))

    async def test_connected_worker_checks_running_version_even_after_template_update(self):
        ident = self.worker.worker_id
        events = workers.worker_streams[ident] = asyncio.Queue()
        await self.repo.update_worker(
            ident,
            {
                "status": "idle",
                "last_heartbeat": datetime.now(timezone.utc),
                "package_version": "5.1.0",
                "vast_rental": {"image": VAST_IMAGE_PREFIX + "5.1.1-cu132-vast.1"},
            },
        )
        config = {"lycoris_config": {"algo": "lokr"}}
        failed = await submit_worker_job("sdxl-test", config, self.user, target_worker_id=ident)
        self.assertIn("5.1.1", failed.error)
        self.assertTrue(events.empty())
        await self.repo.update_worker(ident, {"package_version": "5.1.1"})
        submitted = await submit_worker_job("sdxl-test", config, self.user, target_worker_id=ident)
        self.assertTrue(submitted.success)
        self.assertEqual(events.get_nowait()["config"]["lycoris_config"], config["lycoris_config"])

    async def test_stopped_worker_image_update_then_job_submission(self):
        async def update(data):
            self.assertEqual(data["env"]["SIMPLETUNER_WORKER_TOKEN"], "worker-secret")
            return httpx.Response(200, json={"success": True})

        client, path = self.image_api(update)
        result = await client.put(
            path, json={"current": "5.1.0-cu132-vast.1", "tag": "5.1.1-cu132-vast.1", "recycle_instance_id": 42}
        )
        self.assertEqual(result.status_code, 200)
        self.assertFalse((await self.repo.get_worker(self.worker.worker_id)).drain_requested)
        self.assertEqual(self.actions, ["recycle"])
        await self.repo.update_worker(self.worker.worker_id, {"package_version": "5.1.0"})
        result = await self.submit(config={"lycoris_config": {"algo": "lokr"}})
        self.assertEqual(result.status, "queued")
        self.assertEqual(self.actions, ["recycle", "running"])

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
            self.assertEqual(data["env"]["SIMPLETUNER_DISABLE_SSH"], "1")
            return httpx.Response(200, json={"success": True})

        client, path = self.image_api(update)
        settings = (await client.get(path)).json()
        self.assertIn("missing", settings["connection_error"])
        body = {"current": settings["current"], "tag": settings["current"], "repair": True, "recycle_instance_id": 42}
        self.assertEqual((await client.put(path, json={**body, "repair": False})).status_code, 409)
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
        self.assertEqual(self.actions, ["recycle"])
        job = await self.submit()
        self.assertEqual(job.status, "queued")
        self.assertEqual(self.actions, ["recycle", "running"])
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
            path,
            json={"current": "5.1.0-cu132-vast.1", "tag": "5.1.0-cu132-vast.1", "repair": True, "recycle_instance_id": 42},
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
            path,
            json={"current": "5.1.0-cu132-vast.1", "tag": "5.1.0-cu132-vast.1", "repair": True, "recycle_instance_id": 42},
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
        valid = training.training_service.TrainingValidationResult()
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
                self.outputs.save(7, StorageSettings(revision=1))
                blocked = await api.post("/api/training/start", headers=headers)
                self.assertEqual(blocked.headers["X-Worker-Storage"], "vast")
                self.assertIn("data-output-required", blocked.text)
                self.assertFalse(await self.jobs.list_jobs(provider="worker"))
                self.assertEqual(self.actions, [])
                saved = self.outputs.save(7, StorageSettings(revision=2, vast="@environment"))
                choice = {
                    "output": "@return",
                    "mode": "source",
                    "source_id": "missing",
                    "checkpoint": "checkpoint-100",
                    "remember": "vast",
                    "revision": saved.revision,
                }
                headers["X-Worker-Launch"] = json.dumps(choice)
                unavailable = await api.post("/api/training/start", headers=headers)
                self.assertEqual(unavailable.headers["X-Launch-Error"], "1")
                self.assertFalse(await self.jobs.list_jobs(provider="worker"))
                self.assertEqual(self.actions, [])
                self.assertEqual(self.outputs.read(7).vast, "@environment")
                headers["X-Worker-Launch"] = json.dumps({**choice, "mode": "fresh", "source_id": None, "checkpoint": None})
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
                self.assertIn(">Queue</button>", refused.text)
                self.assertIn(">Select another host</button>", refused.text)
                self.assertNotIn("Repair worker", refused.text)
                self.assertNotIn("Manage Vast instances", refused.text)
                self.assertNotIn("secret", refused.text)
                self.assertEqual(self.actions, ["running"])
                self.refusal = None
                response = await api.post("/api/training/start", headers=headers)
                self.assertIn("is starting on Vast.ai", response.text)
                self.assertIn("queued until the worker connects", response.text)
                self.assertEqual(self.actions, ["running", "running"])
                self.assertEqual(self.outputs.read(7).vast, "@return")
                local.assert_not_called()

    async def test_cli_preview_and_no_wait_leave_the_rental_stopped(self):
        from simpletuner.simpletuner_sdk.server.routes.queue import LocalJobSubmitRequest, submit_local_job
        from simpletuner.simpletuner_sdk.server.services import config_store, webui_state

        self.instance["disk_space"] = 1
        with (
            patch.object(webui_state, "WebUIStateStore") as state,
            patch.object(config_store, "ConfigStore") as configs,
        ):
            state.return_value.load_defaults.return_value.configs_dir = "."
            state.return_value.get_defaults_bundle.return_value = {"resolved": {"output_dir": "."}}
            configs.return_value.config_dir = Path(".")
            configs.return_value.load_config.return_value = (
                {"model_family": "sdxl", "pretrained_model_name_or_path": "local-test-model"},
                SimpleNamespace(allow_mixed_gpu_models=False),
            )
            request = LocalJobSubmitRequest(
                config_name="sdxl-test", worker_ids=[self.worker.worker_id], target="worker", preview_workers=True
            )
            preview = await submit_local_job(request, self.user)
            self.assertEqual(preview.status, "on_demand")
            self.assertIn("paid GPU", preview.reason)
            self.assertIn("Vast #31 has 1 GB allocated", preview.disk_warnings[0])
            request.preview_workers = False
            request.no_wait = True
            self.assertFalse((await submit_local_job(request, self.user)).success)
            self.assertEqual(self.actions, [])
            request.no_wait = False
            submitted = await submit_local_job(request, self.user)
            self.assertEqual(submitted.status, "queued")
            self.assertEqual(submitted.disk_warnings, preview.disk_warnings)
            self.assertEqual(self.actions, ["running"])

    async def test_vast_group_capability_requires_a_connection(self):
        ident = self.worker.worker_id
        gpu = {"accelerator": "cuda", "name": "RTX 3090", "count": 2, "distributed_address": "node.example"}
        await self.repo.update_worker(ident, {"gpu_info": gpu})
        rental = (await list_launch_workers(self.user))[0]
        self.assertEqual(rental["status"], "on_demand")
        self.assertEqual(rental["provider"], "vast")
        self.assertEqual(rental["multinode_gpus"], 0)
        workers.worker_streams[ident] = asyncio.Queue()
        await self.repo.update_worker(ident, {"status": "idle"})
        connected = (await list_launch_workers(self.user))[0]
        self.assertEqual(connected["multinode_gpus"], 2)
        self.assertFalse(connected["lifetime_limited"])
        self.assertEqual(self.actions, [])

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

    async def check_at(self, now):
        with patch.object(worker_power, "time") as clock:
            clock.time.return_value = now
            await self.manager._check_all_workers()

    async def test_slow_start_gets_one_connection_window_across_restarts(self):
        job = await self.submit()
        ident = self.worker.worker_id
        session = (await self.repo.get_worker(ident)).power_session
        start = session["loading_deadline"] - 900
        self.assertAlmostEqual(start + 300, session["deadline"], delta=1)
        self.instance["actual_status"] = "scheduling"
        await self.check_at(start + 360)
        self.instance["actual_status"] = "loading"
        await self.check_at(start + 780)
        self.manager = self.new_manager()
        self.instance["actual_status"] = "running"
        await self.check_at(start + 840)
        self.assertEqual((await self.repo.get_worker(ident)).power_session["deadline"], start + 1140)
        self.manager = self.new_manager()
        await self.check_at(start + 1139)
        self.assertEqual((await self.jobs.get_job(job.job_id)).status, "pending")
        self.assertEqual(self.actions, ["running"])
        await self.check_at(start + 1140)
        failed = await self.jobs.get_job(job.job_id)
        self.assertEqual(failed.status, "failed")
        self.assertIn("did not connect", failed.error_message)
        self.assertNotIn("token", failed.error_message)
        self.assertEqual(self.actions, ["running", "stopped"])
        stopping = await workers.list_workers(None, self.user, status_filter="stopping")
        self.assertEqual(stopping.workers[0].status, "stopping")
        self.assertFalse((await workers.list_workers(None, self.user, status_filter="starting")).workers)

    async def test_late_worker_connection_wins_during_final_status_check(self):
        job = await self.submit()
        ident = self.worker.worker_id
        deadline = (await self.repo.get_worker(ident)).power_session["loading_deadline"]
        events = asyncio.Queue()

        async def connect(*args):
            workers.worker_streams[ident] = events
            await self.repo.update_worker(ident, {"status": "idle", "last_heartbeat": datetime.now(timezone.utc)})
            return self.instance

        with patch.object(VastClient, "worker_instance", side_effect=connect):
            await self.check_at(deadline)
        await self.manager.dispatch_pending_jobs()
        self.assertEqual(events.get_nowait()["job_id"], job.job_id)
        self.assertEqual(self.actions, ["running"])

    async def test_loading_timeout_stops_replacement_with_all_queued_jobs(self):
        await self.deleted_rental()
        first = await self.submit()
        self.inventory[0]["actual_status"] = "loading"
        ident = self.worker.worker_id
        deadline = (await self.repo.get_worker(ident)).power_session["loading_deadline"]
        await self.check_at(deadline - 1)
        self.assertFalse(self.actions)
        second = await submit_worker_job("other", {}, self.user, target_worker_id=ident, on_demand_instance="43")
        self.manager = self.new_manager()
        await self.check_at(deadline)
        for job in (first, second):
            failed = await self.jobs.get_job(job.job_id)
            self.assertEqual(failed.status, "failed")
            self.assertIn("loading after 15 minutes", failed.error_message)
        self.assertEqual(self.actions, ["stopped"])
        self.assertEqual(len(self.contracts), 1)

    async def test_prompt_start_does_not_wait_for_loading_timeout(self):
        job = await self.submit()
        session = (await self.repo.get_worker(self.worker.worker_id)).power_session
        start = session["loading_deadline"] - 900
        self.instance["actual_status"] = "running"
        await self.check_at(start + 30)
        await self.check_at(start + 330)
        self.assertEqual((await self.jobs.get_job(job.job_id)).status, "failed")
        self.assertEqual(self.actions, ["running", "stopped"])

    async def test_failed_status_checks_cannot_extend_loading_indefinitely(self):
        job = await self.submit()
        deadline = (await self.repo.get_worker(self.worker.worker_id)).power_session["loading_deadline"]
        with patch.object(VastClient, "worker_instance", side_effect=httpx.ReadTimeout("private")):
            await self.check_at(deadline - 1)
            self.assertEqual((await self.jobs.get_job(job.job_id)).status, "pending")
            await self.check_at(deadline)
            failed = await self.jobs.get_job(job.job_id)
            self.assertIn("Could not verify Vast startup", failed.error_message)
            self.assertNotIn("private", failed.error_message)
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["running", "stopped"])

    async def test_start_rejections_explain_the_next_step_without_leaking_provider_text(self):
        for status, body, expected in (
            (200, {"success": False}, "doesn't reserve a GPU"),
            (
                200,
                {"success": False, "msg": "Required resources are currently unavailable, state change queued."},
                "lacks the resources",
            ),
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
                self.assertEqual(result.vast_retryable, expected in ("no free GPU", "lacks the resources"))
                self.assertIn("#42", result.error)
                self.assertNotIn("secret", result.error)
                record = await self.repo.get_worker(self.worker.worker_id)
                self.assertIsNone(record.power_session)
                self.assertEqual(record.status, WorkerStatus.OFFLINE)
                self.assertEqual((await self.jobs.get_job(result.job_id)).error_message, result.error)

    async def test_stop_cancels_queued_start_even_when_current_state_is_stopped(self):
        result = await self.submit()
        await self.jobs.update_job(result.job_id, {"status": "cancelled"})
        self.instance.update(cur_state="stopped", intended_status="stopped", next_state="running")
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["running", "stopped"])
        self.assertTrue((await self.repo.get_worker(self.worker.worker_id)).stopping)
        self.instance["next_state"] = "stopped"
        await self.manager._check_all_workers()
        self.assertIsNone((await self.repo.get_worker(self.worker.worker_id)).power_session)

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

    async def test_enable_cleanup_on_confirmed_storage_only_rental(self):
        self.instance.update(actual_status="created", next_state="running")
        changes = await worker_power.rental_cleanup_changes(self.worker, True)
        self.assertNotIn("delete_at", changes["vast_rental"])
        self.instance["next_state"] = "stopped"
        before = time.time()
        changes = await worker_power.rental_cleanup_changes(self.worker, True)
        self.assertGreaterEqual(changes["vast_rental"]["delete_at"], before + 900)

    async def record_cleanup_choice(self, enabled, actor_id=7):
        await audit.audit_log(
            audit.AuditEventType.CONFIG_CHANGED,
            "Worker launch settings updated",
            actor_id=actor_id,
            target_type="worker",
            target_id=self.worker.worker_id,
            details={"delete_stopped": enabled},
        )

    async def test_recover_explicit_cleanup_with_a_fresh_deadline_after_provider_outage(self):
        ident = self.worker.worker_id
        self.instance.update(actual_status="created", next_state="stopped")
        await self.repo.update_worker(ident, {"vast_rental": {"delete_stopped": True}})
        await self.record_cleanup_choice(True)
        with patch.object(VastClient, "worker_instance", side_effect=httpx.ReadTimeout("offline")):
            await self.manager._check_all_workers()
        self.assertNotIn("delete_at", (await self.repo.get_worker(ident)).vast_rental)
        before = time.time()
        await self.manager._check_all_workers()
        deadline = (await self.repo.get_worker(ident)).vast_rental["delete_at"]
        self.assertGreaterEqual(deadline, before + 900)
        self.assertLessEqual(deadline, time.time() + 900)
        await self.new_manager()._check_all_workers()
        self.assertEqual((await self.repo.get_worker(ident)).vast_rental["delete_at"], deadline)
        self.assertEqual(self.actions, [])

        await self.repo.update_worker(ident, {"vast_rental": {"delete_stopped": True, "delete_at": 1}})
        with patch.dict(self.instance, next_state="running"):
            await self.manager._check_all_workers()
        self.assertIn("delete_at", (await self.repo.get_worker(ident)).vast_rental)

        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["delete"])
        self.assertEqual((await self.repo.get_worker(ident)).vast_rental, {"delete_stopped": True})

    async def test_recovery_skips_workers_that_reconnect_or_change_settings(self):
        ident = self.worker.worker_id
        self.instance.update(actual_status="created", next_state="stopped")
        await self.repo.update_worker(ident, {"vast_rental": {"delete_stopped": True}})
        await self.record_cleanup_choice(True)
        with patch.dict(workers.worker_streams, {ident: asyncio.Queue()}):
            await self.manager._check_all_workers()
        self.assertNotIn("delete_at", (await self.repo.get_worker(ident)).vast_rental)

        async def disable_cleanup(*args):
            await self.repo.update_worker(ident, {"vast_rental": {"delete_stopped": False}})
            return self.instance

        with patch.object(VastClient, "worker_instance", side_effect=disable_cleanup):
            await self.new_manager()._check_all_workers()
        self.assertEqual((await self.repo.get_worker(ident)).vast_rental, {"delete_stopped": False})

    async def test_registration_default_does_not_start_a_timer_before_first_job(self):
        ident = self.worker.worker_id
        self.instance.update(actual_status="created", next_state="stopped")
        await self.repo.update_worker(ident, {"vast_rental": {"delete_stopped": True}})
        with patch.object(VastPoolProvider, "client") as client:
            await self.manager._check_all_workers()
            await self.record_cleanup_choice(True, actor_id=8)
            await self.new_manager()._check_all_workers()
            await self.record_cleanup_choice(True)
            await self.record_cleanup_choice(False)
            await self.new_manager()._check_all_workers()
            client.assert_not_awaited()
        self.assertNotIn("delete_at", (await self.repo.get_worker(ident)).vast_rental)

    async def test_idle_deletion_after_queue_drain_persists_across_restart(self):
        ident = self.worker.worker_id
        await self.repo.update_worker(ident, {"vast_rental": {"delete_stopped": True}})
        self.instance["actual_status"] = "exited"
        await self.manager._check_all_workers()
        self.assertNotIn("delete_at", (await self.repo.get_worker(ident)).vast_rental)
        first = await self.submit()
        second = await self.submit("other")
        await self.jobs.update_job(first.job_id, {"status": "completed"})
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["running"])
        await self.jobs.update_job(second.job_id, {"status": "completed"})
        before = time.time()
        await self.manager._check_all_workers()
        await self.manager._check_all_workers()
        record = await self.repo.get_worker(ident)
        self.assertIsNone(record.power_session)
        self.assertGreaterEqual(record.vast_rental["delete_at"], before + 900)
        self.assertLessEqual(record.vast_rental["delete_at"], time.time() + 900)
        await self.new_manager()._check_all_workers()
        self.assertEqual(self.actions, ["running", "stopped"])
        record.vast_rental["delete_at"] = before - 1
        await self.repo.update_worker(ident, {"vast_rental": record.vast_rental})

        with patch.object(self.user, "is_active", False):
            await self.new_manager()._check_all_workers()
        with patch.dict(self.instance, intended_status="running"):
            await self.new_manager()._check_all_workers()
        self.assertEqual(self.actions, ["running", "stopped"])
        await self.new_manager()._check_all_workers()
        await self.new_manager()._check_all_workers()
        self.assertEqual(self.actions, ["running", "stopped", "delete"])
        kept = await self.repo.get_worker(ident)
        self.assertEqual(kept.vast_rental, {"delete_stopped": True})
        self.assertEqual(kept.on_demand_instance(self.user), "42")

    async def test_job_queued_during_instance_check_prevents_deletion(self):
        ident = self.worker.worker_id
        await self.repo.update_worker(ident, {"vast_rental": {"delete_stopped": True, "delete_at": 1}})
        pending = []
        self.instance.update(actual_status="exited")

        def handler(request):
            self.assertEqual(request.method, "GET")
            pending.append(SimpleNamespace(metadata={"target_worker_id": ident}))
            return self.vast(request)

        httpx.AsyncClient.side_effect = lambda **kw: self.http_client(transport=httpx.MockTransport(handler), **kw)
        with patch.object(self.jobs, "list_jobs", return_value=pending):
            await self.manager._check_all_workers()
        self.assertTrue(pending)
        self.assertIn("delete_at", (await self.repo.get_worker(ident)).vast_rental)

    async def test_reuse_cancels_timer_and_a_stale_cleanup_cannot_delete_a_new_session(self):
        ident = self.worker.worker_id
        previous = await self.repo.update_worker(ident, {"vast_rental": {"delete_stopped": True, "delete_at": 1}})
        result = await self.submit()
        self.assertTrue(result.success)
        self.assertNotIn("delete_at", (await self.repo.get_worker(ident)).vast_rental)
        await self.jobs.update_job(result.job_id, {"status": "cancelled"})
        await self.manager._check_all_workers()
        await self.manager._check_all_workers()
        await worker_power.reconcile_stopped_rentals(self.manager, [previous], time.time(), set())
        self.assertEqual(self.actions, ["running", "stopped"])
        self.assertGreater((await self.repo.get_worker(ident)).vast_rental["delete_at"], 1)

    async def test_enable_cleanup_during_job_and_cancel_during_stop(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.worker_power import reconcile_power, rental_cleanup_changes

        ident = self.worker.worker_id
        busy = await self.repo.update_worker(
            ident, {"status": "busy", "current_job_id": "active", "vast_rental": {"image": "keep"}}
        )
        await self.repo.update_worker(ident, await rental_cleanup_changes(busy, True))
        self.instance.update(cur_state="running", intended_status="running", actual_status="running")
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, [])
        await self.repo.update_worker(ident, {"status": "idle", "current_job_id": None})
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["stopped"])

        stopping = await self.repo.get_worker(ident)
        await self.repo.update_worker(ident, await rental_cleanup_changes(stopping, False))
        self.instance.update(actual_status="exited")
        await reconcile_power(self.manager, stopping, [])
        await self.manager._check_all_workers()
        worker = await self.repo.get_worker(ident)
        self.assertIsNone(worker.power_session)
        self.assertEqual(worker.vast_rental, {"image": "keep", "delete_stopped": False})

    async def test_initial_running_rental_joins_on_demand_lifecycle_after_first_job(self):
        ident = self.worker.worker_id
        self.instance.update(cur_state="running", intended_status="running")
        workers.worker_streams[ident] = asyncio.Queue()
        await self.repo.update_worker(
            ident, {"status": "idle", "vast_rental": {"delete_stopped": True}, "last_heartbeat": datetime.now(timezone.utc)}
        )
        await self.manager._check_all_workers()
        self.assertFalse(self.actions)
        result = await submit_worker_job("sdxl-test", {}, self.user, target_worker_id=ident)
        self.assertEqual(result.status, "running")
        await self.jobs.update_job(result.job_id, {"status": "completed"})
        await self.repo.update_worker(ident, {"current_job_id": None, "status": "idle"})
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["stopped"])
        del workers.worker_streams[ident]
        await self.manager._check_all_workers()
        self.assertIn("delete_at", (await self.repo.get_worker(ident)).vast_rental)

    async def test_stopped_instance_deletion_keeps_registration_and_checks_live_state(self):
        from fastapi import HTTPException

        deleted = []

        def handler(request):
            if request.method == "DELETE":
                deleted.append(request.url.path)
                return httpx.Response(200, json={"success": True})
            return self.vast(request)

        httpx.AsyncClient.side_effect = lambda **kw: self.http_client(transport=httpx.MockTransport(handler), **kw)
        ident = self.worker.worker_id

        async def reject(code=409, resource="42"):
            with self.assertRaises(HTTPException) as exc:
                await workers.delete_worker_instance(ident, resource, self.user)
            self.assertEqual(exc.exception.status_code, code)

        with patch.object(self.user, "id", 9):
            await reject(403)
        await reject(resource="99")
        for key, value in (
            ("label", "other"),
            ("intended_status", "running"),
            ("actual_status", "scheduling"),
            ("cur_state", "running"),
        ):
            with patch.dict(self.instance, {key: value}):
                await reject()
        await reject()
        self.instance.update(next_state="running")
        await reject()
        self.instance.update(next_state="stopped")
        with patch.dict(workers.worker_streams, {ident: asyncio.Queue()}):
            await reject()
        await self.repo.update_worker(ident, {"current_job_id": "busy"})
        await reject()
        await self.repo.update_worker(ident, {"current_job_id": None})
        with patch.object(self.jobs, "list_jobs", return_value=[SimpleNamespace(metadata={"target_worker_id": ident})]):
            await reject()
        self.assertFalse(deleted)
        await workers.delete_worker_instance(ident, "42", self.user)
        self.assertEqual(deleted, ["/api/v0/instances/42/"])
        record = await self.repo.get_worker(ident)
        self.assertEqual(record.on_demand_instance(self.user), "42")
        self.assertEqual(record.token_hash, self.worker.token_hash)

    async def test_declined_gpu_start_cancels_scheduling_and_verifies_stop_after_restart(self):
        def scheduling(request):
            if request.method == "PUT" and json.loads(request.content)["state"] == "running":
                self.actions.append("running")
                self.instance.update(actual_status="scheduling", intended_status="running")
                return httpx.Response(200, json={"success": False, "error": "no_gpus_available"})
            return self.vast(request)

        httpx.AsyncClient.side_effect = lambda **kw: self.http_client(transport=httpx.MockTransport(scheduling), **kw)
        self.decline = True
        result = await self.submit()
        self.assertFalse(result.success)
        self.assertIn("no free GPU", result.error)
        self.assertEqual(self.actions, ["running", "stopped"])
        self.assertTrue((await self.repo.get_worker(self.worker.worker_id)).stopping)
        self.decline = False
        await self.new_manager()._check_all_workers()
        self.assertEqual(self.actions, ["running", "stopped", "stopped"])
        self.instance.update(actual_status="exited")
        await self.new_manager()._check_all_workers()
        self.assertIsNone((await self.repo.get_worker(self.worker.worker_id)).power_session)

    async def deleted_rental(self, legacy=False):
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.worker_pools import PoolSettings, WorkerPoolStore

        self.prefs = PoolSettings()
        store = AsyncMock()
        store.settings.return_value = self.prefs
        self.enterContext(patch.object(WorkerPoolStore, "get_instance", return_value=store))
        self.terms = {
            "account": 8,
            "image": VAST_IMAGE_PREFIX + "5.1.1-cu132-vast.1",
            "gpu_name": "RTX 3090",
            "volume_id": None,
            "filters": {"num_gpus": 1, "min_hours": 6, "min_vram_gb": 24, "disk_gb": 240},
            "hourly": 0.3,
            "storage": 0.12,
        }
        await self.repo.update_worker(
            self.worker.worker_id,
            {
                "labels": {**self.worker.labels, "vast_machine": "55"},
                "vast_rental": None if legacy else self.terms,
            },
        )
        self.offer = dict(
            id=11,
            host_id=31,
            machine_id=55,
            num_gpus=1,
            gpu_name="RTX 3090",
            gpu_ram=23900,
            duration=86400,
            storage_cost=0.12,
            dph_total=0.3,
        )
        self.contracts = []
        self.inventory = []
        self.lost_response = False
        self.detail = {"instances": None}
        self.account = 8

        def handler(request):
            path = request.url.path
            if path == "/api/v0/instances/42/":
                self.assertEqual(request.method, "GET")
                return httpx.Response(200, json=self.detail)
            if path == "/api/v0/users/current/":
                return httpx.Response(200, json={"id": self.account})
            if path == "/api/v1/instances/":
                return httpx.Response(200, json={"success": True, "instances": self.inventory, "next_token": None})
            if path == "/api/v0/bundles/":
                query = json.loads(request.content)
                self.assertEqual(query["machine_id"], {"eq": 55})
                self.assertEqual(query["host_id"], {"in": [31]})
                return httpx.Response(200, json={"offers": [self.offer]})
            if path == "/api/v0/asks/11/":
                data = json.loads(request.content)
                self.contracts.append(data)
                self.inventory.append(
                    {
                        "id": 43,
                        "label": data["label"],
                        "extra_env": list(data["env"].items()),
                        "intended_status": "running",
                        "cur_state": "running",
                    }
                )
                if self.lost_response:
                    raise httpx.ReadTimeout("lost")
                return httpx.Response(200, json={"success": True, "new_contract": 43})
            self.assertEqual(path, "/api/v0/instances/43/")
            if request.method == "PUT":
                state = json.loads(request.content)["state"]
                self.actions.append(state)
                self.inventory[0].update(cur_state=state, intended_status=state)
                return httpx.Response(200, json={"success": True})
            return httpx.Response(200, json={"instances": self.inventory[0] if self.inventory else None})

        httpx.AsyncClient.side_effect = lambda **kw: self.http_client(transport=httpx.MockTransport(handler), **kw)

    async def test_deleted_rental_image_is_saved_for_the_next_launch(self):
        client, path = self.image_api(AsyncMock())
        await self.deleted_rental()
        target = "5.2.0-cu132-vast.1"
        current = "5.1.1-cu132-vast.1"
        vast._worker_tags.return_value = [target, current]
        with patch.object(self.manager.remote_access, "advertised_url", None):
            response = await client.get(path)
            self.assertEqual(response.status_code, 200)
            settings = response.json()
            self.assertTrue(settings["missing"])
            self.assertEqual(settings["current"], current)
            self.assertIsNone(settings["blocked"])
            body = {"current": current, "tag": target, "previous_instance_id": settings["instance_id"]}
            self.assertEqual((await client.patch(path, json=body)).status_code, 200)
            self.assertEqual((await client.get(path)).json()["current"], target)
            self.assertEqual((await client.patch(path, json=body)).status_code, 409)
        worker = await self.repo.get_worker(self.worker.worker_id)
        self.assertEqual(worker.vast_rental, {**self.terms, "image": VAST_IMAGE_PREFIX + target})
        self.assertEqual(worker.token_hash, self.worker.token_hash)
        self.assertEqual(worker.labels["vast_instance"], "42")
        self.assertFalse(self.contracts)
        self.assertFalse(self.actions)
        result = await self.submit()
        self.assertEqual(result.status, "queued", result.error)
        self.assertEqual([c["image"] for c in self.contracts], [VAST_IMAGE_PREFIX + target])

    async def test_replacement_keeps_development_profile_with_volume_data(self):
        client, path = self.image_api(AsyncMock())
        await self.deleted_rental()
        self.terms.update(volume_data=True, volume_id=52, image=vast.VAST_WORKER_IMAGE)
        await self.repo.update_worker(self.worker.worker_id, {"vast_rental": self.terms})
        vast._worker_tags.return_value = [vast.VAST_WORKER_TAG]
        body = {"current": vast.VAST_WORKER_TAG, "tag": vast.VAST_WORKER_TAG, "previous_instance_id": 42, "variant": "devel"}
        self.assertEqual((await client.patch(path, json=body)).status_code, 200)
        self.assertEqual((await client.get(path)).json()["current_variant"], "devel")
        self.assertEqual((await client.patch(path, json=body)).status_code, 409)
        worker = await self.repo.get_worker(self.worker.worker_id)
        self.assertEqual(worker.vast_rental["image"], vast.VAST_DEVEL_IMAGE)
        self.assertEqual(worker.vast_rental["volume_id"], 52)
        self.assertFalse(self.contracts)
        volume = SimpleNamespace(id=52, machine_id=55, attached=False)
        with patch.object(VastClient, "list", return_value=SimpleNamespace(volumes=[volume])):
            self.assertTrue((await self.submit()).success)
        self.assertEqual(self.contracts[0]["image"], vast.VAST_DEVEL_IMAGE)

    async def test_deleted_rental_save_never_rebuilds_a_live_instance(self):
        client, path = self.image_api(AsyncMock())
        await self.deleted_rental()
        body = {"current": "5.1.1-cu132-vast.1", "tag": "5.1.0-cu132-vast.1", "previous_instance_id": 42}
        for changes, status in (
            ({"previous_instance_id": 41}, 409),
            ({"tag": "latest"}, 422),
            ({"tag": body["current"]}, 422),
            ({"previous_instance_id": None}, 422),
        ):
            with self.subTest(changes=changes):
                self.assertEqual((await client.patch(path, json={**body, **changes})).status_code, status)
        self.detail = {"instances": {**self.instance, "image_uuid": self.terms["image"]}}
        self.assertEqual((await client.patch(path, json=body)).status_code, 409)
        self.assertEqual((await self.repo.get_worker(self.worker.worker_id)).vast_rental, self.terms)
        self.assertFalse(self.contracts)
        self.assertFalse(self.actions)

    async def test_deleted_rental_image_save_rechecks_worker_activity(self):
        client, path = self.image_api(AsyncMock())
        await self.deleted_rental()
        ident = self.worker.worker_id
        body = {"current": "5.1.1-cu132-vast.1", "tag": "5.1.0-cu132-vast.1", "previous_instance_id": 42}
        await self.repo.update_worker(ident, {"power_session": {"stopping": True}})
        self.assertIn("stopping", (await client.get(path)).json()["blocked"])
        self.assertEqual((await client.patch(path, json=body)).status_code, 409)
        await self.repo.update_worker(ident, {"power_session": None})

        async def change_rental_during_lookup(request):
            await self.repo.update_worker(ident, {"vast_rental": {**self.terms, "delete_stopped": True}})
            return httpx.Response(404)

        httpx.AsyncClient.side_effect = lambda **kw: self.http_client(
            transport=httpx.MockTransport(change_rental_during_lookup), **kw
        )
        self.assertEqual((await client.patch(path, json=body)).status_code, 409)
        self.assertEqual((await self.repo.get_worker(ident)).vast_rental, {**self.terms, "delete_stopped": True})

    async def test_budget_prevents_wake(self):
        await self.jobs.save_provider_config(
            "vast", dict(cost_limit_amount=0.001, cost_limit_enabled=True, cost_limit_action="block")
        )
        result = await self.submit()
        self.assertIn("budget", result.error)
        self.assertEqual(self.actions, [])
        self.assertIsNone((await self.repo.get_worker(self.worker.worker_id)).power_session)

    async def test_budget_prevents_replacement(self):
        await self.deleted_rental()
        await self.jobs.save_provider_config(
            "vast", dict(cost_limit_amount=0.00001, cost_limit_enabled=True, cost_limit_action="block")
        )
        result = await self.submit()
        self.assertIn("budget", result.error)
        self.assertFalse(self.contracts)

    async def test_deleted_rental_auto_replaced_once_and_original_job_runs(self):
        await self.deleted_rental()
        result = await self.submit()
        self.assertEqual(result.status, "queued", result.error)
        self.assertEqual(len(self.contracts), 1)
        contract = self.contracts[0]
        self.assertEqual(contract["image"], self.terms["image"])
        self.assertEqual(contract["disk"], 240)
        self.assertTrue(contract["cancel_unavail"])
        worker = await self.repo.get_worker(self.worker.worker_id)
        self.assertEqual(worker.labels["vast_instance"], "43")
        self.assertEqual(worker.labels["vast_offer"], "11")
        self.assertEqual(worker.token_hash, hash_token(contract["env"]["SIMPLETUNER_WORKER_TOKEN"]))
        self.assertNotEqual(worker.token_hash, self.worker.token_hash)
        events = workers.worker_streams[worker.worker_id] = asyncio.Queue()
        await self.repo.update_worker(worker.worker_id, {"status": "idle", "last_heartbeat": datetime.now(timezone.utc)})
        await self.new_manager().dispatch_pending_jobs()
        self.assertEqual(events.get_nowait()["job_id"], result.job_id)
        await self.jobs.update_job(result.job_id, {"status": "completed"})
        await self.repo.update_worker(worker.worker_id, {"status": "offline", "current_job_id": None})
        del workers.worker_streams[worker.worker_id]
        await self.manager._check_all_workers()
        await self.manager._check_all_workers()
        self.assertEqual(self.actions, ["stopped"])
        self.assertIsNone((await self.repo.get_worker(worker.worker_id)).power_session)
        self.assertEqual(len(self.contracts), 1)

    async def test_deleted_rental_with_old_image_requires_approval_for_compatible_image(self):
        await self.deleted_rental()
        ident = self.worker.worker_id
        old = {**self.terms, "image": self.instance["image_uuid"]}
        await self.repo.update_worker(ident, {"vast_rental": old})
        result = await self.submit(config={"lycoris_config": {"algo": "lokr"}})
        self.assertTrue(result.vast_quote_id)
        self.assertEqual(result.vast_quote_details["Docker image"], vast.VAST_WORKER_IMAGE)
        self.assertFalse(self.contracts)
        self.assertEqual((await self.repo.get_worker(ident)).vast_rental, old)
        job = await self.jobs.get_job(result.job_id)
        await self.jobs.update_job(
            job.job_id, {"status": "pending", "metadata": {"approved_vast_rental": job.metadata["vast_quote"]}}
        )
        await self.manager.dispatch_pending_jobs()
        self.assertEqual([contract["image"] for contract in self.contracts], [vast.VAST_WORKER_IMAGE])
        self.assertEqual((await self.repo.get_worker(ident)).vast_rental["image"], vast.VAST_WORKER_IMAGE)

    async def test_replacement_quote_formats_rates_without_changing_approval_limits(self):
        await self.deleted_rental(legacy=True)
        self.offer.update(dph_total=0.24333333333333335, storage_cost=0.19999999999999998)
        result = await self.submit()
        self.assertEqual(result.vast_quote_details["Running rate"], "$0.243333/hr plus transfers")
        self.assertEqual(result.vast_quote_details["New disk"], "60 GB at $0.20/GB/month")
        self.assertIn("\nRunning rate: $0.243333/hr plus transfers\n", result.error)
        self.assertNotIn("9999999", result.error)
        job = await self.jobs.get_job(result.job_id)
        self.assertEqual(job.metadata["vast_quote"]["hourly"], self.offer["dph_total"])
        self.assertEqual(job.metadata["vast_quote"]["storage"], self.offer["storage_cost"])
        self.assertFalse(self.contracts)

    def training_api(self):
        from fastapi import FastAPI

        from simpletuner.simpletuner_sdk.server.routes import training
        from simpletuner.simpletuner_sdk.server.services.cloud.storage import job_repository

        app = FastAPI()
        app.include_router(training.router)
        app.dependency_overrides[training.get_current_user] = lambda: self.user
        self.enterContext(patch.object(job_repository, "get_job_repository", return_value=self.jobs._jobs))
        return self.http_client(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def test_missing_replacement_triggers_host_agent(self):
        from simpletuner.simpletuner_sdk.server.services.agents.store import AgentStore
        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig, AgentTemplate

        agents = AgentStore(self.jobs._jobs.get_database_path())
        agents.save_config(AgentConfig(enabled=True))
        for event in ("job.failed", "host.unavailable"):
            agents.save_template(AgentTemplate(name=event, prompt="Inspect", enabled=True, events=[event]))

        await self.deleted_rental()
        with patch.dict(self.offer, duration=30):
            result = await self.submit()
        self.assertTrue(result.vast_retryable)
        agents.next_run()
        self.assertEqual([(run["job_id"], run["event"]) for run in agents.runs()], [(result.job_id, "host.unavailable")])

    async def test_capacity_retry_reuses_snapshot_and_stops_after_requested_attempts(self):
        await self.deleted_rental()
        self.offer["duration"] = 30
        result = await self.submit(config={"seed": 42})
        self.assertTrue(result.vast_retryable)
        api = await self.enterAsyncContext(self.training_api())
        path = f"/api/training/vast-retry/{result.job_id}"
        settings = {"interval_minutes": 2, "limit": "attempts", "value": 2}
        with patch.object(self.user, "id", 99):
            self.assertEqual((await api.post(path, json=settings)).status_code, 404)
        for change in ({"interval_minutes": 0}, {"value": -1}, {"value": 1.2}, {"limit": "minutes", "value": 1}):
            self.assertEqual((await api.post(path, json={**settings, **change})).status_code, 422)
        with patch("time.time", return_value=1000) as now:
            response = await api.post(path, json=settings)
            self.assertIn("queued for a Vast.ai capacity check", response.text)
            self.assertEqual((await api.post(path, json=settings)).status_code, 409)
            with patch.object(worker_power, "search_vast_offers", wraps=worker_power.search_vast_offers) as search:
                for timestamp, attempts in ((1119, 0), (1120, 1), (1239, 1), (1240, 2), (1500, 2)):
                    now.return_value = timestamp
                    await self.manager.dispatch_pending_jobs()
                    self.assertEqual(search.await_count, attempts)
                    job = await self.jobs.get_job(result.job_id)
                    self.assertEqual(job.status, "pending" if attempts < 2 else "failed")
                    self.assertEqual(job.metadata["config"]["seed"], 42)
            self.assertIn("Retry limit reached", job.error_message)
            self.assertNotIn("vast_retry", job.metadata)
            self.assertTrue(job.metadata["vast_retryable"])
            self.assertEqual(len(await self.jobs.list_jobs(provider="worker")), 1)
            self.assertFalse(self.contracts)

    async def test_capacity_retry_wakes_after_restart_and_only_rents_once(self):
        await self.deleted_rental()
        with patch.dict(self.offer, duration=30):
            result = await self.submit()
        path = f"/api/training/vast-retry/{result.job_id}"
        with patch("time.time", return_value=1000) as now:
            api = await self.enterAsyncContext(self.training_api())
            response = await api.post(path, json={"interval_minutes": 1, "limit": "minutes", "value": 5})
            self.assertEqual(response.status_code, 200)
            self.manager = self.new_manager()
            now.return_value = 1060
            await self.manager.start()
            try:
                async with asyncio.timeout(3):
                    while not self.contracts:
                        await asyncio.sleep(0.01)
                await self.manager.dispatch_pending_jobs()
            finally:
                await self.manager.stop()
        job = await self.jobs.get_job(result.job_id)
        self.assertNotIn("vast_retry", job.metadata)
        self.assertEqual(job.status, "pending")
        self.assertEqual(len(self.contracts), 1)

    async def test_capacity_retry_respects_deadline_cancellation_and_price_approval(self):
        await self.deleted_rental()
        api = await self.enterAsyncContext(self.training_api())
        settings = {"interval_minutes": 1, "limit": "minutes", "value": 2}
        with patch("time.time", return_value=1000) as now:
            with patch.dict(self.offer, duration=30):
                expired, cancelled, higher = [await self.submit(name) for name in ("expired", "cancelled", "higher")]
                for result, queued_at in ((expired, 1000), (cancelled, 1000), (higher, 1001)):
                    now.return_value = queued_at
                    response = await api.post(f"/api/training/vast-retry/{result.job_id}", json=settings)
                    self.assertEqual(response.status_code, 200)
                await self.jobs.update_job(cancelled.job_id, {"status": "cancelled"})
                now.return_value = 1061
                await self.manager.dispatch_pending_jobs()
            now.return_value = 1121
            self.offer["dph_total"] = 0.5
            await self.manager.dispatch_pending_jobs()
            self.assertIn("expired", (await self.jobs.get_job(expired.job_id)).error_message)
            self.assertEqual((await self.jobs.get_job(cancelled.job_id)).status, "cancelled")
            job = await self.jobs.get_job(higher.job_id)
            self.assertTrue(job.metadata["vast_quote_id"])
            self.assertNotIn("vast_retry", job.metadata)
            self.assertEqual((await api.post(f"/api/training/vast-retry/{higher.job_id}", json=settings)).status_code, 409)
            self.assertFalse(self.contracts)

    async def test_deleted_legacy_worker_requires_one_owner_approval_and_requotes_higher_rate(self):
        await self.deleted_rental(legacy=True)
        result = await self.submit()
        self.assertFalse(result.success)
        self.assertIn("$0.30/hr", result.error)
        self.assertIn("No attached volume", result.error)
        self.assertEqual(self.contracts, [])
        url = f"/api/training/vast-replacement/{result.job_id}/"
        async with self.training_api() as api:
            self.assertEqual((await api.post(url + "stale")).status_code, 409)
            with patch.object(self.user, "id", 99):
                self.assertEqual((await api.post(url + result.vast_quote_id)).status_code, 404)
            self.offer["dph_total"] = 0.4
            higher = await api.post(url + result.vast_quote_id)
            self.assertIn("Recreate and run", higher.text)
            self.assertIn("$0.40/hr", higher.text)
            self.assertEqual((await api.post(url + result.vast_quote_id)).status_code, 409)
            self.assertEqual(self.contracts, [])
            job = await self.jobs.get_job(result.job_id)
            path = url + job.metadata["vast_quote_id"]
            approved = await api.post(path)
            self.assertIn("is starting on Vast.ai", approved.text)
            self.assertEqual((await api.post(path)).status_code, 409)
            self.assertEqual(len(self.contracts), 1)
            self.assertEqual((await self.repo.get_worker(self.worker.worker_id)).vast_rental["hourly"], 0.4)
            resumed = await self.jobs.get_job(result.job_id)
            self.assertEqual(resumed.status, "pending")
            self.assertNotIn("vast_quote_details", resumed.metadata)

    async def test_replacement_requires_unambiguous_absence_and_original_terms(self):
        await self.deleted_rental()
        for detail in (
            {},
            {"success": False, "instances": None},
            {"instances": {}},
            {"instances": {"id": 42, "label": "other"}},
        ):
            self.detail = detail
            self.assertFalse((await self.submit()).success)
        self.detail = {"instances": None}
        self.inventory = [{"id": 43, "label": self.worker.worker_id}]
        self.assertFalse((await self.submit()).success)
        self.inventory.clear()
        self.account = 9
        self.assertFalse((await self.submit()).success)
        self.account = 8
        self.prefs.bans[31] = "slow"
        self.assertFalse((await self.submit()).success)
        self.prefs.bans.clear()
        self.prefs.excluded_countries.add("CN")
        with patch.dict(self.offer, geolocation="Beijing, CN"):
            self.assertIn("no matching offer", (await self.submit()).error)
        self.prefs.excluded_countries.clear()
        for key, value in (("gpu_name", "other"), ("machine_id", 999), ("host_id", 99), ("num_gpus", 2), ("duration", 30)):
            with patch.dict(self.offer, {key: value}):
                self.assertIn("no matching offer", (await self.submit()).error)
        with patch.dict(self.offer, storage_cost=0.13):
            self.assertIsNotNone((await self.submit()).vast_quote_id)
        self.assertEqual(self.contracts, [])

    async def test_pending_volume_waits_for_replacement_and_compatible_image_approval(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VAST_VOLUME_IMAGE
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_volume import volume_worker_args

        await self.deleted_rental()
        ident = self.worker.worker_id
        self.terms.update(volume_id=41, next_volume={"volume_id": 52, "volume_data": True})
        await self.repo.update_worker(ident, {"vast_rental": self.terms})
        volume = SimpleNamespace(id=52, machine_id=55, attached=False)
        with patch.object(VastClient, "list", return_value=SimpleNamespace(volumes=[volume])):
            result = await self.submit()
            self.assertIn("#52", result.vast_quote_details["Volume"])
            self.assertEqual(result.vast_quote_details["Docker image"], VAST_VOLUME_IMAGE)
            self.assertFalse(self.contracts)
            self.assertEqual((await self.repo.get_worker(ident)).vast_rental, self.terms)
            job = await self.jobs.get_job(result.job_id)
            await self.jobs.update_job(
                job.job_id, {"status": "pending", "metadata": {"approved_vast_rental": job.metadata["vast_quote"]}}
            )
            await self.manager.dispatch_pending_jobs()
        self.assertEqual(self.contracts[0]["volume_info"]["volume_id"], 52)
        self.assertEqual(self.contracts[0]["args"], volume_worker_args())
        saved = (await self.repo.get_worker(ident)).vast_rental
        self.assertNotIn("next_volume", saved)
        self.assertEqual(saved["volume_id"], 52)
        self.assertTrue(saved["volume_data"])

    async def test_replacement_requires_the_original_volume_and_mounts_it(self):
        await self.deleted_rental()
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VAST_VOLUME_IMAGE
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_volume import volume_worker_args

        self.terms.update(volume_id=52, volume_data=True, image=VAST_VOLUME_IMAGE)
        await self.repo.update_worker(self.worker.worker_id, {"vast_rental": self.terms})
        volume = SimpleNamespace(id=52, machine_id=55, attached=True)
        with patch.object(VastClient, "list", return_value=SimpleNamespace(volumes=[volume])):
            self.assertIn("volume is unavailable", (await self.submit()).error)
            self.assertFalse(self.contracts)
            volume.attached = False
            self.assertTrue((await self.submit()).success)
        self.assertEqual(
            self.contracts[0]["volume_info"], {"mount_path": "/workspace", "create_new": False, "volume_id": 52}
        )
        self.assertEqual(self.contracts[0]["args"], volume_worker_args())
        self.assertEqual(self.contracts[0]["image"], VAST_VOLUME_IMAGE)

    async def test_lost_create_response_reconciles_by_identity_and_stops_without_duplicate(self):
        await self.deleted_rental()
        self.lost_response = True
        self.terms["next_volume"] = {"volume_id": 52, "volume_data": False}
        ident = self.worker.worker_id
        await self.repo.update_worker(ident, {"vast_rental": self.terms})
        volume = SimpleNamespace(id=52, machine_id=55, attached=False)
        with patch.object(VastClient, "list", return_value=SimpleNamespace(volumes=[volume])):
            result = await self.submit()
        self.assertFalse(result.success)
        self.assertEqual((await self.repo.get_worker(ident)).vast_rental, self.terms)
        await self.new_manager()._check_all_workers()
        self.assertEqual(self.actions, ["stopped"])
        rental = (await self.repo.get_worker(ident)).vast_rental
        self.assertEqual(rental["volume_id"], 52)
        self.assertNotIn("next_volume", rental)
        self.assertEqual(self.contracts[0]["args"], ["simpletuner", "worker"])
        self.inventory.clear()
        await self.new_manager()._check_all_workers()
        self.assertIsNone((await self.repo.get_worker(self.worker.worker_id)).power_session)
        self.assertEqual(len(self.contracts), 1)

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
