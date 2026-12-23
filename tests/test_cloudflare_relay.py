"""Tests for the Cloudflare Durable Objects relay worker package and management service."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import boto3
import httpx
from botocore.config import Config
from cryptography.fernet import Fernet
from fastapi import HTTPException
from jinja2 import Environment, FileSystemLoader
from pydantic import SecretStr

from simpletuner.cloudflare_relay import RELAY_WORKER_SCRIPT, RELAY_WRANGLER_TOML
from simpletuner.simpletuner_sdk.server.models.worker import WorkerStatus
from simpletuner.simpletuner_sdk.server.routes.cloud import cloudflare as cf_routes
from simpletuner.simpletuner_sdk.server.services import cloudflare_media, cloudflare_relay_bridge, worker_repository
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth import UserStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.stores.base import BaseAuthStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloudflare_config import save_account_credential
from simpletuner.simpletuner_sdk.server.services.cloudflare_relay import (
    check_relay_health,
    deploy_relay_worker,
    get_relay_state,
    get_relay_tokens,
    normalize_relay_url,
    normalize_script_name,
)
from simpletuner.simpletuner_sdk.server.services.output_storage import Destination, OutputStore, StorageSettings
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository
from simpletuner.worker_transport import CloudflareTransport


class RelayProbeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.base = "https://relay.example.com"
        self.roster = [{"worker_id": "gpu", "connected": True, "health_probe": True}]
        self.worker = SimpleNamespace(worker_id="gpu", session_id="current", user_id=7, status=WorkerStatus.BUSY)
        self.repo = AsyncMock()
        self.repo.get_worker.return_value = self.worker
        self.repo.get_worker_by_token_hash.return_value = self.worker
        self.enterContext(patch.object(worker_repository, "get_worker_repository", return_value=self.repo))
        self.bridge = cloudflare_relay_bridge.CloudflareRelayBridge()
        self.bridge._connected = True
        self.bridge._relay_url = self.base
        self.bridge._orchestrator_token = "admin"
        self.bridge._relay_workers["gpu"] = SimpleNamespace(session_id="current")
        self.bridge._ws = SimpleNamespace(closed=False, send_json=AsyncMock(side_effect=self.dispatch))
        self.enterContext(patch.object(cloudflare_relay_bridge, "_bridge", self.bridge))
        self.transport = CloudflareTransport(self.base, "private-worker-token")
        self.socket = SimpleNamespace(closed=False, send_json=AsyncMock(side_effect=self.reply))

        client = boto3.client(
            "s3",
            endpoint_url="https://example.r2.cloudflarestorage.com",
            region_name="auto",
            aws_access_key_id="example",
            aws_secret_access_key="private-signing-key",
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )
        self.bucket = self.enterContext(patch.object(cloudflare_media, "relay_bucket", return_value=(client, "bound")))
        self.http = MagicMock()
        self.http.put.return_value.__aenter__.return_value.status = 200
        self.read = self.http.get.return_value.__aenter__.return_value
        self.read.status = 200
        self.read.content_length = 32
        self.delete = self.http.delete.return_value.__aenter__.return_value
        self.delete.status = 204
        session = self.enterContext(patch("aiohttp.ClientSession"))
        session.return_value.__aenter__.return_value = self.http

    async def dispatch(self, message):
        self.assertEqual(message["type"], "health.probe")
        self.assertEqual(message["session_id"], "current")
        self.assertNotIn("admin", message["url"])
        data = self.http.put.call_args.kwargs["data"]
        self.read.content.readexactly.return_value = data
        await self.transport._answer_probe(self.http, self.socket, "current", message)

    async def reply(self, payload):
        await self.bridge.handle_relay_event({"type": "worker.event", "worker_id": "gpu", "payload": payload})

    async def check(self):
        def handle(request):
            if request.url.path == "/health":
                return httpx.Response(200, json={"ok": True, "version": "2", "health_probe": True, "r2_bound": True})
            return httpx.Response(200, json={"workers": self.roster, "orchestrators_connected": 1})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            result = await check_relay_health(self.base, "admin", user_id=7, client=client)
        for private in ("X-Amz", "private-", "admin", "cloudflarestorage.com"):
            self.assertNotIn(private, json.dumps(result))
        self.assertFalse(self.bridge._health_probes)
        return result

    async def test_real_signed_round_trip_and_cleanup_without_job_effects(self):
        result = await self.check()
        self.assertTrue(result["healthy"], result)
        self.bucket.assert_awaited_once_with(7, purpose="validations")
        paths = set()
        for operation in (self.http.put, self.http.get, self.http.delete):
            call = operation.call_args
            url = call.args[0]
            self.assertEqual(url.query["X-Amz-Expires"], "60")
            self.assertTrue(url.query["X-Amz-Signature"])
            self.assertFalse(call.kwargs["allow_redirects"])
            paths.add(url.path)
        self.assertEqual(len(paths), 1)
        self.assertRegex(paths.pop(), r"^/bound/health/[a-f0-9]{32}$")
        self.assertEqual(len(self.http.put.call_args.kwargs["data"]), 32)
        self.repo.update_worker.assert_not_called()
        self.assertEqual(self.worker.status, WorkerStatus.BUSY)

    async def test_stale_foreign_and_unsupported_workers_never_receive_urls(self):
        for obj, field, bad in (
            (self.worker, "session_id", "stale"),
            (self.worker, "user_id", 8),
            (self.worker, "status", WorkerStatus.OFFLINE),
            (self.bridge, "_orchestrator_token", "different"),
        ):
            with self.subTest(field=field), patch.object(obj, field, bad):
                self.assertFalse((await self.check())["healthy"])
        self.roster[0]["health_probe"] = False
        self.assertIn("Update", (await self.check())["detail"])
        self.bucket.assert_not_awaited()
        self.http.put.assert_not_called()

    async def test_probe_rejects_untrusted_read_url_and_misconfigured_target(self):
        probe = {"id": "a" * 32, "url": "https://example.invalid/health/" + "a" * 32 + "?X-Amz-Signature=secret"}
        await self.transport._answer_probe(self.http, self.socket, "current", probe)
        self.http.get.assert_not_called()
        self.assertIsNone(self.socket.send_json.call_args.args[0]["digest"])
        self.bucket.side_effect = HTTPException(409, "Add the relay bucket as an R2 storage target.")
        self.assertIn("storage target", (await self.check())["detail"])
        self.http.put.assert_not_called()

    async def test_write_error_does_not_contact_worker(self):
        self.http.put.return_value.__aenter__.return_value.status = 403
        self.assertIn("write failed", (await self.check())["detail"])
        self.bridge._ws.send_json.assert_not_awaited()

    async def test_worker_read_failure_and_bad_digest_still_delete_object(self):
        self.read.status = 403
        self.assertIn("read", (await self.check())["detail"])
        self.read.status = 200
        self.read.content.readexactly.side_effect = [b"x" * 32]
        self.assertIn("different data", (await self.check())["detail"])
        self.assertEqual(self.http.delete.call_count, 2)

    async def test_wrong_bucket_timed_out_worker_and_cleanup_failure(self):
        async def mismatch(message):
            await self.bridge.handle_relay_event({"type": "health.error", "reason": "bucket", "id": message["id"]})

        self.bridge._ws.send_json.side_effect = mismatch
        self.assertIn("mismatch", (await self.check())["detail"])
        self.bridge._ws.send_json.side_effect = None
        with patch.object(cloudflare_relay_bridge, "HEALTH_PROBE_TIMEOUT", 0.01):
            self.assertIn("timed out", (await self.check())["detail"])
        self.assertEqual(self.http.delete.call_count, 2)
        self.bridge._ws.send_json.side_effect = self.dispatch
        self.delete.status = 403
        self.assertIn("cleanup failed", (await self.check())["detail"])

    async def test_only_matching_authenticated_reply_completes_live_probe(self):
        sent = asyncio.Event()
        self.bridge._ws.send_json.side_effect = lambda message: sent.set()
        task = asyncio.create_task(self.bridge.probe_worker("gpu", "current", "probe", "signed"))
        await asyncio.wait_for(sent.wait(), timeout=1)
        reply = {
            "type": "health.result",
            "worker_token": "token",
            "session_id": "current",
            "id": "probe",
            "digest": "result",
        }
        await self.reply({**reply, "id": "other"})
        with self.assertRaises(HTTPException):
            await self.reply({**reply, "session_id": "old"})
        self.assertFalse(task.done())
        await self.reply(reply)
        self.assertEqual(await task, {"digest": "result"})
        await self.reply(reply)
        self.assertFalse(self.bridge._health_probes)


class CloudflareRelayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.account = "b" * 32
        self.token = "cf-deploy-token-secret"

        OutputStore.reset_instance()
        UserStore.reset_instance()
        self.addCleanup(OutputStore.reset_instance)
        self.addCleanup(UserStore.reset_instance)

        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.enterContext(patch.object(BaseAuthStore, "_instances", {}))
        self.output_store = OutputStore(self.root / "storage.db")
        self.user_store = UserStore(self.root / "auth.db")
        self.enterContext(patch.object(UserStore, "_instance", self.user_store))
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloudflare_config.UserStore",
                return_value=self.user_store,
            )
        )
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloudflare_relay.UserStore",
                return_value=self.user_store,
            )
        )
        self.job_store = AsyncJobStore(self.root)
        await self.job_store._ensure_initialized()
        self.worker_repo = WorkerRepository(self.root / "workers.db")
        self.addAsyncCleanup(self.job_store.close)
        self.enterContext(patch.object(AsyncJobStore, "_instance", self.job_store))
        self.bridge = self.enterContext(patch.object(cloudflare_relay_bridge, "_bridge", AsyncMock()))

        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.auth.credential_encryption._get_fernet",
                return_value=Fernet(Fernet.generate_key()),
            )
        )
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.routes.cloud.cloudflare.get_job_store",
                return_value=self.job_store,
            )
        )
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.routes.cloud.cloudflare.get_worker_repository",
                return_value=self.worker_repo,
            )
        )
        self.user = await self.user_store.create_user(
            email="admin@example.com", username="admin", password="TestPassword123!", is_admin=True
        )

    def _request(self):
        return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(remote_access=None)))

    def test_packaged_worker_source_defines_sqlite_dos_websockets_and_r2_binding(self):
        wrangler = RELAY_WRANGLER_TOML.read_text(encoding="utf-8")
        source = RELAY_WORKER_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('new_sqlite_classes = ["WorkerPoolDO", "JobDO"]', wrangler)
        for token in (
            "export class WorkerPoolDO",
            "export class JobDO",
            "this.ctx.acceptWebSocket",
            "ctx.storage.sql",
            "INSERT OR IGNORE INTO validations",
            "env.ARTIFACTS",
            "timingSafeEqual",
        ):
            self.assertIn(token, source)

    def test_url_and_script_name_validation(self):
        self.assertEqual(
            normalize_relay_url("https://simpletuner-relay.acct.workers.dev/"),
            "https://simpletuner-relay.acct.workers.dev",
        )
        for bad_url in (
            "http://simpletuner-relay.acct.workers.dev",
            "https://user:pass@simpletuner-relay.acct.workers.dev",
            "https://simpletuner-relay.acct.workers.dev?x=1",
            "https://simpletuner-relay.acct.workers.dev#frag",
        ):
            with self.subTest(bad_url=bad_url), self.assertRaises(ValueError):
                normalize_relay_url(bad_url)

        self.assertEqual(normalize_script_name("SimpleTuner-Relay"), "simpletuner-relay")
        with self.assertRaises(ValueError):
            normalize_script_name("bad_name!")

    async def test_deploy_relay_worker_uploads_sqlite_migration_and_bindings(self):
        seen_metadata = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/workers/scripts"):
                scripts = [{"id": "simpletuner-relay"}] if seen_metadata else []
                return httpx.Response(200, json={"success": True, "result": scripts})
            if request.url.path.endswith("/settings"):
                return httpx.Response(200, json={"success": True, "result": seen_metadata[-1]})
            if request.method == "PUT" and request.url.path.endswith("/workers/scripts/simpletuner-relay"):
                body = request.content.decode("utf-8", errors="ignore")
                self.assertIn("export class WorkerPoolDO", body)
                # Extract metadata JSON part from multipart payload.
                start = body.index('{"main_module"')
                end = body.index("\r\n--", start)
                seen_metadata.append(json.loads(body[start:end]))
                return httpx.Response(200, json={"success": True, "result": {"id": "simpletuner-relay"}})
            if request.method == "POST" and request.url.path.endswith("/subdomain"):
                return httpx.Response(200, json={"success": True, "result": {"enabled": True}})
            if request.method == "GET" and request.url.path.endswith("/workers/subdomain"):
                return httpx.Response(200, json={"success": True, "result": {"subdomain": "myteam"}})
            return httpx.Response(404, json={"success": False})

        async with httpx.AsyncClient(
            base_url="https://api.cloudflare.com/client/v4/", transport=httpx.MockTransport(handler)
        ) as client:
            first = await deploy_relay_worker(
                client, self.account, script_name="simpletuner-relay", bucket_name="training-artifacts"
            )
            second = await deploy_relay_worker(
                client,
                self.account,
                script_name="simpletuner-relay",
                bucket_name="training-artifacts",
                orchestrator_token=first["orchestrator_token"],
                worker_secret=first["worker_secret"],
                previous_url=first["url"],
            )

        self.assertEqual(first["url"], "https://simpletuner-relay.myteam.workers.dev")
        self.assertEqual(second["url"], first["url"])
        self.assertEqual(seen_metadata[0]["migrations"]["new_sqlite_classes"], ["WorkerPoolDO", "JobDO"])
        self.assertNotIn("migrations", seen_metadata[1])
        binding_names = {b["name"] for b in seen_metadata[0]["bindings"]}
        self.assertEqual(binding_names, {"WORKER_POOL", "JOB_STATE", "ORCHESTRATOR_TOKEN", "WORKER_SECRET", "ARTIFACTS"})

    async def test_relay_routes_deploy_health_and_disconnect(self):
        await save_account_credential(self.user.id, self.account, self.token, user_store=self.user_store)

        _, uploaded = self._mock_account()
        self.output_store.save(
            self.user.id,
            StorageSettings(
                destinations=[
                    Destination(
                        name="Relay",
                        kind="s3",
                        bucket="st-r2-bucket",
                        r2_jurisdiction="eu",
                        endpoint=f"https://{self.account}.eu.r2.cloudflarestorage.com",
                        validations=True,
                        access_key="example",
                        secret_key="secret",
                    )
                ]
            ),
        )
        with patch.object(cf_routes, "OutputStore", return_value=self.output_store):
            deployed = await cf_routes.deploy_cloudflare_relay(
                cf_routes.CloudflareRelayDeployPayload(script_name="st-relay", bucket="st-r2-bucket"),
                request=self._request(),
                user=self.user,
            )

        self.bridge.start.assert_awaited_once()
        self.assertTrue(deployed["success"])
        self.assertEqual(deployed["relay"]["account_id"], self.account)
        self.assertEqual(deployed["relay"]["jurisdiction"], "eu")
        self.assertEqual(deployed["relay"]["url"], "https://st-relay.team.workers.dev")
        self.assertEqual(deployed["relay"]["bucket"], "st-r2-bucket")
        self.assertTrue(deployed["relay"]["configured"])
        orch, wrk = await get_relay_tokens(self.user.id, user_store=self.user_store)
        self.assertTrue(orch and wrk)
        self.assertNotIn(orch, json.dumps(deployed))
        self.assertNotIn(wrk, json.dumps(deployed))

        # Verify health check against mocked relay endpoints.
        def relay_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"ok": True, "version": "2", "r2_bound": True})
            if request.url.path == "/api/workers":
                if request.headers.get("X-Orchestrator-Token") != orch:
                    return httpx.Response(401, json={"error": "Unauthorized"})
                return httpx.Response(
                    200,
                    json={
                        "workers": [{"worker_id": "w1", "connected": True}, {"worker_id": "w2", "connected": False}],
                        "orchestrators_connected": 1,
                    },
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(relay_handler)) as mock_relay:
            healthy = await check_relay_health(deployed["relay"]["url"], orch, client=mock_relay, user_id=self.user.id)
            rejected = await check_relay_health(
                deployed["relay"]["url"], "wrong-token", client=mock_relay, user_id=self.user.id
            )

        # The older v2 relay exposes counts and a binding flag but cannot verify a worker.
        self.assertFalse(healthy["healthy"])
        self.assertIn("redeploy", healthy["detail"])
        self.assertEqual(healthy["workers_connected"], 1)
        self.assertEqual(healthy["workers_total"], 2)
        self.assertTrue(healthy["r2_bound"])
        self.assertFalse(rejected["healthy"])
        self.assertIn("rejected", rejected["detail"])

        # Token rotation replaces both encrypted secrets and re-deploys without migration.
        rotated = await cf_routes.rotate_cloudflare_relay_tokens(request=self._request(), user=self.user)
        self.assertNotIn("migrations", uploaded[-1])
        for upload in uploaded:
            binding = next(b for b in upload["bindings"] if b["name"] == "ARTIFACTS")
            self.assertEqual(binding["jurisdiction"], "eu")
        self.assertTrue(rotated["success"])
        new_orch, new_worker = await get_relay_tokens(self.user.id, user_store=self.user_store)
        self.assertIsNotNone(new_orch)
        self.assertIsNotNone(new_worker)
        self.assertNotEqual(new_orch, orch)
        self.assertNotEqual(new_worker, wrk)

        # Disconnect clears URL and secrets.
        cleared = await cf_routes.disconnect_cloudflare_relay(user=self.user)
        self.bridge.stop.assert_awaited_once()
        self.assertFalse(cleared["relay"]["configured"])
        self.assertIsNone(cleared["relay"]["url"])
        self.assertEqual(await get_relay_tokens(self.user.id, user_store=self.user_store), (None, None))
        with self.assertRaises(HTTPException) as exc:
            await cf_routes.test_cloudflare_relay_health(user=self.user)
        self.assertEqual(exc.exception.status_code, 409)

    async def test_reachable_without_connections_or_binding_is_not_healthy(self):
        def handle(request):
            if request.url.path == "/health":
                return httpx.Response(200, json={"ok": True, "r2_bound": False})
            return httpx.Response(200, json={"workers": [], "orchestrators_connected": 0})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            result = await check_relay_health("https://relay.example.com", "token", client=client, user_id=self.user.id)
        self.assertTrue(result["reachable"])
        self.assertFalse(result["healthy"])
        for reason in ("orchestrator", "worker", "R2"):
            self.assertIn(reason, result["detail"])

    def _mock_account(self):
        self.subdomain = "team"
        scripts = {"unrelated": []}
        uploads = []

        def handler(request):
            path = request.url.path
            if request.method == "GET":
                if path.endswith("/workers/subdomain"):
                    result = {"subdomain": self.subdomain}
                elif path.endswith("/workers/scripts"):
                    result = [{"id": name} for name in scripts]
                elif path.endswith("/settings"):
                    result = {"bindings": scripts[path.split("/")[-2]]}
                else:
                    self.fail(path)
            elif request.method == "PUT":
                name = path.split("/")[-1]
                body = request.content.decode()
                start = body.index('{"main_module"')
                metadata = json.loads(body[start : body.index("\r\n--", start)])
                scripts[name] = metadata["bindings"]
                uploads.append(metadata)
                result = {"id": name}
            else:
                self.assertTrue(path.endswith("/subdomain"))
                result = {"enabled": True}
            return httpx.Response(200, json={"success": True, "result": result})

        def client(token):
            return httpx.AsyncClient(
                base_url="https://api.cloudflare.com/client/v4/", transport=httpx.MockTransport(handler)
            )

        self.enterContext(patch("simpletuner.simpletuner_sdk.server.services.cloudflare_config.api_client", client))

        return scripts, uploads

    async def test_relay_deployment_follows_the_remote_script_and_account(self):
        await save_account_credential(self.user.id, self.account, self.token, user_store=self.user_store)
        self.enterContext(patch.object(cloudflare_relay_bridge, "refresh_cloudflare_relay_bridge"))
        scripts, uploads = self._mock_account()

        async def deploy(name):
            payload = cf_routes.CloudflareRelayDeployPayload(script_name=name)
            return await cf_routes.deploy_cloudflare_relay(payload, self._request(), self.user)

        await deploy("first")
        with self.assertRaises(HTTPException) as forbidden:
            await cf_routes.rotate_cloudflare_relay_tokens(self._request(), SimpleNamespace(id=self.user.id + 1))
        self.assertEqual(forbidden.exception.status_code, 403)
        original = await get_relay_tokens(self.user.id)
        await deploy("first")
        self.assertNotIn("migrations", uploads[-1])
        self.assertEqual(await get_relay_tokens(self.user.id), original)
        await deploy("second")
        self.assertIn("migrations", uploads[-1])
        self.assertNotEqual(await get_relay_tokens(self.user.id), original)
        await deploy("first")
        self.assertNotIn("migrations", uploads[-1])
        with self.assertRaises(HTTPException) as collision:
            await deploy("unrelated")
        self.assertEqual(collision.exception.status_code, 409)
        self.subdomain = "another"
        with self.assertRaises(HTTPException) as changed:
            await cf_routes.rotate_cloudflare_relay_tokens(self._request(), self.user)
        self.assertEqual(changed.exception.status_code, 409)
        self.assertEqual(len(uploads), 4)
        scripts.clear()
        await deploy("first")
        self.assertIn("migrations", uploads[-1])
        self.subdomain = None
        with self.assertRaises(HTTPException):
            await deploy("first")
        self.assertEqual(len(uploads), 5)

    async def test_retention_refuses_a_different_account_or_jurisdiction(self):
        await save_account_credential(self.user.id, self.account, self.token, user_store=self.user_store)
        payload = cf_routes.CloudflareStorageLifecyclePayload(
            validation_retention_days=7, apply_to_bucket=True, bucket="training"
        )
        for account, jurisdiction in [("c" * 32, "default"), (self.account, "eu")]:
            state = {"account_id": account, "jurisdiction": jurisdiction, "bucket": "training"}
            with (
                patch.object(cf_routes, "get_relay_state", return_value=state),
                patch.object(cf_routes, "set_validation_lifecycle_rule") as write,
                self.assertRaises(HTTPException) as denied,
            ):
                await cf_routes.update_r2_storage_lifecycle(payload, self._request(), self.user)
            self.assertEqual(denied.exception.status_code, 409)
            write.assert_not_awaited()

    async def test_manual_relay_clears_managed_deployment_and_disallows_rotation(self):
        self.enterContext(patch.object(cloudflare_relay_bridge, "refresh_cloudflare_relay_bridge"))
        await self.job_store.save_provider_config(
            "cloudflare", {"relay_deployed_at": "2026-10-01", "relay_status": "active"}
        )
        manual = cf_routes.CloudflareRelayManualPayload(
            url="https://custom.example.org", orchestrator_token="custom-operator", worker_secret="custom-workers"
        )
        saved = await cf_routes.configure_cloudflare_relay(manual, self.user)
        self.assertIsNone(saved["relay"]["deployed_at"])
        with patch.object(cf_routes, "resolve_cloudflare_api") as api, self.assertRaises(HTTPException) as denied:
            await cf_routes.rotate_cloudflare_relay_tokens(self._request(), self.user)
        self.assertEqual(denied.exception.status_code, 409)
        api.assert_not_called()

    async def test_previous_owner_cannot_probe_new_relay(self):
        state = {"owner_user_id": self.user.id + 1, "url": "https://relay.example.com"}
        with (
            patch.object(cf_routes, "get_relay_state", return_value=state),
            patch.object(cf_routes, "get_relay_tokens", return_value=("old-token", "old-worker-secret")),
            patch.object(cf_routes, "check_relay_health") as check,
            self.assertRaises(HTTPException) as denied,
        ):
            await cf_routes.test_cloudflare_relay_health(user=self.user)
        self.assertEqual(denied.exception.status_code, 403)
        check.assert_not_awaited()

    async def test_manual_relay_configuration_and_template_controls(self):
        result = await cf_routes.configure_cloudflare_relay(
            cf_routes.CloudflareRelayManualPayload(
                url="https://custom-relay.example.workers.dev/",
                orchestrator_token=SecretStr("orch-manual-secret"),
                worker_secret=SecretStr("worker-manual-secret"),
                bucket="my-r2-bucket",
            ),
            user=self.user,
        )
        self.assertTrue(result["success"])
        state = await get_relay_state(self.job_store, user_id=self.user.id, user_store=self.user_store)
        self.assertEqual(state["url"], "https://custom-relay.example.workers.dev")
        self.assertTrue(state["configured"])

        templates_dir = Path(__file__).resolve().parent.parent / "simpletuner" / "templates"
        html = (
            Environment(loader=FileSystemLoader(str(templates_dir))).get_template("partials/cloud_cloudflare.html").render()
        )
        for expected_id in (
            'id="cf-relay-deploy"',
            'id="cf-relay-health"',
            'id="cf-relay-rotate"',
            'id="cf-relay-custom-url"',
            'id="cf-relay-save-manual"',
        ):
            self.assertIn(expected_id, html)

        js = RELAY_WORKER_SCRIPT.read_text(encoding="utf-8")
        for expected_token in (
            "worker.response",
            "/internal/broadcast",
            "worker.request",
            "job.validation",
            "job.milestone",
            "validations\\/",
            "media_storage",
        ):
            self.assertIn(expected_token, js)


if __name__ == "__main__":
    unittest.main()
