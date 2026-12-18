"""Tests for the Cloudflare Durable Objects relay worker package and management service."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from cryptography.fernet import Fernet
from fastapi import HTTPException
from jinja2 import Environment, FileSystemLoader
from pydantic import SecretStr

from simpletuner.cloudflare_relay import RELAY_WORKER_SCRIPT, RELAY_WRANGLER_TOML
from simpletuner.simpletuner_sdk.server.routes.cloud import cloudflare as cf_routes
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
from simpletuner.simpletuner_sdk.server.services.output_storage import OutputStore
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository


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
                client, self.account, script_name="simpletuner-relay", bucket_name="training-artifacts", first_deploy=True
            )
            second = await deploy_relay_worker(
                client,
                self.account,
                script_name="simpletuner-relay",
                bucket_name="training-artifacts",
                orchestrator_token=first["orchestrator_token"],
                worker_secret=first["worker_secret"],
                first_deploy=False,
            )

        self.assertEqual(first["url"], "https://simpletuner-relay.myteam.workers.dev")
        self.assertEqual(second["url"], first["url"])
        self.assertEqual(seen_metadata[0]["migrations"]["new_sqlite_classes"], ["WorkerPoolDO", "JobDO"])
        self.assertNotIn("migrations", seen_metadata[1])
        binding_names = {b["name"] for b in seen_metadata[0]["bindings"]}
        self.assertEqual(binding_names, {"WORKER_POOL", "JOB_STATE", "ORCHESTRATOR_TOKEN", "WORKER_SECRET", "ARTIFACTS"})

    async def test_relay_routes_deploy_health_and_disconnect(self):
        await save_account_credential(self.user.id, self.account, self.token, user_store=self.user_store)

        def cf_api_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "PUT" and "/workers/scripts/" in request.url.path:
                return httpx.Response(200, json={"success": True, "result": {"id": "st-relay"}})
            if request.method == "POST" and request.url.path.endswith("/subdomain"):
                return httpx.Response(200, json={"success": True, "result": {"enabled": True}})
            if request.method == "GET" and request.url.path.endswith("/workers/subdomain"):
                return httpx.Response(200, json={"success": True, "result": {"subdomain": "team"}})
            return httpx.Response(404, json={"success": False})

        client_cls = httpx.AsyncClient
        with patch(
            "simpletuner.simpletuner_sdk.server.services.cloudflare_config.api_client",
            side_effect=lambda token: client_cls(
                base_url="https://api.cloudflare.com/client/v4/",
                headers={"Authorization": f"Bearer {token}"},
                transport=httpx.MockTransport(cf_api_handler),
            ),
        ):
            deployed = await cf_routes.deploy_cloudflare_relay(
                cf_routes.CloudflareRelayDeployPayload(script_name="st-relay", bucket="st-r2-bucket"),
                request=self._request(),
                user=self.user,
            )

        self.assertTrue(deployed["success"])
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
            healthy = await check_relay_health(deployed["relay"]["url"], orch, client=mock_relay)
            rejected = await check_relay_health(deployed["relay"]["url"], "wrong-token", client=mock_relay)

        self.assertTrue(healthy["healthy"])
        self.assertEqual(healthy["workers_connected"], 1)
        self.assertEqual(healthy["workers_total"], 2)
        self.assertTrue(healthy["r2_bound"])
        self.assertFalse(rejected["healthy"])
        self.assertIn("rejected", rejected["detail"])

        # Token rotation replaces both encrypted secrets and re-deploys without migration.
        with patch(
            "simpletuner.simpletuner_sdk.server.services.cloudflare_config.api_client",
            side_effect=lambda token: client_cls(
                base_url="https://api.cloudflare.com/client/v4/",
                headers={"Authorization": f"Bearer {token}"},
                transport=httpx.MockTransport(cf_api_handler),
            ),
        ):
            rotated = await cf_routes.rotate_cloudflare_relay_tokens(request=self._request(), user=self.user)
        self.assertTrue(rotated["success"])
        new_orch, new_worker = await get_relay_tokens(self.user.id, user_store=self.user_store)
        self.assertIsNotNone(new_orch)
        self.assertIsNotNone(new_worker)
        self.assertNotEqual(new_orch, orch)
        self.assertNotEqual(new_worker, wrk)

        # Disconnect clears URL and secrets.
        cleared = await cf_routes.disconnect_cloudflare_relay(user=self.user)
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
            result = await check_relay_health("https://relay.example.com", "token", client=client)
        self.assertTrue(result["reachable"])
        self.assertFalse(result["healthy"])
        for reason in ("orchestrator", "worker", "R2"):
            self.assertIn(reason, result["detail"])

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
