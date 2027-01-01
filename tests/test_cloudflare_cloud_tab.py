"""Tests for the Cloud page Cloudflare tab, account sharing, and transport default."""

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

from simpletuner.simpletuner_sdk.server.routes.cloud import cloudflare as cf_routes
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth import UserStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.stores.base import BaseAuthStore
from simpletuner.simpletuner_sdk.server.services.cloud.provider_registry import (
    get_available_provider_ids,
    get_enriched_providers,
    get_provider_ids,
)
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloudflare_config import (
    get_cloudflare_config,
    get_saved_account_credential,
    normalize_worker_transport,
)
from simpletuner.simpletuner_sdk.server.services.output_storage import OutputStore
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository


class CloudflareCloudTabTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.account = "a" * 32
        self.token = "cf-secret-token-value"

        OutputStore.reset_instance()
        UserStore.reset_instance()
        self.addCleanup(OutputStore.reset_instance)
        self.addCleanup(UserStore.reset_instance)

        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.enterContext(patch.object(BaseAuthStore, "_instances", {}))
        self.output_store = OutputStore(self.root / "storage.db")
        self.user_store = UserStore(self.root / "auth.db")
        self.enterContext(patch.object(UserStore, "_instance", self.user_store))
        self.enterContext(patch("simpletuner.simpletuner_sdk.server.services.cloud.credential_resolver._resolver", None))
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloudflare_config.UserStore",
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
                "simpletuner.simpletuner_sdk.server.routes.cloud._shared.get_job_store",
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

    def _mock_cf_api(self, handler):
        client = httpx.AsyncClient
        return patch(
            "simpletuner.simpletuner_sdk.server.services.cloudflare_config.api_client",
            side_effect=lambda token: client(
                base_url="https://api.cloudflare.com/client/v4/",
                headers={"Authorization": f"Bearer {token}"},
                transport=httpx.MockTransport(handler),
            ),
        )

    def _request(self, remote_access=None):
        return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(remote_access=remote_access)))

    def _auth(self, permissions: set[str] | None = None):
        perms = permissions if permissions is not None else {"api.access", "admin.config"}
        return SimpleNamespace(
            user=self.user,
            has_permission=lambda perm: perm in perms,
        )

    def test_provider_registry_registers_cloudflare_without_breaking_vast_order(self):
        ids = get_provider_ids()
        self.assertIn("cloudflare", ids)
        self.assertEqual(ids[ids.index("replicate") + 1], "vast")
        self.assertNotIn("cloudflare", get_available_provider_ids())

    def test_normalize_worker_transport_validates_values(self):
        self.assertEqual(normalize_worker_transport(None), "direct")
        self.assertEqual(normalize_worker_transport("DIRECT"), "direct")
        self.assertEqual(normalize_worker_transport("cloudflare"), "cloudflare")
        with self.assertRaises(ValueError):
            normalize_worker_transport("tunnel")

    async def test_connect_account_shares_r2_credential_and_updates_enriched_providers(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers["Authorization"], f"Bearer {self.token}")
            if request.url.path.endswith("/r2/buckets"):
                return httpx.Response(200, json={"success": True, "result": {"buckets": []}})
            if request.url.path.endswith("/workers/scripts"):
                return httpx.Response(200, json={"success": True, "result": []})
            if request.url.path.endswith("/workers/durable_objects/namespaces"):
                return httpx.Response(403, json={"success": False, "errors": [{"message": "forbidden"}]})
            return httpx.Response(404, json={"success": False})

        with self._mock_cf_api(handler):
            result = await cf_routes.connect_cloudflare_account(
                cf_routes.CloudflareAccountPayload(account_id=self.account.upper(), token=SecretStr(self.token)),
                user=self.user,
            )

        self.assertTrue(result["success"])
        self.assertEqual(result["account_id"], self.account)
        self.assertEqual(
            result["capabilities"],
            {"r2": "available", "workers": "available", "durable_objects": "denied", "artifacts": "unavailable"},
        )
        self.assertNotIn(self.token, json.dumps(result))

        # Credential is saved in the exact slot used by /api/storage/r2/*.
        saved = await get_saved_account_credential(self.user.id, user_store=self.user_store)
        self.assertEqual(saved, (self.account, self.token))

        # Enriched providers reflect configured=True for Cloudflare.
        providers = await get_enriched_providers(self.user.id)
        cf_provider = next(p for p in providers if p["id"] == "cloudflare")
        self.assertTrue(cf_provider["configured"])
        self.assertEqual(cf_provider["account_id"], self.account)
        self.assertEqual(cf_provider["default_worker_transport"], "direct")

        # Test-access uses the saved credential cleanly.
        with self._mock_cf_api(handler):
            tested = await cf_routes.test_cloudflare_access(self._request(), user=self.user)
        self.assertTrue(tested["success"])
        self.assertEqual(tested["credential_source"], "saved")
        self.assertEqual(tested["capabilities"]["r2"], "available")

        # Disconnect clears the saved credential.
        disconnected = await cf_routes.disconnect_cloudflare_account(user=self.user)
        self.assertTrue(disconnected["deleted"])
        self.assertIsNone(await get_saved_account_credential(self.user.id, user_store=self.user_store))

    async def test_connect_account_accepts_artifacts_only_token(self):
        def handler(request):
            if request.url.path.endswith("/artifacts/namespaces"):
                return httpx.Response(200, json={"success": True, "result": []})
            return httpx.Response(403, json={"success": False})

        with self._mock_cf_api(handler):
            result = await cf_routes.connect_cloudflare_account(
                cf_routes.CloudflareAccountPayload(account_id=self.account, token=SecretStr(self.token)), user=self.user
            )
        self.assertEqual(result["capabilities"]["artifacts"], "available")
        self.assertEqual(await get_saved_account_credential(self.user.id), (self.account, self.token))

    async def test_connect_account_rejects_denied_token(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, json={"success": False, "errors": [{"message": "denied"}]})

        with self._mock_cf_api(handler), self.assertRaises(HTTPException) as exc:
            await cf_routes.connect_cloudflare_account(
                cf_routes.CloudflareAccountPayload(account_id=self.account, token=SecretStr("bad-token")),
                user=self.user,
            )
        self.assertEqual(exc.exception.status_code, 403)
        self.assertIsNone(await get_saved_account_credential(self.user.id, user_store=self.user_store))

    async def test_transport_default_persists_and_audits_without_interrupting_workers(self):
        initial = await cf_routes.get_cloudflare_settings(self._request(), auth=self._auth())
        self.assertEqual(initial["default_worker_transport"], "direct")
        self.assertFalse(initial["configured"])
        self.assertTrue(initial["can_manage_transport"])

        updated = await cf_routes.update_default_worker_transport(
            cf_routes.CloudflareTransportPayload(default_worker_transport="cloudflare"),
            request=self._request(),
            user=self.user,
        )
        self.assertTrue(updated["success"])
        self.assertEqual(updated["default_worker_transport"], "cloudflare")
        self.assertIn("not interrupted", updated["message"])

        persisted = await get_cloudflare_config(self.job_store)
        self.assertEqual(persisted["default_worker_transport"], "cloudflare")

        audit = await self.job_store.get_audit_log(limit=10)
        self.assertTrue(any(entry["action"] == "cloudflare.transport_default.updated" for entry in audit))

    async def test_settings_falls_back_to_remote_access_account(self):
        remote = SimpleNamespace(
            config={"owner": self.user.id, "remembered": True, "account": self.account},
            status=lambda: {"enabled": True, "hostname": "train.example.com", "phase": "connected"},
        )
        settings = await cf_routes.get_cloudflare_settings(self._request(remote_access=remote), auth=self._auth())
        self.assertTrue(settings["configured"])
        self.assertEqual(settings["credential_source"], "remote_access")
        self.assertEqual(settings["account_id"], self.account)
        self.assertEqual(settings["remote_access"]["hostname"], "train.example.com")

    def test_cloud_cloudflare_template_renders_all_subtabs_and_reuses_remote_access(self):
        templates_dir = Path(__file__).resolve().parent.parent / "simpletuner" / "templates"
        env = Environment(loader=FileSystemLoader(str(templates_dir)))
        html = env.get_template("partials/cloud_cloudflare.html").render()
        for expected_id in (
            'id="cloud-cloudflare-panel"',
            'id="cf-tab-overview"',
            'id="cf-tab-storage"',
            'id="cf-tab-relay"',
            'id="cf-tab-tunnel"',
            'id="cf-transport-direct"',
            'id="cf-transport-cloudflare"',
            'id="cloud-cf-remote-access-hostname"',
            'id="cf-r2-bucket"',
        ):
            self.assertIn(expected_id, html)
        # Ensure remote_access component IDs are uniquely namespaced for the Cloudflare tab.
        self.assertNotIn('id="remote-access-hostname"', html)


if __name__ == "__main__":
    unittest.main()
