"""Replicate machine callbacks through the orchestrator's remote-access gate."""

import base64
import hashlib
import hmac
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from simpletuner.simpletuner_sdk.server.middleware.remote_access import RemoteAccessGate
from simpletuner.simpletuner_sdk.server.routes import webhooks
from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import AuthContext


class ReplicateTunnelTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.state.remote_access_auth_required = True
        app.add_middleware(RemoteAccessGate)
        app.include_router(webhooks.router)
        self.client = self.enterContext(TestClient(app))
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.middleware.remote_access.get_auth_context",
                AsyncMock(return_value=AuthContext()),
            )
        )
        self.store = AsyncMock()
        self.store.get_provider_config.return_value = {"webhook_require_signature": False}
        self.job = SimpleNamespace(
            provider="replicate", status="running", job_id="tracking-id", user_id=17, metadata={}, cost_usd=None
        )
        self.store.get_job.return_value = None
        self.store.find_job_by_external_id.return_value = self.job
        self.enterContext(patch.object(webhooks, "get_job_store", return_value=self.store))
        self.key = b"fixture-key"
        self.secret = self.enterContext(
            patch.object(
                webhooks, "_get_webhook_signing_secret", AsyncMock(return_value=base64.b64encode(self.key).decode())
            )
        )
        self.sse = AsyncMock()
        self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.services.sse_manager.get_sse_manager", return_value=self.sse)
        )
        self.path = "/api/webhooks/replicate/prediction"

    def send(self, status="succeeded", key=None, timestamp=None, **extra):
        body = json.dumps(
            {
                **extra,
                "id": "prediction-id",
                "status": status,
                "output": ["https://example.com/result"],
                "input": {"hf_token": "fixture-private"},
            }
        ).encode()
        ts = str(timestamp if timestamp is not None else int(time.time()))
        signature = hmac.digest(key or self.key, b"delivery." + ts.encode() + b"." + body, hashlib.sha256)
        return self.client.post(
            self.path,
            content=body,
            headers={
                "webhook-id": "delivery",
                "webhook-timestamp": ts,
                "webhook-signature": "v1," + base64.b64encode(signature).decode(),
            },
        )

    def test_completion_prices_exact_profile_and_late_metrics_once(self):
        self.job.metadata = {"hardware_profile": "h100-x4"}
        self.assertEqual(self.send(metrics={"predict_time": 3600}).status_code, 200)
        self.assertAlmostEqual(self.store.update_job.await_args.args[1]["cost_usd"], 21.96)
        self.job.status = "completed"
        self.job.metadata["usd_per_second"] = 0.01
        self.assertEqual(self.send(metrics={"predict_time": 60}).status_code, 200)
        self.assertEqual(self.store.update_job.await_args.args[1], {"cost_usd": 0.6})
        self.job.cost_usd = 0.6
        self.assertEqual(self.send(metrics={"predict_time": 60}).status_code, 200)
        self.assertEqual(self.store.update_job.await_count, 2)

    def test_signed_terminal_delivery_is_scoped_and_idempotent(self):
        self.assertEqual(self.send().status_code, 200)
        self.store.find_job_by_external_id.assert_awaited_with("prediction-id", provider="replicate")
        args, kwargs = self.store.update_job.await_args
        self.assertEqual(args[0], "tracking-id")
        self.assertEqual(args[1]["status"], "completed")
        self.assertEqual(args[1]["output_url"], "https://example.com/result")
        self.assertEqual(kwargs, {"expected_status": "running"})
        self.assertNotIn("fixture-private", str(self.sse.broadcast.await_args))
        self.job.status = "completed"
        self.assertEqual(self.send().status_code, 200)
        self.assertEqual(self.send("starting").status_code, 200)
        self.store.update_job.assert_awaited_once()

    def test_named_credential_webhook_checks_the_job_owners_signing_key(self):
        self.job.metadata["replicate_credential_name"] = "training"
        owner_signing_key = b"owner-signing-key"
        self.secret.return_value = base64.b64encode(owner_signing_key).decode()
        with patch.object(
            webhooks, "get_replicate_job_auth", new=AsyncMock(return_value={"api_token": "owner-token"})
        ) as auth:
            self.assertEqual(self.send().status_code, 401)
            self.store.update_job.assert_not_awaited()
            self.assertEqual(self.send(key=owner_signing_key).status_code, 200)
        auth.assert_awaited_with(self.job)
        self.secret.assert_awaited_with(api_token="owner-token")
        self.store.update_job.assert_awaited_once()

    def test_signed_aborted_delivery_closes_prediction_without_a_start(self):
        self.assertEqual(self.send("aborted").status_code, 200)
        updates = self.store.update_job.await_args.args[1]
        self.assertEqual(updates["status"], "cancelled")
        self.assertIsNone(updates["started_at"])
        self.assertIn("before training started", updates["error_message"])
        self.job.status = "cancelled"
        self.assertEqual(self.send("processing").status_code, 200)
        self.store.update_job.assert_awaited_once()

    def test_signed_update_waits_for_registration_and_ignores_other_providers(self):
        self.store.get_job.return_value = SimpleNamespace(provider="local")
        self.store.find_job_by_external_id.return_value = None
        self.assertEqual(self.send().status_code, 503)
        self.store.update_job.assert_not_awaited()

    def test_probe_and_signed_receiver_are_the_only_public_paths(self):
        self.assertEqual(self.client.post("/api/webhooks/replicate/probe").status_code, 200)
        self.assertEqual(self.client.post("/api/webhooks/test", json={}).status_code, 401)
        self.assertEqual(self.client.post("/api/webhooks/replicate", json={}).status_code, 401)
        self.assertEqual(self.client.post(self.path, json={}).status_code, 401)
        self.assertEqual(self.send(key=b"wrong").status_code, 401)
        self.assertEqual(self.send(timestamp=1).status_code, 401)
        self.secret.return_value = None
        self.assertEqual(self.send().status_code, 503)
        self.store.update_job.assert_not_awaited()


class ReplicateProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_configured_tunnel_probe_and_login_page(self):
        from simpletuner.simpletuner_sdk.server.routes.cloud import providers

        app = FastAPI()
        app.include_router(webhooks.router)
        url = "https://train.example.net"
        store = AsyncMock()
        store.get_provider_config.return_value = {"webhook_url": url}
        with (
            patch.object(providers, "get_job_store", return_value=store),
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.http_client.get_async_client",
                return_value=httpx.AsyncClient(transport=httpx.ASGITransport(app=app)),
            ),
        ):
            result = await providers.test_webhook_connection("replicate")
            self.assertTrue(result.success, result.error)

        def login(request):
            self.assertEqual(str(request.url), url + "/api/webhooks/replicate/probe")
            return httpx.Response(200, text="Sign in")

        with (
            patch.object(providers, "get_job_store", return_value=store),
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.http_client.get_async_client",
                return_value=httpx.AsyncClient(transport=httpx.MockTransport(login)),
            ),
        ):
            result = await providers.test_webhook_connection("replicate")
            self.assertFalse(result.success)
            self.assertIn("probe", result.error)
