"""Tests for direct R2 validation media upload, durable gallery serving, and R2 lifecycle rules."""

from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from simpletuner.helpers.webhooks.worker_telemetry import WorkerTelemetrySender
from simpletuner.simpletuner_sdk.server.routes.cloud import cloudflare
from simpletuner.simpletuner_sdk.server.routes.cloud.cloudflare import check_cloud_access, manage_cloudflare
from simpletuner.simpletuner_sdk.server.routes.cloud.cloudflare import router as cloudflare_router
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth import UserStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import AuthContext, get_auth_context
from simpletuner.simpletuner_sdk.server.services.cloud.auth.stores.base import BaseAuthStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloudflare_media import (
    fetch_r2_media_object,
    fetch_r2_validation_gallery,
    flatten_validation_assets,
    select_default_r2_output_destination,
    validate_media_key,
)
from simpletuner.simpletuner_sdk.server.services.cloudflare_r2 import (
    VALIDATION_LIFECYCLE_RULE_ID,
    set_validation_lifecycle_rule,
)
from simpletuner.simpletuner_sdk.server.services.cloudflare_relay import save_relay_config
from simpletuner.simpletuner_sdk.server.services.output_storage import OutputStore


def _fake_user(user_id: int = 1):
    return SimpleNamespace(
        id=user_id,
        username="admin",
        is_admin=True,
        has_permission=lambda perm: True,
    )


class WorkerTelemetryR2UploadTests(unittest.TestCase):
    def test_uploads_validation_media_directly_to_r2_and_sends_compact_manifest(self):
        sender = WorkerTelemetrySender(
            "https://relay.example.workers.dev/api/jobs/job-77/status",
            "relay-worker-tok",
            relay_url="https://relay.example.workers.dev",
            relay_token="relay-worker-tok",
            job_id="job-77",
        )
        png_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload"
        mp4_bytes = b"\x00\x00\x00\x18ftypmp42fake-video"
        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfake-audio"

        puts: list[tuple[str, bytes, str]] = []

        class _FakeResponse:
            def __init__(self, status_code=200):
                self.status_code = status_code

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

        session = MagicMock()

        def _fake_put(url, *, headers, data, timeout, allow_redirects):
            puts.append((url, data, headers["Content-Type"]))
            return _FakeResponse(200)

        session.put.side_effect = _fake_put

        report = {
            "delivery_id": "deliv-1",
            "step": 1000,
            "message": "Validation complete",
            "timestamp": "2026-12-15T00:00:00Z",
            "images": [{"data": "data:image/png;base64," + base64.b64encode(png_bytes).decode(), "prompt": "a cat"}],
            "videos": [{"data": base64.b64encode(mp4_bytes).decode(), "content_type": "video/mp4", "name": "clip.mp4"}],
            "audios": [{"data": base64.b64encode(wav_bytes).decode(), "content_type": "audio/wav"}],
        }

        manifest = sender._upload_validation_media_to_r2(session, report)
        self.assertEqual(manifest["media_storage"], "cloudflare_r2")
        self.assertEqual(len(puts), 3)
        self.assertEqual(puts[0][1], png_bytes)
        self.assertEqual(puts[0][2], "image/png")
        self.assertIn("/api/media/validations/job-77/step-1000/deliv-1/", puts[0][0])
        self.assertEqual(puts[1][1], mp4_bytes)
        self.assertTrue(puts[1][0].endswith("/clip.mp4"))
        self.assertEqual(puts[2][1], wav_bytes)

        # Compact manifest contains R2 keys and metadata, no base64 payloads, plus flat media list for JobDO.
        self.assertNotIn("data", manifest["images"][0])
        self.assertEqual(manifest["images"][0]["prompt"], "a cat")
        self.assertEqual(manifest["images"][0]["size"], len(png_bytes))
        self.assertTrue(manifest["images"][0]["key"].startswith("validations/job-77/step-1000/deliv-1/"))
        self.assertEqual(manifest["videos"][0]["name"], "clip.mp4")
        self.assertEqual(len(manifest["media"]), 3)

    def test_falls_back_to_inline_when_relay_has_no_r2_bucket(self):
        sender = WorkerTelemetrySender(
            "https://relay.example.workers.dev/api/jobs/job-77/status",
            "relay-worker-tok",
            relay_url="https://relay.example.workers.dev",
            job_id="job-77",
        )
        session = MagicMock()
        resp = MagicMock()
        resp.status_code = 501
        session.put.return_value = resp

        original = {
            "delivery_id": "deliv-2",
            "images": [base64.b64encode(b"img").decode()],
        }
        result = sender._upload_validation_media_to_r2(session, original)
        self.assertIs(result, original)
        self.assertTrue(sender._r2_media_disabled)


class CloudflareR2ValidationMediaIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        OutputStore.reset_instance()
        UserStore.reset_instance()
        self.addCleanup(OutputStore.reset_instance)
        self.addCleanup(UserStore.reset_instance)

        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.enterContext(patch.object(BaseAuthStore, "_instances", {}))

        self.output_store = OutputStore(self.root / "storage.db")
        self.user_store = UserStore(self.root / "auth.db")
        self.user = await self.user_store.create_user(
            username="admin",
            email="admin@example.com",
            password="test-password-123!",
            is_admin=True,
        )
        self.job_store = AsyncJobStore(self.root)
        await self.job_store._ensure_initialized()
        self.addAsyncCleanup(self.job_store.close)

    async def asyncTearDown(self):
        self._tmp.cleanup()

    def test_validate_media_key_blocks_traversal(self):
        self.assertEqual(
            validate_media_key("/validations/job-1/step-10/d1/image_000.png"),
            "validations/job-1/step-10/d1/image_000.png",
        )
        self.assertEqual(
            validate_media_key("/jobs/job-1/validations/step-10/d1/image_000.png"),
            "jobs/job-1/validations/step-10/d1/image_000.png",
        )
        for bad in ("", "../secret", "validations/../etc/passwd", "other/bucket/file.png"):
            with self.assertRaises(ValueError):
                validate_media_key(bad)

    async def test_flatten_and_paginate_r2_validation_gallery_and_range_proxy(self):
        await save_relay_config(
            self.job_store,
            self.user.id,
            url="https://relay.example.workers.dev",
            bucket="simpletuner-artifacts",
            orchestrator_token="orch-secret-12345678",
            worker_secret="worker-secret-12345678",
            user_store=self.user_store,
        )

        from io import BytesIO

        from PIL import Image

        buf = BytesIO()
        Image.new("RGB", (16, 16), color=(20, 120, 220)).save(buf, format="PNG")
        real_png = buf.getvalue()

        manifests = [
            {
                "delivery_id": "d-1",
                "step": 500,
                "timestamp": "2026-12-15T01:00:00Z",
                "images": [
                    {
                        "key": "validations/job-9/step-500/d-1/img_0.png",
                        "name": "img_0.png",
                        "content_type": "image/png",
                        "size": len(real_png),
                        "prompt": "sunset",
                    }
                ],
                "videos": [
                    {
                        "key": "validations/job-9/step-500/d-1/vid_0.mp4",
                        "name": "vid_0.mp4",
                        "content_type": "video/mp4",
                        "size": 5000,
                    }
                ],
            }
        ]
        all_assets = flatten_validation_assets(manifests, checkpoint_name="checkpoint-500")
        self.assertEqual(len(all_assets), 2)
        self.assertEqual(
            all_assets[0]["url"],
            "/api/cloud/providers/cloudflare/media/validations/job-9/step-500/d-1/img_0.png",
        )
        only_images = flatten_validation_assets(manifests, checkpoint_name="checkpoint-500", images_only=True)
        self.assertEqual(len(only_images), 1)
        self.assertEqual(only_images[0]["kind"], "image")

        def _handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers.get("X-Orchestrator-Token"), "orch-secret-12345678")
            if request.url.path == "/api/jobs/job-9":
                return httpx.Response(200, json={"validations": manifests})
            if request.url.path.startswith("/api/media/validations/job-9/"):
                if request.headers.get("Range") == "bytes=0-3":
                    return httpx.Response(
                        206,
                        content=b"0123",
                        headers={
                            "Content-Type": "video/mp4",
                            "Content-Range": "bytes 0-3/10",
                            "Accept-Ranges": "bytes",
                        },
                    )
                return httpx.Response(200, content=real_png, headers={"Content-Type": "image/png"})
            return httpx.Response(404)

        with patch(
            "simpletuner.simpletuner_sdk.server.services.cloudflare_relay.UserStore",
            return_value=self.user_store,
        ):
            async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
                page = await fetch_r2_validation_gallery(
                    "job-9",
                    checkpoint_name="checkpoint-500",
                    offset=0,
                    limit=1,
                    include_inline_data=True,
                    store=self.job_store,
                    user_id=self.user.id,
                    client=client,
                )
                self.assertIsNotNone(page)
                self.assertEqual(page["total"], 2)
                self.assertEqual(page["next_offset"], 1)
                self.assertEqual(page["source"], "cloudflare_r2")
                self.assertTrue(page["assets"][0]["data"].startswith("data:image/png;base64,"))

                # Verify review_validation_images contact sheet renders from R2-fetched inline data.
                from simpletuner.simpletuner_sdk.server.services.agents.validation_review import (
                    ImagePage,
                    write_review_sheet,
                )

                sheet_path = self.root / "review_sheet.jpg"
                desc = write_review_sheet(
                    ImagePage("Run job-9 R2", [(page["assets"][0]["name"], page["assets"][0]["data"])], None),
                    sheet_path,
                )
                self.assertTrue(sheet_path.exists())
                self.assertIn("1. img_0.png", desc)

                status_code, body, headers = await fetch_r2_media_object(
                    "validations/job-9/step-500/d-1/vid_0.mp4",
                    range_header="bytes=0-3",
                    store=self.job_store,
                    user_id=self.user.id,
                    client=client,
                )
                self.assertEqual(status_code, 206)
                self.assertEqual(body, b"0123")
                self.assertEqual(headers["Content-Range"], "bytes 0-3/10")
                self.assertEqual(headers["Accept-Ranges"], "bytes")

    async def test_r2_lifecycle_rule_api_and_default_r2_destination_selection(self):
        # Verify default R2 destination selection prefers the relay bucket.
        fake_store = MagicMock()
        fake_store.list_destinations.return_value = [
            {"name": "Local", "kind": "directory", "path": "/tmp/out"},
            {"name": "R2 Other", "kind": "s3", "bucket": "other-bucket", "endpoint": "https://abc.r2.cloudflarestorage.com"},
            {
                "name": "R2 Relay",
                "kind": "s3",
                "bucket": "simpletuner-artifacts",
                "endpoint": "https://abc.r2.cloudflarestorage.com",
            },
        ]
        chosen = select_default_r2_output_destination(
            self.user.id,
            relay_bucket="simpletuner-artifacts",
            output_store=fake_store,
        )
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["name"], "R2 Relay")

        # Verify lifecycle API merges with existing unrelated rules.
        captured_put: dict = {}

        def _cf_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and request.url.path.endswith("/lifecycle"):
                return httpx.Response(
                    200,
                    json={
                        "success": True,
                        "result": {
                            "rules": [
                                {"id": "keep-other-rule", "enabled": True, "conditions": {"prefix": "tmp/"}},
                                {"id": VALIDATION_LIFECYCLE_RULE_ID, "enabled": True, "conditions": {"prefix": "jobs/"}},
                            ]
                        },
                    },
                )
            if request.method == "PUT" and request.url.path.endswith("/lifecycle"):
                import json

                captured_put["body"] = json.loads(request.content.decode())
                return httpx.Response(200, json={"success": True, "result": captured_put["body"]})
            return httpx.Response(404)

        async with httpx.AsyncClient(
            base_url="https://api.cloudflare.com/client/v4",
            transport=httpx.MockTransport(_cf_handler),
        ) as client:
            result = await set_validation_lifecycle_rule(
                client,
                "0123456789abcdef0123456789abcdef",
                "default",
                "simpletuner-artifacts",
                14,
            )
            self.assertTrue(result["enabled"])
            self.assertEqual(result["retention_days"], 14)
            self.assertEqual(result["prefix"], "validations/")
            rules = captured_put["body"]["rules"]
            self.assertEqual([r["id"] for r in rules], ["keep-other-rule", VALIDATION_LIFECYCLE_RULE_ID])
            self.assertEqual(rules[1]["conditions"]["prefix"], "validations/")
            self.assertEqual(rules[1]["deleteObjectsTransition"]["condition"]["maxAge"], 14 * 86400)

    async def test_missing_bucket_does_not_save_unapplied_retention_settings(self):
        app = FastAPI()
        app.include_router(cloudflare_router, prefix="/api/cloud")
        app.dependency_overrides[check_cloud_access] = lambda: _fake_user(self.user.id)
        app.dependency_overrides[manage_cloudflare] = lambda: _fake_user(self.user.id)
        with patch.object(cloudflare, "get_job_store", return_value=self.job_store):
            before = await cloudflare.get_cloudflare_config(self.job_store)
            response = TestClient(app).put(
                "/api/cloud/providers/cloudflare/storage/lifecycle",
                json={"validation_retention_days": 17, "default_r2_artifacts": False, "apply_to_bucket": True},
            )
            self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(await cloudflare.get_cloudflare_config(self.job_store), before)

    async def test_cloudflare_lifecycle_and_media_routes_and_template(self):
        app = FastAPI()
        app.include_router(cloudflare_router, prefix="/api/cloud")
        user = _fake_user(self.user.id)
        app.dependency_overrides[check_cloud_access] = lambda: user
        app.dependency_overrides[manage_cloudflare] = lambda: user
        app.dependency_overrides[get_auth_context] = lambda: AuthContext(user=user, is_authenticated=True)

        with (
            patch(
                "simpletuner.simpletuner_sdk.server.routes.cloud.cloudflare.get_job_store",
                return_value=self.job_store,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.routes.cloud.cloudflare.fetch_r2_media_object",
                new=AsyncMock(return_value=(206, b"abc", {"Content-Type": "video/mp4", "Accept-Ranges": "bytes"})),
            ),
        ):
            client = TestClient(app)
            resp = client.put(
                "/api/cloud/providers/cloudflare/storage/lifecycle",
                json={"validation_retention_days": 14, "default_r2_artifacts": False, "apply_to_bucket": False},
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(resp.json()["validation_retention_days"], 14)
            self.assertFalse(resp.json()["default_r2_artifacts"])

            media_ok = client.get("/api/cloud/providers/cloudflare/media/jobs/job-1/validations/step-1/d/a.mp4")
            self.assertEqual(media_ok.status_code, 206)
            self.assertEqual(media_ok.content, b"abc")
            self.assertEqual(media_ok.headers["accept-ranges"], "bytes")

            media_bad = client.get("/api/cloud/providers/cloudflare/media/not-jobs/secret.txt")
            self.assertEqual(media_bad.status_code, 400)

        template = Path("simpletuner/templates/partials/cloud_cloudflare.html").read_text(encoding="utf-8")
        self.assertIn('id="cf-r2-lifecycle-form"', template)
        self.assertIn('id="cf-r2-retention-days"', template)
        self.assertIn('id="cf-r2-default-artifacts"', template)
        self.assertIn('id="cf-r2-apply-lifecycle"', template)


if __name__ == "__main__":
    unittest.main()
