"""Tests for direct R2 validation media upload, durable gallery serving, and R2 lifecycle rules."""

from __future__ import annotations

import base64
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import requests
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
    relay_target,
    validate_media_key,
)
from simpletuner.simpletuner_sdk.server.services.cloudflare_r2 import (
    VALIDATION_LIFECYCLE_RULE_ID,
    set_validation_lifecycle_rule,
)
from simpletuner.simpletuner_sdk.server.services.cloudflare_relay import save_relay_config
from simpletuner.simpletuner_sdk.server.services.output_storage import Destination, OutputStore, StorageSettings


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

        def sign(url, **options):
            self.assertTrue(url.endswith("/api/workers/job/job-77/validation-upload"))
            return MagicMock(
                **{"json.return_value": {"url": "https://data.r2.cloudflarestorage.com/bucket/" + options["json"]["key"]}}
            )

        session.post.side_effect = sign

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
        self.assertIn(".r2.cloudflarestorage.com/bucket/validations/job-77/step-1000/deliv-1/", puts[0][0])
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

    def test_validation_producers_populate_offline_checkpoints_by_step(self):
        import torch
        from PIL import Image

        from simpletuner.helpers.training import validation_audio, validation_images, validation_video
        from simpletuner.helpers.training.state_tracker import StateTracker
        from simpletuner.helpers.webhooks.handler import WebhookHandler
        from simpletuner.simpletuner_sdk.server.routes import checkpoints, workers
        from simpletuner.simpletuner_sdk.server.services import cloudflare_media, worker_checkpoint_service

        env = {
            "SIMPLETUNER_WORKER_STATUS_URL": "https://relay.example/api/jobs/demo/status",
            "SIMPLETUNER_WORKER_TOKEN": "relay-token",
            "SIMPLETUNER_CF_WORKER_TOKEN": "worker-token",
            "SIMPLETUNER_CF_RELAY_URL": "https://relay.example",
            "SIMPLETUNER_JOB_ID": "demo",
        }
        samples = [(0, "", 0), (200, "blue car", 42)]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, env),
            patch("requests.Session") as factory,
            patch.object(StateTracker, "get_job_id", return_value="demo"),
            patch.object(StateTracker, "get_global_step") as step,
        ):
            session = factory.return_value.__enter__.return_value
            session.post.return_value.status_code = 200
            session.post.return_value.json.return_value = {"url": "https://bucket.example/upload"}
            session.put.return_value.status_code = 200
            handler = WebhookHandler(None, "worker")
            clip = Path(directory, "clip.mp4")
            clip.write_bytes(b"encoded-video")
            with patch.object(StateTracker, "get_webhook_handler", return_value=handler):
                for number, prompt, seed in samples:
                    step.return_value = number
                    images = {"test": [Image.new("RGB", (2, 2))]}
                    validation_images.log_images_to_webhook(images, "test", prompt, {}, seed=seed)
                    validation_video.log_videos_to_webhook({}, {"test": [clip]}, "test", prompt, {}, seed=seed)
                    validation_audio.log_audio_to_webhook({"test": [torch.zeros(8)]}, "test", prompt, seed=seed)
            handler.close_worker_telemetry()

        posts = session.post.call_args_list
        manifests = [
            call.kwargs["json"] for call in posts if call.args[0] == "https://relay.example/api/jobs/demo/validation"
        ]
        signed = [call.kwargs["json"]["key"] for call in posts if call.args[0].endswith("/validation-upload")]
        self.assertEqual(len(manifests), 6)
        self.assertEqual(session.put.call_count, 6)
        self.assertEqual(signed, [record["media"][0]["key"] for record in manifests])
        for manifest in manifests:
            number = manifest["step"]
            self.assertTrue(manifest["media"][0]["key"].startswith(f"validations/demo/step-{number}/"))
        manifests.append({"images": [{"key": "validations/demo/step-latest/legacy.png"}]})
        self.assertEqual(len(flatten_validation_assets(manifests)), 7)

        job = SimpleNamespace(provider="worker", job_id="demo", user_id=1, metadata={"worker_id": "gone"})
        app = FastAPI()
        app.include_router(checkpoints.router)
        app.dependency_overrides[checkpoints.get_current_user] = lambda: _fake_user()
        with (
            TestClient(app) as client,
            patch.object(worker_checkpoint_service, "get_checkpoint_job", return_value=job),
            patch.object(worker_checkpoint_service, "_request_worker", side_effect=AssertionError("offline")),
            patch.object(workers, "is_worker_connected", return_value=False),
            patch.object(cloudflare_media, "fetch_job_validation_manifests", return_value=manifests),
        ):
            listing = client.get("/api/checkpoints?environment=demo")
            self.assertEqual(listing.status_code, 200, listing.text)
            self.assertEqual(listing.json()["source"], "cloudflare_r2")
            self.assertEqual([row["step"] for row in listing.json()["checkpoints"]], [200, 0])
            for number, prompt, seed in samples:
                page = client.get(f"/api/checkpoints/checkpoint-{number}/assets?environment=demo")
                self.assertEqual(page.status_code, 200, page.text)
                self.assertEqual(page.json()["total"], 3)
                assets = page.json()["assets"]
                self.assertCountEqual([asset["kind"] for asset in assets], ["image", "video", "audio"])
                for asset in assets:
                    self.assertEqual((asset["step"], asset["prompt"], asset["seed"]), (number, prompt, seed))

    def test_unknown_steps_are_only_visible_in_unscoped_gallery(self):
        records = [
            {"step": step, "images": [{"key": f"validations/demo/{idx}/image.png"}]}
            for idx, step in enumerate([None, "unknown", True, 1.5])
        ]
        self.assertEqual(len(flatten_validation_assets(records)), len(records))
        self.assertEqual(flatten_validation_assets(records, checkpoint_name="checkpoint-1"), [])
        self.assertEqual(flatten_validation_assets(records, checkpoint_name="checkpoint-unknown"), [])
        records.append({"step": 1, "payload": {"images": [{"key": "validations/demo/step-1/img.png"}]}})
        rolling = flatten_validation_assets(records, checkpoint_name="checkpoint-1-rolling")
        self.assertEqual([row["step"] for row in rolling], [1])
        self.assertIsNone(rolling[0]["seed"])

    def test_unbound_bucket_never_sends_inline_validation(self):
        sender = WorkerTelemetrySender(
            "https://relay.example.workers.dev/api/jobs/job-77/status",
            "relay-worker-tok",
            relay_url="https://relay.example.workers.dev",
            job_id="job-77",
        )
        session = MagicMock()
        session.post.return_value.raise_for_status.side_effect = requests.HTTPError("Missing bucket")
        original = {"delivery_id": "deliv-2", "images": [base64.b64encode(b"img").decode()]}
        with self.assertRaises(requests.HTTPError):
            sender._upload_validation_media_to_r2(session, original)
        session.put.assert_not_called()
        self.assertNotIn("images", session.post.call_args.kwargs["json"])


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

    def save_targets(self):
        self.output_store.save(
            self.user.id,
            StorageSettings(
                destinations=[
                    Destination(
                        name=name,
                        kind="s3",
                        bucket=bucket,
                        endpoint="https://abc.r2.cloudflarestorage.com",
                        r2_jurisdiction="default",
                        checkpoints=True,
                        validations=True,
                        access_key="id",
                        secret_key="secret",
                    )
                    for name, bucket in (("R2 Other", "other-bucket"), ("R2 Relay", "simpletuner-artifacts"))
                ]
            ),
        )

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

        self.save_targets()

        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/jobs/job-9":
                self.assertEqual(request.headers.get("X-Orchestrator-Token"), "orch-secret-12345678")
                return httpx.Response(200, json={"validations": manifests})
            if request.url.path.startswith("/simpletuner-artifacts/validations/job-9/"):
                self.assertNotIn("X-Orchestrator-Token", request.headers)
                self.assertEqual(request.url.params["X-Amz-Expires"], "300")
                self.assertEqual(request.url.host, "abc.r2.cloudflarestorage.com")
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
        self.save_targets()
        chosen = relay_target(
            self.output_store.read(self.user.id).destinations, {"bucket": "simpletuner-artifacts"}, purpose="checkpoints"
        )
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.name, "R2 Relay")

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

    def test_same_bucket_name_requires_the_relay_account_and_jurisdiction(self):
        self.save_targets()
        target = self.output_store.read(self.user.id).destinations[-1]
        us = target.model_copy(update={"endpoint": "https://abc.us.r2.cloudflarestorage.com", "r2_jurisdiction": "us"})
        other = target.model_copy(update={"endpoint": "https://other.r2.cloudflarestorage.com"})
        relay = {"bucket": target.bucket, "account_id": "abc", "jurisdiction": "default"}
        for purpose in ("validations", "checkpoints"):
            self.assertIs(relay_target([other, us, target], relay, purpose=purpose), target)
            self.assertIsNone(relay_target([other, us], relay, purpose=purpose))
            self.assertIsNone(relay_target([other, target], {"bucket": target.bucket}, purpose=purpose))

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

    async def test_disconnected_job_gallery_agent_and_monitor_share_the_manifest(self):
        from simpletuner.simpletuner_sdk.server.routes.cloud import jobs as routes
        from simpletuner.simpletuner_sdk.server.services import cloudflare_media as media
        from simpletuner.simpletuner_sdk.server.services import worker_checkpoint_service as gallery
        from simpletuner.simpletuner_sdk.server.services import worker_repository
        from simpletuner.simpletuner_sdk.server.services.agents import validation_review as review
        from simpletuner.simpletuner_sdk.server.services.cloud.storage import job_repository as jobs

        user = _fake_user(self.user.id)
        repo = jobs.JobRepository(self.root / "offline.db")
        workers = worker_repository.WorkerRepository(self.root / "workers.db")
        job = jobs.UnifiedJob(
            job_id="done",
            job_type=jobs.JobType.CLOUD,
            provider="worker",
            status="completed",
            config_name="demo",
            created_at="2026-01-01T00:00:00Z",
            user_id=user.id,
            metadata={"worker_id": "gone"},
        )
        await repo.add(job)
        key = "validations/done/step-4/a/run.png"
        records = [{"delivery_id": "a", "step": 4, "images": [{"key": key, "content_type": "image/png"}]}]
        with (
            patch.object(media, "fetch_job_validation_manifests", return_value=records),
            patch.object(media, "fetch_r2_media_object", return_value=(200, b"img", {})),
            patch.object(media, "sign_validation_object", return_value="https://example.invalid/signed"),
            patch.object(worker_repository, "get_worker_repository", return_value=workers),
            patch.object(gallery, "get_job_repository", return_value=repo),
            patch.object(review, "get_job_repository", return_value=repo),
            patch.object(routes, "get_job_store", return_value=SimpleNamespace(get_job=repo.get)),
            patch.object(routes, "enrich_jobs_with_queue_info", new=AsyncMock(side_effect=lambda vals: vals)),
            patch.object(gallery, "_request_worker", side_effect=AssertionError("offline")),
        ):
            page = await gallery.get_checkpoint_assets("demo", user, "checkpoint-4", job_id="done")
            self.assertEqual(page["assets"][0]["key"], key)
            images = await review.validation_page({"job_id": "done"}, "demo", user)
            self.assertEqual(images.samples, [("run.png", "data:image/png;base64,aW1n")])
            detail = await routes.monitor_job("done", user)
            self.assertEqual(detail["members"][0]["status"], "offline")
            (event,) = detail["validations"]
            self.assertEqual(event["outputs"][0]["reference"], page["assets"][0]["url"])
            response = await routes.download_validation_output("done", event["id"], "image", 1, user)
            self.assertEqual(response.headers["location"], "https://example.invalid/signed")

    async def test_retention_rejects_stale_binding_before_policy_writes(self):
        payload = cloudflare.CloudflareStorageLifecyclePayload(
            validation_retention_days=7, apply_to_bucket=True, bucket="training"
        )
        with (
            patch.object(cloudflare, "get_job_store", return_value=self.job_store),
            patch.object(cloudflare, "get_relay_state", return_value={"bucket": "relay-data"}),
            patch.object(cloudflare, "set_validation_lifecycle_rule") as apply,
            self.assertRaises(cloudflare.HTTPException) as error,
        ):
            await cloudflare.update_r2_storage_lifecycle(payload, None, self.user)
        self.assertEqual(error.exception.status_code, 409)
        apply.assert_not_awaited()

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
            patch.object(self.job_store, "get_job", return_value=SimpleNamespace(user_id=user.id)),
            patch.object(cloudflare, "sign_validation_object", return_value="https://r2.example.invalid/signed"),
        ):
            client = TestClient(app)
            resp = client.put(
                "/api/cloud/providers/cloudflare/storage/lifecycle",
                json={"validation_retention_days": 14, "default_r2_artifacts": False, "apply_to_bucket": False},
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(resp.json()["validation_retention_days"], 14)
            self.assertFalse(resp.json()["default_r2_artifacts"])

            media_ok = client.get(
                "/api/cloud/providers/cloudflare/media/validations/job-1/step-1/d/a.mp4",
                headers={"Range": "bytes=0-2"},
                follow_redirects=False,
            )
            self.assertEqual(media_ok.status_code, 307)
            self.assertEqual(media_ok.headers["location"], "https://r2.example.invalid/signed")
            self.assertEqual(media_ok.headers["cache-control"], "private, no-store")

            media_bad = client.get("/api/cloud/providers/cloudflare/media/not-jobs/secret.txt")
            self.assertEqual(media_bad.status_code, 400)

        template = Path("simpletuner/templates/partials/cloud_cloudflare.html").read_text(encoding="utf-8")
        self.assertIn('id="cf-r2-lifecycle-form"', template)
        self.assertIn('id="cf-r2-retention-days"', template)
        self.assertIn('id="cf-r2-default-artifacts"', template)
        self.assertIn('id="cf-r2-apply-lifecycle"', template)


if __name__ == "__main__":
    unittest.main()
