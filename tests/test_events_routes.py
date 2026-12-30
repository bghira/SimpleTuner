"""
Unit tests for events API routes.

Tests cover:
- POST /api/events/callback
- Client disconnect handling
"""

from __future__ import annotations

import asyncio
import base64
import json
import unittest
from contextlib import aclosing
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from PIL import Image
from starlette.requests import ClientDisconnect, Request

from simpletuner.helpers.webhooks.events import validation_output_event
from simpletuner.simpletuner_sdk.server.services.callback_service import CallbackService
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.event_store import EventStore
from simpletuner.simpletuner_sdk.server.services.sse_manager import SSEManager


class CallbackHandlerTestCase(unittest.TestCase):
    """Test suite for callback handler behavior."""

    def test_callback_client_disconnect_handled_gracefully(self) -> None:
        """Test that ClientDisconnect is caught and doesn't raise.

        This tests the exception handling added to prevent stack traces
        when a training process is killed mid-callback (e.g., during cancellation).
        """
        from simpletuner.simpletuner_sdk.server.routes.events import handle_callback

        # Create a mock request that raises ClientDisconnect on json()
        mock_request = MagicMock()
        mock_request.json = AsyncMock(side_effect=ClientDisconnect())

        # Run the async handler - should not raise
        result = asyncio.run(handle_callback(mock_request))

        # Should return gracefully with appropriate message
        self.assertEqual(result["message"], "Client disconnected")

    def test_callback_success(self) -> None:
        """Test that callback handler processes valid requests."""
        from simpletuner.simpletuner_sdk.server.routes.events import handle_callback

        # Create a mock request with valid JSON
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"type": "test", "status": "ok"})

        # Mock the callback service
        mock_service = MagicMock()
        mock_service.handle_incoming.return_value = None

        with unittest.mock.patch(
            "simpletuner.simpletuner_sdk.server.routes.events._get_callback_service",
            return_value=mock_service,
        ):
            result = asyncio.run(handle_callback(mock_request))

        self.assertEqual(result["message"], "Callback received successfully")
        mock_service.handle_incoming.assert_called_once_with({"type": "test", "status": "ok"})


class ValidationReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_completed_validation_replays_on_new_connections_and_reconnects(self):
        from simpletuner.simpletuner_sdk.server.routes.events import events_stream

        callbacks = CallbackService(EventStore())
        before = callbacks.handle_incoming({"type": "notification", "message": "Before validation"})
        preview = callbacks.handle_incoming(
            {"type": "validation.image", "message": "Sampling", "step": 5, "images": ["preview"]}
        )
        self.assertNotIn("global_step", preview.data)
        result = callbacks.handle_incoming(
            {"type": "training.validation", "message": "Finished", "global_step": 45, "images": ["final"]}
        )
        marker = callbacks.handle_incoming({"type": "notification", "message": "After validation"})
        for headers in ([], [(b"last-event-id", before.id.encode())]):
            with self.subTest(headers=headers):
                manager = SSEManager()
                request = Request(
                    {
                        "type": "http",
                        "headers": headers,
                        "app": SimpleNamespace(state=SimpleNamespace(callback_service=callbacks)),
                    }
                )
                with (
                    patch("simpletuner.simpletuner_sdk.server.routes.events.get_sse_manager", return_value=manager),
                    patch(
                        "simpletuner.simpletuner_sdk.server.routes.events.get_auth_middleware",
                        return_value=AsyncMock(return_value=SimpleNamespace(is_authenticated=False)),
                    ),
                ):
                    response = await events_stream(request, _user=None)
                    images = []
                    async with aclosing(response.body_iterator) as stream:
                        async with asyncio.timeout(2):
                            async for item in stream:
                                if item.get("event") == "callback:validation":
                                    images.append((item["id"], json.loads(item["data"])))
                                if item.get("id") == marker.id:
                                    break
                    self.assertEqual([identifier for identifier, _ in images], [result.id])
                    self.assertEqual(images[0][1]["images"], ["final"])
                    self.assertEqual(images[0][1]["data"]["global_step"], 45)
                    self.assertTrue(images[0][1]["is_replay"])

    async def test_compact_replay_omits_embedded_media_and_preserves_live_events(self):
        from simpletuner.simpletuner_sdk.server.routes.events import events_stream, validation_media

        callbacks = CallbackService(EventStore(max_events=2))
        request = Request(
            {"type": "http", "headers": [], "app": SimpleNamespace(state=SimpleNamespace(callback_service=callbacks))}
        )
        buffer = BytesIO()
        Image.new("RGB", (800, 600), "blue").save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        remote = "/api/cloud/providers/cloudflare/media/validations/job/sample.png"
        payload = {
            **validation_output_event("lake", "A mountain lake", step=0, seed=42),
            "images": [encoded, remote],
            "videos": [{"src": "data:video/mp4;base64,dmlkZW8="}],
            "audios": [{"src": "data:audio/wav;base64,YXVkaW8="}],
        }
        event = callbacks.handle_incoming(payload)
        with (
            patch("simpletuner.simpletuner_sdk.server.routes.events.get_sse_manager", return_value=SSEManager()),
            patch(
                "simpletuner.simpletuner_sdk.server.routes.events.get_auth_middleware",
                return_value=AsyncMock(return_value=SimpleNamespace(is_authenticated=False)),
            ),
        ):
            response = await events_stream(request, compact_replay=True, _user=None)
            validations = []
            async with aclosing(response.body_iterator) as stream:
                async with asyncio.timeout(3):
                    async for item in stream:
                        if item.get("event") != "callback:validation":
                            continue
                        validations.append(json.loads(item["data"]))
                        if len(validations) == 2:
                            break
                        callbacks.handle_incoming(payload)

        replay, live = validations
        self.assertEqual(replay["data"]["global_step"], 0)
        self.assertEqual(live["data"]["global_step"], 0)
        self.assertTrue(replay["is_replay"])
        self.assertNotIn(encoded, json.dumps(replay))
        self.assertNotIn("base64", json.dumps(replay))
        self.assertEqual(replay["images"][1], remote)
        self.assertNotIn("is_replay", live)
        self.assertEqual(live["images"], payload["images"])
        self.assertEqual(live["validation"]["assets"][0]["url"], encoded)
        for kind, expected in (("image", buffer.getvalue()), ("video", b"video"), ("audio", b"audio")):
            self.assertEqual(replay[kind + "s"][0], f"/api/events/{event.index}/validation-media/{kind}/1")
            original = await validation_media(request, event.index, kind, 1, _user=None)
            self.assertEqual(original.body, expected)
            self.assertEqual(original.headers["cache-control"], "private, no-store")
        thumb = await validation_media(request, event.index, "image", 1, thumbnail=True, _user=None)
        self.assertEqual(thumb.media_type, "image/jpeg")
        with Image.open(BytesIO(thumb.body)) as image:
            self.assertEqual(image.size, (256, 192))
        for kind, index in (("image", 0), ("image", 2), ("audio", 2), ("unknown", 1)):
            with self.assertRaises(HTTPException) as error:
                await validation_media(request, event.index, kind, index, _user=None)
            self.assertEqual(error.exception.status_code, 404)
        for step in range(5):
            callbacks.handle_incoming({"type": "training.status", "progress": {"step": step}}, record_only=True)
        original = await validation_media(request, event.index, "image", 1, _user=None)
        self.assertEqual(original.body, buffer.getvalue())
        callbacks.set_validation_history_steps(1)
        callbacks.handle_incoming({"type": "training.validation", "step": 1, "message": "Next", "images": [encoded]})
        with self.assertRaises(HTTPException) as error:
            await validation_media(request, event.index, "image", 1, _user=None)
        self.assertEqual(error.exception.status_code, 404)

    async def test_only_visible_worker_validation_is_replayed_and_attributed(self):
        from simpletuner.simpletuner_sdk.server.routes.events import (
            broadcast,
            events_stream,
            get_recent_events,
            validation_media,
        )

        callbacks = CallbackService(EventStore())
        for job_id in ("mine", "other", "deleted"):
            callbacks.handle_incoming(
                {
                    "type": "training.validation",
                    "job_id": job_id,
                    "message": job_id,
                    "images": ["aW1hZ2U="],
                    "data": {"worker_id": f"worker-{job_id}", "worker": f"Worker for {job_id}"},
                },
                record_only=True,
            )
        callbacks.handle_incoming(
            {"type": "training.validation", "job_id": "other-local", "message": "Local", "images": ["aW1hZ2U="]},
            record_only=True,
        )
        marker = callbacks.handle_incoming({"type": "notification", "message": "After validation"})
        jobs = {
            job_id: SimpleNamespace(job_id=job_id, provider=provider, user_id=user_id, metadata={})
            for job_id, provider, user_id in (("mine", "worker", 1), ("other", "worker", 2), ("other-local", "local", 2))
        }
        repository = SimpleNamespace(list=AsyncMock(return_value=list(jobs.values())), get=AsyncMock(side_effect=jobs.get))
        request = Request(
            {"type": "http", "headers": [], "app": SimpleNamespace(state=SimpleNamespace(callback_service=callbacks))}
        )
        with (
            patch("simpletuner.simpletuner_sdk.server.routes.events.get_sse_manager", return_value=SSEManager()),
            patch("simpletuner.simpletuner_sdk.server.routes.events.get_job_repository", return_value=repository),
            patch(
                "simpletuner.simpletuner_sdk.server.routes.events.get_auth_middleware",
                return_value=AsyncMock(return_value=SimpleNamespace(is_authenticated=False)),
            ),
        ):
            user = User(id=1, email="trainer@example.com", username="trainer")
            response = await events_stream(request, compact_replay=True, _user=user)
            validations = []
            async with aclosing(response.body_iterator) as stream:
                async with asyncio.timeout(2):
                    async for item in stream:
                        if item.get("event") == "callback:validation":
                            validations.append(json.loads(item["data"]))
                        if item.get("event") == "message" and json.loads(item["data"])["type"] == "validation.history":
                            self.assertEqual(json.loads(item["data"])["ids"], [validations[0]["validation_id"]])
                            break

            polled = json.loads((await broadcast(request, last_event_index=-1, _user=user)).body)
            self.assertEqual([event["id"] for event in polled["events"]], ["0", marker.id])
            self.assertEqual(polled["next_index"], marker.index)
            recent = (await get_recent_events(request, _user=user)).body
            self.assertIn(b"mine", recent)
            self.assertNotIn(b"other", recent)
            self.assertNotIn(b"deleted", recent)

            original = await validation_media(request, 0, "image", 1, _user=user)
            self.assertEqual(original.body, b"image")
            for index in (1, 2, 3, marker.index):
                with self.assertRaises(HTTPException) as error:
                    await validation_media(request, index, "image", 1, _user=user)
                self.assertEqual(error.exception.status_code, 404)

        self.assertEqual([event["job_id"] for event in validations], ["mine"])
        self.assertEqual(validations[0]["worker_id"], "worker-mine")
        self.assertEqual(validations[0]["worker_name"], "Worker for mine")


if __name__ == "__main__":
    unittest.main()
