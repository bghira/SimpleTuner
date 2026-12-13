import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from simpletuner.simpletuner_sdk.server.middleware.remote_access import RemoteAccessGate
from simpletuner.simpletuner_sdk.server.routes.workers import router
from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import AuthContext


class RemoteGateTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.state.remote_access_auth_required = True
        app.add_middleware(RemoteAccessGate)
        app.include_router(router)

        @app.get("/private")
        def private():
            return "hello"

        self.client = self.enterContext(TestClient(app))
        self.auth = self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.middleware.remote_access.get_auth_context", new_callable=AsyncMock)
        )
        self.auth.return_value = AuthContext()

    def test_anonymous_and_worker_requests(self):
        self.assertEqual(self.client.get("/private", headers={"X-Forwarded-For": "127.0.0.1"}).status_code, 401)
        self.assertEqual(self.client.get("/private", headers={"X-Worker-Token": "worker"}).status_code, 401)
        self.assertEqual(self.client.get("/api/workers/stream?worker_id=test").status_code, 422)
        user = SimpleNamespace(is_active=True, username="operator", email="operator@example.com")
        self.auth.return_value = AuthContext(user=user, is_authenticated=True)
        self.assertEqual(self.client.get("/private").status_code, 200)

    def test_worker_update_failure_uses_worker_auth_on_published_listener(self):
        path = "/api/workers/update-failed"
        payload = {"request_id": "request", "session_id": "session", "error": "Update failed."}
        self.assertEqual(self.client.post(path, json=payload).status_code, 422)
        worker = SimpleNamespace(source_update=None)
        with patch(
            "simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token", new=AsyncMock(return_value=worker)
        ) as authenticate:
            response = self.client.post(path, headers={"X-Worker-Token": "test-worker"}, json=payload)
        self.assertEqual(response.status_code, 409)
        authenticate.assert_awaited_once_with("test-worker")

    def test_worker_cache_reply_uses_worker_auth_on_published_listener(self):
        from uuid import uuid4

        route = "/api/workers/model-cache-result"
        reply = {"request_id": str(uuid4()), "result": {"revisions": []}}
        self.assertEqual(self.client.post(route, json=reply).status_code, 422)
        with patch(
            "simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token",
            new=AsyncMock(return_value=SimpleNamespace(worker_id="gpu")),
        ) as authenticate:
            response = self.client.post(route, headers={"X-Worker-Token": "test-worker"}, json=reply)
        self.assertEqual(response.status_code, 404)
        authenticate.assert_awaited_once_with("test-worker")

    def test_inference_routes_require_worker_credentials_and_assignment(self):
        from uuid import uuid4

        probe = str(uuid4())
        for method, path, kwargs in (
            ("GET", f"probe/{probe}", {}),
            ("POST", "probe", {"json": {"request_id": probe, "access": "cached", "gbps": 1}}),
            ("GET", "one/file/0", {}),
            ("POST", "one/status", {"json": {"status": "running"}}),
            ("POST", "one/output", {"data": {"metadata": "{}"}, "files": {"media": ("test.png", b"sample")}}),
        ):
            route = f"/api/workers/inference/{path}"
            with (
                self.subTest(path=path),
                patch(
                    "simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token",
                    new=AsyncMock(return_value=SimpleNamespace(worker_id="gpu")),
                ) as authenticate,
            ):
                self.assertEqual(self.client.request(method, route, **kwargs).status_code, 422)
                response = self.client.request(method, route, headers={"X-Worker-Token": "worker"}, **kwargs)
                self.assertEqual(response.status_code, 409)
                authenticate.assert_awaited_once_with("worker")

    def test_worker_checkpoint_reply_uses_worker_auth_on_published_listener(self):
        from uuid import uuid4

        route = "/api/workers/job/one/checkpoints"
        reply = {"request_id": str(uuid4()), "checkpoints": []}
        self.assertEqual(self.client.post(route, json=reply).status_code, 422)
        worker = SimpleNamespace(worker_id="lead")
        job = SimpleNamespace(job_id="one", provider="worker", metadata={"worker_id": "lead"})
        with (
            patch(
                "simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token", new=AsyncMock(return_value=worker)
            ) as authenticate,
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=AsyncMock(get=AsyncMock(return_value=job)),
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_checkpoint_service.complete_checkpoint_request",
                return_value=True,
            ),
        ):
            response = self.client.post(route, headers={"X-Worker-Token": "test-worker"}, json=reply)
        self.assertEqual(response.status_code, 200, response.text)
        authenticate.assert_awaited_once_with("test-worker")

    def test_worker_milestone_uses_worker_auth_on_published_listener(self):
        route = "/api/workers/job/one/milestone"
        payload = {"event": "checkpoint_saved", "timestamp": "1970-01-01T00:00:01Z"}
        worker = SimpleNamespace(worker_id="lead")
        job = SimpleNamespace(
            job_id="one", provider="worker", status="running", is_terminal=False, metadata={"worker_id": "lead"}
        )
        with (
            patch(
                "simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token", new=AsyncMock(return_value=worker)
            ) as authenticate,
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=SimpleNamespace(get=AsyncMock(return_value=job)),
            ),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.publish_trainer_event") as publish,
        ):
            response = self.client.post(route, headers={"X-Worker-Token": "test-worker"}, json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(self.client.post(route, json=payload).status_code, 422)
        authenticate.assert_awaited_once_with("test-worker")
        publish.assert_called_once_with("one", "checkpoint_saved", 1.0)

    def test_durable_checkpoint_receipt_uses_worker_auth_on_published_listener(self):
        from uuid import uuid4

        route = "/api/workers/job/one/durable-checkpoint"
        request = uuid4()
        uri = f"s3://checkpoints/run/worker-checkpoints/{request.hex}/checkpoint-11"
        payload = {"request_id": str(request), "uri": uri, "step": 11}
        self.assertEqual(self.client.post(route, json=payload).status_code, 422)
        worker = SimpleNamespace(worker_id="lead", session_id="training-session")
        job = SimpleNamespace(job_id="one", attempt=2, metadata={"worker_id": "lead"})
        jobs = SimpleNamespace(get=AsyncMock(return_value=job), record_worker_checkpoint=AsyncMock(return_value=True))
        with (
            patch(
                "simpletuner.simpletuner_sdk.server.routes.workers.validate_worker_token", new=AsyncMock(return_value=worker)
            ) as authenticate,
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=jobs,
            ),
        ):
            response = self.client.post(route, headers={"X-Worker-Token": "test-worker"}, json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        authenticate.assert_awaited_once_with("test-worker")
        jobs.record_worker_checkpoint.assert_awaited_once_with(
            "one", "lead", 2, request.hex, "training-session", receipt={"uri": uri, "step": 11}
        )

    def test_browser_can_open_login_shell(self):
        response = self.client.get("/web")
        self.assertEqual(response.status_code, 200)
        self.assertIn("submitLogin", response.text)

    def test_anonymous_websocket(self):
        with (
            patch(
                "simpletuner.simpletuner_sdk.server.middleware.remote_access.get_auth_context_ws",
                new=AsyncMock(return_value=AuthContext()),
            ),
            self.assertRaises(WebSocketDisconnect),
        ):
            with self.client.websocket_connect("/socket"):
                self.fail("Unexpected connection")
