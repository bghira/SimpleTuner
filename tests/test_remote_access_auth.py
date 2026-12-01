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
