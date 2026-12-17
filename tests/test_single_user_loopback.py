"""Single-user auto-auth must only trust direct loopback clients."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from fastapi import Depends, FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import (
    get_current_user,
    get_current_user_ws,
    single_user_auto_auth_allowed,
)
from tests.unittest_support import APITestCase


def _app() -> FastAPI:
    app = FastAPI()

    @app.get("/me")
    async def me(user=Depends(get_current_user)):
        return {"username": user.username, "is_admin": user.is_admin}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket, user=Depends(get_current_user_ws)):
        await websocket.accept()
        await websocket.send_json({"username": user.username})
        await websocket.close()

    return app


class TestSingleUserLoopback(APITestCase, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        os.environ.pop("SIMPLETUNER_ALLOW_REMOTE_SINGLE_USER", None)
        self.app = _app()

    def test_helper(self) -> None:
        self.assertTrue(single_user_auto_auth_allowed("127.0.0.1", {}))
        self.assertTrue(single_user_auto_auth_allowed("::1", {}))
        self.assertFalse(single_user_auto_auth_allowed("192.168.1.10", {}))
        self.assertFalse(single_user_auto_auth_allowed("127.0.0.1", {"X-Forwarded-For": "192.168.1.10"}))
        # Proxy header families deny as a whole, including names not in
        # the explicit list.
        self.assertFalse(single_user_auto_auth_allowed("127.0.0.1", {"X-Forwarded-Client-Cert": "abc"}))
        self.assertFalse(single_user_auto_auth_allowed("127.0.0.1", {"X-Envoy-External-Address": "192.168.1.10"}))
        self.assertFalse(single_user_auto_auth_allowed("127.0.0.1", {"X-Envoy-Original-Path": "/api/users/me"}))
        self.assertFalse(single_user_auto_auth_allowed("127.0.0.1", {b"X-Forwarded-For": "192.168.1.10"}))
        self.assertFalse(single_user_auto_auth_allowed("127.0.0.1", ["X-Forwarded-For"]))
        self.assertFalse(single_user_auto_auth_allowed(None, {}))
        self.assertFalse(single_user_auto_auth_allowed("testclient", {}))
        with patch.dict(os.environ, {"SIMPLETUNER_ALLOW_REMOTE_SINGLE_USER": "1"}):
            self.assertTrue(single_user_auto_auth_allowed("192.168.1.10", {}))
            # Proxy headers deny even under opt-in, so a reverse proxy in
            # front of a loopback-published port cannot lend trust.
            self.assertFalse(single_user_auto_auth_allowed("127.0.0.1", {"X-Forwarded-For": "192.168.1.10"}))
        with patch.dict(os.environ, {"SIMPLETUNER_ALLOW_REMOTE_SINGLE_USER": "0"}):
            self.assertFalse(single_user_auto_auth_allowed("192.168.1.10", {}))

    def test_loopback_http_works(self) -> None:
        with TestClient(self.app, client=("127.0.0.1", 50000)) as client:
            response = client.get("/me")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["username"], "local")

    def test_non_loopback_http_401(self) -> None:
        with TestClient(self.app, client=("192.168.1.10", 50000)) as client:
            response = client.get("/me")
        self.assertEqual(response.status_code, 401)

    def test_proxied_loopback_http_401(self) -> None:
        with TestClient(self.app, client=("127.0.0.1", 50000)) as client:
            response = client.get("/me", headers={"X-Forwarded-For": "192.168.1.10"})
        self.assertEqual(response.status_code, 401)

    def test_proxied_loopback_http_401_unlisted_proxy_headers(self) -> None:
        with TestClient(self.app, client=("127.0.0.1", 50000)) as client:
            for headers in (
                {"X-Forwarded-Client-Cert": "abc"},
                {"X-Envoy-External-Address": "192.168.1.10"},
            ):
                self.assertEqual(client.get("/me", headers=headers).status_code, 401)

    def test_remote_opt_in_http_works(self) -> None:
        with (
            patch.dict(os.environ, {"SIMPLETUNER_ALLOW_REMOTE_SINGLE_USER": "1"}),
            TestClient(self.app, client=("192.168.1.10", 50000)) as client,
        ):
            response = client.get("/me")
        self.assertEqual(response.status_code, 200)

    def test_websocket_loopback_and_remote(self) -> None:
        with TestClient(self.app, client=("127.0.0.1", 50000)) as client:
            with client.websocket_connect("/ws") as websocket:
                self.assertEqual(websocket.receive_json()["username"], "local")
        with (
            TestClient(self.app, client=("192.168.1.10", 50000)) as client,
            self.assertRaises(WebSocketDisconnect),
            client.websocket_connect("/ws"),
        ):
            pass
        with (
            TestClient(self.app, client=("127.0.0.1", 50000)) as client,
            self.assertRaises(WebSocketDisconnect),
            client.websocket_connect("/ws", headers={"X-Forwarded-For": "192.168.1.10"}),
        ):
            pass

    def test_first_admin_remote_forbidden_loopback_works(self) -> None:
        from simpletuner.simpletuner_sdk.server.routes.auth import router

        app = FastAPI()
        app.include_router(router)
        payload = {
            "email": "admin@example.com",
            "username": "admin",
            "password": "test-password-123",
        }
        with TestClient(app, client=("192.168.1.10", 50000)) as client:
            self.assertEqual(client.post("/api/auth/setup/first-admin", json=payload).status_code, 403)
        with TestClient(app, client=("127.0.0.1", 50000)) as client:
            proxied = client.post("/api/auth/setup/first-admin", json=payload, headers={"X-Forwarded-For": "192.168.1.10"})
            self.assertEqual(proxied.status_code, 403)
        with TestClient(app, client=("127.0.0.1", 50000)) as client:
            self.assertEqual(client.post("/api/auth/setup/first-admin", json=payload).status_code, 200)

    def test_storage_list_buckets_remote_401_loopback_200(self) -> None:
        from simpletuner.simpletuner_sdk.server.routes.cloud.storage import router as storage_router

        app = FastAPI()
        app.include_router(storage_router)
        with TestClient(app, client=("192.168.1.10", 50000)) as client:
            self.assertEqual(client.get("/storage").status_code, 401)
        with TestClient(app, client=("127.0.0.1", 50000)) as client:
            self.assertEqual(client.get("/storage").status_code, 200)


class TestServerCliDefaults(unittest.TestCase):
    def test_host_defaults_to_loopback(self) -> None:
        from simpletuner.cli import create_parser

        args = create_parser().parse_args(["server"])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertFalse(args.allow_remote_single_user)


if __name__ == "__main__":
    unittest.main()
