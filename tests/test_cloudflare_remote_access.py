import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from fastapi import FastAPI

from simpletuner.simpletuner_sdk.server.services import remote_access
from simpletuner.simpletuner_sdk.server.services.cloudflare_tunnel import (
    ProvisionedTunnel,
    TunnelError,
    inspect_token,
    normalize_hostname,
    provision,
)
from simpletuner.simpletuner_sdk.server.services.webui_state import WebUIStateStore


class CloudflareAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_interrupted_setup_resumes_without_duplicate_resources(self):
        writes = []
        tunnel_id = str(uuid4())
        record = []
        tunnel = []
        token_requests = 0

        def handle(request):
            nonlocal token_requests
            route = request.url.path
            method = request.method
            if method != "GET":
                writes.append((method, route))
            if route == "/zones":
                result = (
                    [{"id": "zone", "account": {"id": "account"}}] if request.url.params["name"] == "example.org" else []
                )
            elif route.endswith("/cfd_tunnel"):
                if method == "POST":
                    tunnel.append({"id": tunnel_id, "name": "install"})
                result = tunnel if method == "GET" else tunnel[0]
            elif route.endswith("/configurations"):
                ingress = json.loads(request.content)["config"]["ingress"]
                self.assertEqual(
                    ingress,
                    [
                        {
                            "hostname": "ui.example.org",
                            "service": "https://localhost:8443",
                            "originRequest": {"caPool": "origin.pem"},
                        },
                        {"service": "http_status:404"},
                    ],
                )
                result = {}
            elif route.endswith("/dns_records"):
                if method == "POST":
                    record.append(json.loads(request.content))
                result = record
            elif route.endswith("/token"):
                token_requests += 1
                if token_requests == 1:
                    return httpx.Response(503)
                result = "connector-token"
            else:
                self.fail(route)
            return httpx.Response(200, json={"success": True, "result": result})

        async with httpx.AsyncClient(base_url="https://api.example", transport=httpx.MockTransport(handle)) as client:
            args = (client, "ui.example.org", "install", "https://localhost:8443")
            with self.assertRaisesRegex(TunnelError, "503"):
                await provision(*args)
            self.assertEqual(await provision(*args), ProvisionedTunnel("account", tunnel_id, "connector-token"))
            self.assertEqual(
                [p for m, p in writes if m == "POST"], ["/accounts/account/cfd_tunnel", "/zones/zone/dns_records"]
            )
            record[0]["content"] = "other.example.org"
            writes.clear()
            with self.assertRaisesRegex(TunnelError, "already has"):
                await provision(*args)
            self.assertFalse(writes)

    async def test_zone_pagination_and_independent_read_capabilities(self):
        def handle(request):
            self.assertEqual(request.method, "GET")
            if request.url.path == "/zones":
                page = request.url.params["page"]
                return httpx.Response(
                    200,
                    json={
                        "success": True,
                        "result": [{"name": f"zone{page}.org", "account": {"id": page}}],
                        "result_info": {"total_pages": 2},
                    },
                )
            self.assertTrue(request.url.path.startswith("/accounts/2/"))
            return httpx.Response(200 if request.url.path.endswith("/buckets") else 403)

        async with httpx.AsyncClient(base_url="https://api.example", transport=httpx.MockTransport(handle)) as client:
            status = await inspect_token(client, "zone2.org")
        self.assertEqual(status["zones"], ["zone1.org", "zone2.org"])
        self.assertEqual(status["read_access"]["R2 buckets"], "available")
        self.assertEqual(status["read_access"]["Access applications"], "denied")

    def test_hostname(self):
        self.assertEqual(normalize_hostname(" GPU.Example.Org. "), "gpu.example.org")
        for host in ["*.example.org", "https://gpu.example.org", "127.0.0.1", "example.org/path", "a." + "a" * 64]:
            with self.subTest(host=host), self.assertRaises(TunnelError):
                normalize_hostname(host)


class ConnectorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = FastAPI()
        self.app.state.remote_access_origin = "http://127.0.0.1:8001"
        self.store = WebUIStateStore(self.enterContext(tempfile.TemporaryDirectory()))
        self.vault = AsyncMock()
        self.service = remote_access.RemoteAccess(self.app, self.store, self.vault)
        self.addAsyncCleanup(self.service.close)

    async def test_configuration_secrets_and_restart(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.auth.credential_encryption import reset_cipher

        self.enterContext(patch.dict(os.environ, {"SIMPLETUNER_CREDENTIAL_KEY": "test"}))
        reset_cipher()
        self.addCleanup(reset_cipher)
        stored = {}

        async def write(owner, provider, name, value):
            stored[name] = value

        self.vault.set_provider_credential.side_effect = write
        self.enterContext(patch.object(remote_access.ExternalDependencyInstaller, "executable", return_value="cloudflared"))
        self.enterContext(
            patch.object(
                remote_access,
                "provision",
                new=AsyncMock(return_value=ProvisionedTunnel("account", "tunnel", "connector-value")),
            )
        )

        async def supervise():
            self.assertTrue(self.app.state.remote_access_auth_required)
            await asyncio.Future()

        self.enterContext(patch.object(self.service, "_supervise", supervise))
        args = dict(enabled=True, hostname="gpu.example.org", token="provisioning-value", remember=False, user_id=42)
        await self.service.configure(**args)
        self.assertIn("connector", stored)
        self.assertNotIn("api_token", stored)
        self.assertNotIn("connector-value", stored["connector"])
        self.assertNotIn("value", json.dumps(self.store.load_remote_access()))
        self.assertIsNone(self.service.advertised_url)
        await self.service.close()
        restarted = remote_access.RemoteAccess(self.app, self.store, self.vault)
        self.addAsyncCleanup(restarted.close)
        with patch.object(restarted, "_supervise", supervise):
            restarted.start()
            await asyncio.sleep(0)
            self.assertTrue(self.app.state.remote_access_auth_required)
            self.assertIsNotNone(restarted.task)
            await restarted.configure(**{**args, "enabled": False})
            self.assertFalse(self.store.load_remote_access()["enabled"])
            self.assertFalse(self.app.state.remote_access_auth_required)

    async def test_public_identity_and_outage_grace(self):
        self.service._claim()
        self.service.save(enabled=True, hostname="gpu.example.org")
        self.service.observe_worker("gpu", "gpu.example.org")
        self.service.observe_worker("local", "localhost")

        def response(request):
            return httpx.Response(200, json={"instance": "different-server"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as client:
            self.assertFalse(await self.service._probe(client, "127.0.0.1:5555"))
        self.assertTrue(self.service.awaiting_reconnect("gpu", 120))
        self.assertFalse(self.service.awaiting_reconnect("local", 120))
        self.service.phase = "connected"
        self.service.recovered_at = time.monotonic()
        self.assertTrue(self.service.awaiting_reconnect("gpu", 120))
        self.service.recovered_at -= 121
        self.assertFalse(self.service.awaiting_reconnect("gpu", 120))

    async def test_connector_terminates_when_owner_pipe_closes(self):
        helper = Path(remote_access.__file__).with_name("tunnel_connector.py")
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            str(helper),
            sys.executable,
            "-c",
            "import os,time; print(os.getpid(), flush=True); time.sleep(60)",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        pid = int(await asyncio.wait_for(child.stdout.readline(), 5))
        child.stdin.close()
        await asyncio.wait_for(child.wait(), 8)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
