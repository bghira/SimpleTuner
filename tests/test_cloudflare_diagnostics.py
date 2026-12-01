import json
import unittest

import httpx

from simpletuner.simpletuner_sdk.server.services.cloudflare_diagnostics import _read, connections, dns_route, logpush_jobs
from simpletuner.simpletuner_sdk.server.services.remote_access import instance_probe


class ConnectorDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_public_diagnostic_fields_leave_cloudflare_client(self):
        def handle(request):
            if request.url.path.endswith("/connections"):
                result = [
                    {
                        "id": "private-connector",
                        "version": "2026.11.2",
                        "conns": [{"colo_name": "dfw08", "origin_ip": "192.0.2.1", "id": "private-connection"}],
                    }
                ]
            elif request.url.path.endswith("/zones"):
                result = [{"id": "private-zone", "account": {"id": "private-account"}}]
            elif request.url.path.endswith("/dns_records"):
                result = [{"type": "CNAME", "content": "test.cfargotunnel.com", "proxied": True}]
            else:
                self.assertTrue(request.url.path.endswith("/logpush/jobs"))
                result = [
                    {
                        "dataset": "access_requests",
                        "name": "private-name",
                        "destination_conf": "private-url",
                        "enabled": True,
                    }
                ]
            return httpx.Response(200, json={"success": True, "result": result})

        async with httpx.AsyncClient(base_url="https://api.example", transport=httpx.MockTransport(handle)) as client:
            summary = [
                await connections(client, "private-account", "test"),
                await dns_route(client, "ui.example.org", "test"),
                await logpush_jobs(client, "private-account"),
            ]
        self.assertEqual(
            summary,
            [
                "1 edge connection(s) · cloudflared 2026.11.2 · DFW08",
                "Proxied to this tunnel",
                "1 enabled Access request job(s)",
            ],
        )
        self.assertNotIn("private", json.dumps(summary))

    async def test_disconnected_denied_and_origin_failure_are_distinct(self):
        def handle(request):
            if request.url.path.endswith("/connections"):
                return httpx.Response(200, json={"success": True, "result": []})
            return httpx.Response(403 if "/logpush/" in request.url.path else 502)

        async with httpx.AsyncClient(base_url="https://api.example", transport=httpx.MockTransport(handle)) as client:
            self.assertEqual(await _read(connections(client, "account", "tunnel")), "Disconnected")
            self.assertEqual(await _read(logpush_jobs(client, "account")), "Permission denied")
            self.assertEqual(await instance_probe(client, "https://ui.example.org", "nonce"), "HTTP 502")
