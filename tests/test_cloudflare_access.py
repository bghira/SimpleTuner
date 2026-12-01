import unittest

import httpx

from simpletuner.simpletuner_sdk.server.services.cloudflare_access import matching_applications, route_check
from simpletuner.simpletuner_sdk.server.services.cloudflare_tunnel import CloudflareDenied


class AccessCoverageTests(unittest.IsolatedAsyncioTestCase):
    async def test_destinations_take_precedence_and_wildcards_match_one_label(self):
        def handler(request):
            page = int(request.url.params["page"])
            app = {"name": "Exact", "type": "self_hosted", "domain": "train.example.org/web"}
            if page == 2:
                app = {
                    "name": "Pattern",
                    "type": "self_hosted",
                    "domain": "train.example.org/ignored",
                    "self_hosted_domains": ["train.example.org/old"],
                    "destinations": [
                        {"type": "public", "uri": "*.example.org/api"},
                        {"type": "public", "uri": "*.org"},
                        {"type": "private", "hostname": "train.example.org"},
                    ],
                }
            return httpx.Response(200, json={"success": True, "result": [app], "result_info": {"total_pages": 2}})

        async with httpx.AsyncClient(base_url="https://api.example", transport=httpx.MockTransport(handler)) as client:
            self.assertEqual(
                await matching_applications(client, "account", "train.example.org"),
                [
                    {"application": "Exact", "destination": "train.example.org/web"},
                    {"application": "Pattern", "destination": "*.example.org/api"},
                ],
            )
            self.assertEqual(await matching_applications(client, "account", "deep.train.example.org"), [])
        async with httpx.AsyncClient(
            base_url="https://api.example", transport=httpx.MockTransport(lambda r: httpx.Response(403))
        ) as client:
            with self.assertRaises(CloudflareDenied):
                await matching_applications(client, "account", "train.example.org")

    async def test_browser_challenge_and_worker_authentication_are_independent(self):
        def handler(request):
            self.assertNotIn("Authorization", request.headers)
            self.assertNotIn("X-Worker-Token", request.headers)
            if request.url.path == "/web/trainer":
                return httpx.Response(302, headers={"location": "https://team.example/cdn-cgi/access/login/example"})
            return httpx.Response(422, json={"detail": [{"loc": ["header", "X-Worker-Token"]}]})

        async with httpx.AsyncClient(base_url="https://test.example", transport=httpx.MockTransport(handler)) as client:
            self.assertEqual(
                await route_check(client, "/web/trainer", 200, b"simpletuner training studio"),
                "Cloudflare Access sign-in required",
            )
            self.assertEqual(await route_check(client, "/api/workers/stream", 422, b"x-worker-token"), "Reached SimpleTuner")
