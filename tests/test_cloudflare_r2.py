import unittest

import httpx

from simpletuner.simpletuner_sdk.server.services.cloudflare_r2 import list_buckets
from simpletuner.simpletuner_sdk.server.services.cloudflare_tunnel import CloudflareDenied


class R2Tests(unittest.IsolatedAsyncioTestCase):
    async def test_jurisdiction_pages(self):
        def handler(request):
            self.assertEqual(request.url.path, "/accounts/selected/r2/buckets")
            self.assertEqual(request.headers["cf-r2-jurisdiction"], "eu")
            cursor = request.url.params.get("cursor")
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "result": {"buckets": [{"name": cursor or "first"}]},
                    "result_info": {"cursor": None if cursor else "second"},
                },
            )

        async with httpx.AsyncClient(base_url="https://api.example", transport=httpx.MockTransport(handler)) as client:
            self.assertEqual(
                await list_buckets(client, "selected", "eu"),
                {"endpoint": "https://selected.eu.r2.cloudflarestorage.com", "buckets": ["first", "second"]},
            )

    async def test_empty_and_denied(self):
        for code in [200, 403]:
            async with httpx.AsyncClient(
                base_url="https://api.example",
                transport=httpx.MockTransport(
                    lambda req: httpx.Response(code, json={"success": True, "result": {"buckets": []}, "result_info": {}})
                ),
            ) as client:
                if code == 403:
                    with self.assertRaises(CloudflareDenied):
                        await list_buckets(client, "selected", "default")
                else:
                    self.assertEqual((await list_buckets(client, "selected", "default"))["buckets"], [])
