import json
import unittest

import httpx

from simpletuner.simpletuner_sdk.server.services.cloudflare_r2 import (
    VALIDATION_LIFECYCLE_RULE_ID,
    list_buckets,
    set_validation_lifecycle_rule,
)
from simpletuner.simpletuner_sdk.server.services.cloudflare_tunnel import CloudflareDenied, TunnelError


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

    async def test_lifecycle_never_replaces_unreadable_rules(self):
        for status, result, error in [
            (403, None, CloudflareDenied),
            (503, None, TunnelError),
            (200, {}, TunnelError),
            (200, {"rules": [None]}, TunnelError),
        ]:
            with self.subTest(status=status, result=result):
                calls = []

                def handler(request):
                    calls.append(request.method)
                    return httpx.Response(status, json={"success": status == 200, "result": result})

                async with httpx.AsyncClient(
                    base_url="https://api.example", transport=httpx.MockTransport(handler)
                ) as client:
                    with self.assertRaises(error):
                        await set_validation_lifecycle_rule(client, "selected", "eu", "outputs", 0)
                self.assertEqual(calls, ["GET"])

    async def test_disable_retention_removes_only_the_validation_rule(self):
        other = {"id": "archive", "enabled": False, "conditions": {"prefix": "checkpoints/"}}
        writes = []

        def handler(request):
            self.assertEqual(request.headers["cf-r2-jurisdiction"], "eu")
            if request.method == "GET":
                rules = [{"id": VALIDATION_LIFECYCLE_RULE_ID}, other]
                return httpx.Response(200, json={"success": True, "result": {"rules": rules}})
            writes.append(json.loads(request.content))
            return httpx.Response(200, json={"success": True})

        async with httpx.AsyncClient(base_url="https://api.example", transport=httpx.MockTransport(handler)) as client:
            result = await set_validation_lifecycle_rule(client, "selected", "eu", "outputs", 0)
        self.assertFalse(result["enabled"])
        self.assertEqual(writes, [{"rules": [other]}])
