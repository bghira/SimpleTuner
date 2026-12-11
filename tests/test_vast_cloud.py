import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi import FastAPI

from simpletuner.simpletuner_sdk.server.routes.cloud import router, vast
from simpletuner.simpletuner_sdk.server.services.cloud.provider_registry import get_available_provider_ids, get_provider_ids
from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VAST_OFFERS_URL, VastVolumeClient


class VastCloudTests(unittest.IsolatedAsyncioTestCase):
    path = "/api/cloud/providers/vast/offers"

    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("VAST_API_KEY", None)
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.dependency_overrides[vast.check_vast_access] = lambda: SimpleNamespace(id=7)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    def mock_vast(self, handler):
        client = httpx.AsyncClient
        return patch(
            "simpletuner.simpletuner_sdk.server.services.cloud.vast_client.httpx.AsyncClient",
            side_effect=lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
        )

    def test_vast_is_next_to_replicate_but_is_not_a_direct_submission_provider(self):
        ids = get_provider_ids()
        self.assertEqual(ids[ids.index("replicate") + 1], "vast")
        self.assertNotIn("vast", get_available_provider_ids())

    async def test_search_maps_filters_and_does_not_send_credentials(self):
        def handler(request):
            self.assertEqual(str(request.url), VAST_OFFERS_URL)
            self.assertEqual(request.method, "POST")
            self.assertNotIn("Authorization", request.headers)
            filters = json.loads(request.content)
            self.assertEqual(filters["type"], "on-demand")
            self.assertEqual(filters["verified"], {"eq": True})
            self.assertEqual(filters["rentable"], {"eq": True})
            self.assertEqual(filters["rented"], {"eq": False})
            self.assertEqual(filters["gpu_arch"], {"eq": "nvidia"})
            self.assertEqual(filters["cpu_arch"], {"eq": "amd64"})
            self.assertEqual(filters["cuda_max_good"], {"gte": 13.2})
            self.assertEqual(filters["compute_cap"], {"gte": 800})
            self.assertEqual(filters["num_gpus"], {"eq": 4})
            self.assertEqual(filters["gpu_ram"], {"gte": 48000})
            self.assertEqual(filters["duration"], {"gte": 43200})
            self.assertEqual(filters["disk_space"], {"gte": 60})
            self.assertEqual(filters["allocated_storage"], 60)
            self.assertEqual(filters["order"], [["dph_total", "asc"]])
            self.assertEqual(filters["limit"], 20)
            return httpx.Response(
                200,
                json={
                    "offers": [
                        {
                            "id": 1,
                            "gpu_name": "L40S",
                            "num_gpus": 4,
                            "gpu_ram": 49140,
                            "dph_total": 2.1,
                            "duration": 45000.0,
                            "geolocation": "Oregon, US",
                            "inet_down": 1250.5,
                            "inet_up": 340,
                            "internet_down_cost_per_tb": 1.25,
                            "internet_up_cost_per_tb": 3.75,
                            "machine_id": 1000,
                        }
                    ]
                },
            )

        with patch.dict(os.environ, {"VAST_API_KEY": "environment-key"}), self.mock_vast(handler):
            response = await self.client.get(self.path, params={"num_gpus": 4, "min_vram_gb": 48, "min_hours": 12})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "offers": [
                    {
                        "id": 1,
                        "gpu_name": "L40S",
                        "num_gpus": 4,
                        "vram_mib": 49140,
                        "usd_per_hour": 2.1,
                        "duration_seconds": 45000.0,
                        "geolocation": "Oregon, US",
                        "download_mbps": 1250.5,
                        "upload_mbps": 340,
                        "download_usd_per_tib": 1.25,
                        "upload_usd_per_tib": 3.75,
                    }
                ]
            },
        )

    async def test_empty_catalog_is_not_an_error(self):
        with self.mock_vast(lambda _: httpx.Response(200, json={"offers": []})):
            response = await self.client.get(self.path)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"offers": []})

    async def test_invalid_filters_do_not_contact_vast(self):
        handler = Mock()
        with self.mock_vast(handler):
            response = await self.client.get(self.path, params={"num_gpus": 0, "min_hours": 0})
        self.assertEqual(response.status_code, 422)
        handler.assert_not_called()

    async def test_upstream_errors_are_sanitized(self):
        for upstream in (httpx.Response(429, text="internal quota info"), httpx.Response(200, json={"offers": [None]})):
            with self.subTest(status=upstream.status_code), self.mock_vast(lambda _: upstream):
                response = await self.client.get(self.path)
                self.assertEqual(response.status_code, 502)
                self.assertNotIn("internal quota info", response.text)

    async def test_network_errors_are_retryable(self):
        def unreachable(request):
            raise httpx.ConnectTimeout("upstream private details", request=request)

        with self.mock_vast(unreachable):
            response = await self.client.get(self.path)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("upstream private details", response.text)

    def use_volume_key(self):
        self.app.dependency_overrides[vast.get_vast_volume_client] = lambda: VastVolumeClient("personal-key")

    @staticmethod
    def volume(*, attached=False):
        return {
            "id": 12,
            "machine_id": 99,
            "label": "training",
            "status": "initialized",
            "disk_space": 60.0,
            "storage_total_cost": 0.015,
            "instances": [{"id": 456}] if attached else [],
        }

    async def test_volume_key_is_required(self):
        resolver = Mock(get_credential=AsyncMock(return_value=None))
        with patch.object(vast, "get_credential_resolver", return_value=resolver):
            response = await self.client.get("/api/cloud/providers/vast/volumes")
        self.assertEqual(response.status_code, 412)
        resolver.get_credential.assert_awaited_once_with("vast", "api_token", user_id=7)

    async def test_saved_key_fallback_sanitizes_attachment_details(self):
        resolver = Mock(get_credential=AsyncMock(return_value="personal-key"))

        def handler(request):
            self.assertEqual(request.headers["authorization"], "Bearer personal-key")
            self.assertEqual(request.url.params["owner"], "me")
            return httpx.Response(200, json={"volumes": [self.volume(attached=True)]})

        with (
            patch.dict(os.environ, {"VAST_API_KEY": " "}),
            patch.object(vast, "get_credential_resolver", return_value=resolver),
            self.mock_vast(handler),
        ):
            response = await self.client.get("/api/cloud/providers/vast/volumes")
        resolver.get_credential.assert_awaited_once_with("vast", "api_token", user_id=7)
        self.assertEqual(response.status_code, 200)
        volume = response.json()["volumes"][0]
        self.assertTrue(volume["attached"])
        self.assertNotIn("instances", volume)

    async def test_environment_key_takes_precedence_over_saved_key(self):
        resolver = Mock(get_credential=AsyncMock(return_value="personal-key"))

        def handler(request):
            if request.url.path.endswith("/volumes/"):
                self.assertEqual(request.headers["authorization"], "Bearer environment-key")
                return httpx.Response(200, json={"volumes": [self.volume()]})
            self.assertNotIn("authorization", request.headers)
            self.assertEqual(json.loads(request.content)["machine_id"], {"eq": 99})
            return httpx.Response(200, json={"offers": []})

        with (
            patch.dict(os.environ, {"VAST_API_KEY": " environment-key "}),
            patch.object(vast, "get_credential_resolver", return_value=resolver),
            self.mock_vast(handler),
        ):
            response = await self.client.get("/api/cloud/providers/vast/volumes")
            offers = await self.client.get(self.path, params={"volume_id": 12})
        resolver.get_credential.assert_not_awaited()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["volumes"][0]["id"], 12)
        self.assertEqual(offers.status_code, 200)

    async def test_owned_volume_pins_gpu_offers_to_its_host(self):
        resolver = Mock(get_credential=AsyncMock(return_value="personal-key"))

        def handler(request):
            if request.url.path.endswith("/volumes/"):
                return httpx.Response(200, json={"volumes": [self.volume()]})
            self.assertEqual(json.loads(request.content)["machine_id"], {"eq": 99})
            self.assertNotIn("authorization", request.headers)
            return httpx.Response(200, json={"offers": []})

        with patch.object(vast, "get_credential_resolver", return_value=resolver), self.mock_vast(handler):
            self.assertEqual((await self.client.get(self.path, params={"volume_id": 12})).status_code, 200)
            self.assertEqual((await self.client.get(self.path, params={"volume_id": 13})).status_code, 404)

    async def test_volume_create_revalidates_quote_before_renting(self):
        self.use_volume_key()
        methods = []

        def handler(request):
            methods.append(request.method)
            self.assertEqual(request.headers["authorization"], "Bearer personal-key")
            payload = json.loads(request.content)
            if request.method == "POST":
                self.assertEqual(payload["ask_contract_id"], {"eq": 33})
                self.assertEqual(payload["allocated_storage"], 60)
                return httpx.Response(
                    200, json={"offers": [{"id": 33, "machine_id": 99, "disk_space": 100, "storage_total_cost": 0.03}]}
                )
            self.assertEqual(payload, {"id": 33, "size": 60, "name": "training"})
            return httpx.Response(200, json={"success": True, "volume_id": 12})

        request = {"offer_id": 33, "size_gb": 60, "name": "training", "max_usd_per_hour": 0.03}
        with self.mock_vast(handler):
            self.assertEqual((await self.client.post("/api/cloud/providers/vast/volumes", json=request)).status_code, 201)
            request["max_usd_per_hour"] = 0.02
            self.assertEqual((await self.client.post("/api/cloud/providers/vast/volumes", json=request)).status_code, 409)
        self.assertEqual(methods, ["POST", "PUT", "POST"])

    async def test_only_unattached_owned_volume_is_sent_to_delete(self):
        self.use_volume_key()
        methods = []

        def handler(request):
            methods.append(request.method)
            if request.method == "DELETE":
                self.assertEqual(request.url.params["id"], "13")
                return httpx.Response(200, json={"success": True})
            return httpx.Response(200, json={"volumes": [self.volume(attached=True), dict(self.volume(), id=13)]})

        with self.mock_vast(handler):
            for volume, status in ((12, 409), (13, 200), (14, 200)):
                response = await self.client.delete(f"/api/cloud/providers/vast/volumes/{volume}")
                self.assertEqual(response.status_code, status)
        self.assertEqual(methods, ["GET", "GET", "DELETE", "GET"])
