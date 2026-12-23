import asyncio
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import httpx
from fastapi import FastAPI

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.routes.cloud import router, vast
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth import UserStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.quotas import QuotaChecker
from simpletuner.simpletuner_sdk.server.services.cloud.auth.stores.base import BaseAuthStore
from simpletuner.simpletuner_sdk.server.services.cloud.provider_registry import get_available_provider_ids, get_provider_ids
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VAST_OFFERS_URL, VastClient, worker_environment
from simpletuner.simpletuner_sdk.server.services.worker_credentials import hash_token
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository


class VastCloudTests(unittest.IsolatedAsyncioTestCase):
    path = "/api/cloud/providers/vast/offers"

    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("VAST_API_KEY", None)
        self.app = FastAPI()
        self.app.include_router(router)
        self.user = SimpleNamespace(id=7, has_permission=lambda permission: True)
        self.app.dependency_overrides[vast.check_vast_access] = lambda: self.user
        self.app.dependency_overrides[vast.manage_workers] = lambda: self.user
        directory = self.enterContext(tempfile.TemporaryDirectory())
        tmp = Path(directory)
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.enterContext(patch.object(BaseAuthStore, "_instances", {}))
        self.enterContext(patch.object(UserStore, "_instance", None))
        self.store = vast.WorkerPoolStore(tmp / "prefs.db")
        self.repo = WorkerRepository(tmp / "workers.db")
        self.jobs = AsyncJobStore(tmp)
        await self.jobs._ensure_initialized()
        self.addAsyncCleanup(self.jobs.close)
        self.enterContext(patch.object(AsyncJobStore, "_instance", self.jobs))
        self.enterContext(patch.object(QuotaChecker, "get_effective_quotas", return_value={}))
        await self.store.ensure_initialized()
        self.addAsyncCleanup(self.store.close)
        self.app.dependency_overrides[vast.get_pool_store] = lambda: self.store
        self.base = "/api/cloud/providers/vast"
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
            self.assertEqual(filters["gpu_ram"], {"gte": 47872})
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
                            "host_id": 15,
                            "storage_cost": 0.2,
                            "disk_space": 500,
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
                        "machine_id": 1000,
                        "host_id": 15,
                        "storage_usd_per_gb_month": 0.2,
                        "disk_space_gb": 500,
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

    async def test_requested_disk_must_fit_and_be_a_positive_whole_number(self):
        base = dict(host_id=31, machine_id=123, gpu_name="4090", num_gpus=1, gpu_ram=24576, dph_total=0.3, duration=86400)
        offers = [dict(base, id=1, disk_space=239.9), dict(base, id=2, disk_space=240)]
        with self.mock_vast(lambda request: httpx.Response(200, json={"offers": offers})):
            response = await self.client.get(self.path, params={"disk_gb": 240})
            self.assertEqual([offer["id"] for offer in response.json()["offers"]], [2])
        handler = Mock()
        with self.mock_vast(handler):
            for disk in (0, -1, 1.5):
                response = await self.client.get(self.path, params={"disk_gb": disk})
                self.assertEqual(response.status_code, 422)
        handler.assert_not_called()

    async def test_minimum_speeds_filter_the_catalog_and_exclude_unknown_measurements(self):
        base = dict(host_id=31, machine_id=123, gpu_name="4090", num_gpus=1, gpu_ram=24576, dph_total=0.3, duration=86400)
        offers = [
            dict(base, id=1, inet_down=1250.5, inet_up=600),
            dict(base, id=2, inet_down=1250.4, inet_up=601),
            dict(base, id=3, inet_down=1251),
            dict(base, id=4, inet_up=601),
        ]

        def handler(request):
            query = json.loads(request.content)
            self.assertEqual(query.get("inet_down"), {"gte": down} if down else None)
            self.assertEqual(query.get("inet_up"), {"gte": up} if up else None)
            return httpx.Response(200, json={"offers": offers})

        for down, up, expected in [(0, 0, [1, 2, 3, 4]), (1250.5, 0, [1, 3]), (0, 600, [1, 2, 4]), (1250.5, 600, [1])]:
            with self.subTest(down=down, up=up), self.mock_vast(handler):
                response = await self.client.get(self.path, params={"min_download_mbps": down, "min_upload_mbps": up})
                self.assertEqual(response.status_code, 200)
                self.assertEqual([offer["id"] for offer in response.json()["offers"]], expected)

    async def test_invalid_speed_limits_are_rejected_before_search(self):
        with self.mock_vast(lambda request: self.fail("Invalid speed reached Vast")):
            for key in ("min_download_mbps", "min_upload_mbps"):
                for invalid in ("-1", "NaN", "inf"):
                    self.assertEqual((await self.client.get(self.path, params={key: invalid})).status_code, 422)

    async def test_pool_destinations_include_pools_without_vast_hosts(self):
        member = vast.Member(provider="replicate", target="h100:version")
        await self.store.update(7, lambda prefs: prefs.add("Training", member))
        await self.store.update(8, lambda prefs: prefs.add("Private", member))
        before = (await self.store.settings(7)).vast()
        self.assertEqual(before["pool_names"], ["Training"])
        self.assertEqual(before["pools"], {})

        for host in (31, 32):
            response = await self.client.put(self.base + f"/hosts/{host}/pool", json={"pool": "Training"})
            self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["pool_names"], ["Training"])
        self.assertEqual(response.json()["pools"], {"Training": [31, 32]})
        self.assertIn(member, (await self.store.settings(7)).pools["Training"])

    async def test_pools_bans_and_dismissal_are_user_scoped(self):
        path = self.base + "/hosts/31"
        await self.client.post(self.base + "/dismiss-hero")
        for name in ("fast", "nearby", "fast"):
            result = await self.client.put(path + "/pool", json={"pool": name})
            self.assertEqual(result.json()["pools"][name], [31])

        def handler(request):
            query = json.loads(request.content)
            self.assertLessEqual(query["gpu_ram"]["gte"], 23900)
            self.assertEqual(query["host_id"], expected)
            return httpx.Response(200, json={"offers": []})

        expected = {"in": [31]}
        with self.mock_vast(handler):
            self.assertEqual((await self.client.get(self.path + "?pool=fast")).status_code, 200)
        removed = await self.client.delete(path + "/pool?pool=fast")
        self.assertEqual(removed.json()["pools"], {"nearby": [31]})
        self.assertEqual((await self.client.put(path + "/ban", json={"note": " "})).status_code, 422)
        banned = await self.client.put(path + "/ban", json={"note": "Bad network"})
        self.assertEqual(
            banned.json(),
            {"hero_dismissed": True, "pool_names": [], "pools": {}, "bans": {"31": "Bad network"}, "excluded_countries": []},
        )
        self.assertEqual((await self.client.put(path + "/pool", json={"pool": "fast"})).status_code, 409)
        expected = {"notin": [31]}
        with self.mock_vast(handler):
            self.assertEqual((await self.client.get(self.path)).status_code, 200)
        self.assertFalse((await self.store.settings(8)).hero_dismissed)
        self.assertFalse((await self.store.settings(8)).bans)
        self.assertEqual((await self.client.delete(path + "/ban")).json()["bans"], {})

    async def test_country_exclusions_filter_catalog_and_stale_offers_without_removing_pool_hosts(self):
        path = self.base + "/excluded-countries/"
        self.assertEqual((await self.client.put(path + "ZZ")).status_code, 422)
        await self.client.put(self.base + "/hosts/31/pool", json={"pool": "fast"})
        for _ in range(2):
            data = (await self.client.put(path + "CN")).json()
            self.assertEqual(data["excluded_countries"], ["CN"])
            self.assertEqual(data["pools"], {"fast": [31]})
        self.assertFalse((await self.store.settings(8)).excluded_countries)

        def handler(request):
            self.assertEqual(json.loads(request.content)["geolocation"], {"notin": ["CN"]})
            item = dict(
                id=12,
                host_id=31,
                machine_id=123,
                gpu_name="RTX 4090",
                num_gpus=1,
                gpu_ram=23900,
                dph_total=0.3,
                duration=86400,
            )
            return httpx.Response(
                200,
                json={
                    "offers": [
                        dict(item, geolocation="Shanghai, cn "),
                        dict(item, id=13, geolocation="US"),
                        dict(item, id=14),
                    ]
                },
            )

        body = self.pool_request()
        with self.mock_vast(handler):
            rows = (await self.client.get(self.path + "?pool=fast")).json()["offers"]
            self.assertEqual([row["id"] for row in rows], [13, 14])
            self.assertEqual((await self.client.post(self.base + "/workers", json=body)).status_code, 409)
        self.assertEqual((await self.client.delete(path + "CN")).json()["excluded_countries"], [])

    def pool_offer(self):
        offer = dict(
            id=12, host_id=31, machine_id=123, gpu_name="RTX 4090", num_gpus=1, gpu_ram=23900, dph_total=0.3, duration=86400
        )

        def handler(request):
            self.assertEqual(str(request.url), VAST_OFFERS_URL)
            self.assertEqual(json.loads(request.content)["ask_contract_id"], {"eq": 12})
            return httpx.Response(200, json={"offers": [offer]})

        self.enterContext(self.mock_vast(handler))
        self.enterContext(patch.object(vast, "get_worker_repository", return_value=self.repo))
        return self.pool_request()

    def pool_request(self):
        return dict(
            request_id=str(uuid4()),
            offer_id=12,
            host_id=31,
            machine_id=123,
            num_gpus=1,
            min_hours=6,
            min_vram_gb=24,
            max_usd_per_hour=0.3,
            deployment="manual",
            add_to_pool=" fast ",
        )

    async def test_offer_creates_one_persistent_worker_across_pools(self):
        body = self.pool_offer()
        path = self.base + "/workers"
        await self.client.put(self.base + "/hosts/42/pool", json={"pool": "fast"})
        first, second = await asyncio.gather(
            self.client.post(path, json=body),
            self.client.post(path, json=dict(body, request_id=str(uuid4()))),
        )
        reused, created = sorted([first, second], key=lambda r: r.status_code)
        self.assertEqual([reused.status_code, created.status_code], [200, 201])
        self.assertEqual(created.headers["cache-control"], "no-store")
        self.assertEqual(created.json()["preferences"]["pools"], {"fast": [42, 31]})
        self.assertNotIn("token", reused.json())
        (worker,) = await self.repo.list_workers(user_id=7)
        self.assertEqual(worker.worker_id, created.json()["worker_id"])
        self.assertEqual(worker.worker_id, reused.json()["worker_id"])
        self.assertTrue(worker.persistent)
        self.assertEqual(worker.provider, "vast")
        self.assertIsNone(worker.vast_rental)
        self.assertEqual(worker.labels, {"vast_host": "31", "vast_machine": "123", "vast_offer": "12", "vast_pool": "fast"})
        self.assertEqual(worker.token_hash, hash_token(created.json()["token"]))
        again = await self.client.post(path, json=dict(body, pool="fast", add_to_pool="nearby", request_id=str(uuid4())))
        self.assertEqual(again.json()["preferences"]["pools"], {"fast": [42, 31], "nearby": [31]})
        self.assertNotIn("token", again.json())
        self.assertEqual((await self.repo.get_worker(worker.worker_id)).token_hash, worker.token_hash)
        self.user.id = 8
        other = await self.client.post(path, json=body)
        self.assertEqual(other.status_code, 201)
        self.assertNotEqual(other.json()["worker_id"], worker.worker_id)
        self.assertEqual(other.json()["preferences"]["pools"], {"fast": [31]})

    async def test_pool_add_reuses_manual_worker_and_recovers_missing_worker(self):
        body = self.pool_offer()
        path = self.base + "/workers"
        manual = await self.client.post(path, json=dict(body, add_to_pool=None))
        self.assertEqual(manual.status_code, 201)
        worker_id = manual.json()["worker_id"]
        added = await self.client.post(path, json=dict(body, request_id=str(uuid4())))
        self.assertEqual(added.json()["worker_id"], worker_id)
        self.assertNotIn("token", added.json())
        await self.repo.delete_worker(worker_id)
        restored = await self.client.post(path, json=dict(body, request_id=str(uuid4())))
        self.assertEqual(restored.status_code, 201)
        self.assertNotEqual(restored.json()["worker_id"], worker_id)
        self.assertEqual(restored.json()["preferences"]["pools"], {"fast": [31]})

    async def test_failed_pool_registration_does_not_leave_partial_state(self):
        body = self.pool_offer()
        path = self.base + "/workers"
        for changes, status in (
            (dict(deployment="running"), 422),
            (dict(deployment="stopped"), 422),
            (dict(add_to_pool="  "), 422),
            (dict(max_usd_per_hour=0.2), 409),
        ):
            self.assertEqual((await self.client.post(path, json=dict(body, **changes))).status_code, status)
        with patch.object(self.repo, "create_worker", side_effect=vast.sqlite3.IntegrityError):
            self.assertEqual((await self.client.post(path, json=body)).status_code, 409)
        with patch.object(vast.PoolSettings, "model_dump_json", side_effect=RuntimeError("save failed")):
            with self.assertRaisesRegex(RuntimeError, "save failed"):
                await self.client.post(path, json=body)
        await self.client.put(self.base + "/hosts/31/ban", json={"note": "Unavailable"})
        self.assertEqual((await self.client.post(path, json=body)).status_code, 409)
        self.assertEqual((await self.store.settings(7)).pools, {})
        self.assertEqual(await self.repo.list_workers(), [])

    async def test_key_status_and_access_never_expose_credentials(self):
        resolver = Mock(has_user_credential=AsyncMock(return_value=True))

        def handler(request):
            self.assertTrue(request.url.path.endswith("users/current/"))
            self.assertEqual(request.headers["authorization"], "Bearer server-token")
            return httpx.Response(200, json={"id": 11, "email": "private"})

        with (
            patch.dict(os.environ, {"VAST_API_KEY": "server-token"}),
            patch.object(vast, "get_credential_resolver", return_value=resolver),
            self.mock_vast(handler),
        ):
            status = await self.client.get(self.base + "/settings")
            self.assertTrue(status.json()["server_key"])
            self.assertTrue(status.json()["saved_key"])
            self.assertNotIn("server-token", status.text)
            self.assertEqual((await self.client.post(self.base + "/test-access")).json(), {"success": True})

    async def test_worker_image_versions_and_confirmed_change(self):
        worker = Worker(
            "vast-test",
            "GPU",
            WorkerType.PERSISTENT,
            WorkerStatus.IDLE,
            hash_token("worker-secret"),
            7,
            provider="vast",
            labels={"vast_instance": "42"},
            drain_requested=True,
        )
        repo = AsyncMock()
        repo.get_worker.return_value = worker
        path = self.base + "/workers/vast-test/image"
        current = "5.1.0-cu132-vast.1"
        target = "5.1.1-cu132-vast.1"
        self.app.state.remote_access = SimpleNamespace(advertised_url="https://example.test")
        env = {**worker_environment(worker.worker_id, "worker-secret", "https://example.test"), "KEEP": "other"}
        instance = {
            "id": 42,
            "label": worker.worker_id,
            "image_uuid": "ghcr.io/bghira/simpletuner:" + current,
            "extra_env": [(key, value) for key, value in env.items() if key != "SIMPLETUNER_DISABLE_SSH"],
        }
        updates = []
        recycled = []

        def handler(request):
            if request.url.host == "ghcr.io":
                if request.url.path == "/token":
                    self.assertNotIn("authorization", request.headers)
                    if request.url.params["scope"] == "repository:bghira/simpletuner-devel:pull":
                        return httpx.Response(200, json={"token": "devel"})
                    self.assertEqual(request.url.params["scope"], "repository:bghira/simpletuner:pull")
                    return httpx.Response(200, json={"token": "public"})
                if request.url.path == "/v2/bghira/simpletuner-devel/tags/list":
                    self.assertEqual(request.headers["authorization"], "Bearer devel")
                    return httpx.Response(200, json={"tags": [target, "latest"]})
                self.assertEqual(request.headers["authorization"], "Bearer public")
                self.assertEqual(request.url.path, "/v2/bghira/simpletuner/tags/list")
                return httpx.Response(
                    200,
                    json={
                        "tags": [
                            "latest",
                            current,
                            target,
                            "5.1.0-cu132-vast.10",
                            "5.1.0-cu132-vast.2",
                            "5.1.1-cu132",
                            "5.1.2-cu139-vast.1",
                            "other/" + target,
                        ]
                    },
                )
            self.assertEqual(request.headers["authorization"], "Bearer vast-key")
            if request.method == "GET":
                self.assertEqual(request.url.path, "/api/v0/instances/42/")
                return httpx.Response(200, json={"instances": instance})
            self.assertEqual(request.method, "PUT")
            if request.url.path == "/api/v0/instances/recycle/42/":
                recycled.append(instance["image_uuid"])
                return httpx.Response(200, json={"success": True})
            self.assertEqual(request.url.path, "/api/v0/instances/update_template/42/")
            updates.append(json.loads(request.content))
            instance.update(image_uuid=updates[-1]["image"], extra_env=list(updates[-1]["env"].items()))
            return httpx.Response(200, json={"success": True})

        with (
            patch.dict(os.environ, {"VAST_API_KEY": "vast-key"}),
            patch.object(vast, "get_worker_repository", return_value=repo),
            self.mock_vast(handler),
        ):
            response = await self.client.get(path)
            self.assertEqual(
                response.json(),
                {
                    "instance_id": 42,
                    "current": current,
                    "current_variant": "standard",
                    "tags": [target, "5.1.0-cu132-vast.10", "5.1.0-cu132-vast.2", current],
                    "blocked": None,
                    "connection_error": None,
                },
            )
            for tag in (current, "latest", "6.0.0-cu132-vast.1", "other/image:" + target):
                self.assertEqual((await self.client.put(path, json={"current": current, "tag": tag})).status_code, 422)
            body = {"current": current, "tag": target}
            self.assertEqual((await self.client.put(path, json={**body, "current": "stale"})).status_code, 409)
            instance["label"] = "another-worker"
            self.assertEqual((await self.client.put(path, json=body)).status_code, 409)
            instance["label"] = worker.worker_id
            self.assertEqual(updates, [])
            self.assertEqual(recycled, [])
            self.assertEqual((await self.client.put(path, json=body)).status_code, 200)
            self.assertEqual(recycled, ["ghcr.io/bghira/simpletuner:" + target])
            self.assertEqual(updates[0]["env"]["SIMPLETUNER_DISABLE_SSH"], "1")
            self.assertEqual(updates, [{"id": 42, "image": "ghcr.io/bghira/simpletuner:" + target, "env": env}])
            self.assertEqual(
                repo.update_worker.await_args.args[1]["vast_rental"]["image"], "ghcr.io/bghira/simpletuner:" + target
            )

            versions = await self.client.get(self.base + "/images/devel")
            self.assertEqual(versions.json(), {"tags": [target]})
            change = {"current": target, "tag": target, "variant": "devel"}
            for invalid in ({"variant": "third-party"}, {"tag": current}):
                self.assertEqual((await self.client.put(path, json={**change, **invalid})).status_code, 422)
            self.assertEqual((await self.client.put(path, json=change)).status_code, 200)
            self.assertEqual(recycled[-1], "ghcr.io/bghira/simpletuner-devel:" + target)
            self.assertEqual(repo.update_worker.await_args.args[1]["vast_rental"]["image"], recycled[-1])
            self.assertEqual((await self.client.get(path)).json()["current_variant"], "devel")
            self.assertEqual((await self.client.put(path, json=change)).status_code, 409)
            switch_back = {"current": target, "tag": target, "current_variant": "devel"}
            self.assertEqual((await self.client.put(path, json=switch_back)).status_code, 200)
            self.assertEqual(recycled[-1], "ghcr.io/bghira/simpletuner:" + target)

    async def test_worker_image_requires_owned_inactive_standalone_instance(self):
        worker = Worker(
            "vast-test",
            "GPU",
            WorkerType.PERSISTENT,
            WorkerStatus.OFFLINE,
            "hash",
            7,
            provider="vast",
            labels={"vast_instance": "42"},
            drain_requested=True,
        )
        repo = AsyncMock()
        repo.get_worker.return_value = worker
        path = self.base + "/workers/vast-test/image"
        with (
            patch.object(vast, "get_worker_repository", return_value=repo),
            self.mock_vast(lambda request: self.fail("Ineligible worker reached an external service")),
        ):
            for changes, status in [
                ({"user_id": 8}, 404),
                ({"provider": "replicate"}, 409),
                ({"labels": {}}, 409),
                ({"labels": {"vast_instance": "42", "worker_pool": "pool"}}, 409),
                ({"status": WorkerStatus.BUSY}, 409),
                ({"current_job_id": "active"}, 409),
                ({"status": WorkerStatus.STARTING}, 409),
                ({"power_session": {"stopping": True}}, 409),
            ]:
                with self.subTest(changes=changes), patch.multiple(worker, **changes):
                    response = await self.client.put(path, json={"current": "old", "tag": "new"})
                    self.assertEqual(response.status_code, status)

        os.environ["VAST_API_KEY"] = "test-key"
        with (
            patch.object(vast, "get_worker_repository", return_value=repo),
            self.mock_vast(lambda request: httpx.Response(404)),
            patch.object(vast, "_worker_tags", return_value=["5.2.0-cu132-vast.1"]),
        ):
            response = await self.client.get(path)
            self.assertTrue(response.json()["missing"])
            self.assertEqual(response.json()["current"], vast.VAST_WORKER_TAG)

    async def test_instance_inventory_reads_all_v1_pages_and_only_exposes_hardware_and_state(self):
        os.environ["VAST_API_KEY"] = "test-key"
        instances = [
            {"id": 22, "host_id": 31, "actual_status": "running", "gpu_name": "H100", "num_gpus": 2, "geolocation": "US"},
            {"id": 23, "host_id": 32, "cur_state": "stopped"},
        ]

        pages = iter([(None, instances[0], "cursor+/="), ("cursor+/=", instances[1], None)])

        def handler(request):
            after, item, next_token = next(pages)
            self.assertEqual(request.method, "GET")
            self.assertEqual(str(request.url.copy_with(query=None)), "https://console.vast.ai/api/v1/instances/")
            self.assertEqual(request.url.params.get("after_token"), after)
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "instances": [{**item, "label": "private", "env": {"TOKEN": "secret"}, "ssh_host": "private"}],
                    "next_token": next_token,
                },
            )

        with self.mock_vast(handler):
            response = await self.client.get(self.base + "/instances")
        self.assertEqual(response.status_code, 200)
        rows = response.json()
        self.assertEqual([row.pop("cost")["state"] for row in rows], ["running", "stopped"])
        self.assertEqual([{k: v for k, v in row.items() if v is not None} for row in rows], instances)

    async def test_invalid_inventory_does_not_return_partial_results(self):
        os.environ["VAST_API_KEY"] = "test-key"
        first = {"success": True, "instances": [{"id": 22}], "next_token": "next"}
        for invalid in (
            {"success": False, "instances": [], "next_token": None},
            {"success": True, "instances": [{}], "next_token": None},
            {"success": True, "instances": []},
            first,
        ):
            pages = iter([first, invalid])
            with self.subTest(invalid=invalid), self.mock_vast(lambda request: httpx.Response(200, json=next(pages))):
                response = await self.client.get(self.base + "/instances")
                self.assertEqual(response.status_code, 502)

    async def test_confirmed_worker_rechecks_host_and_price_before_renting(self):
        body = dict(
            request_id=str(uuid4()),
            offer_id=12,
            machine_id=123,
            host_id=31,
            num_gpus=1,
            min_hours=6,
            disk_gb=240,
            min_vram_gb=24,
            max_usd_per_hour=0.2,
            max_storage_usd_per_gb_month=0.12,
            deployment="stopped",
            delete_stopped=True,
        )
        self.app.state.remote_access = SimpleNamespace(advertised_url="https://example.test")
        repo = AsyncMock()

        def handler(request):
            if request.url.path.endswith("/users/current/"):
                return httpx.Response(200, json={"id": 9})
            payload = json.loads(request.content)
            if request.url.path.endswith("/bundles/"):
                self.assertEqual(payload["ask_contract_id"], {"eq": 12})
                self.assertEqual(payload["allocated_storage"], 240)
                self.assertEqual(payload["disk_space"], {"gte": 240})
                return httpx.Response(
                    200,
                    json={
                        "offers": [
                            dict(
                                id=12,
                                host_id=31,
                                machine_id=123,
                                gpu_name="RTX 4090",
                                num_gpus=1,
                                gpu_ram=23900,
                                dph_total=0.3,
                                duration=86400,
                                storage_cost=0.12,
                                inet_down=1000,
                                inet_up=300,
                            )
                        ]
                    },
                )
            self.assertTrue(request.url.path.endswith("/asks/12/"))
            self.assertEqual(payload["image"], vast.VAST_WORKER_IMAGE)
            self.assertEqual(payload["target_state"], "stopped")
            self.assertEqual(payload["disk"], 240)
            self.assertEqual(payload["env"]["SIMPLETUNER_ORCHESTRATOR_URL"], "https://example.test")
            self.assertEqual(payload["env"]["SIMPLETUNER_DISABLE_SSH"], "1")
            self.assertEqual(payload["runtype"], "args")
            self.assertTrue(payload["env"]["SIMPLETUNER_WORKER_TOKEN"])
            self.assertEqual(payload["args"], ["simpletuner", "worker"])
            return httpx.Response(200, json={"success": False, "new_contract": 42, "instance_api_key": "private"})

        with (
            patch.dict(os.environ, {"VAST_API_KEY": "secret"}),
            patch.object(vast, "get_worker_repository", return_value=repo),
            self.mock_vast(handler),
        ):
            path = self.base + "/workers"
            self.assertEqual((await self.client.post(path, json=body)).status_code, 409)
            repo.create_worker.assert_not_awaited()
            body["max_usd_per_hour"] = 0.3
            body.update(min_download_mbps=1000, min_upload_mbps=301)
            self.assertEqual((await self.client.post(path, json=body)).status_code, 409)
            repo.create_worker.assert_not_awaited()
            body["min_upload_mbps"] = 300
            await self.jobs.save_provider_config(
                "vast", dict(cost_limit_amount=0.000001, cost_limit_enabled=True, cost_limit_action="block")
            )
            denied = await self.client.post(path, json=body)
            self.assertEqual(denied.status_code, 409)
            self.assertIn("budget", denied.text)
            repo.create_worker.assert_not_awaited()
            await self.jobs.save_provider_config("vast", {"cost_limit_enabled": False})
            body["output_destination"] = "@return"
            result = await self.client.post(path, json=body)
            self.assertEqual(result.status_code, 201)
            self.assertEqual(result.json()["instance_id"], 42)
            self.assertNotIn("private", result.text)
            repo.delete_worker.assert_not_awaited()
            self.assertNotIn("token", result.json())
            from simpletuner.simpletuner_sdk.server.services.output_storage import OutputStore

            worker = repo.create_worker.await_args.args[0]
            self.assertEqual(OutputStore().read(worker.user_id).resolve("vast", worker.worker_id), "@return")
            self.assertEqual(worker.provider, "vast")
            update = repo.update_worker.await_args.args[1]
            self.assertEqual(update["status"], "offline")
            self.assertEqual(update["labels"]["vast_instance"], "42")
            self.assertEqual(update["vast_rental"]["image"], vast.VAST_WORKER_IMAGE)
            self.assertTrue(update["vast_rental"]["delete_stopped"])
            self.assertEqual(update["vast_rental"]["account"], 9)
            self.assertEqual(update["vast_rental"]["hourly"], 0.3)
            self.assertEqual(update["vast_rental"]["filters"]["min_upload_mbps"], 300)
            await self.client.put(self.base + "/hosts/31/ban", json={"note": "Slow"})
            self.assertEqual((await self.client.post(path, json=body)).status_code, 409)
            repo.create_worker.assert_awaited_once()

    @unittest.skipUnless(os.name == "posix", "The Vast worker image runs a POSIX shell")
    def test_volume_startup_requires_mount_and_only_links_the_copy_cache(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_volume import volume_worker_args

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        volume = root / "volume"
        data = volume / "data"
        for name, check in (("mountpoint", 'test -d "$2"'), ("simpletuner", 'test "$1" = worker')):
            command = root / name
            command.write_text("#!/bin/sh\n" + check + "\n")
            command.chmod(0o700)
        args = volume_worker_args()[:-2] + [str(volume), str(data)]
        env = {"HOME": str(root), "PATH": str(root) + os.pathsep + os.defpath}
        copies = root / ".cache" / "simpletuner" / "worker-datasets"
        self.assertNotEqual(subprocess.run(args, env=env, capture_output=True).returncode, 0)
        self.assertFalse(copies.is_symlink())
        volume.mkdir()
        for _ in range(2):
            subprocess.run(args, env=env, check=True)
        self.assertEqual(copies.resolve(), data / "worker-datasets")
        self.assertFalse(copies.parent.is_symlink())
        self.assertTrue((data / "cache").is_dir())
        copies.unlink()
        copies.mkdir()
        self.assertNotEqual(subprocess.run(args, env=env, capture_output=True).returncode, 0)
        self.assertTrue(copies.is_dir())
        self.assertFalse(copies.is_symlink())

    async def test_volume_data_is_opt_in_and_requires_a_detached_volume_on_this_machine(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_volume import VAST_DATA, VAST_MOUNT, volume_worker_args

        self.app.state.remote_access = SimpleNamespace(advertised_url="https://example.test")
        os.environ["VAST_API_KEY"] = "test-key"
        path = self.base + "/workers"
        body = dict(self.pool_request(), add_to_pool=None, volume_data=True, max_storage_usd_per_gb_month=0.12)
        self.assertEqual((await self.client.post(path, json=dict(body, volume_id=12))).status_code, 422)
        body["deployment"] = "stopped"
        self.assertEqual((await self.client.post(path, json=body)).status_code, 422)
        body["volume_id"] = 12
        volume = self.volume()
        rentals = []

        def handler(request):
            if request.url.path.endswith("/volumes/"):
                return httpx.Response(200, json={"volumes": [volume]})
            if request.url.path.endswith("users/current/"):
                return httpx.Response(200, json={"id": 9})
            if request.url.path.endswith("/bundles/"):
                return httpx.Response(
                    200,
                    json={
                        "offers": [
                            dict(
                                id=12,
                                host_id=31,
                                machine_id=123,
                                gpu_name="RTX 4090",
                                num_gpus=1,
                                gpu_ram=23900,
                                dph_total=0.3,
                                duration=86400,
                                storage_cost=0.12,
                            )
                        ]
                    },
                )
            self.assertTrue(request.url.path.endswith("/asks/12/"))
            rentals.append(json.loads(request.content))
            return httpx.Response(200, json={"success": True, "new_contract": 40 + len(rentals)})

        with patch.object(vast, "get_worker_repository", return_value=self.repo), self.mock_vast(handler):
            self.assertEqual((await self.client.post(path, json=body)).status_code, 409)
            volume.update(machine_id=123, instances=[{"id": 88}])
            self.assertEqual((await self.client.post(path, json=body)).status_code, 409)
            self.assertFalse(rentals)
            volume.update(instances=[])
            for enabled in (True, False):
                body.update(volume_data=enabled, request_id=str(uuid4()))
                response = await self.client.post(path, json=body)
                self.assertEqual(response.status_code, 201, response.text)
                saved = (await self.repo.get_worker(response.json()["worker_id"])).vast_rental
                self.assertEqual(saved["volume_data"], enabled)
                self.assertEqual(saved["image"], rentals[-1]["image"])
                self.assertEqual(rentals[-1]["env"]["SIMPLETUNER_DISABLE_SSH"], "1")
                self.assertEqual(
                    rentals[-1]["volume_info"], {"volume_id": 12, "mount_path": str(VAST_MOUNT), "create_new": False}
                )
            body.update(request_id=str(uuid4()), image_variant="devel", volume_data=True)
            with patch.object(vast, "_worker_tags", return_value=[]) as tags:
                self.assertEqual((await self.client.post(path, json=body)).status_code, 422)
                tags.assert_awaited_once_with("devel")
                self.assertEqual(len(rentals), 2)
                tags.return_value = [vast.VAST_WORKER_TAG]
                self.assertEqual((await self.client.post(path, json=body)).status_code, 201)
                self.assertEqual(rentals[-1]["image"], vast.VAST_DEVEL_IMAGE)
        self.assertEqual(rentals[0]["args"], volume_worker_args())
        self.assertIn(str(VAST_DATA), rentals[0]["args"])
        self.assertEqual(rentals[0]["image"], vast.VAST_VOLUME_IMAGE)
        self.assertEqual(rentals[1]["image"], vast.VAST_WORKER_IMAGE)
        self.assertEqual(rentals[1]["args"], ["simpletuner", "worker"])

    async def test_vast_deploy_distinguishes_a_rejected_offer_from_a_stopped_contract(self):
        client = VastClient("test-token")
        options = dict(offer_id=1, worker_id="worker", token="worker-token", url="https://example.test", volume_id=None)
        with self.mock_vast(lambda request: httpx.Response(200, json={"success": False})):
            with self.assertRaises(vast.VastOfferConflict):
                await client.deploy(**options, storage_only=True)

        def running(request):
            self.assertEqual(json.loads(request.content)["target_state"], "running")
            return httpx.Response(200, json={"success": True, "new_contract": 17})

        with self.mock_vast(running):
            self.assertEqual(await client.deploy(**options, storage_only=False), 17)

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
        self.app.dependency_overrides[vast.get_vast_client] = lambda: VastClient("personal-key")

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

    async def volume_worker(self):
        self.use_volume_key()
        self.enterContext(patch.object(vast, "get_worker_repository", return_value=self.repo))
        await self.repo.create_worker(
            Worker(
                "pinned",
                "Vast",
                WorkerType.PERSISTENT,
                WorkerStatus.IDLE,
                hash_token("token"),
                self.user.id,
                provider="vast",
                labels={"vast_instance": "42", "vast_machine": "99", "vast_host": "31"},
                vast_rental={"account": 9, "volume_id": 5},
            )
        )
        return self.base + "/workers/pinned"

    async def test_volume_changes_require_a_stable_standalone_worker(self):
        worker = await self.volume_worker()
        path = worker + "/volumes"
        body = {"offer_id": 33, "size_gb": 60, "name": "training", "max_usd_per_hour": 0.03, "volume_data": True}
        await self.repo.update_worker("pinned", {"power_session": {"creating": 11}})
        self.assertEqual((await self.client.post(path, json=body)).status_code, 409)
        self.assertEqual((await self.client.put(path, json={"volume_id": None})).status_code, 409)
        await self.repo.update_worker("pinned", {"power_session": None, "labels": {"vast_machine": "99"}})
        self.assertEqual((await self.client.post(path, json=body)).status_code, 422)
        self.assertEqual((await self.client.put(path, json={"volume_id": 12})).status_code, 409)
        for labels in ({"vast_host": "31"}, {"vast_machine": "99", "worker_pool": "pool"}):
            await self.repo.update_worker("pinned", {"labels": labels})
            self.assertEqual((await self.client.get(worker + "/volume-offers?size_gb=60")).status_code, 409)

    async def test_volume_selection_is_owned_reversible_and_does_not_change_the_current_mount(self):
        worker = await self.volume_worker()
        path = worker + "/volumes"
        volumes = [self.volume(), dict(self.volume(), id=14, machine_id=100), dict(self.volume(attached=True), id=5)]

        def handler(request):
            self.assertEqual(request.method, "GET")
            if request.url.path.endswith("users/current/"):
                return httpx.Response(200, json={"id": 9})
            return httpx.Response(200, json={"volumes": volumes})

        with self.mock_vast(handler):
            self.user.id = 8
            self.assertEqual((await self.client.get(path)).status_code, 404)
            self.user.id = 7
            self.assertEqual([v["id"] for v in (await self.client.get(path)).json()["volumes"]], [12, 5])
            for invalid in [14, 5, 200]:
                self.assertEqual((await self.client.put(path, json={"volume_id": invalid})).status_code, 409)
            selected = {"volume_id": 12, "volume_data": True}
            self.assertEqual((await self.client.put(path, json=selected)).status_code, 200)
            settings = (await self.client.get(path)).json()
            self.assertEqual(settings["next_volume"], selected)
            self.assertEqual(settings["volume_id"], 5)
            self.assertEqual((await self.client.put(path, json={"volume_id": None})).status_code, 200)
            self.assertEqual((await self.repo.get_worker("pinned")).vast_rental, {"account": 9, "volume_id": 5})
            await self.repo.update_worker("pinned", {"vast_rental": {"account": 10}})
            self.assertEqual((await self.client.get(path)).status_code, 409)

    async def test_volume_create_revalidates_quote_before_renting(self):
        worker = await self.volume_worker()
        path = worker + "/volumes"
        machine = 99
        methods = []

        def handler(request):
            if request.url.path.endswith("/users/current/"):
                return httpx.Response(200, json={"id": 9})
            methods.append(request.method)
            self.assertEqual(request.headers["authorization"], "Bearer personal-key")
            payload = json.loads(request.content)
            if request.method == "POST":
                self.assertEqual(payload["machine_id"], {"eq": 99})
                if "ask_contract_id" in payload:
                    self.assertEqual(payload["ask_contract_id"], {"eq": 33})
                self.assertEqual(payload["allocated_storage"], 60)
                return httpx.Response(
                    200, json={"offers": [{"id": 33, "machine_id": machine, "disk_space": 100, "storage_total_cost": 0.03}]}
                )
            self.assertEqual(payload, {"id": 33, "size": 60, "name": "training"})
            return httpx.Response(200, json={"success": True, "volume_id": 12})

        request = {"offer_id": 33, "size_gb": 60, "name": "training", "max_usd_per_hour": 0.03}
        with self.mock_vast(handler):
            await self.jobs.save_provider_config(
                "vast", dict(cost_limit_amount=0.000001, cost_limit_enabled=True, cost_limit_action="block")
            )
            denied = await self.client.post(path, json=request)
            self.assertEqual(denied.status_code, 409)
            self.assertIn("budget", denied.text)
            self.assertFalse(methods)
            await self.jobs.save_provider_config("vast", {"cost_limit_enabled": False})
            machine = 100
            offers = await self.client.get(worker + "/volume-offers", params={"size_gb": 60})
            self.assertEqual(offers.json(), {"offers": []})
            self.assertEqual((await self.client.post(path, json=request)).status_code, 409)
            machine = 99
            created = await self.client.post(path, json=dict(request, volume_data=True))
            self.assertEqual(created.status_code, 201)
            self.assertTrue(created.json()["scheduled"])
            rental = (await self.repo.get_worker("pinned")).vast_rental
            self.assertEqual(rental["volume_id"], 5)
            self.assertEqual(rental["next_volume"], {"volume_id": 12, "volume_data": True})
            request["max_usd_per_hour"] = 0.02
            self.assertEqual((await self.client.post(path, json=request)).status_code, 409)
        self.assertEqual(methods, ["POST", "POST", "POST", "PUT", "POST"])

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
