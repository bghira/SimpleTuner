import asyncio
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import httpx
from fastapi import FastAPI

from simpletuner.simpletuner_sdk.server.models.worker import WorkerType
from simpletuner.simpletuner_sdk.server.routes.cloud import pools
from simpletuner.simpletuner_sdk.server.services.cloud import pool_providers, vast_client, worker_pools
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth import UserStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.quotas import QuotaChecker
from simpletuner.simpletuner_sdk.server.services.cloud.auth.stores.base import BaseAuthStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.worker_pools import WorkerPoolStore
from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VastClient, VastOffers
from simpletuner.simpletuner_sdk.server.services.cloud.worker_pools import (
    Choice,
    Member,
    Offer,
    Placement,
    PoolConnection,
    PoolScheduler,
    Rejected,
    Rental,
    Start,
    rank_offers,
)
from simpletuner.simpletuner_sdk.server.services.output_storage import Destination, OutputStore, StorageSettings
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository


class PoolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.enterContext(patch.object(BaseAuthStore, "_instances", {}))
        self.enterContext(patch.object(UserStore, "_instance", None))
        self.root = tmp
        self.repo = WorkerRepository(tmp / "workers.db")
        path = tmp / "cloud.db"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE vast_preferences (user_id INTEGER PRIMARY KEY, data TEXT NOT NULL)")
            conn.execute(
                "INSERT INTO vast_preferences VALUES (7, ?)",
                (json.dumps({"pools": {"fast": [31]}, "bans": {"99": "Bad network"}, "hero_dismissed": True}),),
            )
        self.store = WorkerPoolStore(path)
        self.jobs = AsyncJobStore(tmp)
        await self.jobs._ensure_initialized()
        self.addAsyncCleanup(self.jobs.close)
        self.enterContext(patch.object(AsyncJobStore, "_instance", self.jobs))
        self.enterContext(patch.object(QuotaChecker, "get_effective_quotas", return_value={}))
        await self.store.ensure_initialized()
        self.enterContext(patch.object(WorkerPoolStore, "get_instance", return_value=self.store))
        self.addAsyncCleanup(self.store.close)

        self.vast = Member(provider="vast", target="31")
        self.cog = Member(provider="replicate", target="h100:version")
        await self.store.update(7, lambda settings: settings.add("fast", self.cog))
        self.first = Offer(member=self.vast, offer_id="123", hardware="1 × 4090", total_vram_mib=24576, usd_per_hour=0.3)
        self.second = Offer(member=self.cog, offer_id="version", hardware="H100", total_vram_mib=81920, usd_per_hour=5.4)
        self.providers = {}
        for quote in [self.second, self.first]:
            self.providers[quote.member.provider] = SimpleNamespace(
                worker_type=WorkerType.PERSISTENT,
                quotes=AsyncMock(return_value=[quote]),
                launch=AsyncMock(return_value=Rental(id=quote.offer_id)),
                release=AsyncMock(return_value=True),
            )
        self.connected = Mock(return_value=False)
        self.scheduler = PoolScheduler(self.store, self.repo, self.providers, self.connected, lambda: "https://example.test")
        self.start = Start(
            request_id=uuid4(),
            pool="fast",
            num_gpus=1,
            min_hours=6,
            min_vram_gb=24,
            max_usd_per_hour=6,
            timeout_minutes=1,
            offers=[Choice(member=q.member, offer_id=q.offer_id) for q in [self.first, self.second]],
        )
        self.state = Placement(user_id=7, request=self.start)

    async def advance(self):
        [(state, cancel)] = await self.store.placements()
        await self.scheduler.advance(state, cancel)
        return (await self.store.placements(7))[0][0]

    async def check_budget_denial(self, name):
        await self.jobs.save_provider_config(
            name, dict(cost_limit_amount=0.001, cost_limit_enabled=True, cost_limit_action="block")
        )
        self.state.request.offers = [q for q in self.start.offers if q.member.provider == name]
        await self.store.submit(self.state)
        state = await self.advance()
        self.assertEqual(state.phase, "failed")
        self.assertIn("budget", state.message)
        self.providers[name].launch.assert_not_awaited()

    async def setup_relay(self, *, checkpoints=True):
        await self.jobs.save_provider_config("cloudflare", {"default_worker_transport": "cloudflare"})
        relay = dict(url="https://relay.example", worker_secret="relay-secret", bucket="training")
        self.relay = relay
        self.enterContext(patch.object(worker_pools, "get_relay_connection_config", return_value=relay))
        self.bridge = SimpleNamespace(is_connected=True, relay_url=relay["url"])
        self.enterContext(patch.object(worker_pools, "get_cloudflare_relay_bridge", return_value=self.bridge))
        self.outputs = OutputStore(self.root / "output.db")
        self.enterContext(patch.object(worker_pools, "OutputStore", return_value=self.outputs))
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.output_storage.encrypt_credential",
                side_effect=lambda value, **_: value,
            )
        )
        self.scheduler.remote_url = Mock(side_effect=AssertionError("No tunnel"))
        target = Destination(
            name="Relay",
            kind="s3",
            bucket="training",
            r2_jurisdiction="default",
            endpoint="https://account.r2.cloudflarestorage.com",
            access_key="key",
            secret_key="secret",
            checkpoints=checkpoints,
            validations=True,
        )
        self.outputs.save(7, StorageSettings(destinations=[target]))

    async def test_outbound_pool_retry_persists_no_tokens_and_releases_destination(self):
        await self.setup_relay()
        app = FastAPI()
        app.state.pool_dispatch = asyncio.get_running_loop().create_future()
        user = SimpleNamespace(id=7)
        self.providers["vast"].launch.side_effect = Rejected
        self.enterContext(patch.object(pools, "pool_providers", return_value=self.providers))
        async with self.pool_api(app, user) as api:
            self.assertEqual((await api.get("/worker-pools")).json()["default_transport"], "cloudflare")
            quote = await api.post("/worker-pools/quotes", json=dict(pool="fast", num_gpus=1, min_vram_gb=1, min_hours=1))
            self.assertEqual(quote.json()["transport"], "cloudflare")
            url = "/worker-pools/deployments"
            body = self.start.model_dump(mode="json")
            body["quoted_transport"] = "direct"
            self.assertEqual((await api.post(url, json=body)).status_code, 409)
            body["quoted_transport"] = "cloudflare"
            self.assertEqual((await api.post(url, json=body)).status_code, 202)
            self.assertEqual((await self.advance()).phase, "queued")
            self.assertFalse(self.outputs.read(7).workers)
            state = await self.advance()
            self.assertEqual(state.phase, "connecting")
            self.assertEqual(self.outputs.read(7).workers, {state.worker_id: "Relay"})
            worker = await self.repo.get_worker(state.worker_id)
            self.assertEqual(worker.transport, "inherit")
            _, worker_id, token, connection = self.providers["replicate"].launch.await_args.args
            self.assertEqual(
                (worker_id, connection.url, connection.relay_token), (state.worker_id, self.bridge.relay_url, "relay-secret")
            )
            history = await api.get(url)
            self.assertEqual(history.json()[0]["transport"], "cloudflare")
            for secret in (token, connection.relay_token):
                self.assertNotIn(secret, state.model_dump_json() + history.text + repr(connection))
            await self.store.cancel(7, self.start.request_id)
            self.assertEqual((await self.advance()).phase, "releasing")
            self.assertEqual((await self.advance()).phase, "cancelled")
            self.assertFalse(self.outputs.read(7).workers)

    async def test_pool_checks_storage_and_bridge_before_charging(self):
        await self.setup_relay(checkpoints=False)
        self.start.transport = "cloudflare"
        self.bridge.is_connected = False
        app = FastAPI()
        app.state.pool_dispatch = asyncio.get_running_loop().create_future()
        async with self.pool_api(app, SimpleNamespace(id=7)) as api:
            body = self.start.model_dump(mode="json")
            url = "/worker-pools/deployments"
            blocked = await api.post(url, json=body)
            self.assertEqual(blocked.status_code, 409)
            self.assertIn("relay", blocked.text)
            self.bridge.is_connected = True
            self.assertIn("checkpoint publishing", (await api.post(url, json=body)).text)
            await self.jobs.save_provider_config("cloudflare", {"default_r2_artifacts": False})
            self.assertEqual((await api.post(url, json=body)).status_code, 202)

            async def disconnect_during_refresh(*_):
                self.bridge.is_connected = False
                return [self.first]

            self.providers["vast"].quotes.side_effect = disconnect_during_refresh
            self.assertEqual((await self.advance()).phase, "failed")
            self.providers["vast"].launch.assert_not_awaited()

    async def test_wrong_r2_account_blocks_a_pool_before_rental(self):
        await self.setup_relay()
        self.relay["account_id"] = "other"
        await self.store.submit(self.state)
        result = await self.advance()
        self.assertEqual(result.phase, "failed")
        self.assertIn("validation media", result.message)
        for provider in self.providers.values():
            provider.launch.assert_not_awaited()

    async def test_default_change_after_approval_stops_inherited_pool(self):
        self.start.quoted_transport = "cloudflare"
        await self.store.submit(self.state)
        self.assertIn("transport changed", (await self.advance()).message)
        self.providers["vast"].launch.assert_not_awaited()

    async def test_relay_vast_container_starts_using_only_the_worker_credentials(self):
        from simpletuner.worker_agent import WorkerConfig

        provider = pool_providers.VastPoolProvider(7)
        client = VastClient("api-token")
        client.account_id = AsyncMock(return_value=7)
        client._request = AsyncMock(return_value=b'{"success":true,"new_contract":123}')
        provider.client = AsyncMock(return_value=client)
        connection = PoolConnection("https://relay.example", "worker-relay-token")
        self.first.labels["vast_disk_gb"] = "60"
        with patch.dict(os.environ, {}, clear=True), patch.object(vast_client, "VAST_WORKER_TAG", "5.2.0-cu132-vast.1"):
            with self.assertRaises(Rejected):
                await provider.launch(self.first, "enrolled", "worker-token", connection)
            client._request.assert_not_awaited()
            image = "trusted/worker@sha256:" + "b" * 64
            os.environ["SIMPLETUNER_CF_VAST_IMAGE"] = image
            await provider.launch(self.first, "enrolled", "worker-token", connection)
            payload = client._request.await_args.kwargs["json"]
            self.assertEqual(payload["image"], image)
            self.assertEqual(payload["args"], ["simpletuner", "worker"])
            self.assertEqual(payload["env"]["SIMPLETUNER_DISABLE_SSH"], "1")
            self.assertNotIn("SIMPLETUNER_ORCHESTRATOR_URL", payload["env"])
            os.environ.update(payload["env"])
            config = WorkerConfig.from_env()
            self.assertEqual(
                (config.transport, config.worker_id, config.worker_token), ("cloudflare", "enrolled", "worker-token")
            )
            self.assertEqual((config.relay_url, config.relay_token), (connection.url, connection.relay_token))

    async def test_vast_budget_prevents_launch(self):
        await self.check_budget_denial("vast")

    async def test_replicate_budget_prevents_launch(self):
        await self.check_budget_denial("replicate")

    async def test_blocked_provider_does_not_block_another_approved_offer(self):
        await self.jobs.save_provider_config(
            "vast", dict(cost_limit_amount=0.001, cost_limit_enabled=True, cost_limit_action="block")
        )
        await self.store.submit(self.state)
        self.assertEqual((await self.advance()).phase, "queued")
        self.assertEqual((await self.advance()).phase, "connecting")
        self.providers["vast"].launch.assert_not_awaited()
        self.providers["replicate"].launch.assert_awaited_once()

    async def test_legacy_pool_migration_and_mixed_ranking(self):
        settings = await self.store.settings(7)
        self.assertEqual(settings.pools, {"fast": [self.vast, self.cog]})
        self.assertEqual(settings.bans, {99: "Bad network"})
        self.assertTrue(settings.hero_dismissed)
        self.assertFalse((await self.store.settings(8)).pools)
        policy = settings.pricing_policy("fast")
        self.assertEqual(policy, "lowest_total")
        ranked, errors = await rank_offers(self.providers, [self.cog, self.vast], self.start, policy)
        self.assertEqual(ranked, [self.first, self.second])
        self.assertFalse(errors)
        self.providers["vast"].quotes.side_effect = httpx.ConnectTimeout("Unavailable")
        ranked, errors = await rank_offers(self.providers, [self.cog, self.vast], self.start, policy)
        self.assertEqual((ranked, errors), ([self.second], ["vast"]))

    async def test_priorities_use_estimated_cost_components_and_break_ties_by_total(self):
        def quote(identifier, base, transfer, vram):
            return Offer(
                member=self.vast,
                offer_id=identifier,
                hardware="4090",
                total_vram_mib=vram * 1024,
                base_usd_per_hour=base,
                transfer_usd_per_hour=transfer,
                usd_per_hour=base + transfer,
            )

        self.providers["vast"].quotes.return_value = [
            quote("d", 2, 1, 24),
            quote("c", 2, 1, 24),
            quote("b", 1, 3, 32),
            quote("a", 1, 4, 80),
        ]
        for policy, expected in (
            ("lowest_total", ["c", "d", "b", "a", "version"]),
            ("best_vram_value", ["a", "version", "c", "d", "b"]),
            ("lowest_base", ["b", "a", "c", "d", "version"]),
            ("lowest_transfer", ["version", "c", "d", "b", "a"]),
        ):
            with self.subTest(policy=policy):
                ranked, _ = await rank_offers(self.providers, [self.vast, self.cog], self.start, policy)
                self.assertEqual([offer.offer_id for offer in ranked], expected)

    async def test_value_handles_zero_price_and_requires_known_capacity(self):
        self.first.usd_per_hour = 0
        missing = self.first.model_copy(update={"offer_id": "unknown", "total_vram_mib": None})
        self.providers["vast"].quotes.return_value = [missing, self.first]
        ranked, _ = await rank_offers(self.providers, [self.cog, self.vast], self.start, "best_vram_value")
        self.assertEqual(ranked, [self.first, self.second])

    async def test_priority_never_overrides_total_price_limit(self):
        self.first.transfer_usd_per_hour = 1.7
        self.first.usd_per_hour = 2
        self.start.pricing_policy = "best_vram_value"
        self.start.max_usd_per_hour = 2
        await self.store.submit(self.state)
        self.assertEqual((await self.advance()).selected, self.first)
        self.providers["replicate"].launch.assert_not_awaited()

    async def test_value_priority_respects_provider_budget_and_requotes(self):
        self.first.transfer_usd_per_hour = 1.7
        self.first.usd_per_hour = 2
        self.start.pricing_policy = "best_vram_value"
        await self.jobs.save_provider_config(
            "replicate", dict(cost_limit_amount=0.001, cost_limit_enabled=True, cost_limit_action="block")
        )
        await self.store.submit(self.state)
        self.assertEqual((await self.advance()).phase, "queued")
        self.providers["replicate"].launch.assert_not_awaited()
        self.assertEqual((await self.advance()).selected, self.first)
        self.assertEqual(self.providers["vast"].quotes.await_count, 2)

    async def test_timeout_must_verify_release_before_other_provider_launch(self):
        await self.store.submit(self.state)
        state = await self.advance()
        self.assertEqual(state.phase, "connecting")
        self.assertEqual((await self.repo.get_worker(state.worker_id)).labels["worker_pool"], "fast")
        self.assertNotIn(self.providers["vast"].launch.await_args.args[2], state.model_dump_json())
        state.deadline = 0
        await self.store.save(state)
        self.assertEqual((await self.advance()).phase, "releasing")
        self.providers["vast"].release.side_effect = [False, True]
        self.assertEqual((await self.advance()).phase, "releasing")
        self.assertIsNone(await self.repo.get_worker(state.worker_id))
        self.providers["replicate"].launch.assert_not_awaited()
        self.assertEqual((await self.advance()).phase, "queued")
        self.assertEqual((await self.advance()).selected, self.second)
        self.connected.return_value = True
        self.assertEqual((await self.advance()).phase, "ready")
        self.assertEqual(await self.store.placements(), [])
        self.providers["replicate"].release.assert_not_awaited()

    async def test_conflict_requotes_and_obeys_new_price(self):
        self.providers["vast"].launch.side_effect = Rejected
        await self.store.submit(self.state)
        self.assertEqual((await self.advance()).phase, "queued")
        self.second.usd_per_hour = 6.01
        self.assertEqual((await self.advance()).phase, "failed")
        self.providers["replicate"].launch.assert_not_awaited()

    async def test_eviction_and_unapproved_offers(self):
        await self.store.submit(self.state)
        await self.store.update(7, lambda settings: settings.remove("fast", self.vast))
        self.second.offer_id = "another-version"
        self.assertEqual((await self.advance()).phase, "failed")
        self.providers["vast"].quotes.assert_not_awaited()
        self.providers["replicate"].launch.assert_not_awaited()

    async def test_unknown_launch_is_never_repeated(self):
        self.providers["vast"].launch.side_effect = httpx.ReadTimeout("lost reply")
        await self.store.submit(self.state)
        self.assertEqual((await self.advance()).phase, "unknown")
        self.assertFalse(await self.store.placements())
        self.providers["replicate"].launch.assert_not_awaited()

    async def test_concurrent_requests_cannot_double_rent(self):
        await self.store.submit(self.state)
        await asyncio.gather(
            self.scheduler.advance(self.state.model_copy(deep=True)),
            self.scheduler.advance(self.state.model_copy(deep=True)),
        )
        self.providers["vast"].launch.assert_awaited_once()
        self.providers["replicate"].launch.assert_not_awaited()

    async def test_cancellation_does_not_replace(self):
        await self.store.submit(self.state)
        await self.advance()
        self.assertFalse(await self.store.cancel(8, self.start.request_id))
        self.assertTrue(await self.store.cancel(7, self.start.request_id))
        self.assertEqual((await self.advance()).phase, "releasing")
        self.assertEqual((await self.advance()).phase, "cancelled")
        self.providers["replicate"].launch.assert_not_awaited()

    async def test_job_assignment_before_release_prevents_destruction(self):
        await self.store.submit(self.state)
        state = await self.advance()
        await self.store.cancel(7, self.start.request_id)
        await self.advance()
        await self.repo.update_worker(state.worker_id, {"current_job_id": "training"})
        self.assertEqual((await self.advance()).phase, "ready")
        self.providers["vast"].release.assert_not_awaited()

    def pool_api(self, app, user):
        app.include_router(pools.router)
        app.dependency_overrides[pools.manage_workers] = lambda: user
        app.dependency_overrides[pools.check_access] = lambda: user
        app.dependency_overrides[pools.get_pool_store] = lambda: self.store
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def test_pricing_policy_is_scoped_to_existing_pool_and_removed_with_last_member(self):
        await self.store.update(7, lambda settings: settings.add("other", self.cog))
        user = SimpleNamespace(id=7)
        url = "/worker-pools/pricing-policy"
        body = {"pool": "fast", "pricing_policy": "lowest_base"}
        async with self.pool_api(FastAPI(), user) as api:
            self.assertEqual((await api.put(url, json=dict(body, pricing_policy="invalid"))).status_code, 422)
            self.assertEqual((await api.put(url, json=body)).json(), {"fast": "lowest_base"})
            await self.store.close()
            settings = await self.store.settings(7)
            self.assertEqual(settings.pricing_policy("other"), "lowest_total")
            self.assertEqual((await api.get("/worker-pools")).json()["pricing_policies"], {"fast": "lowest_base"})
            user.id = 8
            self.assertEqual((await api.put(url, json=body)).status_code, 404)
            self.assertEqual((await api.get("/worker-pools")).json()["pricing_policies"], {})
            await self.store.update(7, lambda settings: settings.remove("fast", self.cog))
            self.assertEqual((await self.store.settings(7)).pricing_policy("fast"), "lowest_base")
            await self.store.update(7, lambda settings: settings.remove("fast", self.vast))
            await self.store.update(7, lambda settings: settings.add("fast", self.vast))
            self.assertEqual((await self.store.settings(7)).pricing_policy("fast"), "lowest_total")

    async def test_quoted_policy_is_checked_at_submission_and_pinned_for_retries(self):
        app = FastAPI()
        app.state.remote_access = SimpleNamespace(advertised_url="https://example.test")
        app.state.pool_dispatch = asyncio.get_running_loop().create_future()
        self.first.transfer_usd_per_hour = 0.5
        self.first.usd_per_hour = 0.8
        self.providers["replicate"].launch.side_effect = Rejected
        url = "/worker-pools/pricing-policy"
        policy = {"pool": "fast", "pricing_policy": "lowest_transfer"}
        body = self.start.model_dump(mode="json")
        async with self.pool_api(app, SimpleNamespace(id=7)) as api:
            await api.put(url, json=policy)
            with patch.object(pools, "pool_providers", return_value=self.providers):
                requirements = dict(pool="fast", num_gpus=1, min_hours=6, min_vram_gb=24)
                preview = (await api.post("/worker-pools/quotes", json=requirements)).json()
            self.assertEqual([q["offer_id"] for q in preview["offers"]], ["version", "123"])
            self.assertEqual(preview["pricing_policy"], "lowest_transfer")
            deployments = "/worker-pools/deployments"
            self.assertEqual((await api.post(deployments, json=body)).status_code, 409)
            body["pricing_policy"] = preview["pricing_policy"]
            self.assertEqual((await api.post(deployments, json=body)).status_code, 202)
            await api.put(url, json=dict(policy, pricing_policy="lowest_total"))
            await self.store.close()
            self.assertEqual((await self.advance()).selected, self.second)
            self.assertEqual((await self.advance()).selected, self.first)
            self.assertEqual((await api.get(deployments)).json()[0]["pricing_policy"], "lowest_transfer")

    async def test_api_scope_remote_access_and_duplicate_start(self):
        app = FastAPI()
        user = SimpleNamespace(id=7)
        async with self.pool_api(app, user) as api:
            profiles = (await api.get("/worker-pools")).json()["profiles"]
            self.assertEqual({p["id"]: p["num_gpus"] for p in profiles}["h100-x4"], 4)
            url = "/worker-pools/deployments"
            body = self.start.model_dump(mode="json")
            self.assertEqual((await api.post(url, json=body)).status_code, 409)
            app.state.remote_access = SimpleNamespace(advertised_url="https://example.test")
            self.assertEqual((await api.post(url, json=body)).status_code, 503)
            app.state.pool_dispatch = asyncio.get_running_loop().create_future()
            self.assertEqual((await api.post(url, json=body)).status_code, 202)
            self.assertEqual((await api.post(url, json=body)).status_code, 409)
            self.assertEqual(len((await api.get(url)).json()), 1)
            user.id = 8
            self.assertFalse((await api.get(url)).json())
            self.assertEqual((await api.post(url, json=body)).status_code, 409)

    async def test_vast_release_requires_matching_account_and_instance_absence(self):
        client = VastClient("token")
        client.account_id = AsyncMock(return_value=1)
        client._request = AsyncMock(
            side_effect=[
                b'{"success":true,"instances":[{"id":1,"label":"other"}],"next_token":"next"}',
                b'{"success":true,"instances":[{"id":2,"label":"worker"}],"next_token":null}',
                b'{"success":true}',
                b'{"success":true,"instances":[],"next_token":null}',
            ]
        )
        with self.assertRaises(ValueError):
            await client.release_worker(2, "worker", 3)
        self.assertFalse(await client.release_worker(2, "worker", 1))
        self.assertTrue(await client.release_worker(2, "worker", 1))

    async def test_vast_transfer_requirement_and_missing_rates(self):
        provider = pool_providers.VastPoolProvider(7)
        provider.client = AsyncMock()
        self.start.disk_gb = 240
        self.start.download_tib = 0.5
        entry = dict(
            id=123, host_id=31, machine_id=5, gpu_name="4090", num_gpus=1, gpu_ram=23900, dph_total=0.3, duration=21600
        )
        inventory = VastOffers(offers=[entry, dict(entry, id=124, internet_down_cost_per_tb=2)])
        with patch.object(pool_providers, "search_vast_offers", return_value=inventory) as search:
            quotes = await provider.quotes(["31"], self.start)
            self.assertEqual(search.await_args.kwargs["disk_gb"], 240)
            client = provider.client.return_value
            client.deploy.return_value = 123
            client.account_id.return_value = 7
            await provider.launch(quotes[0], "worker", "token", PoolConnection("https://example.test"))
            self.assertEqual(client.deploy.await_args.kwargs["disk_gb"], 240)
            self.assertEqual([(q.offer_id, q.usd_per_hour) for q in quotes], [("124", 1.3)])
            self.assertEqual((quotes[0].base_usd_per_hour, quotes[0].transfer_usd_per_hour), (0.3, 1))
            self.assertEqual(quotes[0].total_vram_mib, 23900)

    async def test_pool_search_keeps_speed_requirements_and_excludes_unmeasured_profiles(self):
        await self.store.update(7, lambda prefs: prefs.excluded_countries.add("CN"))
        self.start.min_download_mbps = 800
        self.start.min_upload_mbps = 300
        provider = pool_providers.VastPoolProvider(7)
        provider.client = AsyncMock()
        with patch.object(pool_providers, "search_vast_offers", return_value=VastOffers(offers=[])) as search:
            await provider.quotes(["31"], self.start)
            self.assertEqual(search.await_args.kwargs["excluded_countries"], {"CN"})
            self.assertEqual(search.await_args.kwargs["min_download_mbps"], 800)
            self.assertEqual(search.await_args.kwargs["min_upload_mbps"], 300)
        self.assertEqual(await pool_providers.ReplicatePoolProvider(7).quotes(["h100:version"], self.start), [])

    async def test_replicate_only_allows_pinned_bootstrap_versions(self):
        provider = pool_providers.ReplicatePoolProvider(7)
        provider.token = AsyncMock(return_value="token")

        def version(identifier, inputs):
            return {
                "id": identifier,
                "openapi_schema": {"components": {"schemas": {"Input": {"properties": dict.fromkeys(inputs)}}}},
            }

        versions = [
            version("old", ["images"]),
            version("version", ["worker_name", "worker_token", "worker_orchestrator_url"]),
        ]
        with (
            patch.object(pool_providers.ReplicateCogClient, "model_versions", return_value=versions),
            patch.object(pool_providers, "get_job_store"),
            patch.object(pool_providers, "get_hardware_info_async", return_value={"gpu-h100": {"cost_per_second": 0.001}}),
        ):
            self.assertEqual(await provider.versions("h100"), ["version"])
            self.start.transport = "cloudflare"
            self.assertEqual(await provider.quotes(["h100:version"], self.start), [])
            versions.append(version("outbound", ["worker_name", "worker_token", "worker_relay_token", "worker_relay_url"]))
            [relay] = await provider.quotes(["h100:version", "h100:outbound"], self.start)
            self.assertEqual(relay.offer_id, "outbound")
            self.start.transport = "direct"
            quotes = await provider.quotes(["h100:version", "h100:old"], self.start)
            self.assertEqual(len(quotes), 1)
            self.assertEqual(quotes[0].usd_per_hour, 3.6)
            self.assertEqual((quotes[0].base_usd_per_hour, quotes[0].transfer_usd_per_hour), (3.6, 0))
            self.start.num_gpus = 4
            [multi] = await provider.quotes(["h100-x4:version"], self.start)
            self.assertEqual(multi.total_vram_mib, 4 * 80 * 1024)

    async def test_reject_then_select_another_approved_offer_on_same_host(self):
        alternative = self.first.model_copy(update={"offer_id": "456", "usd_per_hour": 0.32})
        self.start.offers.append(Choice(member=self.vast, offer_id="456"))
        self.providers["vast"].quotes.return_value = [self.first, alternative]
        self.providers["vast"].launch.side_effect = [Rejected(), Rental(id="789")]
        await self.store.submit(self.state)
        self.assertEqual((await self.advance()).phase, "queued")
        state = await self.advance()
        self.assertEqual((state.phase, state.selected.offer_id), ("connecting", "456"))

    async def test_cancel_or_remove_while_quoting_blocks_launch(self):
        async def evict(targets, requirements):
            await self.store.update(7, lambda settings: settings.remove("fast", self.vast))
            return [self.first]

        self.providers["vast"].quotes.side_effect = evict
        await self.store.submit(self.state)
        self.assertEqual((await self.advance()).phase, "queued")
        self.providers["vast"].launch.assert_not_awaited()
        stale = (await self.store.placements())[0][0]
        await self.store.cancel(7, self.start.request_id)
        await self.scheduler.advance(stale)
        self.providers["replicate"].launch.assert_not_awaited()
        self.assertEqual((await self.advance()).phase, "cancelled")

    async def test_restart_cannot_repeat_interrupted_rental(self):
        self.state.phase = "launching"
        self.state.selected = self.first
        self.state.attempted = [self.start.offers[0]]
        await self.store.submit(self.state)
        await self.store.close()
        self.assertEqual((await self.advance()).phase, "unknown")
        self.providers["vast"].launch.assert_not_awaited()
        self.providers["replicate"].launch.assert_not_awaited()

    async def test_worker_logs_use_the_matching_placement_prediction(self):
        from simpletuner.simpletuner_sdk.server.services import worker_logs

        self.state.selected = self.second
        self.state.attempted = [self.start.offers[1]]
        self.state.resource = Rental(id="testprediction")
        await self.store.submit(self.state)
        worker = SimpleNamespace(user_id=7, worker_id=self.state.worker_id, provider="replicate", is_job_bound=False)

        def handle(request):
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.url.path, "/v1/predictions/testprediction")
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            return httpx.Response(200, json={"id": "testprediction", "logs": "booting", "output": "artifact"})

        client = httpx.AsyncClient
        with (
            patch.object(WorkerPoolStore, "get_instance", return_value=self.store),
            patch.object(pool_providers.ReplicatePoolProvider, "token", return_value="test-key"),
            patch.object(httpx, "AsyncClient", side_effect=lambda **kw: client(transport=httpx.MockTransport(handle), **kw)),
        ):
            self.assertEqual(await worker_logs._provider_logs(worker, 7), "booting")
            worker.worker_id = worker.worker_id[:-1] + "0"
            self.assertIsNone(await worker_logs._provider_logs(worker, 7))

    async def test_replicate_prediction_must_reach_terminal_state(self):
        provider = pool_providers.ReplicatePoolProvider(7)
        provider.token = AsyncMock(return_value="api-secret")
        self.enterContext(
            patch.object(
                pool_providers.get_credential_resolver(),
                "resolve_replicate_credential",
                return_value=SimpleNamespace(token="api-secret", name=None),
            )
        )
        statuses = iter(["starting", "canceled"])

        def handler(request):
            if request.url.path == "/v1/predictions":
                payload = json.loads(request.content)
                self.assertEqual(payload["version"], "version")
                self.assertEqual(payload["input"]["worker_token"], "worker-secret")
                if payload["input"]["worker_name"] == "relay":
                    self.assertEqual(payload["input"]["worker_relay_token"], "relay-secret")
                    self.assertEqual(payload["input"]["worker_relay_url"], "https://relay.example")
                    self.assertNotIn("worker_orchestrator_url", payload["input"])
                else:
                    self.assertEqual(payload["input"]["worker_orchestrator_url"], "https://example.test")
                return httpx.Response(201, json={"id": "testprediction"})
            if request.method == "POST":
                self.assertTrue(request.url.path.endswith("/testprediction/cancel"))
                return httpx.Response(200, json={})
            return httpx.Response(
                200, json={"id": "testprediction", "input": {"worker_name": "test"}, "status": next(statuses)}
            )

        client = httpx.AsyncClient
        with patch.object(
            httpx, "AsyncClient", side_effect=lambda **kw: client(transport=httpx.MockTransport(handler), **kw)
        ):
            await provider.launch(
                self.second, "relay", "worker-secret", PoolConnection("https://relay.example", "relay-secret")
            )
            rental = await provider.launch(self.second, "test", "worker-secret", PoolConnection("https://example.test"))
            self.assertFalse(await provider.release(rental, "test"))
            self.assertTrue(await provider.release(rental, "test"))

    async def test_dispatcher_recovers_connecting_worker_and_honors_revocation(self):
        app = FastAPI()
        app.state.remote_access = SimpleNamespace(advertised_url="https://example.test")
        await self.store.submit(self.state)
        user = Mock()
        user.has_permission.return_value = True
        auth = SimpleNamespace(get_user=AsyncMock(return_value=user))
        signal = asyncio.Event()

        async def tick(_seconds):
            signal.set()
            await asyncio.Future()

        async def run_once():
            signal.clear()
            task = asyncio.create_task(pools.dispatch_pool_workers(app))
            try:
                await asyncio.wait_for(signal.wait(), 3)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        with (
            patch.object(pools, "get_pool_store", return_value=self.store),
            patch.object(pools, "get_worker_repository", return_value=self.repo),
            patch.object(pools, "UserStore", return_value=auth),
            patch.object(pools, "pool_providers", return_value=self.providers),
            patch.object(pools, "asyncio", SimpleNamespace(gather=asyncio.gather, sleep=tick)),
            patch("simpletuner.simpletuner_sdk.server.routes.workers.is_worker_connected", self.connected),
        ):
            await run_once()
            self.assertEqual((await self.store.placements(7))[0][0].phase, "connecting")
            self.connected.return_value = True
            await self.store.close()
            await run_once()
            self.assertEqual((await self.store.placements(7))[0][0].phase, "ready")
            user.has_permission.return_value = False
            await self.store.submit(Placement(user_id=7, request=self.start.model_copy(update={"request_id": uuid4()})))
            await run_once()
            self.assertEqual((await self.store.placements(7))[0][0].phase, "failed")
            self.providers["vast"].launch.assert_awaited_once()
