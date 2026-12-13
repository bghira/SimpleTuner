import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import HTTPException

from simpletuner.simpletuner_sdk.server.models.worker import WorkerStatus
from simpletuner.simpletuner_sdk.server.routes.workers import current_worker_costs
from simpletuner.simpletuner_sdk.server.services.cloud import pool_providers as providers
from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VastInstance
from simpletuner.simpletuner_sdk.server.services.cloud.worker_costs import worker_costs


def worker(name, provider=None, **labels):
    return SimpleNamespace(
        worker_id=name,
        user_id=7,
        provider=provider,
        labels=labels,
        vast_rental=None,
        status=WorkerStatus.OFFLINE,
        power_session=None,
        current_job_id=None,
    )


class WorkerCostTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_admin_can_query(self):
        with self.assertRaises(HTTPException) as error:
            await current_worker_costs(SimpleNamespace(has_permission=lambda _: False))
        self.assertEqual(error.exception.status_code, 403)

    def test_new_and_recycled_containers_require_confirmed_stop_and_no_pending_start(self):
        stopped = dict(id=42, cur_state="stopped", intended_status="stopped")
        for state in ("created", "loading"):
            self.assertTrue(VastInstance(**stopped, actual_status=state, next_state="stopped").stopped)
            self.assertFalse(VastInstance(**stopped, actual_status=state).stopped)
            for key in ("cur_state", "intended_status"):
                self.assertFalse(
                    VastInstance(**{**stopped, key: "running"}, actual_status=state, next_state="stopped").stopped
                )
        for state in ("exited", "stopped", "loading", "created"):
            self.assertFalse(VastInstance(**stopped, actual_status=state, next_state="running").stopped)
        for state in ("running", "scheduling", None):
            self.assertFalse(VastInstance(**stopped, actual_status=state, next_state="stopped").stopped)

    def test_container_state_and_hourly_rates_during_start_and_stop(self):
        for actual in ("loading", "scheduling", "running"):
            instance = VastInstance(
                id=42, cur_state="running", actual_status=actual, intended_status="running", dph_total=0.28, dph_base=0.27
            )
            self.assertEqual(instance.cost.state, actual)
            self.assertEqual((instance.cost.current, instance.cost.compute), (0.28, 0.27))
            instance.intended_status = "stopped"
            self.assertEqual(instance.cost.state, "stopping")
        recycled = VastInstance(
            id=42,
            cur_state="stopped",
            intended_status="stopped",
            next_state="stopped",
            actual_status="loading",
            storage_total_cost=0.01,
        )
        self.assertEqual((recycled.cost.state, recycled.cost.current), ("stopped", 0.01))

    async def test_stopped_inventory_does_not_allow_deletion_during_start_or_stop(self):
        client = AsyncMock()
        client.list_instances.return_value = [
            VastInstance(
                id=1,
                label="a",
                cur_state="stopped",
                intended_status="stopped",
                next_state="stopped",
                actual_status="created",
            )
        ]
        node = worker("a", "vast", vast_instance="1")
        with patch.object(providers.VastPoolProvider, "client", return_value=client):
            self.assertTrue((await worker_costs([node], 7))["a"].can_delete)
            for field, value in (
                ("status", WorkerStatus.STARTING),
                ("power_session", {"stopping": True}),
                ("current_job_id", "job"),
            ):
                with patch.object(node, field, value):
                    self.assertFalse((await worker_costs([node], 7))["a"].can_delete)

    async def test_batch_inventory_scoped_by_owner_and_resource(self):
        client = AsyncMock()
        client.list_instances.return_value = [
            VastInstance(
                id=1,
                label="a",
                cur_state="stopped",
                actual_status="exited",
                intended_status="stopped",
                dph_total=0.28,
                dph_base=0.27,
                storage_total_cost=0.01,
                disk_space=60,
                internet_down_cost_per_tb=0,
            ),
            VastInstance(id=2, label="b", cur_state="running", dph_total=0.34, dph_base=0.3, storage_total_cost=0.04),
            VastInstance(id=3, label="different", cur_state="running", dph_total=0.24),
        ]
        workers = [
            worker("a", "vast", vast_instance="1"),
            worker("b", "vast", worker_pool="fast", pool_resource="2"),
            worker("manual", "vast", vast_host="14"),
            worker("local"),
            worker("wrong", "vast", vast_instance="3"),
            worker("gone", "vast", vast_instance="4"),
            worker("foreign", "vast", vast_instance="5"),
        ]
        workers[-1].user_id = 8
        with patch.object(providers.VastPoolProvider, "client", return_value=client):
            costs = await worker_costs(workers, 7)
        client.list_instances.assert_awaited_once()
        self.assertEqual(set(costs), {"a", "b", "gone"})
        self.assertEqual(costs["gone"].state, "not found")
        self.assertIsNone(costs["gone"].current)
        self.assertEqual((costs["a"].current, costs["a"].compute, costs["a"].running), (0.01, 0, 0.28))
        self.assertEqual(costs["a"].download_per_tib, 0)
        self.assertTrue(costs["a"].can_delete)
        self.assertFalse(costs["b"].can_delete)
        self.assertEqual((costs["b"].current, costs["b"].compute), (0.34, 0.3))

    async def test_replicate_prediction_state_and_profile_estimate_isolated_from_vast_failure(self):
        store = AsyncMock()
        store.worker_rental.return_value = SimpleNamespace(id="prediction")
        with (
            patch.object(providers.VastPoolProvider, "client", side_effect=httpx.ReadTimeout("private")),
            patch.object(providers.WorkerPoolStore, "get_instance", return_value=store),
            patch.object(providers, "get_job_store"),
            patch.object(providers, "get_hardware_info_async", return_value={"gpu-h100": {"cost_per_second": 0.001}}),
            patch.object(providers.ReplicatePoolProvider, "token", return_value="test"),
            patch.object(providers.ReplicatePoolProvider, "_prediction") as prediction,
        ):
            workers = [
                worker("v", "vast", vast_instance="3"),
                worker("r", "replicate", replicate_profile="h100-x4", pool_resource="prediction"),
            ]
            for state, expected in [("starting", None), ("processing", 14.4), ("failed", 0)]:
                prediction.return_value = {"status": state}
                costs = await worker_costs(workers, 7)
                self.assertEqual(costs["r"].current, expected)
                self.assertTrue(costs["r"].estimated)
                self.assertEqual(costs["r"].hardware, "4x H100")
                self.assertNotIn("v", costs)
