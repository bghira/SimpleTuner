"""Spending decisions against the same SQLite database used by submission."""

import asyncio
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from simpletuner.simpletuner_sdk.server.routes import metrics
from simpletuner.simpletuner_sdk.server.routes.cloud import metrics as cloud
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.quotas import Quota, QuotaChecker, QuotaType
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.commands import CommandContext, SubmitJobCommand
from simpletuner.simpletuner_sdk.server.services.cloud.prometheus_metrics import CloudMetricsCollector
from simpletuner.simpletuner_sdk.server.services.cloud.spending import BudgetDenied
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore


class SpendingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = AsyncJobStore(self.root)
        await self.store._ensure_initialized()
        self.addAsyncCleanup(self.store.close)
        self.budget = self.store.spending
        self.config = dict(
            cost_limit_enabled=True, cost_limit_amount=10, cost_limit_period="daily", cost_limit_action="block"
        )
        for name in ("replicate", "vast"):
            await self.store.save_provider_config(name, self.config)

    async def add(self, key, amount, provider="replicate", user=7, days=0, **metadata):
        created = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        job = UnifiedJob(
            key, JobType.CLOUD, provider, "completed", "trainer", created, cost_usd=amount, user_id=user, metadata=metadata
        )
        await self.store.add_job(job)
        return job

    async def test_status_and_submission_share_provider_totals(self):
        await self.add("first", 8)
        await self.add("second", 4, "vast")
        await self.add("old", 9, days=2)
        command = SubmitJobCommand({"name": "training"}, [])
        ctx = CommandContext(job_store=self.store, user_permissions=["job.submit"])
        self.assertIsNone(await command.validate(ctx))
        self.assertIn("Approaching", command._cost_limit_warning)
        for route in (metrics, cloud):
            with patch.object(route, "get_job_store", return_value=self.store):
                result = await route.get_cost_limit_status("replicate")
                self.assertTrue(result.is_warning)
                self.assertEqual(result.current_spend, 8)
        with patch("simpletuner.simpletuner_sdk.server.services.cloud.container.get_job_store", return_value=self.store):
            (gauge,) = await CloudMetricsCollector()._collect_provider_metrics()
        self.assertEqual({v.labels["provider"]: v.value for v in gauge.values}, {"replicate": 80, "vast": 40})
        await self.add("other-user", 2, user=9)
        self.assertIn("exceeded", await command.validate(ctx))
        self.assertEqual((await self.budget.usage(1, user_id=7)).spent, 12)

    async def test_history_clear_restart_and_reimport_do_not_reset_or_duplicate(self):
        job = await self.add("tracking", 12, prediction_id="prediction")
        await self.store.clear_job_history(job, clear_logs=False)
        await self.store.close()
        BaseSQLiteStore._instances.clear()
        reopened = AsyncJobStore(self.root)
        await reopened._ensure_initialized()
        self.addAsyncCleanup(reopened.close)
        self.assertEqual((await reopened.spending.usage(1)).spent, 12)
        job.job_id = "prediction"
        job.user_id = None
        await reopened.add_job(job)
        self.assertEqual((await reopened.spending.usage(1, user_id=7)).spent, 12)
        self.assertEqual((await reopened.spending.usage(1)).spent, 12)

    async def test_only_one_of_two_simultaneous_paid_calls_fits(self):
        reached = asyncio.Event()

        async def call():
            try:
                async with self.budget.authorize("replicate", None, 6):
                    await asyncio.wait_for(reached.wait(), 2)
                    return True
            except BudgetDenied:
                reached.set()
                return False

        self.assertCountEqual(await asyncio.gather(call(), call()), [True, False])
        self.assertEqual((await self.budget.usage(1)).reserved, 0)

    async def test_user_quota_spans_providers_and_survives_clear(self):
        job = await self.add("tracked", 5)
        await self.store.clear_job_history(job, clear_logs=False)
        quota = Quota(1, QuotaType.COST_DAILY, 6)
        with patch.object(QuotaChecker, "get_effective_quotas", return_value={quota.quota_type: quota}):
            with self.assertRaisesRegex(BudgetDenied, "cost_daily"):
                async with self.budget.authorize("vast", 7, 2):
                    self.fail()
            async with self.budget.authorize("vast", 8, 2):
                self.assertEqual((await self.budget.usage(1, user_id=8)).reserved, 2)

    async def test_accounting_error_cannot_authorize_spending(self):
        cmd = SubmitJobCommand({"name": "train"}, [])
        with patch.object(self.budget, "usage", side_effect=RuntimeError), self.assertLogs(level="ERROR"):
            self.assertIn("Unable to verify", await cmd._check_cost_limit(CommandContext(job_store=self.store)))

    async def test_active_then_completed_prediction_replaces_estimate(self):
        now = datetime.now(timezone.utc)
        job = UnifiedJob(
            "prediction",
            JobType.CLOUD,
            "replicate",
            "running",
            "test",
            now.isoformat(),
            started_at=(now - timedelta(minutes=5)).isoformat(),
            metadata={"usd_per_second": 0.01, "budget_usd": 7},
        )
        await self.store.add_job(job)
        usage = await self.budget.usage(1)
        self.assertAlmostEqual(usage.spent, 3, delta=0.1)
        self.assertAlmostEqual(usage.spent + usage.reserved, 7)
        await self.store.update_job(job.job_id, {"cost_usd": 4, "completed_at": now.isoformat(), "status": "completed"})
        usage = await self.budget.usage(1)
        self.assertEqual((usage.spent, usage.reserved), (4, 0))
