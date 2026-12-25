"""Spending decisions against the same SQLite database used by submission."""

import asyncio
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from simpletuner.simpletuner_sdk.server.routes import metrics
from simpletuner.simpletuner_sdk.server.routes.cloud import metrics as cloud
from simpletuner.simpletuner_sdk.server.routes.cloud import providers
from simpletuner.simpletuner_sdk.server.services.cloud import spending_monitor as monitor
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.quotas import Quota, QuotaChecker, QuotaType
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.commands import CommandContext, SubmitJobCommand
from simpletuner.simpletuner_sdk.server.services.cloud.metrics_service import MetricsService
from simpletuner.simpletuner_sdk.server.services.cloud.prometheus_metrics import CloudMetricsCollector
from simpletuner.simpletuner_sdk.server.services.cloud.spending import BudgetDenied
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VastClient, VastInstance


class SpendingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = datetime.now(timezone.utc)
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

    async def test_dashboard_scopes_jobs_and_spending_to_provider_and_period(self):
        await self.add("prediction", 3)
        await self.add("recent", 2, "vast")
        await self.add("older", 4, "vast", days=14)
        for route in (metrics, cloud):
            with patch.object(route, "get_job_store", return_value=self.store):
                week = await route.get_metrics(days=7, provider="vast")
                self.assertEqual((week.total_cost, week.estimated_usd, week.billed_usd), (2, 2, 0))
                self.assertEqual(week.jobs_by_status, {"completed": 1})
                month = await route.get_metrics(days=30, provider="vast")
                self.assertEqual((month.total_cost, month.job_count), (6, 2))
                self.assertEqual(sum(day["total_cost_usd"] for day in month.cost_by_day), 6)
                self.assertEqual(sum(day["total_jobs"] for day in month.cost_by_day), 2)
                replica = await route.get_metrics(days=30, provider="replicate")
                self.assertEqual((replica.total_cost, replica.job_count), (3, 1))
                combined = await route.get_metrics(days=30)
                self.assertEqual((combined.total_cost, combined.job_count), (9, 3))

    async def add_run(self, key, provider, start, end, status="completed", **metadata):
        def hours_ago(hours):
            return (self.now - timedelta(hours=hours)).isoformat() if hours is not None else None

        await self.store.add_job(
            UnifiedJob(
                key,
                JobType.LOCAL if provider in ("worker", "local") else JobType.CLOUD,
                provider,
                status,
                "trainer",
                hours_ago((start or 0) + 1),
                started_at=hours_ago(start),
                completed_at=hours_ago(end),
                metadata=metadata,
            )
        )

    async def test_runtime_counts_only_time_running_inside_the_period(self):
        clock = self.enterContext(patch("simpletuner.simpletuner_sdk.server.services.cloud.storage.metrics_store.datetime"))
        clock.now.return_value = self.now
        await self.add_run("crossed-cutoff", "replicate", 170, 167)
        await self.add_run("active", "replicate", 2, None, "running")
        await self.add_run("failed", "replicate", 3, 2.5, "failed")
        await self.add_run("cancelled", "replicate", 3, 2.75, "cancelled")
        await self.add_run("queued", "replicate", None, None, "queued")
        await self.add_run("missing-end", "replicate", 8, None, "failed")
        await self.add_run("reversed", "replicate", 2, 3)
        await self.add_run("other", "vast", 1, 0)
        await self.add_run("local", "local", 0.5, None, "starting")
        for route in (metrics, cloud):
            with patch.object(route, "get_job_store", return_value=self.store):
                week = await route.get_metrics(days=7, provider="replicate")
                self.assertEqual(week.total_runtime_hours, 3.75)
                self.assertEqual(week.lifetime_runtime_hours, 5.75)
                self.assertIsNone(week.avg_job_duration_seconds)
                month = await route.get_metrics(days=30, provider="replicate")
                self.assertEqual(month.total_runtime_hours, 5.75)
                self.assertEqual(month.avg_job_duration_seconds, 10800)
                combined = await route.get_metrics(days=30)
                self.assertEqual(combined.total_runtime_hours, 7.25)

    async def test_gpu_hours_use_the_launched_devices_and_only_the_selected_interval(self):
        await self.add_run(
            "group",
            "worker",
            170,
            167,
            worker_launch={"workers": ["a", "b"], "topology": {"nnodes": 2, "nproc_per_node": 4}, "gpu_ids": [None, None]},
        )
        await self.add_run("single", "worker", 2, None, "running", worker_launch={"workers": ["c"], "gpu_ids": [[1, 3]]})
        await self.add_run("local", "local", 2, 1)
        await self.store.update_job("local", {"allocated_gpus": "[0, 2, 4]"})
        await self.add_run("cpu", "local", 2, 1)
        await self.store.update_job("cpu", {"hardware_type": "CPU"})
        await self.add_run("imported", "replicate", 3, 2.5, model="simpletuner/advanced-trainer-l40s-x4")
        await self.add_run("check", "worker", 5, 4, group_check=True)
        await self.add_run("queued", "local", None, None, "queued")
        await self.add_run("invalid", "local", 3, None, "failed")

        async def check():
            week = await self.store._metrics.runtime_by_source(self.now, 7)
            self.assertEqual(week.hours_by_source, {"worker": 3, "local": 2, "cloud": 0.5})
            self.assertEqual(week.gpu_hours_by_source, {"worker": 12, "local": 3, "cloud": 2})
            self.assertFalse(week.gpu_hours_incomplete)
            lifetime = await self.store._metrics.runtime_by_source(self.now, 0)
            self.assertEqual(lifetime.gpu_hours_by_source, {"worker": 28, "local": 3, "cloud": 2})

        await check()
        self.assertEqual(await self.store.cleanup_old_jobs(7), 1)
        for key in ("local", "cpu", "imported"):
            self.assertTrue(await self.store.clear_job_history(await self.store.get_job(key), clear_logs=False))
        await check()
        later = await self.store._metrics.runtime_by_source(self.now + timedelta(hours=1), 0, status="running")
        self.assertEqual(later.gpu_hours_by_source, {"worker": 6})

    async def test_provider_runtime_survives_clear_restart_and_prediction_reimport(self):
        await self.add_run("upload", "replicate", 4, 2.5, prediction_id="prediction", hardware_profile="h100-x8")
        job = await self.store.get_job("upload")
        await self.store.update_job(job.job_id, {"user_id": 7})
        self.assertTrue(await self.store.clear_job_history(job, clear_logs=False))
        self.assertIsNone(await self.store.get_job("upload"))
        await self.store.close()
        BaseSQLiteStore._instances.clear()
        reopened = AsyncJobStore(self.root)
        await reopened._ensure_initialized()
        self.addAsyncCleanup(reopened.close)

        async def check_runtime(expected_count):
            result = await cloud.dashboard_metrics(reopened, 7, "replicate")
            self.assertEqual(result.job_count, expected_count)
            self.assertEqual((result.total_runtime_hours, result.lifetime_runtime_hours), (1.5, 1.5))
            self.assertEqual(await reopened.get_job_runtime(0, None, None, 7, None), {"cloud": 1.5})
            self.assertEqual(await reopened.get_job_runtime(0, None, None, 8, None), {})
            runtime = await reopened.get_job_runtime_summary(0, None, None, 7, None)
            self.assertEqual(runtime.gpu_hours_by_source, {"cloud": 12})

        await check_runtime(0)
        job.job_id = "prediction"
        job.metadata = {"imported": True}
        await reopened.add_job(job)
        await check_runtime(1)
        await reopened.delete_job(job.job_id)
        await check_runtime(0)

    async def test_upgrade_preserves_old_wall_time_and_tracks_new_clears(self):
        await self.add_run("recent", "local", 2, 1)
        await self.store.update_job("recent", {"num_processes": 4})
        await self.store.close()
        BaseSQLiteStore._instances.clear()
        conn = sqlite3.connect(self.store.get_database_path())
        self.addCleanup(conn.close)
        with conn:
            conn.executescript(
                """
                DROP TRIGGER preserve_job_runtime;
                ALTER TABLE job_runtime_history DROP COLUMN gpu_count;
                CREATE TRIGGER preserve_job_runtime BEFORE DELETE ON jobs BEGIN SELECT 1; END;
                INSERT INTO job_runtime_history(provider, resource, job_type, status, start, finish)
                VALUES ('local', 'old', 'local', 'completed', julianday('now', '-10 days'), julianday('now', '-9 days'));
                """
            )
        reopened = AsyncJobStore(self.root)
        await reopened._ensure_initialized()
        self.addAsyncCleanup(reopened.close)
        self.assertTrue(await reopened.delete_job("recent"))
        all_time = await reopened.get_job_runtime_summary(0, None, None, None, None)
        self.assertEqual(all_time.hours_by_source, {"local": 25})
        self.assertEqual(all_time.gpu_hours_by_source, {"local": 4})
        self.assertTrue(all_time.gpu_hours_incomplete)
        week = await reopened.get_job_runtime_summary(7, None, None, None, None)
        self.assertEqual(week.hours_by_source, {"local": 1})
        self.assertEqual(week.gpu_hours_by_source, {"local": 4})
        self.assertFalse(week.gpu_hours_incomplete)

    async def test_auto_cleanup_keeps_lifetime_without_extending_the_selected_period(self):
        await self.add_run("old", "local", 4000, 3995, "failed")
        await self.add_run("recent", "local", 5, 4)
        self.assertEqual(await self.store.cleanup_old_jobs(90), 1)
        self.assertEqual(await self.store.get_job_runtime(0, JobType.LOCAL, "failed", None, "local"), {"local": 5})
        result = await cloud.dashboard_metrics(self.store, 7, "local")
        self.assertEqual((result.job_count, result.total_runtime_hours, result.lifetime_runtime_hours), (1, 1, 6))
        self.assertEqual((await cloud.dashboard_metrics(self.store, 7, "worker")).lifetime_runtime_hours, 0)

    async def test_direct_deletion_freezes_active_runtime_only_on_commit(self):
        await self.add_run("running", "local", 2, None, "running")
        await self.store.update_job("running", {"num_processes": 3})
        await self.add_run("pending", "local", None, None, "pending")
        await self.add_run("invalid", "local", 1, None, "failed")
        conn = sqlite3.connect(self.store.get_database_path())
        self.addCleanup(conn.close)
        conn.execute("DELETE FROM jobs")
        conn.rollback()
        self.assertEqual(conn.execute("SELECT count(*) FROM job_runtime_history").fetchone()[0], 0)
        self.assertIsNotNone(await self.store.get_job("running"))
        with conn:
            conn.execute("DELETE FROM jobs")
        self.assertEqual(conn.execute("SELECT count(*) FROM job_runtime_history").fetchone()[0], 1)
        summary = await self.store.get_metrics_summary(provider="local")
        self.assertAlmostEqual(summary["lifetime_runtime_hours"], 2, delta=0.01)
        with patch("simpletuner.simpletuner_sdk.server.services.cloud.storage.metrics_store.datetime") as clock:
            clock.now.return_value = self.now + timedelta(days=10)
            later = await self.store.get_metrics_summary(days=7, provider="local")
        self.assertEqual(later["total_runtime_hours"], 0)
        self.assertEqual(later["lifetime_runtime_hours"], summary["lifetime_runtime_hours"])
        frozen = await self.store._metrics.runtime_by_source(self.now + timedelta(days=10), 0)
        self.assertAlmostEqual(frozen.gpu_hours_by_source["local"], 3 * summary["lifetime_runtime_hours"])

    async def test_runtime_keeps_assigned_providers_without_a_rental_record(self):
        await self.add_run("group", "worker", 4, 2, worker_providers=["vast", "vast", "replicate"])
        await self.add_run("on-demand", "worker", 2, 1, on_demand_instance="instance-1")

        async def check_providers():
            for provider, expected in (("vast", 3), ("replicate", 2), ("worker", 3), (None, 3)):
                result = await cloud.dashboard_metrics(self.store, 7, provider)
                self.assertEqual((result.total_runtime_hours, result.lifetime_runtime_hours), (expected, expected))

        await check_providers()
        await self.store.delete_job("group")
        await self.store.delete_job("on-demand")
        await check_providers()

    async def test_runtime_counts_worker_jobs_once_and_excludes_idle_rentals(self):
        await self.budget.track("vast", "instance-1", 7, 2, worker="a")
        await self.budget.track("vast", "instance-2", 7, 2, worker="b")
        await self.budget.track("replicate", "host", 7, 2, worker="c")
        await self.add_run("hosting-prediction", "replicate", 6, 0, prediction_id="host")
        await self.add_run("check", "worker", 5, 4, worker_id="a", group_check=True)
        self.assertEqual((await self.store.get_metrics_summary())["total_runtime_hours"], 0)
        await self.add_run("single", "worker", 4, 3, worker_id="a")
        await self.add_run("distributed", "worker", 3, 1, worker_id="lead", worker_ids=["lead", "a", "b"])
        await self.add_run("replica", "worker", 5, 1, worker_id="c")
        vast = await cloud.dashboard_metrics(self.store, 30, "vast")
        self.assertEqual((vast.job_count, vast.total_runtime_hours), (2, 3))
        self.assertEqual(vast.avg_job_duration_seconds, 5400)
        self.assertEqual(sum(day["total_jobs"] for day in vast.cost_by_day), 2)
        replicate = await cloud.dashboard_metrics(self.store, 30, "replicate")
        self.assertEqual((replicate.job_count, replicate.total_runtime_hours), (1, 4))
        dashboard = await MetricsService(self.store).get_dashboard_metrics(include_billing=False)
        self.assertEqual(dashboard.total_runtime_hours, 7)
        with patch("simpletuner.simpletuner_sdk.server.services.cloud.container.get_job_store", return_value=self.store):
            gauges = await CloudMetricsCollector()._collect_jobs_metrics()
        runtime = next(metric for metric in gauges if metric.name == "simpletuner_job_runtime_hours")
        self.assertEqual(runtime.values[0].value, 7)
        runtime = await self.store.get_job_runtime_summary(0, None, None, None, None)
        self.assertEqual(runtime.gpu_hours_by_source, {"worker": 11})
        for key in ("hosting-prediction", "check", "single", "distributed", "replica"):
            self.assertTrue(await self.store.delete_job(key))
        conn = sqlite3.connect(self.store.get_database_path())
        self.addCleanup(conn.close)
        with conn:
            conn.execute("DELETE FROM spending WHERE worker IS NOT NULL")
        self.assertEqual(await self.store.get_job_runtime(0, JobType.LOCAL, None, None, "worker"), {"worker": 7})
        for provider, expected in (("vast", 3), ("replicate", 4), (None, 7)):
            result = await cloud.dashboard_metrics(self.store, 30, provider)
            self.assertEqual(
                (result.job_count, result.total_runtime_hours, result.lifetime_runtime_hours), (0, expected, expected)
            )

    async def test_dashboard_counts_rental_bills_and_keeps_holds_out_of_spend(self):
        now = datetime.now(timezone.utc).timestamp()
        with patch("simpletuner.simpletuner_sdk.server.services.cloud.spending.time.time", return_value=now - 7200):
            await self.budget.track("vast", "instance-42", 7, 2, account=9, worker="w")
        await self.budget.reconcile_charges(9, {"instance-42": [(now - 7200, now - 3600, 3)]})
        async with self.budget.authorize("vast", 7, 1):
            with patch.object(metrics, "get_job_store", return_value=self.store):
                result = await metrics.get_metrics(days=30, provider="vast")
        self.assertEqual(result.billed_usd, 3)
        self.assertAlmostEqual(result.estimated_usd, 2, places=2)
        self.assertAlmostEqual(result.total_cost, 5, places=2)
        self.assertEqual(result.reserved_usd, 1)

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
        with (
            patch.object(self.budget, "usage", side_effect=RuntimeError),
            self.assertLogs(SubmitJobCommand.__module__, level="ERROR"),
        ):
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

    async def test_charges_replace_only_matching_hours(self):
        with patch("simpletuner.simpletuner_sdk.server.services.cloud.spending.time.time") as clock:
            clock.return_value = 100000
            await self.budget.track("vast", "instance-42", 7, 2, account=9, worker="w", committed=2 / 60)
            clock.return_value += 30
            usage = await self.budget.usage(1)
            self.assertAlmostEqual(usage.spent + usage.reserved, 2 / 60)
            clock.return_value = 103600
            await self.budget.observe("vast", "instance-42", 0.1)
            clock.return_value += 3600
            await self.budget.observe("vast", "instance-42", None)
            clock.return_value += 3600
            charges = {"instance-42": [(100000, 103600, 3)], "instance-70": [(100000, 103600, 10)]}
            await self.budget.reconcile_charges(10, charges)
            self.assertAlmostEqual((await self.budget.usage(1)).spent, 2.1)
            for _ in range(2):
                await self.budget.reconcile_charges(9, charges)
            usage = await self.budget.usage(1, user_id=7)
            self.assertAlmostEqual(usage.estimated, 0.1)
            self.assertEqual(usage.billed, 3)
            self.assertEqual(usage.reserved, 0)
            self.assertEqual((await self.budget.usage(1, user_id=8)).spent, 0)

    async def test_charges_pagination_and_contract_total(self):
        client = VastClient("test")

        def page(start, token):
            return json.dumps(
                dict(
                    success=True,
                    results=[dict(source="instance-42", amount="3", start=start, end=start + 3600, items=[{"amount": 2}])],
                    next_token=token,
                )
            )

        with patch.object(client, "_request", side_effect=[page(100000, "next"), page(103600, None)]) as request:
            charges = await client.charges(108000)
            self.assertEqual(request.await_args.kwargs["params"]["after_token"], "next")
            self.assertEqual(charges, {"instance-42": [(100000, 103600, 3), (103600, 107200, 3)]})

    async def test_only_admin_can_change_limit_and_disable_clears_opt_in(self):
        with patch.object(providers, "get_job_store", return_value=self.store):
            user = SimpleNamespace(has_permission=lambda p: False)
            update = providers.ProviderConfigUpdate(cost_limit_stop_running=True)
            with self.assertRaises(HTTPException) as denied:
                await providers.update_provider_config("vast", update, user)
            self.assertEqual(denied.exception.status_code, 403)
            user.has_permission = lambda p: p == "admin.config"
            enabled = await providers.update_provider_config("vast", update, user)
            self.assertTrue(enabled.config["cost_limit_stop_running"])
            disabled = await providers.update_provider_config(
                "vast", providers.ProviderConfigUpdate(cost_limit_action="warn"), user
            )
            self.assertFalse(disabled.config.get("cost_limit_stop_running"))

    async def test_only_stop_verified_running_resources_after_opt_in(self):
        for name in ("vast", "replicate"):
            await self.add(name, 12, name)
        await self.budget.track("vast", "instance-42", 7, 2, account=9, worker="w")
        await self.budget.track("replicate", "prediction", 7, 2, worker="p")
        vast = AsyncMock()
        vast.account_id.return_value = 9
        vast.list_instances.return_value = [
            VastInstance(id=i, label="w", cur_state="running", intended_status="running", dph_total=2) for i in (42, 43)
        ]
        cog = AsyncMock()
        cog.get_job_status.return_value = SimpleNamespace(
            job_id="prediction", status=monitor.CloudJobStatus.RUNNING, metadata={"worker_name": "p"}, started_at=None
        )
        with (
            patch.object(monitor.VastPoolProvider, "client", return_value=vast),
            patch.object(monitor, "ReplicateCogClient", return_value=cog),
        ):
            await monitor.reconcile_spending(self.store, bills=False)
            vast.set_instance_state.assert_not_awaited()
            cog.cancel_job.assert_not_awaited()
            for name in ("vast", "replicate"):
                await self.store.save_provider_config(name, dict(self.config, cost_limit_stop_running=True))
            vast.account_id.return_value = 10
            cog.get_job_status.return_value.metadata = {"worker_name": "other"}
            await monitor.reconcile_spending(self.store, bills=False)
            vast.set_instance_state.assert_not_awaited()
            cog.cancel_job.assert_not_awaited()
            vast.account_id.return_value = 9
            cog.get_job_status.return_value.metadata = {"worker_name": "p"}
            await monitor.reconcile_spending(self.store, bills=False)
            vast.worker_instance.assert_awaited_once_with(42, "w")
            vast.set_instance_state.assert_awaited_once_with(42, "stopped")
            cog.cancel_job.assert_awaited_once_with("prediction")

    async def test_quota_preview_includes_reservations_and_allows_exact_fit(self):
        from simpletuner.simpletuner_sdk.server.routes import quotas

        quota = Quota(1, QuotaType.COST_DAILY, 6)
        with (
            patch.object(quotas, "get_job_store", return_value=self.store),
            patch.object(QuotaChecker, "get_effective_quotas", return_value={quota.quota_type: quota}),
        ):
            await self.add("previous", 2, "vast")
            async with self.budget.authorize("replicate", 7, 1):
                result = await quotas.estimate_cost_impact(3, SimpleNamespace(id=7))
                self.assertFalse(result["would_exceed"])
                self.assertEqual(result["impacts"][0]["after"], 6)
                result = await quotas.estimate_cost_impact(3.01, SimpleNamespace(id=7))
                self.assertTrue(result["would_exceed"])

    async def test_invalid_spending_settings_cannot_silently_succeed(self):
        with self.assertRaisesRegex(ValueError, "Unknown spending"):
            providers.ProviderConfigUpdate(cost_limit_cost_limit_enabled=True)
        with patch.object(providers, "get_job_store", return_value=self.store):
            admin = SimpleNamespace(has_permission=lambda _: True)
            for values in [
                {"cost_limit_enabled": True, "cost_limit_amount": 0},
                {"cost_limit_action": "warn", "cost_limit_stop_running": True},
                {"hardware_info": {"gpu-h100": {"cost_per_second": float("nan")}}},
            ]:
                with self.assertRaises(HTTPException) as denied:
                    await providers.update_provider_config("vast", providers.ProviderConfigUpdate(**values), admin)
                self.assertEqual(denied.exception.status_code, 400)
            self.assertEqual(await self.store.get_provider_config("vast"), self.config)
