"""Retained daily totals and delivery through persisted notification routes."""

import asyncio
import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import httpx

from simpletuner.simpletuner_sdk.server.services.cloud import spending_monitor
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.notification.models import ChannelConfig, NotificationPreference
from simpletuner.simpletuner_sdk.server.services.cloud.notification.notification_service import NotificationService
from simpletuner.simpletuner_sdk.server.services.cloud.notification.notification_store import NotificationStore
from simpletuner.simpletuner_sdk.server.services.cloud.notification.protocols import ChannelType, NotificationEventType
from tests.test_enterprise_quotas import EnterpriseCase


class SpendingAlertTests(EnterpriseCase):
    async def add(self, job_id, amount):
        job = UnifiedJob(
            job_id,
            JobType.CLOUD,
            "replicate",
            "completed",
            "trainer",
            datetime.now(timezone.utc).isoformat(),
            user_id=self.user.id,
            cost_usd=amount,
        )
        await self.jobs.add_job(job)
        return job

    async def test_retained_costs_and_vast_interval_crossing_midnight(self):
        job = await self.add("completed", 13)
        await self.jobs.clear_job_history(job, clear_logs=False)
        budget = self.jobs.spending
        now = int(time.time())
        midnight = now - now % 86400 - 86400
        await budget.track("vast", "instance-1", self.user.id, 0, account=4)
        await budget.reconcile_charges(4, {"instance-1": [(midnight - 3600, midnight + 3600, 5)]})
        for provider, expected in ((None, [2.5, 2.5, 13]), ("vast", [2.5, 2.5]), ("replicate", [13])):
            with self.subTest(provider=provider):
                rows = await self.jobs.get_job_history_for_chart(30, provider=provider)
                summary = await self.jobs.get_metrics_summary(30, provider=provider)
                self.assertEqual([r["total_cost_usd"] for r in rows], expected)
                self.assertFalse(any(r["total_jobs"] for r in rows))
                self.assertEqual(sum(expected), summary["total_cost_usd"])

    async def test_warning_escalation_and_recovery(self):
        self.enterContext(patch.object(NotificationStore, "_instance", None))
        store = NotificationStore(self.jobs._db_path.parent / "notifications.db")
        service = NotificationService(store)
        self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.services.cloud.notification.get_notifier", return_value=service)
        )
        url = "https://example.test/alerts"
        channel = await store.create_channel(ChannelConfig(name="alerts", channel_type=ChannelType.WEBHOOK, webhook_url=url))
        for event in NotificationEventType.quota_events():
            await store.set_preference(NotificationPreference(event_type=event, channel_id=channel, recipients=[url]))
        await store.set_preference(
            NotificationPreference(
                user_id=999,
                event_type=NotificationEventType.QUOTA_WARNING,
                channel_id=channel,
                recipients=["https://other.test/"],
            )
        )
        config = dict(cost_limit_enabled=True, cost_limit_action="notify", cost_limit_amount=10)
        await self.jobs.save_provider_config("replicate", config)
        saved = await self.http.post(
            "quotas", json=dict(quota_type="cost_daily", user_id=self.user.id, action="notify", limit_value=10)
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        await self.add("first", 8)

        async def poll():
            await spending_monitor.send_spending_alerts(self.jobs)

        with patch("simpletuner.simpletuner_sdk.server.services.cloud.http_client.get_async_client") as factory:
            client = AsyncMock()
            factory.return_value.__aenter__.return_value = client
            client.post.return_value = httpx.Response(200)
            await asyncio.gather(poll(), poll())
            self.assertEqual(client.post.await_count, 2)
            await self.add("second", 2)
            await poll()
            await poll()
            self.assertEqual(client.post.await_count, 4)
            async with self.jobs.spending.authorize("replicate", self.user.id, 1):
                pass
            await self.jobs.save_provider_config("replicate", dict(config, cost_limit_amount=20))
            await poll()
            await self.jobs.save_provider_config("replicate", config)
            await poll()
            calls = client.post.await_args_list
            self.assertTrue(all(call.args[0] == url for call in calls))
            self.assertCountEqual(
                [call.kwargs["headers"]["X-SimpleTuner-Event"] for call in calls],
                ["cost.warning", "quota.warning", "cost.exceeded", "quota.exceeded", "cost.exceeded"],
            )
            self.assertEqual(len(await store.get_delivery_history()), 5)
