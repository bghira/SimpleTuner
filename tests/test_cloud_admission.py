"""Exercise the actual HTTP submission, approval and idempotency boundaries."""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import httpx

from simpletuner.simpletuner_sdk.server.routes import approvals
from simpletuner.simpletuner_sdk.server.routes.cloud import jobs, providers
from simpletuner.simpletuner_sdk.server.services.cloud import job_submission
from simpletuner.simpletuner_sdk.server.services.cloud.approval.approval_store import ApprovalStore
from simpletuner.simpletuner_sdk.server.services.cloud.approval.rules_engine import ApprovalRulesEngine
from simpletuner.simpletuner_sdk.server.services.cloud.auth import credential_encryption
from simpletuner.simpletuner_sdk.server.services.cloud.base import CloudJobInfo, CloudJobStatus
from simpletuner.simpletuner_sdk.server.services.cloud.credential_resolver import ReplicateCredential
from simpletuner.simpletuner_sdk.server.services.cloud.storage.idempotency_store import IdempotencyStore
from tests.test_enterprise_quotas import EnterpriseCase


class AdmissionTests(EnterpriseCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.enterContext(patch.object(ApprovalStore, "_instance", None))
        self.enterContext(patch.dict(os.environ, SIMPLETUNER_CREDENTIAL_KEY="test-key"))
        self.enterContext(patch.object(credential_encryption, "_fernet", None))
        self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.services.cloud.container.get_job_store", return_value=self.jobs)
        )
        self.enterContext(patch.object(jobs, "get_job_store", return_value=self.jobs))
        self.enterContext(patch.object(ApprovalRulesEngine, "_notify_approval_required"))
        self.enterContext(patch.object(ApprovalRulesEngine, "_notify_approval_decision"))
        self.reviews = ApprovalStore(self.jobs._db_path.parent / "approval.db")
        self.include(jobs, "/api/cloud")
        self.include(approvals)
        admin = await self.users.create_user("admin@example.test", "admin", password="test-password", is_admin=True)
        self.admin = await self.users.get_user(admin.id)
        for route in approvals.router.routes:
            for dep in route.dependant.dependencies:
                if dep.name == "user":
                    self.app.dependency_overrides[dep.call] = lambda: self.admin
        self.client = AsyncMock()
        self.client.run_job.return_value = CloudJobInfo(
            "prediction",
            "replicate",
            CloudJobStatus.QUEUED,
            datetime.now(timezone.utc).isoformat(),
            metadata={"prediction_id": "prediction"},
        )
        self.enterContext(patch.object(job_submission.ProviderFactory, "get_provider", return_value=self.client))
        resolver = AsyncMock()
        resolver.resolve_replicate_credential.return_value = ReplicateCredential("fixture")
        self.enterContext(patch.object(job_submission, "get_credential_resolver", return_value=resolver))
        self.payload = dict(config={"model_family": "flux"}, hardware_profile="h100-x8", idempotency_key="retry-key")

    async def submit(self, **changes):
        result = await self.http.post("cloud/jobs/submit", json=dict(self.payload, **changes))
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()

    async def request(self):
        rule = await self.http.post("approvals/rules", json=dict(name="Review", condition="cost_exceeds", threshold="0.01"))
        self.assertEqual(rule.status_code, 200, rule.text)
        replies = await asyncio.gather(self.submit(), self.submit())
        self.assertIn("pending_approval", [r["status"] for r in replies], replies)
        self.client.run_job.assert_not_awaited()
        self.assertEqual((await self.jobs.spending.usage(1)).reserved, 0)
        (request,) = await self.reviews.list_requests()
        self.assertEqual(request.user_id, self.user.id)
        self.assertAlmostEqual(request.estimated_cost, 0.732)
        self.assertNotIn("model_family", self.reviews.pending_submission(request.id))
        return request.id

    async def decide(self, key, action="approve"):
        return await self.http.post(f"approvals/requests/{key}/{action}", json={"reason": "test"})

    async def test_webui_checks_the_submitted_training_config_before_dispatch(self):
        config = dict(model_family="flux", output_dir="output", tracker_project_name="demo", num_train_epochs=1)
        invalid = await self.submit(validate_config=True, config=dict(config, max_train_steps=5))
        self.assertFalse(invalid["success"])
        self.assertIn("num_train_epochs and max_train_steps cannot both be set", invalid["error"])
        self.client.run_job.assert_not_awaited()

        accepted = await self.submit(validate_config=True, config=dict(config, model_family="unknown-fixture"))
        self.assertTrue(accepted["success"], accepted)
        self.assertIn("Unknown model family: unknown-fixture", accepted["config_warnings"])
        self.client.run_job.assert_awaited_once()

    async def test_webui_checks_the_selected_saved_configuration(self):
        from simpletuner.simpletuner_sdk.server.services.webui_state import WebUIDefaults, WebUIStateStore

        root = self.jobs._db_path.parent
        (root / "selected.json").write_text(json.dumps({"--num_train_epochs": 0, "--max_train_steps": 0}))
        with patch.object(WebUIStateStore, "load_defaults", return_value=WebUIDefaults(configs_dir=str(root))):
            result = await self.submit(validate_config=True, config_name_to_load="selected", dataloader_config=[{}])
        self.assertFalse(result["success"])
        self.assertIn("You cannot set both to 0", result["error"])
        self.client.run_job.assert_not_awaited()

    async def test_approval_dispatches_once_under_original_identity(self):
        key = await self.request()
        self.assertTrue((await self.submit())["idempotent_hit"])
        results = await asyncio.gather(self.decide(key), self.decide(key))
        self.assertCountEqual([r.status_code for r in results], [200, 400], [r.text for r in results])
        self.client.run_job.assert_awaited_once()
        self.assertEqual((await self.jobs.get_job("prediction")).user_id, self.user.id)
        self.assertTrue(any(event["job_id"] == "prediction" for event in await self.jobs.get_audit_log()))
        self.assertEqual((await self.submit())["job_id"], "prediction")
        self.assertIsNone(self.reviews.pending_submission(key))

    async def test_rule_edit_preserves_restrictions_and_rejects_invalid_cost(self):
        payload = dict(
            name="Cost",
            condition="cost_exceeds",
            threshold="10",
            applies_to_provider="replicate",
            required_approver_level="lead",
            exempt_levels=["admin"],
        )
        rule = (await self.http.post("approvals/rules", json=payload)).json()
        url = f"approvals/rules/{rule['id']}"
        self.assertEqual((await self.http.patch(url, json=dict(payload, threshold="nan"))).status_code, 422)
        self.assertEqual((await self.http.patch(url, json=dict(payload, threshold="15"))).status_code, 200)
        updated = (await self.http.get(url)).json()
        self.assertEqual(updated["threshold"], "15")
        self.assertEqual(updated["exempt_levels"], ["admin"])
        self.assertEqual((await self.http.delete(url)).status_code, 200)

    async def test_quota_approval(self):
        await self.users.set_quota("cost_daily", 0.1, "require_approval", user_id=self.user.id)
        self.assertEqual((await self.submit())["status"], "pending_approval")
        (review,) = await self.reviews.list_requests()
        self.assertEqual(review.rule_id, 0)
        result = await self.decide(review.id)
        self.assertEqual(result.status_code, 200, result.text)
        self.client.run_job.assert_awaited_once()

    async def test_metered_webhook_uses_the_same_guard_and_ledger(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.webhook_test_service import WebhookTestService

        calls = []

        def respond(request):
            calls.append(request.method)
            if request.method == "POST":
                return httpx.Response(201, json={"id": "probe"})
            return httpx.Response(
                200,
                json={
                    "latest_version": {"id": "version"},
                    "status": "succeeded",
                    "output": {"success": True},
                    "metrics": {"predict_time": 2},
                },
            )

        @asynccontextmanager
        async def client(**kwargs):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
                yield http

        config = dict(
            webhook_url="https://example.test/webhook",
            hardware_info={"cpu": {"cost_per_second": 0.01}},
            cost_limit_enabled=True,
            cost_limit_action="block",
            cost_limit_amount=0.1,
        )
        await self.jobs.save_provider_config("replicate", config)
        with (
            patch.object(providers, "get_job_store", return_value=self.jobs),
            patch("simpletuner.simpletuner_sdk.server.services.cloud.http_client.get_async_client", client),
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.credential_resolver.get_credential_resolver",
                return_value=AsyncMock(),
            ),
        ):
            result = await providers.test_webhook_external("replicate", self.user)
            self.assertFalse(result.success)
            self.assertIn("budget", result.error)
            self.assertEqual(calls, [])
            await self.jobs.save_provider_config("replicate", dict(config, cost_limit_amount=1))
            result = await WebhookTestService().test_webhook(
                config["webhook_url"], force_method="replicate_cog", user=self.user
            )
            self.assertTrue(result.success, result.error)
            self.assertEqual(calls.count("POST"), 1)
            usage = await self.jobs.spending.usage(1, user_id=self.user.id)
            self.assertAlmostEqual(usage.spent, 0.02)
            self.assertEqual(usage.reserved, 0)

    async def test_preview_and_launch_quote_use_same_profile(self):
        from simpletuner.simpletuner_sdk.server.routes.cloud import job_utils

        with patch.object(job_utils, "get_job_store", return_value=self.jobs):
            preview = await job_utils.get_cost_estimate([], "h100-x8")
            self.assertAlmostEqual(preview.estimated_cost_usd, 0.732)
            self.assertIsNone(preview.avg_duration_seconds)
            await self.submit()
            self.assertEqual(preview.estimated_cost_usd, (await self.jobs.spending.usage(1)).reserved)

    async def test_unknown_provider_result_is_never_replayed(self):
        self.client.run_job.side_effect = TimeoutError("uncertain")
        self.assertFalse((await self.submit())["success"])
        self.assertIn("outcome unknown", (await self.submit())["error"])
        self.client.run_job.assert_awaited_once()

    async def test_budget_rechecked_after_approval(self):
        key = await self.request()
        await self.jobs.save_provider_config(
            "replicate", dict(cost_limit_enabled=True, cost_limit_action="block", cost_limit_amount=0.1)
        )
        self.assertEqual((await self.decide(key)).status_code, 400)
        self.client.run_job.assert_not_awaited()

    async def test_rejection_and_expiry_never_dispatch(self):
        key = await self.request()
        self.assertEqual((await self.decide(key, "reject")).status_code, 200)
        self.assertFalse((await self.submit())["success"])
        self.assertEqual((await self.decide(key)).status_code, 400)
        await self.submit(idempotency_key="other")
        (review,) = await self.reviews.list_requests(pending_only=True)
        with self.reviews._get_connection() as conn:
            conn.execute("UPDATE approval_requests SET expires_at='2000-01-01' WHERE id=?", (review.id,))
        self.assertEqual((await self.decide(review.id)).status_code, 400)
        self.client.run_job.assert_not_awaited()

    async def test_claim_survives_reopen_and_is_user_scoped(self):
        keys = self.jobs.submission_keys
        self.assertIsNone(await keys.claim("same", 1, "fingerprint", "owner"))
        reopened = IdempotencyStore(self.jobs._db_path)
        await reopened.ensure_initialized()
        self.addAsyncCleanup(reopened.close)
        with self.assertRaisesRegex(ValueError, "in progress"):
            await reopened.claim("same", 1, "fingerprint", "other")
        self.assertIsNone(await reopened.claim("same", 2, "fingerprint", "other"))
        await keys.finish("owner", "first")
        self.assertIsNone(await reopened.check("same", 2))

    async def test_concurrent_submission_and_replay_after_limit(self):
        results = await asyncio.gather(self.submit(), self.submit())
        self.assertTrue(any(r["success"] for r in results), results)
        self.client.run_job.assert_awaited_once()
        self.assertFalse((await self.submit(hardware_profile="l40s"))["success"])
        await self.jobs.save_provider_config(
            "replicate", dict(cost_limit_enabled=True, cost_limit_action="block", cost_limit_amount=0.1)
        )
        self.assertTrue((await self.submit())["idempotent_hit"])
        self.client.run_job.assert_awaited_once()
