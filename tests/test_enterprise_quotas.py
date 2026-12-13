"""Exercise quota resolution using persisted records and actual route schemas."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from simpletuner.simpletuner_sdk.server.routes import orgs, quotas
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.quotas import QuotaChecker, QuotaType
from simpletuner.simpletuner_sdk.server.services.cloud.auth.stores.base import BaseAuthStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.user_store import UserStore
from simpletuner.simpletuner_sdk.server.services.cloud.commands import CommandContext, SubmitJobCommand
from simpletuner.simpletuner_sdk.server.services.cloud.spending import BudgetDenied
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.local_gpu_allocator import LocalGPUAllocator


class EnterpriseCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.enterContext(patch.object(BaseAuthStore, "_instances", {}))
        self.enterContext(patch.object(UserStore, "_instance", None))
        self.enterContext(patch.object(AsyncJobStore, "_instance", None))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.jobs = await AsyncJobStore.get_instance(root)
        self.addAsyncCleanup(self.jobs.close)
        self.users = UserStore(self.jobs._db_path)
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.container.get_user_store",
                return_value=self.users,
            )
        )
        self.enterContext(patch.object(quotas, "get_job_store", return_value=self.jobs))
        user = await self.users.create_user("test@example.test", "researcher", password="test-password")
        self.org = await self.users.create_organization("Test", "test")
        await self.users.set_user_organization(user.id, self.org.id)
        self.user = await self.users.get_user(user.id)
        self.app = FastAPI()
        self.include(quotas)
        self.include(orgs)
        self.http = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test/api/")
        )

    def include(self, module, prefix=""):
        for route in module.router.routes:
            for dependency in route.dependant.dependencies:
                if dependency.name == "user":
                    self.app.dependency_overrides[dependency.call] = lambda: self.user
        self.app.include_router(module.router, prefix=prefix)


class QuotaTests(EnterpriseCase):
    async def test_user_scope_reload_preview_and_guard(self):
        payload = dict(quota_type="cost_daily", action="warn", limit_value=100)
        invalid = await self.http.post("quotas", json=dict(payload, target_type="user", target_id=self.user.id))
        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(await self.users.list_all_quotas(), [])
        saved = await self.http.post("quotas", json=dict(payload, user_id=self.user.id))
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertFalse(saved.json()["is_global"])
        key = saved.json()["id"]
        UserStore.reset_instance()
        self.assertEqual((await self.http.get(f"quotas/{key}")).json(), saved.json())
        self.assertEqual((await self.http.get("quotas")).json()["quotas"], [saved.json()])
        self.assertTrue((await self.http.get("quotas/me")).json()["can_submit"])
        self.assertEqual((await self.http.get("quotas/types")).status_code, 200)
        async with self.jobs.spending.authorize("vast", self.user.id, 0.01):
            pass
        await self.users.set_quota("cost_daily", 20, org_id=self.org.id)
        for cost, blocked in [(19.99, False), (20, False), (20.01, True)]:
            preview = await self.http.post(f"quotas/cost-estimate?estimated_cost={cost}")
            self.assertEqual(preview.json()["would_exceed"], blocked)
            if blocked:
                with self.assertRaisesRegex(BudgetDenied, "cost_daily"):
                    async with self.jobs.spending.authorize("replicate", self.user.id, cost):
                        self.fail()
            else:
                async with self.jobs.spending.authorize("replicate", self.user.id, cost):
                    pass
        self.assertEqual((await self.http.delete(f"quotas/{key}")).status_code, 200)

    async def test_multiple_teams_and_warning_below_hard_cap(self):
        await self.users.set_quota("cost_monthly", 100, org_id=self.org.id)
        for value in (20, 80):
            team = await self.users.create_team(self.org.id, str(value), f"team-{value}")
            await self.users.add_user_to_team(self.user.id, team.id)
            await self.users.set_quota("cost_monthly", value, team_id=team.id)
        checker = QuotaChecker(self.jobs, self.users)
        resolved = await checker.get_effective_quotas(self.user.id)
        self.assertEqual(resolved[QuotaType.COST_MONTHLY].limit_value, 20)
        await self.users.set_quota("cost_monthly", 10, "warn", user_id=self.user.id)
        async with self.jobs.spending.authorize("vast", self.user.id, 15) as hold:
            self.assertIn("cost_monthly", hold.warning)
            with self.assertRaises(BudgetDenied):
                async with self.jobs.spending.authorize("replicate", self.user.id, 6):
                    self.fail()

    async def test_org_gpu_and_team_limit(self):
        team = await self.users.create_team(self.org.id, "Test", "team")
        base = f"orgs/{self.org.id}"
        payload = dict(quota_type="local_gpus", action="block", limit_value=1)
        self.assertEqual((await self.http.post(f"{base}/quotas", json=payload)).status_code, 200)
        self.assertEqual((await self.http.get(f"{base}/quotas")).json()["quotas"][0]["scope"], "org")
        self.assertEqual((await self.http.post("quotas", json=payload)).status_code, 422)
        self.assertEqual((await self.http.post(f"{base}/teams/{team.id}/quotas", json=payload)).status_code, 422)
        for invalid in (dict(payload, action="warn"), dict(payload, limit_value=1.5)):
            self.assertEqual((await self.http.post(f"{base}/quotas", json=invalid)).status_code, 422)
        payload["quota_type"] = "cost_daily"
        self.assertEqual((await self.http.post(f"{base}/quotas", json=payload)).status_code, 200)
        payload["limit_value"] = 2
        result = await self.http.post(f"{base}/teams/{team.id}/quotas", json=payload)
        self.assertEqual(result.status_code, 400)
        allocator = LocalGPUAllocator()
        with patch.object(allocator, "_get_job_repo", return_value=self.jobs._jobs):
            self.assertIsNone(await allocator._check_org_gpu_quota(self.org.id, 1))
            self.assertFalse((await allocator._check_org_gpu_quota(self.org.id, 2))[0])
            with patch.object(self.users, "get_org_quotas", side_effect=RuntimeError("unavailable")):
                self.assertFalse((await allocator._check_org_gpu_quota(self.org.id, 1))[0])

    async def test_role_upsert_and_scoped_ceiling_delete(self):
        role = self.user.levels[0]
        payload = dict(quota_type="concurrent_jobs", action="block", limit_value=3, level_id=role.id)
        first = await self.http.post("quotas", json=payload)
        second = await self.http.post("quotas", json=dict(payload, limit_value=2))
        self.assertEqual(first.json()["id"], second.json()["id"])
        self.assertEqual((await self.users.get_quotas(self.user.id))["max_concurrent_jobs"], 2)
        team = await self.users.create_team(self.org.id, "Editors", "editors")
        base = f"orgs/{self.org.id}"
        target = f"{base}/teams/{team.id}/quotas"
        payload = dict(quota_type="cost_daily", action="block", limit_value=10)
        self.assertEqual((await self.http.post(target, json=payload)).status_code, 200)
        key = (await self.http.get(target)).json()["quotas"][0]["id"]
        self.assertEqual((await self.http.delete(f"{base}/quotas/{key}")).status_code, 404)
        self.assertEqual((await self.http.delete(f"{target}/{key}")).status_code, 200)
        self.assertEqual((await self.http.get(target)).json()["quotas"], [])

    async def test_queued_allocation_keeps_org(self):
        allocator = LocalGPUAllocator()
        job = SimpleNamespace(job_id="queued", org_id=self.org.id, allocated_gpus=[], num_processes=2, metadata={})
        with (
            patch.object(allocator, "_get_job_repo", return_value=self.jobs._jobs),
            patch.object(self.jobs._jobs, "get_pending_local_jobs", return_value=[job]),
            patch.object(allocator, "can_allocate", return_value=(False, [], "Over limit")) as check,
        ):
            self.assertEqual(await allocator.process_pending_jobs(), [])
            self.assertEqual(check.await_args.kwargs["org_id"], self.org.id)

    async def test_concurrent_slot_and_lookup_error(self):
        await self.users.set_quota("concurrent_jobs", 1, user_id=self.user.id)
        ctx = CommandContext(job_store=self.jobs, user_store=self.users, user_id=self.user.id)
        commands = [SubmitJobCommand({"config": 1}, [], user=self.user) for _ in range(2)]
        with patch.object(self.users, "get_user_quotas", side_effect=RuntimeError("unavailable")):
            self.assertIn("Unable", await commands[0]._reserve_quota(ctx))
        results = await asyncio.gather(*(cmd._reserve_quota(ctx) for cmd in commands))
        self.assertEqual(results.count(None), 1, results)
        for cmd in commands:
            await cmd._release_reservation()


class EnterpriseCliTest(unittest.TestCase):
    def test_quota_scope_and_responses(self):
        from simpletuner.cli import quota

        with patch.object(quota, "cloud_api_request") as api, patch("builtins.print") as output:
            args = SimpleNamespace(quota_action="create", type="COST_DAILY", limit=2, action="notify", team_id=8)
            self.assertEqual(quota.cmd_quota(args), 1)
            api.assert_not_called()
            args.org_id = 5
            api.return_value = {"success": True}
            self.assertEqual(quota.cmd_quota(args), 0)
            api.assert_called_once_with(
                "POST", "/api/orgs/5/teams/8/quotas", data=dict(quota_type="cost_daily", limit_value=2, action="notify")
            )
            api.return_value = {"id": 2}
            args.team_id = args.org_id = None
            args.user_id = 9
            self.assertEqual(quota.cmd_quota(args), 0)
            api.assert_called_with(
                "POST", "/api/quotas", data=dict(quota_type="cost_daily", limit_value=2, action="notify", user_id=9)
            )
            api.return_value = dict(statuses=[dict(quota_type="cost_daily", limit=2, current=1, action="notify")])
            self.assertEqual(quota.cmd_quota(SimpleNamespace(quota_action="status")), 0)
            api.assert_called_with("GET", "/api/quotas/me")
            output.assert_any_call("  1.00 / 2.00 - OK")
            api.return_value = dict(quota_types=[dict(value="cost_daily", description="Daily")])
            self.assertEqual(quota.cmd_quota(SimpleNamespace(quota_action="types")), 0)
            output.assert_any_call("\n  cost_daily")

    def test_approval_requests(self):
        from simpletuner.cli import jobs

        with patch.object(jobs, "cloud_api_request") as api, patch("builtins.print") as output:
            args = SimpleNamespace(jobs_action="approval", approval_action="pending", approval_id=7)
            api.return_value = dict(
                requests=[dict(id=7, user_id=4, provider="replicate", estimated_cost=0.002, created_at="today")]
            )
            self.assertEqual(jobs.cmd_jobs(args), 0)
            api.assert_called_once_with("GET", "/api/approvals/requests?status=pending&limit=50")
            output.assert_any_call("  User 4 on replicate at an estimated $0.0020")
            api.return_value = {"success": True}
            for action, reason, data in [
                ("approve", None, {}),
                ("approve", "OK", {"notes": "OK"}),
                ("reject", "Stop", {"reason": "Stop"}),
            ]:
                args.approval_action, args.reason = action, reason
                self.assertEqual(jobs.cmd_jobs(args), 0)
                api.assert_called_with("POST", f"/api/approvals/requests/7/{action}", data=data)
