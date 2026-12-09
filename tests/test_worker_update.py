import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi import HTTPException

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.routes import workers
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository
from simpletuner.worker_agent import WorkerAgent, WorkerConfig
from simpletuner.worker_update import update_worker_checkout, worker_checkout


class GitWorkerFixture:
    def make_checkout(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.source = base / "source"
        self.checkout = base / "worker"
        self.git(base, "init", "-b", "main", str(self.source))
        self.git(self.source, "config", "user.name", "Worker Test")
        self.git(self.source, "config", "user.email", "worker-test@example.invalid")
        (self.source / "simpletuner").mkdir()
        self.module = self.source / "simpletuner" / "worker_agent.py"
        self.module.write_text("INITIAL = True\n")
        self.git(self.source, "add", ".")
        self.git(self.source, "commit", "-m", "Initial")
        self.old = self.git(self.source, "rev-parse", "HEAD")
        self.git(base, "clone", str(self.source), str(self.checkout))
        self.git(self.source, "switch", "-c", "repair/one")
        self.module.write_text("REPAIRED = True\n")
        self.git(self.source, "commit", "-am", "Repair")
        self.new = self.git(self.source, "rev-parse", "HEAD")

    @staticmethod
    def git(root, *args):
        return subprocess.run(["git", "-C", str(root), *args], check=True, text=True, capture_output=True).stdout.strip()


class WorkerCheckoutTests(GitWorkerFixture, unittest.TestCase):
    def setUp(self):
        self.make_checkout()

    def test_update_checks_out_exact_origin_tip_without_moving_main(self):
        update_worker_checkout(self.checkout, "repair/one", self.new, self.old)
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"), self.new)
        self.assertEqual(self.git(self.checkout, "branch", "--show-current"), "repair/one")
        self.assertEqual(self.git(self.checkout, "rev-parse", "refs/heads/main"), self.old)
        self.assertEqual((self.checkout / "simpletuner" / "worker_agent.py").read_text(), "REPAIRED = True\n")

    def test_fast_forwards_an_existing_local_branch(self):
        self.git(self.checkout, "branch", "repair/one", self.old)
        update_worker_checkout(self.checkout, "repair/one", self.new, self.old)
        self.assertEqual(self.git(self.checkout, "branch", "--show-current"), "repair/one")
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"), self.new)

    def test_refuses_divergence_and_leaves_checkout_unchanged(self):
        self.git(self.checkout, "switch", "-c", "repair/one")
        local_file = self.checkout / "unique.txt"
        local_file.write_text("Independent change")
        self.git(self.checkout, "add", "unique.txt")
        self.git(
            self.checkout,
            "-c",
            "user.name=Worker Test",
            "-c",
            "user.email=worker-test@example.invalid",
            "commit",
            "-m",
            "Preserve a unique local commit",
        )
        divergent = self.git(self.checkout, "rev-parse", "HEAD")
        self.git(self.checkout, "switch", "main")

        with self.assertRaisesRegex(ValueError, "local worker branch has commits"):
            update_worker_checkout(self.checkout, "repair/one", self.new, self.old)
        self.assertEqual(self.git(self.checkout, "branch", "--show-current"), "main")
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"), self.old)
        self.assertEqual(self.git(self.checkout, "rev-parse", "refs/heads/repair/one"), divergent)
        self.assertFalse(local_file.exists())

    def test_refuses_branch_used_by_another_checkout(self):
        other = self.checkout.parent / "other-worktree"
        self.git(self.checkout, "branch", "repair/one", self.old)
        self.git(self.checkout, "worktree", "add", str(other), "repair/one")
        with self.assertRaisesRegex(ValueError, "already checked out in another worktree"):
            update_worker_checkout(self.checkout, "repair/one", self.new, self.old)
        self.assertEqual(self.git(self.checkout, "branch", "--show-current"), "main")
        self.assertEqual(self.git(other, "rev-parse", "HEAD"), self.old)

    def test_reject_wrong_tip_invalid_branch_and_dirty_source(self):
        with self.assertRaisesRegex(ValueError, "tip"):
            update_worker_checkout(self.checkout, "repair/one", self.old, self.old)
        with self.assertRaisesRegex(ValueError, "valid origin branch"):
            update_worker_checkout(self.checkout, "--upload-pack", self.new, self.old)
        (self.checkout / "local.txt").write_text("preserve me")
        with self.assertRaisesRegex(ValueError, "untracked"):
            update_worker_checkout(self.checkout, "repair/one", self.new, self.old)
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"), self.old)
        self.assertEqual((self.checkout / "local.txt").read_text(), "preserve me")

    def test_checkout_requires_the_running_editable_install(self):
        running = self.checkout / "simpletuner" / "worker_agent.py"
        with patch("simpletuner.worker_update._editable_root", return_value=self.source):
            with self.assertRaisesRegex(ValueError, "editable installation running"):
                worker_checkout(running, str(self.checkout))
        with patch("simpletuner.worker_update._editable_root", return_value=self.checkout.resolve()):
            self.assertEqual(worker_checkout(running, str(self.checkout)), (self.checkout.resolve(), self.old))


class WorkerUpdateTests(GitWorkerFixture, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        environment = patch.dict(
            os.environ, {"SIMPLETUNER_CONFIG_DIR": directory.name, "SIMPLETUNER_STATE_DIR": directory.name}
        )
        environment.start()
        self.addCleanup(environment.stop)
        BaseSQLiteStore._instances.clear()
        self.addCleanup(BaseSQLiteStore._instances.clear)
        self.repo = WorkerRepository()
        repo_patch = patch(
            "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
            side_effect=lambda: self.repo,
        )
        repo_patch.start()
        self.addCleanup(repo_patch.stop)
        self.addCleanup(workers.worker_streams.clear)
        self.worker = Worker(
            "worker",
            "Worker",
            WorkerType.PERSISTENT,
            WorkerStatus.IDLE,
            WorkerRepository.hash_token("token"),
            1,
            revision="a" * 40,
            session_id="1" * 32,
            update_enabled=True,
        )
        await self.repo.create_worker(self.worker)
        workers.worker_streams["worker"] = workers.WorkerStream(None, session_id=self.worker.session_id)
        self.user = Mock()
        self.user.has_permission.side_effect = lambda value: value == "admin.workers"
        self.body = workers.WorkerUpdateRequest(branch="repair/one", expected_revision="b" * 40)

    async def test_requires_admin_and_rejects_assigned_worker(self):
        with self.assertRaises(HTTPException) as exc:
            await workers.request_worker_update("worker", self.body, None)
        self.assertEqual(exc.exception.status_code, 403)
        self.assertTrue(await self.repo.reserve_group(["worker"], "job"))
        with self.assertRaises(HTTPException) as exc:
            await workers.request_worker_update("worker", self.body, self.user)
        self.assertEqual(exc.exception.status_code, 409)
        self.assertFalse((await self.repo.get_worker("worker")).drain_requested)

    async def test_drain_blocks_reservation_and_readiness_requires_new_stream(self):
        request = await workers.request_worker_update("worker", self.body, self.user)
        self.assertEqual(request["session_id"], self.worker.session_id)
        self.assertFalse(await self.repo.reserve_group(["worker"], "job"))
        event = workers.worker_streams["worker"].get_nowait()
        self.assertEqual(event["expected_revision"], self.body.expected_revision)
        with self.assertRaises(HTTPException) as exc:
            await workers._set_drain("worker", False, Mock(), self.user)
        self.assertEqual(exc.exception.status_code, 409)
        await self.repo.update_worker("worker", {"session_id": "2" * 32, "revision": self.body.expected_revision})
        state = await workers.get_worker_revision("worker", self.user)
        self.assertFalse(state["connected"])
        workers.worker_streams["worker"] = workers.WorkerStream(None, session_id="2" * 32)
        state = await workers.get_worker_revision("worker", self.user)
        self.assertTrue(state["connected"])
        self.assertTrue(state["drain_requested"])
        self.assertEqual(state["last_update"]["status"], "completed")

    async def test_git_update_survives_controller_restart_and_requires_fresh_registration(self):
        self.make_checkout()
        await self.repo.update_worker("worker", {"revision": self.old})
        body = workers.WorkerUpdateRequest(branch="repair/one", expected_revision=self.new)
        request = await workers.request_worker_update("worker", body, self.user)

        # Simulate losing the in-memory stream immediately after accepting the command.
        workers.worker_streams.clear()
        BaseSQLiteStore._instances.clear()
        self.repo = WorkerRepository()
        pending = await workers.get_worker_revision("worker", self.user)
        self.assertFalse(pending["connected"])
        self.assertTrue(pending["drain_requested"])
        self.assertEqual(pending["last_update"]["status"], "pending")
        self.assertEqual(await workers.request_worker_update("worker", body, self.user), request)
        self.assertFalse(await self.repo.reserve_group(["worker"], "blocked-training"))

        old_stream = await workers.worker_stream("worker", "token", session_id=self.worker.session_id)
        event_data = await anext(old_stream.body_iterator)
        self.assertIn(request["request_id"], event_data)
        with patch("simpletuner.worker_agent.worker_checkout", return_value=(self.checkout, self.old)):
            agent = WorkerAgent(WorkerConfig("https://example.invalid", "token", "worker", persistent=True))
        agent.session_id = self.worker.session_id
        with patch("simpletuner.worker_agent.restart_worker") as restart:
            await agent._handle_sse_line(event_data.splitlines()[1])
        restart.assert_called_once()
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"), self.new)
        self.assertEqual((await workers.get_worker_revision("worker", self.user))["revision"], self.old)
        await old_stream.body_iterator.aclose()

        fresh = workers.WorkerRegistrationRequest(
            name="Worker", persistent=True, revision=self.new, session_id="2" * 32, update_enabled=True
        )
        http_request = Mock()
        http_request.app.state.remote_access = None
        await workers.register_worker(fresh, http_request, "token")
        self.assertFalse((await workers.get_worker_revision("worker", self.user))["connected"])
        with self.assertRaises(HTTPException) as exc:
            await workers.report_worker_update_failure(
                workers.WorkerUpdateFailure(
                    request_id=request["request_id"], session_id=self.worker.session_id, error="stale process"
                ),
                "token",
            )
        self.assertEqual(exc.exception.status_code, 409)
        await workers.worker_stream("worker", "token", session_id=fresh.session_id)
        active = await workers.get_worker_revision("worker", self.user)
        self.assertTrue(active["connected"])
        self.assertEqual(active["last_update"]["status"], "completed")
        self.assertEqual(active["revision"], self.new)
        self.assertTrue(active["drain_requested"])

    async def test_agent_cannot_take_ownership_of_a_manual_drain_or_another_runs_update(self):
        def synthetic(run_id):
            return User(
                id=-1,
                email="agent@example.invalid",
                username="agent",
                metadata={"agent_run_id": run_id},
                _effective_permissions={"admin.workers"},
            )

        request = Mock()
        first = synthetic("first")
        second = synthetic("second")
        with patch("simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log", new=AsyncMock()):
            await workers._set_drain("worker", True, request, self.user)
            with self.assertRaises(HTTPException) as exc:
                await workers.request_worker_update("worker", self.body, first)
            self.assertEqual(exc.exception.status_code, 409)
            with self.assertRaises(HTTPException) as exc:
                await workers._set_drain("worker", False, request, first)
            self.assertEqual(exc.exception.status_code, 403)
            await workers._set_drain("worker", False, request, self.user)

            receipt = await workers.request_worker_update("worker", self.body, first)
            self.assertEqual(await workers.request_worker_update("worker", self.body, first), receipt)
            with self.assertRaises(HTTPException) as exc:
                await workers.request_worker_update("worker", self.body, second)
            self.assertEqual(exc.exception.status_code, 409)
            with self.assertRaises(HTTPException) as exc:
                await workers._set_drain("worker", False, request, first)
            self.assertEqual(exc.exception.status_code, 403)
            await self.repo.update_worker("worker", {"session_id": "2" * 32, "revision": self.body.expected_revision})
            workers.worker_streams["worker"] = workers.WorkerStream(None, session_id="2" * 32)
            with self.assertRaises(HTTPException) as exc:
                await workers._set_drain("worker", False, request, second)
            self.assertEqual(exc.exception.status_code, 403)
            await workers._set_drain("worker", False, request, first)
            self.assertFalse((await self.repo.get_worker("worker")).drain_requested)

            # When an operator drains the updated worker, the old run cannot release it again.
            await workers._set_drain("worker", True, request, self.user)
            with self.assertRaises(HTTPException) as exc:
                await workers._set_drain("worker", False, request, first)
            self.assertEqual(exc.exception.status_code, 403)
            self.assertTrue((await self.repo.get_worker("worker")).drain_requested)

    async def test_agent_updates_only_when_idle_before_replacing_process(self):
        with patch("simpletuner.worker_agent.worker_checkout", return_value=(Path("/checkout"), "a" * 40)):
            agent = WorkerAgent(WorkerConfig("https://example.invalid", "token", "worker", persistent=True))
        event = {
            "session_id": agent.session_id,
            "request_id": "request",
            "deadline": time.time() + 60,
            "branch": self.body.branch,
            "expected_revision": self.body.expected_revision,
        }
        with patch("simpletuner.worker_agent.update_worker_checkout") as update:
            with patch("simpletuner.worker_agent.restart_worker") as restart:
                await agent._update_source(event)
                update.assert_called_once_with(
                    Path("/checkout"), self.body.branch, self.body.expected_revision, agent.revision
                )
                restart.assert_called_once()
                update.reset_mock()
                restart.reset_mock()
                agent.current_job = {"job_id": "busy"}
                with patch("simpletuner.worker_agent.httpx.AsyncClient") as client:
                    client.return_value.__aenter__.return_value.post = AsyncMock(return_value=Mock())
                    await agent._update_source(event)
                update.assert_not_called()
                restart.assert_not_called()
        self.assertEqual(agent.revision, "a" * 40)

    async def test_agent_refuses_guarded_job_before_launch_and_reports_failure(self):
        with patch("simpletuner.worker_agent.worker_checkout", return_value=(None, "a" * 40)):
            agent = WorkerAgent(WorkerConfig("https://example.invalid", "token", "worker"))
        report = AsyncMock()
        with patch.object(agent, "_report_job_status", report), patch.object(agent, "_job_directory") as directory:
            await agent._handle_sse_line(
                "data: " + json.dumps({"type": "job_submit", "job_id": "job", "expected_worker_revision": "b" * 40})
            )
        directory.assert_not_called()
        report.assert_awaited_once_with("failed", error="The worker is not running the required source revision.")
        self.assertIsNone(agent.current_job)
