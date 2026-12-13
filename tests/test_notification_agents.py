import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import requests
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from simpletuner.simpletuner_sdk.server.middleware.agent_access import AgentAccessGate
from simpletuner.simpletuner_sdk.server.middleware.remote_access import RemoteAccessGate
from simpletuner.simpletuner_sdk.server.routes.agents import router
from simpletuner.simpletuner_sdk.server.services.agents.event_waits import WaitForEventAction
from simpletuner.simpletuner_sdk.server.services.agents.outcomes import OUTCOME_INSTRUCTIONS, FinalResponse, Outcome
from simpletuner.simpletuner_sdk.server.services.agents.runner import MODULE, TOKEN_PREFIX, execute, run_environment
from simpletuner.simpletuner_sdk.server.services.agents.store import AgentStore
from simpletuner.simpletuner_sdk.server.services.agents.templates import (
    AgentConfig,
    AgentTemplate,
    build_invocation,
    install_info,
    render,
)
from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import AuthContext, get_current_user
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import APIKey, User
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository


class AgentTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        db = self.root / "jobs.db"
        for store in (JobRepository, AgentStore):
            store.reset_instance()
            self.addCleanup(store.reset_instance)
        self.jobs = JobRepository(db)
        self.store = AgentStore(db)

    def job(self, job_id, status="pending", user_id=1, config_name="example", **metadata):
        with self.jobs.transaction() as db:
            db.execute(
                """INSERT INTO jobs(job_id,job_type,provider,status,config_name,created_at,user_id,metadata)
                       VALUES(?,'local','worker',?,?,'now',?,?)""",
                (job_id, status, config_name, user_id, json.dumps(metadata)),
            )

    def update(self, job_id, status):
        with self.jobs.transaction() as db:
            db.execute("UPDATE jobs SET status=? WHERE job_id=?", (status, job_id))

    def test_event_threshold_survives_restart_and_ignores_descendants(self):
        self.store.save_config(AgentConfig(enabled=True))
        self.store.save_template(
            AgentTemplate(name="repair", prompt="inspect {job_id}", enabled=True, threshold=2, events=["job.failed"]),
            "job-repair",
        )
        self.job("first", "failed")
        self.job("other-owner", "failed", 2)
        self.job("repaired", "failed", parent_job_id="first")
        self.assertIsNone(self.store.next_run())
        self.job("success", "completed")
        self.job("second")
        self.update("second", "failed")
        self.update("second", "failed")
        self.assertIsNone(self.store.next_run())
        self.job("third", "failed")
        AgentStore.reset_instance()
        restarted = AgentStore(self.store.get_database_path())
        run_id = restarted.next_run()
        self.assertEqual(restarted.run(run_id)["job_id"], "third")
        self.assertIsNotNone(restarted.claim(run_id, "stag_once"))
        self.assertIsNone(restarted.claim(run_id, "stag_twice"))
        self.assertIsNone(restarted.next_run())
        self.assertEqual(len(restarted.runs()), 1)

    def test_history_preserves_failure_message_from_before_dispatch(self):
        self.store.save_config(AgentConfig(enabled=True))
        self.store.save_template(
            AgentTemplate(name="Repair", prompt="Inspect", enabled=True, events=["job.failed"]), "job-repair"
        )
        self.job("training")
        error = "ValueError: missing captions\nDataset: <training>"
        with self.jobs.transaction() as db:
            db.execute("UPDATE jobs SET status='failed',error_message=? WHERE job_id='training'", (error,))
            db.execute("UPDATE jobs SET status='pending',error_message=NULL WHERE job_id='training'")
        run_id = self.store.next_run()
        self.assertEqual(self.store.run(run_id)["trigger_error"], error)
        with self.jobs.transaction() as db:
            db.execute("UPDATE jobs SET status='failed',error_message='Later error' WHERE job_id='training'")
        run = self.store.run(run_id)
        self.assertEqual(run["trigger_error"], error)
        self.assertIsNone(run["current_job_error"])
        self.assertNotIn("trigger_error", self.store.runs()[0])
        manual = self.store.manual("job-repair", "training")
        self.assertIsNone(manual["trigger_error"])
        self.assertIsNone(manual["current_job_error"])

    def test_history_exposes_surviving_job_error_separately_for_legacy_failures(self):
        self.store.save_config(AgentConfig(enabled=True))
        self.store.save_template(
            AgentTemplate(name="Repair", prompt="Inspect", enabled=True, events=["job.failed"]), "job-repair"
        )
        self.job("legacy", "failed")
        run_id = self.store.next_run()
        with self.jobs.transaction() as db:
            db.execute("UPDATE jobs SET error_message='Recorded on the job' WHERE job_id='legacy'")
            for trigger in ("submitted", "initial", "transition"):
                db.execute(f"DROP TRIGGER agent_job_{trigger}")
            db.execute("ALTER TABLE agent_signals DROP COLUMN trigger_error")
            db.execute("ALTER TABLE agent_runs DROP COLUMN trigger_error")
        AgentStore.reset_instance()
        upgraded = AgentStore(self.jobs.get_database_path())
        run = upgraded.run(run_id)
        self.assertIsNone(run["trigger_error"])
        self.assertEqual(run["current_job_error"], "Recorded on the job")

    def test_upgrade_retires_automatic_repairs_for_legacy_imports(self):
        self.store.save_config(AgentConfig(enabled=True))
        template = AgentTemplate(name="repair", prompt="inspect", enabled=True, events=["job.failed"])
        self.store.save_template(template, "job-repair")
        with self.jobs.transaction() as db:
            db.execute("UPDATE schema_version SET version=8")
            for job_id, extra in (("imported", {}), ("managed", {"hardware_profile": "h100"})):
                db.execute(
                    """INSERT INTO jobs(job_id,job_type,provider,status,created_at,metadata)
                       VALUES(?, 'cloud','replicate','failed','now',?)""",
                    (job_id, json.dumps(dict(prediction_id=job_id, model="trainer", **extra))),
                )
        queued = self.store.next_run()
        self.assertEqual(self.store.run(queued)["job_id"], "imported")
        manual = self.store.manual("job-repair", "imported")["id"]

        path = self.jobs.get_database_path()
        JobRepository.reset_instance()
        AgentStore.reset_instance()
        JobRepository(path)
        store = AgentStore(path)
        self.assertEqual(store.run(queued)["status"], "cancelled")
        self.assertEqual(store.run(manual)["status"], "queued")
        eligible = store.next_run()
        self.assertEqual(store.run(eligible)["job_id"], "managed")
        self.assertEqual(store.claim(eligible, "first")["attempt"], 1)

    def test_template_edits_preserve_streaks_and_stop_queued_automatic_runs(self):
        self.store.save_config(AgentConfig(enabled=True))
        template = AgentTemplate(name="Before", prompt="inspect {job_id}", enabled=True, threshold=2, events=["job.failed"])
        template_id = self.store.save_template(template)["id"]
        self.job("first", "failed")
        self.assertIsNone(self.store.next_run())
        self.job("second", "failed")
        template.name = "After"
        self.store.save_template(template, template_id)
        automatic = self.store.next_run()
        manual = self.store.manual(template_id, "second")["id"]
        template.enabled = False
        self.store.save_template(template, template_id)
        self.assertEqual(self.store.run(automatic)["status"], "cancelled")
        self.assertEqual(self.store.next_run(), manual)
        self.store.delete_template(template_id)
        self.assertIsNone(self.store.next_run())
        self.assertEqual(self.store.run(manual)["status"], "cancelled")
        self.assertEqual([r["template_name"] for r in self.store.runs()], ["After", "After"])

    def test_can_switch_off_when_instruction_directory_has_disappeared(self):
        directory = self.root / "instructions"
        directory.mkdir()
        original = AgentConfig(enabled=True, instruction_dirs=str(directory))
        self.store.save_config(original)
        directory.rmdir()
        self.store.save_config(AgentConfig(**{**self.store.config(), "enabled": False}))
        with self.assertRaises(ValidationError):
            AgentConfig(**{**self.store.config(), "enabled": True})

    def test_default_and_disabled_template(self):
        self.job("one", "failed")
        with self.assertRaisesRegex(ValueError, "Enable agents"):
            self.store.manual("job-repair", "one")
        self.store.save_config(AgentConfig(enabled=True))
        self.job("two", "failed")
        self.assertIsNone(self.store.next_run())
        run = self.store.manual("job-repair", "two")
        self.store.save_config(AgentConfig())
        self.assertEqual(self.store.run(run["id"])["status"], "cancelled")

    def test_disabling_agent_execution_revokes_an_active_run(self):
        self.job("old")
        self.store.save_config(AgentConfig(enabled=True))
        run_id = self.store.manual("job-repair", "old")["id"]
        key = TOKEN_PREFIX + "fixture"
        self.store.claim(run_id, key)
        self.assertIsNotNone(self.store.authorize(key))
        self.store.save_config(AgentConfig(enabled=False))
        self.store.save_config(AgentConfig(enabled=True))
        self.assertIsNone(self.store.authorize(key))
        self.assertFalse(self.store.progress(run_id, "late completion", "completed"))
        self.assertEqual(self.store.run(run_id)["status"], "cancelled")

    def test_templates_and_cli_contracts(self):
        with self.assertRaises(ValidationError):
            AgentTemplate(name="bad", prompt="{undefined_variable}")
        with self.assertRaises(ValidationError):
            AgentConfig(api_url="http://remote.example")
        with self.assertRaises(ValidationError):
            AgentConfig(backend="custom", binary="bad", arguments="--shell")
        self.assertEqual(render("{job_id} {event}", {"job_id": "{event}", "event": "manual"}), "{event} manual")
        prompt = '-; $(touch anything) "quoted"'
        for backend in ("codex", "ollama", "claude", "gemini", "opencode", "custom"):
            with self.subTest(backend=backend):
                cfg = AgentConfig(backend=backend, binary="fixture", model="my-model", instruction_dirs=str(self.root))
                argv, stdin = build_invocation(cfg, prompt, str(self.root))
                self.assertTrue(prompt in argv or prompt == stdin)
                if backend in ("codex", "claude", "gemini", "ollama"):
                    self.assertIn(str(self.root.resolve()), argv)
                if backend == "ollama":
                    self.assertIn("--local-provider", argv)
        self.assertTrue(Path(install_info()["package_path"]).is_dir())

    def test_wheel_provenance_uses_its_package_directory(self):
        package = self.root / "site-packages" / "simpletuner"
        package.mkdir(parents=True)
        dist = Mock(version="5.0.0")
        dist.read_text.return_value = None
        with (
            patch("simpletuner.__file__", str(package / "__init__.py")),
            patch("importlib.metadata.distribution", return_value=dist),
        ):
            self.assertEqual(
                install_info(),
                {
                    "kind": "installed package",
                    "workspace": str(package.resolve()),
                    "package_path": str(package.resolve()),
                    "version": "5.0.0",
                    "revision": None,
                },
            )

    def test_timeout_releases_run_and_revokes_key(self):
        self.store.save_config(
            AgentConfig(
                enabled=True,
                backend="custom",
                binary=sys.executable,
                arguments='-c "import time; time.sleep(30)" "{template}"',
            )
        )
        self.job("slow")
        run = self.store.manual("job-repair", "slow")
        with patch("simpletuner.simpletuner_sdk.server.services.agents.runner.TIMEOUT", 0):
            asyncio.run(execute(self.store, run["id"], "http://localhost:8001"))
        result = self.store.run(run["id"])
        self.assertEqual(result["status"], "failed")
        self.assertIn("execution limit", result["output"])

    def test_custom_cli_wait_resumes_same_run_after_restart_with_own_retry(self):
        provider = self.root / "wait_provider.py"
        provider.write_text(
            "import json, sys\n"
            "context = json.JSONDecoder().raw_decode(sys.argv[1].split('runtime context (data):\\n', 1)[1])[0]\n"
            "wake = context['wait_wake']\n"
            "if wake is None:\n"
            "    print('First invocation')\n"
            "    result = dict(type='wait_for_event', event='job.started', timeout_seconds=300, "
            "job_id='retry', context='Inspect verification progress')\n"
            "else:\n"
            "    print('Second invocation')\n"
            "    assert wake == dict(event='job.started', reason='event', requested_event='job.started', "
            "job_id='retry', context='Inspect verification progress'), wake\n"
            "    assert context['attempt'] == 1\n"
            "    result = dict(version=1, run_id=context['run_id'], status='success', summary='Verified', "
            "original_failure_passed=True, last_context=None, pull_request=None, commit=None)\n"
            "print(json.dumps(result))\n"
        )
        self.store.save_config(
            AgentConfig(enabled=True, backend="custom", binary=sys.executable, arguments=f'"{provider}" "{{template}}"')
        )
        self.job("original", "failed")
        run_id = self.store.manual("job-repair", "original")["id"]
        self.job("retry", parent_job_id="original")
        with self.jobs.transaction() as db:
            db.execute(
                "INSERT INTO worker_job_retries VALUES(?,?,?,NULL,?)",
                (f"agent:{run_id}", run_id, "original", "retry"),
            )
        with patch("simpletuner.simpletuner_sdk.server.services.agents.runner.secrets.token_urlsafe", return_value="one"):
            asyncio.run(execute(self.store, run_id, "http://localhost:8001"))
        self.assertEqual(self.store.run(run_id)["status"], "waiting")
        self.assertEqual(self.store.run(run_id)["wait"]["job_id"], "retry")
        self.assertIsNone(self.store.authorize("stag_one"))
        self.assertIsNone(self.store.unread_failure())
        self.assertIsNone(self.store.next_run())
        self.assertIsNone(self.store.claim(run_id, "too_soon"))

        other_run_id = self.store.manual("job-repair", "original")["id"]
        self.assertEqual(self.store.next_run(), other_run_id)
        self.store.launch_failed(other_run_id, "Test fixture cancelled queued run")
        db_path = self.store.get_database_path()
        AgentStore.reset_instance()
        self.store = AgentStore(db_path)
        self.update("retry", "running")
        self.assertEqual(self.store.next_run(), run_id)
        asyncio.run(execute(self.store, run_id, "http://localhost:8001"))
        finished = self.store.run(run_id)
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["outcome"]["summary"], "Verified")
        self.assertEqual(finished["attempt"], 1)
        self.assertIsNone(finished["wait"])
        for output in (finished["output"], self.store.session_log(run_id, 0, 50)["text"]):
            self.assertIn("First invocation", output)
            self.assertIn("Second invocation", output)

    def test_wait_scope_timeout_and_disable(self):
        self.store.save_config(AgentConfig(enabled=True))
        self.job("original")
        self.job("unrelated")
        run_id = self.store.manual("job-repair", "original")["id"]
        self.store.claim(run_id, "first")
        wait = WaitForEventAction(
            type="wait_for_event", event="job.completed", timeout_seconds=30, job_id="unrelated", context="Resume this."
        )
        with self.assertRaisesRegex(ValueError, "own retry"):
            self.store.suspend(run_id, "", wait)
        self.assertIsNotNone(self.store.authorize("first"))
        wait = wait.model_copy(update={"job_id": None})
        self.assertTrue(self.store.suspend(run_id, "", wait))
        self.update("unrelated", "completed")
        self.assertIsNone(self.store.next_run())
        with self.store.transaction() as db:
            db.execute("UPDATE agent_event_waits SET deadline=0 WHERE target_id=?", (run_id,))
        self.assertEqual(self.store.next_run(), run_id)
        claimed = self.store.claim(run_id, "second")
        self.assertEqual(claimed["wait_wake"]["reason"], "timeout")
        self.assertEqual(claimed["wait_wake"]["context"], "Resume this.")
        self.assertIsNone(claimed["wait_wake"]["event"])
        self.assertEqual(claimed["attempt"], 1)
        self.assertTrue(self.store.suspend(run_id, "", wait))
        self.store.save_config(AgentConfig(enabled=False))
        self.assertEqual(self.store.run(run_id)["status"], "cancelled")
        self.assertIsNone(self.store.run(run_id)["wait"])
        self.store.save_config(AgentConfig(enabled=True))
        self.update("original", "completed")
        self.assertIsNone(self.store.next_run())

    def test_template_disabled_during_automatic_turn_cannot_create_wait(self):
        self.store.save_config(AgentConfig(enabled=True))
        template = AgentTemplate(
            name="Watch failures", prompt="inspect {job_id}", enabled=True, threshold=1, events=["job.failed"]
        )
        template_id = self.store.save_template(template)["id"]
        self.job("original", "failed")
        run_id = self.store.next_run()
        self.store.claim(run_id, "token")
        template.enabled = False
        self.store.save_template(template, template_id)
        wait = WaitForEventAction(type="wait_for_event", event="checkpoint_saved", timeout_seconds=1800)
        self.assertFalse(self.store.suspend(run_id, "", wait))
        self.assertIsNone(self.store.authorize("token"))
        self.assertEqual(self.store.run(run_id)["status"], "cancelled")
        self.assertIsNone(self.store.run(run_id)["wait"])

    def test_launch_failure_cannot_terminate_a_run_claimed_by_another_process(self):
        self.store.save_config(AgentConfig(enabled=True))
        self.job("original")
        run_id = self.store.manual("job-repair", "original")["id"]
        selection = self.store.next_run(with_selection=True)
        self.assertEqual(selection, (run_id, None))
        self.store.claim(run_id, "winner", runner_pid=101)
        self.store.launch_failed(run_id, "Other runner failed before spawning", selected_at=selection[1])
        self.store.launch_failed(run_id, "Other runner exited", selected_at=selection[1], runner_pid=102)
        self.assertEqual(self.store.run(run_id)["status"], "running")
        self.assertIsNotNone(self.store.authorize("winner"))
        wait = WaitForEventAction(type="wait_for_event", event="job.completed", timeout_seconds=30)
        self.store.suspend(run_id, "", wait)
        self.store.launch_failed(run_id, "Stale runner failed", selected_at=selection[1], runner_pid=101)
        self.assertEqual(self.store.run(run_id)["status"], "waiting")
        self.update("original", "completed")
        selection = self.store.next_run(with_selection=True)
        self.assertEqual(selection[0], run_id)
        self.store.claim(run_id, "next-winner", runner_pid=103)
        self.store.launch_failed(run_id, "Current runner exited", selected_at=selection[1], runner_pid=103)
        self.assertEqual(self.store.run(run_id)["status"], "failed")

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_timeout_stops_cli_descendants_after_the_cli_exits(self):
        import psutil

        provider = self.root / "provider.py"
        provider.write_text(
            "import subprocess,sys\n"
            "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])\n"
            "print(child.pid,flush=True)\n"
        )
        self.store.save_config(
            AgentConfig(enabled=True, backend="custom", binary=sys.executable, arguments=f'"{provider}" "{{template}}"')
        )
        self.job("original")
        run = self.store.manual("job-repair", "original")
        with patch("simpletuner.simpletuner_sdk.server.services.agents.runner.TIMEOUT", 1):
            asyncio.run(execute(self.store, run["id"], "http://localhost:8001"))
        result = self.store.run(run["id"])
        self.assertEqual(result["status"], "failed")
        pid = int(result["output"].splitlines()[0])
        for _ in range(100):
            try:
                if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                    return
            except psutil.NoSuchProcess:
                return
            time.sleep(0.01)
        os.kill(pid, signal.SIGKILL)
        self.fail("The timed-out CLI left its child running")

    def test_external_process_uses_run_context_and_masks_credential(self):
        script = self.root / "client.py"
        script.write_text(
            "import json,os,sys\n"
            "prompt = sys.argv[1]\n"
            "context = json.loads(prompt.split('SimpleTuner runtime context (data):\\n')[1].splitlines()[0])\n"
            "print(os.environ['SIMPLETUNER_API_KEY'], prompt)\n"
            "print(json.dumps(dict(version=1,run_id=context['run_id'],status='success',summary='Inspected job',"
            "original_failure_passed=None,last_context='Checked logs in tests/test_example.py.', "
            "commit='a'*40,pull_request='https://github.com/example/repo/pull/1')))\n"
        )
        self.store.save_config(
            AgentConfig(enabled=True, backend="custom", binary=sys.executable, arguments=f'"{script}" "{{template}}"')
        )
        self.job("original")
        t = self.store.save_template(AgentTemplate(name="echo", prompt="study {job_id} via {api_url}"))
        run = self.store.manual(t["id"], "original")
        subprocess.run(
            [sys.executable, "-m", MODULE, str(self.store.get_database_path()), run["id"], "http://localhost:4321"],
            check=True,
            timeout=30,
        )
        result = self.store.run(run["id"])
        self.assertEqual(result["status"], "completed", result["output"])
        self.assertIn("study original via http://localhost:4321", result["output"])
        self.assertIn("[redacted]", result["output"])
        self.assertNotIn(TOKEN_PREFIX, result["output"])
        self.assertIn(OUTCOME_INSTRUCTIONS.strip(), result["output"])
        self.assertEqual(result["outcome"]["status"], "success")
        self.assertIsNone(self.store.unread_failure())
        next_run = self.store.manual(t["id"], "original")
        self.assertIsNone(next_run["attempt"])
        asyncio.run(execute(self.store, next_run["id"], "http://localhost:4321"))
        next_result = self.store.run(next_run["id"])
        self.assertIn(
            '"last_context": "Checked logs in tests/test_example.py."',
            next_result["output"],
        )
        self.assertIn(
            '"prior_attempt": {"attempt": 1, "pull_request": "https://github.com/example/repo/pull/1", "commit": "'
            + "a" * 40,
            next_result["output"],
        )
        self.assertEqual(next_result["attempt"], 2)

    def test_provider_launch_error_is_visible(self):
        self.store.save_config(AgentConfig(enabled=True, backend="custom", binary=str(self.root / "missing")))
        self.job("original")
        run = self.store.manual("job-repair", "original")
        asyncio.run(execute(self.store, run["id"], "http://localhost:8001"))
        self.assertEqual(self.store.run(run["id"])["status"], "failed")
        self.assertIn("missing", self.store.run(run["id"])["output"])

    def test_run_scope_applies_under_explicit_auth_and_is_revoked(self):
        app = FastAPI()
        app.state.agent_store = self.store
        app.state.remote_access_auth_required = True
        app.include_router(router)
        from simpletuner.simpletuner_sdk.server.routes import system

        app.include_router(system.router)
        app.add_middleware(RemoteAccessGate)
        app.add_middleware(AgentAccessGate)

        @app.get("/api/cloud/jobs/{job_id}/logs")
        def logs(job_id, request: Request, user=Depends(get_current_user)):
            return {"name": user.username, "run": request.scope["simpletuner_agent_run"]["id"]}

        self.job("original", worker_ids=["leader", "peer"])
        self.store.save_config(AgentConfig(enabled=True))
        run = self.store.manual("job-repair", "original")
        key = TOKEN_PREFIX + "test"
        self.store.claim(run["id"], key)
        self.job("verified", parent_job_id="original", agent_run_id=run["id"])
        with self.jobs.transaction() as db:
            db.execute(
                "INSERT INTO worker_job_retries VALUES(?,?,?,?,?)",
                (f"agent:{run['id']}", run["id"], "original", "a" * 40, "verified"),
            )
        self.assertEqual(self.store.run(run["id"])["retry_job_id"], "verified")
        with TestClient(app, headers={"X-API-Key": key}) as c:
            for job in ("original", "verified"):
                r = c.get(f"/api/cloud/jobs/{job}/logs")
                self.assertEqual(r.json(), {"name": "simpletuner-agent", "run": run["id"]})
            for method, path in (
                ("get", "/api/agents/config"),
                ("get", "/api/cloud/jobs/other/logs"),
                ("post", "/api/admin/workers/other/update"),
                ("post", "/api/cloud/jobs/verified/retry"),
            ):
                self.assertEqual(getattr(c, method)(path).status_code, 403)
            with (
                patch.object(system, "_SHUTDOWN_IN_PROGRESS", False),
                patch.object(system, "_initiate_shutdown_sequence", new_callable=AsyncMock) as stop,
                patch("simpletuner.simpletuner_sdk.process_keeper.detach_training_processes") as detach,
            ):
                self.assertEqual(c.post("/api/system/shutdown", json={"stop_local_jobs": True}).status_code, 403)
                self.assertEqual(c.post("/api/system/shutdown", json={"stop_worker_jobs": True}).status_code, 403)
                self.assertEqual(c.post("/api/system/shutdown").status_code, 200)
                self.assertFalse(stop.await_args.args[0].stop_local_jobs)
                self.assertFalse(stop.await_args.args[0].stop_worker_jobs)
                detach.assert_called_once()
            self.store.progress(run["id"], "done", "completed")
            self.assertEqual(c.get("/api/cloud/jobs/original/logs").status_code, 401)

    def test_repair_routes_respect_api_key_scope_for_an_administrator(self):
        from simpletuner.simpletuner_sdk.server.routes.cloud.jobs import router as jobs
        from simpletuner.simpletuner_sdk.server.routes.workers import admin_router

        user = User(id=7, email="admin@example.com", username="admin", is_admin=True)
        key = APIKey(id=1, user_id=7, name="viewer", key_prefix="test", created_at="", scoped_permissions={"job.view.all"})
        app = FastAPI()
        app.include_router(admin_router)
        app.include_router(jobs, prefix="/api/cloud")

        @app.middleware("http")
        async def authenticated(request, call_next):
            request.scope["remote_access_auth"] = AuthContext(user=user, api_key=key, is_authenticated=True)
            return await call_next(request)

        with TestClient(app) as client:
            for method, route, body in [
                ("GET", "/api/admin/workers/worker/revision", None),
                ("POST", "/api/admin/workers/worker/update", {"branch": "fix", "expected_revision": "a" * 40}),
                ("POST", "/api/admin/workers/worker/resume", None),
                ("POST", "/api/cloud/jobs/failed/retry", {}),
            ]:
                with self.subTest(route=route):
                    self.assertEqual(client.request(method, route, json=body).status_code, 403)

    def test_easy_mode_ollama_catalog_matches_runner_and_reports_missing_service(self):
        app = FastAPI()
        app.include_router(router)
        user = User(id=3, email="admin@example.com", username="admin", is_admin=True)
        env = {"OLLAMA_HOST": "model-host:12345"}
        with (
            TestClient(app) as client,
            patch.dict(os.environ, env, clear=True),
            patch(
                "simpletuner.simpletuner_sdk.server.routes.agents.get_auth_context",
                return_value=AuthContext(user=user, is_authenticated=True, session_id="fixture"),
            ),
            patch("simpletuner.simpletuner_sdk.server.routes.agents.requests.get") as catalog,
        ):
            url = run_environment("http://localhost:8001", "token", "ollama")["CODEX_OSS_BASE_URL"]
            self.assertEqual(url, "http://model-host:12345/v1")
            path = "/api/agents/ollama/models"
            catalog.return_value.json.return_value = {"data": [{"id": "coder:small"}, {"id": "coder:large"}]}
            self.assertEqual(client.get(path).json(), {"models": ["coder:large", "coder:small"]})
            catalog.assert_called_once_with(url + "/models", timeout=(2, 4), allow_redirects=False)
            catalog.return_value.json.return_value = {"data": []}
            self.assertEqual(client.get(path).json(), {"models": []})
            catalog.side_effect = requests.ConnectionError()
            self.assertEqual(client.get(path).status_code, 503)

    def test_template_render_before_a_job_does_not_start_a_run(self):
        app = FastAPI()
        app.state.agent_store = self.store
        app.state.remote_access_origin = "https://agents.example.com"
        app.include_router(router)
        user = User(id=3, email="admin@example.com", username="admin", is_admin=True)
        env = self.root / "configs" / "example"
        env.mkdir(parents=True)
        (env / "config.json").write_text('{"report_to": "test-config-secret"}')
        template = self.store.save_template(
            AgentTemplate(name="Inspect", prompt="Inspect {config_name}, job {job_id}, event {event}, run {run_id}")
        )
        url = f"/api/agents/templates/{template['id']}/render"
        installation = install_info()
        popen = subprocess.Popen

        def inspect_revision(args, **kwargs):
            self.assertEqual(args, ["git", "-C", installation["workspace"], "rev-parse", "HEAD"])
            return popen(args, **kwargs)

        with (
            TestClient(app) as client,
            patch(
                "simpletuner.simpletuner_sdk.server.routes.agents.get_auth_context",
                return_value=AuthContext(user=user, is_authenticated=True, session_id="fixture"),
            ),
            patch.dict(os.environ, {"SIMPLETUNER_CONFIG_DIR": str(env.parent)}),
            patch("subprocess.Popen", side_effect=inspect_revision),
            patch("asyncio.create_subprocess_exec", side_effect=AssertionError("Preview must not launch a harness")),
            patch("secrets.token_urlsafe", side_effect=AssertionError("Preview must not issue a credential")),
        ):
            response = client.post(url, json={"environment": "example"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            body = response.json()
            self.assertEqual(body["template_id"], template["id"])
            self.assertEqual(body["environment"], "example")
            self.assertIsNone(body["job_id"])
            self.assertIn("Inspect example, job None, event manual, run <preview>", body["prompt"])
            self.assertIn('"api_url": "https://agents.example.com"', body["prompt"])
            self.assertIn('"attempt": null', body["prompt"])
            self.assertIn('"wait_wake": null', body["prompt"])
            self.assertIn(f'"install_revision": {json.dumps(installation["revision"])}', body["prompt"])
            self.assertIn(OUTCOME_INSTRUCTIONS, body["prompt"])
            self.assertNotIn("test-config-secret", body["prompt"])
            self.assertEqual(client.post(url, json={"environment": "../example"}).status_code, 422)
            self.assertEqual(
                client.post(url.replace(template["id"], "invalid"), json={"environment": "example"}).status_code, 404
            )
        self.assertFalse((env.parent / "default.json").exists())
        self.assertEqual(self.store.runs(), [])

    def test_template_render_scopes_jobs_and_reuses_runtime_context(self):
        app = FastAPI()
        app.state.agent_store = self.store
        app.include_router(router)
        user = User(id=3, email="admin@example.com", username="admin", is_admin=True)
        key = APIKey(
            id=1,
            user_id=3,
            name="viewer",
            key_prefix="test",
            created_at="",
            scoped_permissions={"admin.config", "job.view.own"},
        )
        template = self.store.save_template(AgentTemplate(name="Inspect", prompt="Inspect {job_id}: {provider} {status}"))
        self.job("owned", "failed", user_id=user.id, worker_ids=["worker-a"])
        self.job("not-owned", "failed", user_id=7)
        self.job("wrong-env", "failed", user_id=user.id, config_name="other")
        self.job("group-check", "failed", user_id=user.id, group_check=True)
        self.store.save_config(AgentConfig(enabled=True))
        prior = self.store.manual(template["id"], "owned")
        self.store.claim(prior["id"], "stag_previous")
        self.store.progress(
            prior["id"],
            "Previous attempt",
            "failed",
            outcome=Outcome(
                version=1,
                run_id=prior["id"],
                status="failed",
                summary="Previous attempt",
                original_failure_passed=False,
                last_context="Prior notes",
                pull_request=None,
                commit=None,
            ),
        )
        before = self.store.runs()
        url = f"/api/agents/templates/{template['id']}/render"
        with (
            TestClient(app) as client,
            patch(
                "simpletuner.simpletuner_sdk.server.routes.agents.get_auth_context",
                return_value=AuthContext(user=user, api_key=key, is_authenticated=True),
            ),
        ):
            for job_id in ("not-owned", "wrong-env", "group-check", "missing"):
                with self.subTest(job_id=job_id):
                    self.assertEqual(client.post(url, json={"environment": "example", "job_id": job_id}).status_code, 404)
            response = client.post(url, json={"environment": "example", "job_id": "owned"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["job_id"], "owned")
            prompt = response.json()["prompt"]
            self.assertIn("Inspect owned: worker failed", prompt)
            self.assertIn('"worker_ids": ["worker-a"]', prompt)
            self.assertIn('"attempt": 2', prompt)
            self.assertIn('"last_context": "Prior notes"', prompt)
            self.assertIn(OUTCOME_INSTRUCTIONS, prompt)
            self.assertNotIn("stag_previous", prompt)
        self.assertEqual(self.store.runs(), before)

    def test_template_metadata_survives_legacy_edits_and_restart(self):
        app = FastAPI()
        app.state.agent_store = self.store
        app.include_router(router)
        user = User(id=3, email="admin@example.com", username="admin", is_admin=True)
        path = "/api/agents/templates"
        legacy = {"name": "Inspect", "prompt": "Inspect {job_id}"}
        with (
            TestClient(app) as client,
            patch(
                "simpletuner.simpletuner_sdk.server.routes.agents.get_auth_context",
                return_value=AuthContext(user=user, is_authenticated=True, session_id="fixture"),
            ),
        ):
            created = client.post(path, json={**legacy, "builtin": True, "description": "Read the logs"}).json()
            url = f"{path}/{created['id']}"
            retained = client.put(url, json=legacy).json()
            self.assertTrue(retained["builtin"])
            self.assertEqual(retained["description"], "Read the logs")
            changed = client.put(url, json={**legacy, "builtin": False, "description": ""}).json()
            self.assertFalse(changed["builtin"])
            self.assertEqual(changed["description"], "")
            client.put(f"{path}/job-repair", json={**legacy, "builtin": False}).raise_for_status()
            client.delete(f"{path}/job-repair").raise_for_status()
        AgentStore.reset_instance()
        self.assertEqual(AgentStore(self.store.get_database_path()).templates(), [changed])

    def test_existing_templates_gain_descriptions(self):
        preset = self.store.templates()[0]
        self.assertTrue(preset["description"])
        self.store.save_template(AgentTemplate(name="Other", prompt="Read {job_id}"))
        with self.store.transaction() as db:
            db.execute("UPDATE agent_templates SET data = json_remove(data, '$.description')")
        AgentStore.reset_instance()
        migrated = AgentStore(self.store.get_database_path()).templates()
        self.assertEqual(migrated[0], preset)
        self.assertEqual(migrated[1]["description"], "")

    def test_training_job_choices_match_environment_and_owner(self):
        self.job("old")
        for i in range(31):
            self.job(f"other-env-{i}", config_name="another")
        self.job("other-owner", user_id=2)
        self.job("group-check", group_check=True)
        self.job("new")
        self.assertEqual([job["job_id"] for job in self.store.training_jobs("example", 1)], ["new", "old"])
        self.assertEqual([job["job_id"] for job in self.store.training_jobs("example", None)], ["new", "other-owner", "old"])
        self.assertEqual(self.store.training_jobs("unused", None), [])

    def test_easy_mode_edits_only_the_failure_rule(self):
        app = FastAPI()
        app.state.agent_store = self.store
        app.include_router(router)
        user = User(id=3, email="admin@example.com", username="admin", is_admin=True)
        path = "/api/agents/templates/job-repair/failure-trigger"
        edited = AgentTemplate(
            name="Custom repair", description="Diagnose only", prompt="Diagnose {job_id}", events=["job.failed"]
        )
        with (
            TestClient(app) as client,
            patch(
                "simpletuner.simpletuner_sdk.server.routes.agents.get_auth_context",
                return_value=AuthContext(user=user, is_authenticated=True, session_id="fixture"),
            ),
        ):
            self.store.save_template(edited, "job-repair")
            res = client.patch(path, json={"enabled": True, "threshold": 4})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(
                res.json(), {**edited.model_dump(), "id": "job-repair", "builtin": True, "enabled": True, "threshold": 4}
            )
            edited.events = ["job.completed"]
            self.store.save_template(edited, "job-repair")
            self.assertEqual(client.patch(path, json={"enabled": True, "threshold": 1}).status_code, 409)
            self.assertFalse(self.store.templates()[0]["enabled"])
            self.assertEqual(client.patch(path, json={"enabled": True, "threshold": 0}).status_code, 422)

    def test_latest_unread_failure_acknowledges_only_displayed_version(self):
        app = FastAPI()
        app.state.agent_store = self.store
        app.include_router(router)
        user = User(id=7, email="admin@example.com", username="admin", is_admin=True)
        self.store.save_config(AgentConfig(enabled=True))
        self.job("original")
        self.job("other")

        def fail(job, summary):
            run = self.store.manual("job-repair", job)
            self.store.claim(run["id"], TOKEN_PREFIX + run["id"])
            outcome = Outcome.runner_failure(run["id"], summary)
            self.store.progress(run["id"], "", "failed", outcome=outcome)
            return run["id"]

        first = fail("original", "First failure")
        path = "/api/agents/runs"
        unread_path = path + "/unread-failure"
        with (
            TestClient(app) as client,
            patch(
                "simpletuner.simpletuner_sdk.server.routes.agents.get_auth_context",
                return_value=AuthContext(user=user, is_authenticated=True, session_id="fixture"),
            ),
        ):
            failure = client.get(path).json()["unread_failure"]
            self.assertEqual(failure["id"], first)
            self.assertEqual(failure["summary"], "First failure")
            unread = client.get(unread_path)
            self.assertEqual(unread.headers["Cache-Control"], "no-store")
            self.assertEqual(unread.json(), {"unread_failure": failure})
            details_url = f"{path}/{first}"
            details = client.get(details_url).json()
            self.assertEqual(details["failure_version"], failure["version"])
            self.assertIsNone(details["acknowledged_at"])
            second = fail("other", "Second failure")
            ack_url = details_url + "/acknowledge"
            self.assertEqual(client.post(ack_url, json={"version": "0" * 32}).status_code, 409)
            for _ in range(2):
                self.assertEqual(client.post(ack_url, json={"version": failure["version"]}).status_code, 204)
            self.assertIsNotNone(client.get(details_url).json()["acknowledged_at"])
            self.assertEqual(client.get(path).json()["unread_failure"]["id"], second)
            latest = client.get(path).json()["unread_failure"]
            self.assertEqual(client.get(unread_path).json(), {"unread_failure": latest})
            self.assertEqual(
                client.post(f"{path}/{second}/acknowledge", json={"version": latest["version"]}).status_code, 204
            )
            self.assertIsNone(client.get(path).json()["unread_failure"])
            self.assertEqual(client.get(unread_path).json(), {"unread_failure": None})
        AgentStore.reset_instance()
        self.assertIsNone(AgentStore(self.store.get_database_path()).unread_failure())

    def test_mark_all_read_includes_failures_beyond_the_history_page(self):
        queued = "c" * 32
        with self.store.transaction() as db:
            db.executemany(
                """INSERT INTO agent_runs(id, template_id, job_id, event, status, template, failure_version, acknowledged_at)
                   VALUES (?, 'job-repair', 'original', 'manual', ?, '{}', ?, ?)""",
                [(str(i), "failed", f"{i:032x}", None) for i in range(101)]
                + [("seen", "failed", "f" * 32, 1.0), (queued, "queued", None, None)],
            )
        app = FastAPI()
        app.state.agent_store = self.store
        app.include_router(router)
        user = User(id=7, email="admin@example.com", username="admin", is_admin=True)
        path = "/api/agents/runs"
        with (
            TestClient(app) as client,
            patch(
                "simpletuner.simpletuner_sdk.server.routes.agents.get_auth_context",
                return_value=AuthContext(user=user, is_authenticated=True, session_id="fixture"),
            ),
        ):
            self.assertTrue(client.get(path).json()["has_more"])
            for count in (101, 0):
                response = client.post(path + "/acknowledge-all")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"acknowledged": count, "unread_failure": None})
            self.assertEqual(self.store.run("seen")["acknowledged_at"], 1.0)
            self.assertIsNone(self.store.run(queued)["acknowledged_at"])
            self.assertIsNotNone(self.store.run("0")["acknowledged_at"])
            self.store.claim(queued, TOKEN_PREFIX + queued)
            self.store.progress(queued, "", "failed", outcome=Outcome.runner_failure(queued, "New failure"))
            self.assertEqual(client.get(path + "/unread-failure").json()["unread_failure"]["id"], queued)

    def test_clear_history_respects_run_status_archive_and_attempt_history(self):
        self.job("original")
        self.job("archive-job")
        self.store.save_config(AgentConfig(enabled=True, log_retention_jobs=1))
        archived = self.store.manual("job-repair", "archive-job")["id"]
        self.store.claim(archived, "archive")
        self.store.append_log(archived, "archived log")
        self.store.progress(archived, "archived preview", "completed")
        self.assertEqual(self.store.archive_completed_runs(), 1)
        completed = self.store.manual("job-repair", "original")["id"]
        self.store.claim(completed, "first")
        self.store.append_log(completed, "work finished")
        self.store.progress(completed, "success", "completed")
        failed = self.store.manual("job-repair", "original")["id"]
        self.store.claim(failed, "failed")
        self.store.append_log(failed, "failure log")
        self.store.progress(failed, "failure output", "failed", outcome=Outcome.runner_failure(failed, "Agent failed"))
        # Push both finished runs beyond the first history page.
        statuses = ["queued", "running", "waiting", "failed", "cancelled"] + ["queued"] * 95
        with self.store.transaction() as db:
            db.executemany(
                """INSERT INTO agent_runs(id, template_id, job_id, event, status, template)
                   VALUES (?, 'job-repair', 'original', 'manual', ?, '{}')""",
                [(str(i), status) for i, status in enumerate(statuses)],
            )

        app = FastAPI()
        app.state.agent_store = self.store
        app.include_router(router)
        admin = User(id=7, email="admin@example.com", username="admin", is_admin=True)
        with (
            TestClient(app) as client,
            patch(
                "simpletuner.simpletuner_sdk.server.routes.agents.get_auth_context",
                return_value=AuthContext(user=admin, is_authenticated=True, session_id="fixture"),
            ),
        ):
            path = "/api/agents/runs"
            for size in (0, 101):
                self.assertEqual(client.get(path, params={"page_size": size}).status_code, 422)
            history = client.get(path).json()
            self.assertTrue(history["has_completed"])
            self.assertNotIn(completed, [row["id"] for row in history["runs"]])
            result = client.post(path + "/clear-completed").json()
            self.assertEqual(result["cleared"], 1)
            self.assertFalse(result["has_completed"])
            self.assertEqual(result["runs"], history["runs"])
            self.assertEqual(client.post(path + "/clear-completed").json()["cleared"], 0)
            self.assertEqual(client.get(f"{path}/{completed}/log").status_code, 404)
            self.assertEqual(client.get(f"{path}/{completed}").json()["output"], "")
            self.store.append_log(completed, "late log")
            with self.store.transaction() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM agent_log_chunks WHERE run_id=?", (completed,)).fetchone())
            self.assertEqual([r["id"] for r in client.get(path + "?archived=true").json()["runs"]], [archived])
            self.assertEqual(client.get(f"{path}/{archived}/log").json()["text"], "archived log")
            self.assertEqual(client.get(f"{path}/{archived}").json()["output"], "archived preview")
            self.assertEqual(client.post(path + "/archive-completed").json()["archived"], 0)
            self.assertTrue(result["can_clear_history"])
            self.assertEqual(result["unread_failure"]["id"], failed)
            self.assertNotIn(failed, [row["id"] for row in result["runs"]])
            with self.store.transaction() as db:
                db.execute("UPDATE agent_runs SET status='completed' WHERE id='0'")
            cleared = client.post(path + "/clear-history", params={"page_size": 10}).json()
            self.assertEqual(cleared["cleared"], 3)
            self.assertEqual(len(cleared["runs"]), 10)
            self.assertFalse(cleared["can_clear_history"])
            self.assertIsNone(cleared["unread_failure"])
            self.assertEqual(client.get(f"{path}/{failed}/log").status_code, 404)
            self.assertEqual(client.get(f"{path}/{failed}").json()["output"], "")
            self.assertEqual(client.get(f"{path}/{archived}/log").json()["text"], "archived log")
            self.assertTrue(self.store.progress("1", "later", "completed"))
            self.assertEqual(client.post(path + "/clear-completed?archived=true").json()["cleared"], 1)
            self.assertEqual(client.get(f"{path}/{archived}/log").status_code, 404)
            self.assertEqual(client.get(path + "?archived=true").json()["runs"], [])
        attempt, _ = self.store.preview_job_context("original", "example", None)
        self.assertEqual(attempt, 3)
        AgentStore.reset_instance()
        reopened = AgentStore(self.store.get_database_path())
        self.assertTrue(reopened.has_current_runs("completed"))
        self.assertEqual(reopened.clear_run_history(), 1)
        self.assertEqual({r["id"] for r in reopened.runs()}, {str(i) for i in range(100)} - {"0", "1", "3"})

    def test_archive_lists_older_runs_and_respects_the_clear_scope(self):
        from simpletuner.simpletuner_sdk.server.routes.agents import archive_completed_runs, runs

        with self.store.transaction() as db:
            db.executemany(
                """INSERT INTO agent_runs(id, template_id, job_id, event, status, template)
                   VALUES (?, 'job-repair', 'original', 'manual', 'completed', '{}')""",
                [(str(i),) for i in range(101)],
            )
        first = runs(self.store, page_size=10)
        self.assertTrue(first["has_more"])
        self.assertEqual([r["id"] for r in first["runs"]], [str(i) for i in range(100, 90, -1)])
        last = runs(self.store, page=10, page_size=10)
        self.assertFalse(last["has_more"])
        self.assertEqual([r["id"] for r in last["runs"]], ["0"])
        result = archive_completed_runs(self.store, run_id="0", page_size=10)
        self.assertEqual(result["archived"], 1)
        self.assertEqual(result["runs"], first["runs"])
        self.assertFalse(runs(self.store, page=9, page_size=10)["has_more"])
        self.assertEqual([r["id"] for r in self.store.runs(archived=True)], ["0"])
        self.assertEqual(archive_completed_runs(self.store)["archived"], 100)
        first = runs(self.store, archived=True)
        self.assertTrue(first["has_more"])
        self.assertEqual(len(first["runs"]), 100)
        last = runs(self.store, archived=True, page=1)
        self.assertFalse(last["has_more"])
        self.assertEqual([row["id"] for row in last["runs"]], ["0"])
        self.assertEqual(self.store.clear_run_history(), 0)
        self.assertEqual(self.store.clear_run_history(archived=True), 101)

    def test_previously_hidden_runs_migrate_to_archive_with_their_log(self):
        self.job("original")
        self.store.save_config(AgentConfig(enabled=True))
        run_id = self.store.manual("job-repair", "original")["id"]
        self.store.claim(run_id, "test-token")
        self.store.append_log(run_id, "saved session")
        self.store.progress(run_id, "done", "completed")
        with self.store.transaction() as db:
            db.execute("DROP INDEX agent_run_history")
            db.execute("ALTER TABLE agent_runs DROP COLUMN history_state")
            db.execute("ALTER TABLE agent_runs ADD COLUMN history_cleared INTEGER NOT NULL DEFAULT 0")
            db.execute("UPDATE agent_runs SET history_cleared=1 WHERE id=?", (run_id,))
        AgentStore.reset_instance()
        store = AgentStore(self.store.get_database_path())
        self.assertEqual(store.runs(), [])
        self.assertEqual([r["id"] for r in store.runs(archived=True)], [run_id])
        self.assertEqual(store.session_log(run_id, 0, 10)["text"], "saved session")

    def test_legacy_runs_get_attempts_without_fabricating_outcomes(self):
        self.store.save_config(AgentConfig(enabled=True))
        self.job("original")
        first = self.store.manual("job-repair", "original")["id"]
        self.store.claim(first, "first")
        self.store.progress(first, "legacy output", "failed")
        second = self.store.manual("job-repair", "original")["id"]
        self.store.claim(second, "second")
        self.store.progress(second, "legacy output", "completed")
        unused = self.store.manual("job-repair", "original")["id"]
        self.store.save_config(AgentConfig(enabled=False))
        self.store.save_config(AgentConfig(enabled=True))
        with self.store.transaction() as db:
            db.execute("DROP INDEX agent_run_unread")
            db.execute("DROP INDEX agent_run_job_attempt")
            for field in ("attempt", "outcome", "failure_version", "acknowledged_at"):
                db.execute(f"ALTER TABLE agent_runs DROP COLUMN {field}")
        AgentStore.reset_instance()
        store = AgentStore(self.store.get_database_path())
        self.assertEqual(store.run(first)["attempt"], 1)
        self.assertEqual(store.run(first)["output"], "legacy output")
        self.assertIsNone(store.run(first)["outcome"])
        self.assertIsNone(store.unread_failure())
        self.assertEqual(store.run(second)["attempt"], 2)
        self.assertIsNone(store.run(unused)["attempt"])
        third = store.manual("job-repair", "original")["id"]
        self.assertEqual(store.claim(third, "third")["attempt"], 3)

    def test_runner_failures_and_dead_leases_create_structured_warnings(self):
        self.store.save_config(AgentConfig(enabled=True))
        self.job("original")
        first = self.store.manual("job-repair", "original")["id"]
        self.store.launch_failed(first, "Unable to spawn")
        self.assertEqual(self.store.unread_failure()["id"], first)
        second = self.store.manual("job-repair", "original")["id"]
        self.store.claim(second, TOKEN_PREFIX + second)
        with self.store.transaction() as db:
            db.execute("UPDATE agent_runs SET touched=0 WHERE id=?", (second,))
        self.assertIsNone(self.store.next_run())
        self.assertIn("stopped responding", self.store.run(second)["outcome"]["summary"])
        self.assertEqual(self.store.unread_failure()["id"], second)
        self.assertFalse(self.store.progress(second, "late output", "completed"))
        self.assertIn("stopped responding", self.store.run(second)["output"])

    def test_missing_final_report_and_stderr_cannot_mark_run_successful(self):
        self.job("original")
        script = self.root / "stderr.py"
        script.write_text(
            "import json,sys\n"
            "run=json.loads(sys.argv[1].split('SimpleTuner runtime context (data):\\n')[1].splitlines()[0])\n"
            "print(json.dumps(dict(version=1,run_id=run['run_id'],status='success',summary='Fixture',"
            "original_failure_passed=True,last_context=None,pull_request=None,commit=None)),file=sys.stderr)\n"
        )
        self.store.save_config(
            AgentConfig(enabled=True, backend="custom", binary=sys.executable, arguments=f'"{script}" "{{template}}"')
        )
        run_id = self.store.manual("job-repair", "original")["id"]
        asyncio.run(execute(self.store, run_id, "http://localhost:8001"))
        result = self.store.run(run_id)
        self.assertEqual(result["status"], "failed")
        self.assertIn("did not return a valid final", result["output"])
        self.assertEqual(self.store.unread_failure()["id"], run_id)

    def test_configuration_requires_an_administrator(self):
        user = User(id=2, email="user@example.com", username="user")
        app = FastAPI()
        app.state.agent_store = self.store
        app.include_router(router)
        with (
            TestClient(app) as c,
            patch(
                "simpletuner.simpletuner_sdk.server.routes.agents.get_auth_context",
                return_value=AuthContext(user=user, is_authenticated=True, session_id="fixture"),
            ),
        ):
            self.assertEqual(c.get("/api/agents/config").status_code, 403)
            self.assertEqual(c.get("/api/agents/launcher").status_code, 403)
            self.assertEqual(
                c.put("/api/agents/launcher", json={"visible": False, "destination": "interact"}).status_code,
                403,
            )
            user.is_admin = True
            self.assertEqual(c.get("/api/agents/config").status_code, 200)
            self.assertEqual(
                c.put("/api/agents/config", json={"enabled": True}, headers={"Origin": "https://other.invalid"}).status_code,
                403,
            )

    def test_session_log_retains_distinct_jobs_and_keeps_run_history(self):
        self.store.save_config(AgentConfig(enabled=True, log_retention_jobs=2))

        def complete(job_id):
            run_id = self.store.manual("job-repair", job_id)["id"]
            self.store.claim(run_id, run_id)
            self.store.append_log(run_id, job_id)
            self.store.progress(run_id, "preview", "completed")
            return run_id

        for job_id in ("first", "second", "third"):
            self.job(job_id)

        first = complete("first")
        second = complete("second")
        first_again = complete("first")
        third = complete("third")
        self.assertEqual(self.store.session_log(second, 0, 1)["retention"], "expired")
        for run_id in (first, first_again, third):
            self.assertEqual(self.store.session_log(run_id, 0, 1)["retention"], "retained")
        self.assertEqual(len(self.store.runs()), 4)

        self.store.save_config(AgentConfig(enabled=True, log_retention_jobs=1))
        self.assertEqual(self.store.session_log(first, 0, 1)["retention"], "expired")
        self.assertEqual(self.store.session_log(first_again, 0, 1)["text"], "")
        self.assertEqual(self.store.run(first)["output"], "preview")
        second_again = complete("second")
        self.assertEqual(self.store.session_log(second, 0, 1)["retention"], "expired")
        self.assertEqual(self.store.session_log(second_again, 0, 1)["text"], "second")

    def test_session_log_schema_upgrade_preserves_legacy_run_details(self):
        self.store.save_config(AgentConfig(enabled=True))
        self.job("original")
        run_id = self.store.manual("job-repair", "original")["id"]
        self.store.claim(run_id, "stag_old")
        self.store.progress(run_id, "original output", "completed")
        with self.store.transaction() as db:
            db.execute("UPDATE agent_config SET data=json_remove(data,'$.log_retention_jobs')")
            db.execute("DROP TABLE agent_log_chunks")
            db.execute("DROP TABLE agent_log_sessions")
        db_path = self.store.get_database_path()
        AgentStore.reset_instance()
        restarted = AgentStore(db_path)
        self.assertEqual(restarted.config()["log_retention_jobs"], 20)
        self.assertEqual(restarted.run(run_id)["output"], "original output")
        self.assertEqual(restarted.session_log(run_id, 0, 1)["retention"], "not_recorded")

    def test_session_log_api_paginates_running_output_and_requires_admin(self):
        self.store.save_config(AgentConfig(enabled=True))
        self.job("original")
        run_id = self.store.manual("job-repair", "original")["id"]
        app = FastAPI()
        app.state.agent_store = self.store
        app.include_router(router)
        user = User(id=2, email="user@example.com", username="user")
        with (
            TestClient(app) as c,
            patch(
                "simpletuner.simpletuner_sdk.server.routes.agents.get_auth_context",
                return_value=AuthContext(user=user, is_authenticated=True, session_id="fixture"),
            ),
        ):
            path = f"/api/agents/runs/{run_id}/log"
            self.assertEqual(c.get(path).status_code, 403)
            user.is_admin = True
            [run] = c.get("/api/agents/runs").json()["runs"]
            self.assertEqual(run["id"], run_id)
            self.assertEqual(run["config_name"], "example")
            self.assertEqual(run["created_at"], self.store.run(run_id)["created_at"])
            self.assertEqual(c.get("/api/agents/runs/unknown/log").status_code, 404)
            self.assertEqual(c.get(path, params={"limit": 65}).status_code, 422)
            response = c.get(path)
            self.assertEqual(response.headers["cache-control"], "no-store")
            queued = response.json()
            self.assertEqual((queued["status"], queued["text"]), ("queued", ""))
            self.store.claim(run_id, "stag_fixture")
            self.store.append_log(run_id, '{"type":')
            self.store.append_log(run_id, '"event"}\ntext')
            page = c.get(path, params={"limit": 1}).json()
            self.assertEqual(page["retention"], "retained")
            self.assertEqual(page["status"], "running")
            self.assertEqual(page["text"], '{"type":')
            self.assertTrue(page["has_more"])
            self.assertFalse(page["starts_mid_line"])
            last = c.get(path, params={"after": page["cursor"], "limit": 1}).json()
            self.assertEqual(last["text"], '"event"}\ntext')
            self.assertFalse(last["has_more"])
            self.assertTrue(last["starts_mid_line"])
            self.store.append_log(run_id, " and final partial line")
            self.store.progress(run_id, "done", "failed")
            final = c.get(path, params={"after": last["cursor"]}).json()
            self.assertEqual(final["text"], " and final partial line")
            self.assertEqual(final["status"], "failed")

    def test_session_log_preserves_full_output_and_redacts_independent_streams(self):
        script = self.root / "full_output.py"
        script.write_text(
            "import json,os,sys,time\n"
            "prompt = sys.argv[1]\n"
            "context = json.loads(prompt.split('SimpleTuner runtime context (data):\\n')[1].splitlines()[0])\n"
            "secret = os.environ['SIMPLETUNER_AGENT_CREDENTIAL'].encode()\n"
            "os.write(2, b'stderr start: ' + secret[:6])\n"
            "time.sleep(0.1)\n"
            'os.write(1, b\'{"type":"event"}\\n\')\n'
            "for _ in range(20):\n"
            "    os.write(1, b'A' * 4096)\n"
            "os.write(1, b'\\nstdout after payload\\n')\n"
            "os.write(2, secret[6:] + b'\\nstderr final partial line')\n"
            "report = dict(version=1,run_id=context['run_id'],status='success',summary='Checked',"
            "original_failure_passed=None,last_context=None,pull_request=None,commit=None)\n"
            "print(json.dumps(report))\n"
        )
        self.store.save_config(
            AgentConfig(enabled=True, backend="custom", binary=sys.executable, arguments=f'"{script}" "{{template}}"')
        )
        self.job("original")
        template = self.store.save_template(AgentTemplate(name="Inspect", prompt="Inspect {job_id}"))
        run_id = self.store.manual(template["id"], "original")["id"]
        with patch(
            "simpletuner.simpletuner_sdk.server.services.agents.runner.secrets.token_urlsafe", return_value="fixturekey"
        ):
            asyncio.run(execute(self.store, run_id, "http://localhost:8001"))
        db_path = self.store.get_database_path()
        AgentStore.reset_instance()
        reopened = AgentStore(db_path)
        result = reopened.run(run_id)
        self.assertEqual(result["outcome"]["status"], "success")
        self.assertNotIn('{"type":', result["output"])
        cursor, output = 0, []
        while True:
            page = reopened.session_log(run_id, cursor, 3)
            output.append(page["text"])
            if not page["has_more"]:
                break
            self.assertGreater(page["cursor"], cursor)
            cursor = page["cursor"]
        self.assertEqual(page["status"], "completed")
        transcript = "".join(output)
        # The two pipes may interleave, but output from each pipe remains in order.
        self.assertEqual(transcript.count("A"), 4096 * 20)
        self.assertLess(transcript.index('{"type":"event"}'), transcript.index("stdout after payload"))
        self.assertLess(transcript.index("stderr start:"), transcript.index("stderr final partial line"))
        self.assertIn("[redacted]\nstderr final partial line", transcript)
        self.assertNotIn(TOKEN_PREFIX, transcript)
        self.assertNotIn("xturekey", transcript)


class SessionRedactorTest(unittest.TestCase):
    def test_all_boundaries_preserve_utf8_and_hide_credentials(self):
        from simpletuner.simpletuner_sdk.server.services.agents.session_output import SessionRedactor

        env = {
            "GITHUB_TOKEN": "fixture-credential",
            "HTTPS_PROXY": "http://user:pa%40ss@example.com",
            "SIMPLETUNER_AGENT_CREDENTIAL": "stag_split_token",
        }
        transcript = "start 😀\nfixture-credential stag_split_token ghp_someOtherToken pa%40ss pa@ss\nno newline".encode()
        expected = "start 😀\n[redacted] [redacted] [redacted] [redacted] [redacted]\nno newline"
        for split in range(len(transcript)):
            with self.subTest(split=split):
                redact = SessionRedactor(env)
                text = redact.feed(transcript[:split]) + redact.feed(transcript[split:]) + redact.feed(b"", final=True)
                self.assertEqual(text, expected)
        redact = SessionRedactor(env)
        result = "".join(redact.feed(bytes([byte])) for byte in transcript) + redact.feed(b"", final=True)
        self.assertEqual(result, expected)

    def test_unambiguous_partial_line_is_ready_before_eof(self):
        from simpletuner.simpletuner_sdk.server.services.agents.session_output import SessionRedactor

        redact = SessionRedactor({"GITHUB_TOKEN": "fixture-credential"})
        self.assertEqual(redact.feed(b"short output"), "short output")
        self.assertEqual(redact.feed(b" line fixture-"), " line ")
        self.assertEqual(redact.feed(b"credential"), "[redacted]")

    def test_redacts_a_credential_truncated_at_eof(self):
        from simpletuner.simpletuner_sdk.server.services.agents.session_output import SessionRedactor

        redact = SessionRedactor({"GITHUB_TOKEN": "fixture-credential"})
        self.assertEqual(redact.feed(b"log: fixture-cred", final=True), "log: [redacted]")


class FinalResponseTest(unittest.TestCase):
    def setUp(self):
        self.run_id = "a" * 32
        self.report = dict(
            version=1,
            run_id=self.run_id,
            status="success",
            summary="Checked",
            original_failure_passed=True,
            last_context="Next: inspect tests/example.py.",
            pull_request="https://github.com/example/repo/pull/3",
            commit="c" * 40,
        )

    def parse(self, backend, *events):
        response = FinalResponse(backend)
        data = "\n".join(event if isinstance(event, str) else json.dumps(event) for event in events).encode()
        for offset in range(0, len(data), 13):
            response.feed(data[offset : offset + 13])
        return response.outcome(self.run_id, lambda msg: msg.replace("fixture-secret", "[redacted]"))

    def test_native_final_responses_ignore_tool_results_and_require_terminal_events(self):
        payload = json.dumps(self.report)
        codex = {"type": "item.completed", "item": {"type": "agent_message", "text": payload}}
        for backend in ("codex", "ollama"):
            with self.subTest(backend=backend):
                self.assertEqual(self.parse(backend, codex, {"type": "turn.completed"}).summary, "Checked")
                self.assertIsNone(self.parse(backend, codex, {"type": "turn.failed"}))
                self.assertIsNone(
                    self.parse(
                        backend,
                        codex,
                        {"type": "item.completed", "item": {"type": "command_execution", "aggregated_output": payload}},
                        {"type": "turn.completed"},
                    )
                )
        claude = {"type": "result", "subtype": "success", "is_error": False, "result": payload}
        self.assertEqual(self.parse("claude", self.report, claude).summary, "Checked")
        self.assertIsNone(self.parse("claude", {**claude, "is_error": True}))
        gemini = (
            {"type": "message", "role": "assistant", "content": payload[:10], "delta": True},
            {"type": "message", "role": "assistant", "content": payload[10:], "delta": True},
        )
        terminal = {"type": "result", "status": "success"}
        self.assertEqual(self.parse("gemini", *gemini, terminal).summary, "Checked")
        self.assertIsNone(self.parse("gemini", *gemini, {"type": "tool_result", "output": payload}, terminal))
        opencode = {"type": "text", "part": {"text": payload}}
        self.assertEqual(
            self.parse("opencode", opencode, {"type": "step_finish", "part": {"reason": "stop"}}).summary, "Checked"
        )
        self.assertIsNone(self.parse("opencode", opencode, {"type": "step_finish", "part": {"reason": "tool-calls"}}))

    def test_custom_requires_the_final_report_and_validates_fields(self):
        self.assertEqual(self.parse("custom", "thinking", self.report).commit, "c" * 40)
        self.assertIsNone(self.parse("custom", self.report, "still working"))
        self.assertIsNone(self.parse("custom", self.report, {"type": "tool_result"}))
        self.assertIsNone(
            self.parse("custom", json.dumps(self.report).replace('"version": 1', '"version": 1, "version": 1'))
        )
        for change in (
            {"run_id": "b" * 32},
            {"version": True},
            {"status": "green"},
            {"original_failure_passed": False},
            {"pull_request": "https://me:secret@github.com/example/repo/pull/1"},
            {"commit": "short"},
            {"summary": "fixture-secret"},
            *({"last_context": "Check " + path} for path in ("/private/file", "~/file", "C:\\private\\file")),
        ):
            with self.subTest(change=change):
                self.assertIsNone(self.parse("custom", {**self.report, **change}))

    def test_wait_must_be_final_and_cannot_carry_credentials(self):
        wait = dict(type="wait_for_event", event="job.completed", timeout_seconds=10)
        self.assertIsInstance(self.parse("custom", "thinking", wait), WaitForEventAction)
        self.assertIsNone(self.parse("custom", wait, "still working"))
        for change in ({"event": "job.deleted"}, {"timeout_seconds": True}, {"context": "fixture-secret"}):
            with self.subTest(change=change):
                self.assertIsNone(self.parse("custom", {**wait, **change}))
        message = {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(wait)}}
        self.assertIsNone(self.parse("codex", message, {"type": "turn.failed"}))
        self.assertIsInstance(self.parse("codex", message, {"type": "turn.completed"}), WaitForEventAction)
