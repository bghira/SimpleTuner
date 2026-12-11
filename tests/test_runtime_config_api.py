import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from fastapi import HTTPException
from pydantic import ValidationError

from simpletuner.cli import create_parser, runtime_config
from simpletuner.helpers.training.runtime_config.journal import RuntimeJournal
from simpletuner.simpletuner_sdk import process_keeper
from simpletuner.simpletuner_sdk.server.routes import training
from simpletuner.simpletuner_sdk.server.services import runtime_config_service as service


class RuntimeApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(service, "journal_path", return_value=Path(root) / "test.db"))
        self.job = SimpleNamespace(is_terminal=False, user_id=5)
        self.user = SimpleNamespace(id=5, has_permission=lambda key: key == "job.submit")
        self.enterContext(
            patch.object(service, "get_job_repository", return_value=SimpleNamespace(get=AsyncMock(return_value=self.job)))
        )
        self.enterContext(
            patch.object(process_keeper, "list_processes", return_value={"job": {"alive": True, "status": "running"}})
        )
        env = service.launch_environment("job")
        self.execution = env["SIMPLETUNER_RUNTIME_EXECUTION"]
        self.journal = self.enterContext(closing(RuntimeJournal(env["SIMPLETUNER_RUNTIME_CONFIG_DB"], self.execution)))
        self.journal.publish({"revision": 0, "settings": {}})

    def change(self, **changes):
        return service.RuntimePatch(expected_revision=0, execution_id=self.execution, changes=changes)

    async def test_queued_applied_duplicate_stale_and_history(self):
        update = self.change(checkpointing_steps=10)
        response = await training.update_runtime_settings("job", update, self.user)
        self.assertEqual(response["status"], "queued")
        self.assertEqual(self.journal.receive()["changes"], {"checkpoint_step_interval": 10})
        self.assertEqual(await service.submit("job", update, self.user), response)
        result = dict(request_id=response["request_id"], status="applied", revision=1, global_step=6)
        self.journal.complete(result, {"revision": 1, "settings": {}})
        self.assertIsNone(self.journal.receive())
        self.assertEqual((await training.runtime_settings("job", self.user))["revision"], 1)
        self.assertEqual((await service.submit("job", update, self.user))["status"], "applied")
        with self.assertRaises(HTTPException) as conflict:
            await service.submit("job", self.change(validation_steps=5), self.user)
        self.assertEqual(conflict.exception.status_code, 409)
        self.job.is_terminal = True
        self.assertEqual(len(await training.runtime_history("job", self.user)), 1)
        self.assertEqual((await training.runtime_change("job", response["request_id"], self.user))["actor"], 5)
        with self.assertRaises(HTTPException):
            await training.runtime_settings("job", self.user)

    async def test_finished_job_cannot_confirm_a_late_request(self):
        queued = await service.submit("job", self.change(validation_steps=5), self.user)
        key = queued["request_id"]
        self.assertEqual((await training.runtime_change("job", key, self.user))["status"], "queued")
        self.job.is_terminal = True
        result = await training.runtime_change("job", key, self.user)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["request_id"], key)
        self.assertEqual(await training.runtime_history("job", self.user), [result])

    async def test_unauthorized_and_unsupported(self):
        with self.assertRaises(ValidationError):
            self.change(validation_steps=True)
        with self.assertRaises(HTTPException) as error:
            await service.submit("job", self.change(train_batch_size=4), self.user)
        self.assertEqual(error.exception.status_code, 422)
        self.user.id = 6
        for active in [True, False]:
            with self.assertRaises(HTTPException) as error:
                await service.open_journal("job", self.user, active=active)
            self.assertEqual(error.exception.status_code, 404)

    async def test_old_execution_never_consumes_new_commands(self):
        await service.submit("job", self.change(checkpointing_steps=10), self.user)
        service.launch_environment("job")
        self.assertIsNone(self.journal.receive())
        self.assertEqual(self.journal.history()[0]["status"], "unknown")
        with self.assertRaises(ValueError):
            self.journal.publish({"revision": 2})


class RuntimeCliTests(unittest.TestCase):
    def test_json_stdout_is_parseable_through_cli_exit(self):
        program = """
from simpletuner.cli import main, runtime_config
runtime_config.cloud_api_request = lambda *args, **kwargs: [{"status": "applied"}]
raise SystemExit(main())
"""
        stdout = subprocess.check_output(
            [sys.executable, "-c", program, "jobs", "config", "history", "abc", "--format", "json"], text=True
        )
        self.assertEqual(json.loads(stdout), [{"status": "applied"}])

    def test_wait_for_acknowledgement(self):
        args = create_parser().parse_args("jobs config set abc checkpoint_step_interval=10 --dry-run".split())
        api = Mock(
            side_effect=[
                {"revision": 1, "execution_id": "run"},
                {"status": "queued"},
                {"status": "validated", "request_id": "a", "revision": 1, "global_step": 24},
            ]
        )
        with patch.object(runtime_config, "cloud_api_request", api), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(args.func(args), 0)
        self.assertIn("a validated revision 1 step 24", output.getvalue())
        self.assertEqual(api.call_count, 3)
        self.assertTrue(api.call_args_list[1].args[2]["dry_run"])
        self.assertEqual(api.call_args_list[1].args[2]["changes"], {"checkpoint_step_interval": 10})

    def test_unknown_outcome_is_not_success(self):
        args = create_parser().parse_args("jobs config set abc validation_steps=10 --format json".split())
        for responses in (
            [TimeoutError()],
            [runtime_config.CloudAPIError("timed out")],
            [{"status": "queued"}, runtime_config.CloudAPIError("disconnected")],
        ):
            api = Mock(side_effect=[{"revision": 0, "execution_id": "run"}, *responses])
            with (
                self.subTest(responses=responses),
                patch.object(runtime_config, "cloud_api_request", api),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(args.func(args), 1)
                result = json.loads(output.getvalue())
                self.assertEqual(result["status"], "unknown")
                self.assertEqual(result["request_id"], api.call_args_list[1].args[2]["request_id"])
                self.assertIn("history", result["error"])

    def test_server_conflict_is_not_a_timeout(self):
        args = create_parser().parse_args("jobs config set abc validation_steps=10 --format json".split())
        api = Mock(
            side_effect=[{"revision": 0, "execution_id": "run"}, runtime_config.CloudAPIError("Already pending", 409)]
        )
        with patch.object(runtime_config, "cloud_api_request", api), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(args.func(args), 1)
        result = json.loads(output.getvalue())
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["error"], "Already pending")
