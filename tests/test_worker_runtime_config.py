import json
import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import HTTPException

from simpletuner.helpers.training.runtime_config import RuntimeConfigController
from simpletuner.helpers.training.runtime_config.journal import RuntimeJournal, connect_controller
from simpletuner.simpletuner_sdk.server.routes import workers
from simpletuner.simpletuner_sdk.server.services import runtime_config_service as service
from tests.test_runtime_config import trainer


class WorkerRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(service, "journal_path", return_value=self.root / "job.db"))
        self.job = SimpleNamespace(is_terminal=False, metadata={"worker_id": "leader"})
        self.enterContext(
            patch.object(service, "get_job_repository", return_value=SimpleNamespace(get=AsyncMock(return_value=self.job)))
        )
        self.worker = SimpleNamespace(current_job_id="job", worker_id="leader")
        self.event = {"job_id": "job"}
        self.enterContext(patch.object(workers, "runtime_config_workers", {"leader"}))
        service.prepare_worker_runtime(self.event, ["leader"])

    def test_mixed_agent_versions_do_not_advertise(self):
        event = {"job_id": "other"}
        service.prepare_worker_runtime(event, ["leader", "old"])
        self.assertNotIn("runtime_execution", event)

    async def test_cloudflare_runtime_uses_the_same_journal_and_report_route(self):
        from simpletuner.helpers.training.runtime_config.relay import RuntimeRelay
        from simpletuner.simpletuner_sdk.server.services.cloudflare_relay_bridge import CloudflareRelayBridge
        from simpletuner.worker_agent import WorkerConfig

        config = WorkerConfig(
            "", "token", "test", transport="cloudflare", relay_url="https://relay.test", relay_token="secret"
        )
        relay = RuntimeRelay(self.root / "worker.sqlite", self.event["runtime_execution"], "job", config)
        self.assertEqual(relay.url, "https://relay.test/api/workers/job/job/runtime-config")
        self.assertEqual(relay.headers, {"X-Worker-Token": "token", "X-Relay-Token": "secret"})
        ctrl = RuntimeConfigController(trainer())
        with patch.object(workers, "validate_worker_token", return_value=self.worker):
            code, reply = await CloudflareRelayBridge()._worker_request(
                {
                    "path": "job/job/runtime-config",
                    "worker_token": "token",
                    "body": {"execution_id": relay.execution, "snapshot": ctrl.snapshot(), "result": None},
                }
            )
        self.assertEqual((code, reply), (200, {"request": None}))

    async def test_remote_ack_reconnect_and_replacement(self):
        ctrl = RuntimeConfigController(trainer())
        execution = self.event["runtime_execution"]

        async def report(result=None):
            data = service.RuntimeReport(execution_id=execution, snapshot=ctrl.snapshot(), result=result)
            return await service.worker_report("job", self.worker, data)

        self.assertEqual(await report(), {"request": None})
        req = {
            "execution_id": execution,
            "expected_revision": 0,
            "changes": {"checkpoint_step_interval": 7},
            "request_id": str(uuid4()),
            "dry_run": False,
        }
        with closing(RuntimeJournal(self.root / "job.db")) as journal:
            journal.enqueue(req, 8)
        self.assertEqual((await report())["request"], req)
        self.worker.current_job_id = "other"
        with self.assertRaises(HTTPException):
            await report()
        self.worker.current_job_id = "job"
        result = ctrl.execute(req, 14)
        self.assertIsNone((await report(result))["request"])
        self.assertIsNone((await report(result))["request"])
        service.prepare_worker_runtime(self.event, ["leader"])
        with self.assertRaises(HTTPException):
            await report(result)
        recovered = RuntimeConfigController(trainer())
        recovered.trainer.accelerator = SimpleNamespace(is_main_process=True, num_processes=1)
        env = dict(
            SIMPLETUNER_RUNTIME_EXECUTION=self.event["runtime_execution"],
            SIMPLETUNER_RUNTIME_CONFIG_DB=str(self.root / "job.db"),
            SIMPLETUNER_RUNTIME_RECOVERY=json.dumps(self.event["runtime_recovery"]),
        )
        with patch.dict(os.environ, env):
            connect_controller(recovered)
            self.assertEqual(recovered.snapshot(), ctrl.snapshot())
            recovered.channel.close()
