import asyncio
import json
import os
import unittest
from argparse import ArgumentTypeError, Namespace
from contextlib import chdir
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from fastapi import HTTPException

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.routes import workers
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
from simpletuner.simpletuner_sdk.server.services.worker_checkpoint_service import advance_worker_lifetime
from simpletuner.simpletuner_sdk.server.services.worker_credentials import hash_token
from simpletuner.simpletuner_sdk.server.services.worker_manager import WorkerManager
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository
from simpletuner.worker_agent import WorkerAgent, WorkerConfig
from simpletuner.worker_protocol import parse_worker_lifetime


class WorkerLifetimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.jobs = JobRepository(self.root / "jobs.db")
        self.hosts = WorkerRepository(self.root / "workers.db")
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=self.jobs,
            )
        )
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
                return_value=self.hosts,
            )
        )
        self.streams = self.enterContext(patch.object(workers, "worker_streams", {}))
        self.clock = self.enterContext(patch.object(workers, "datetime", wraps=datetime))
        self.now = datetime.now(timezone.utc)
        self.clock.now.return_value = self.now
        self.old_session = uuid4().hex
        self.new_session = uuid4().hex
        self.http_request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()), client=None, headers={})
        self.gpu_info = {
            "name": "A100",
            "count": 1,
            "accelerator": "cuda",
            "durable_worker_checkpoints": True,
            "worker_rollover_protocol": 1,
        }
        self.config = {
            "model_family": "flux",
            "train_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "--resume_from_checkpoint": "latest",
        }
        self.datasets = [{"id": "dataset", "type": "local"}]
        self.job = UnifiedJob(
            "run",
            JobType.LOCAL,
            "worker",
            "pending",
            "training",
            self.now.isoformat(),
            metadata={"config": self.config, "dataloader": self.datasets},
        )
        self.agent = WorkerAgent(WorkerConfig("https://orchestrator.example", "token", "host", True, max_lifetime=60))
        self.jobs_api = SimpleNamespace(get_job=self.jobs.get, update_job=self.jobs.update, list_jobs=self.jobs.list)
        self.manager = WorkerManager(self.hosts, self.jobs_api, Mock())
        self.worker_id = "worker"
        await self.hosts.create_worker(
            Worker(
                worker_id=self.worker_id,
                name="host",
                worker_type=WorkerType.PERSISTENT,
                status=WorkerStatus.CONNECTING,
                token_hash=hash_token("worker-token"),
                user_id=1,
            )
        )
        await self.jobs.add(self.job)

    async def register(self, session, uptime, *, hardware=None):
        await workers.register_worker(
            workers.WorkerRegistrationRequest(
                name="host",
                persistent=True,
                gpu_info=hardware or self.gpu_info,
                session_id=session,
                max_lifetime_seconds=60,
                worker_uptime_seconds=uptime,
            ),
            self.http_request,
            "worker-token",
        )
        return await self.hosts.get_worker(self.worker_id)

    async def start(self):
        host = await self.register(self.old_session, 0)
        stream = workers.WorkerStream(0, session_id=self.old_session)
        self.streams[self.worker_id] = stream
        self.assertTrue(await self.manager._dispatch_job_to_worker(self.job, host))
        launch = stream.get_nowait()
        self.assertEqual(launch["attempt"], 1)
        self.assertEqual(launch["worker_session_id"], self.old_session)
        self.agent._prepare_replay_inputs(launch, self.config.copy(), self.root)
        await self.jobs.record_worker_launch_input(self.job.job_id, self.worker_id, launch["launch_input"])
        return await self.hosts.get_worker(self.worker_id), stream, launch

    async def checkpoint(self, host, stream):
        self.clock.now.return_value = self.now + timedelta(seconds=60)
        await workers.worker_heartbeat(
            workers.HeartbeatRequest(
                worker_id=self.worker_id, status="busy", session_id=host.session_id, current_job_id=self.job.job_id
            ),
            "worker-token",
        )
        event = stream.get_nowait()
        self.assertEqual(event["type"], "job_manual_action")
        request_id = event["checkpoint_request_id"]
        return workers.DurableCheckpointReceipt(
            request_id=request_id,
            step=11,
            uri=f"s3://checkpoints/run/worker-checkpoints/{request_id}/checkpoint-11",
        )

    def test_cog_rollover_ignores_only_the_temporary_working_directory(self):
        def launch(session, *, cog=True, output="output/run", batch=2, devices="0"):
            config = {**self.config, "output_dir": output, "train_batch_size": batch}
            event = {"worker_session_id": session, "dataloader": self.datasets}
            env = {"SIMPLETUNER_COG_WORKER": "1" if cog else "0", "CUDA_VISIBLE_DEVICES": devices}
            with TemporaryDirectory() as root, chdir(root), patch.dict(os.environ, env):
                self.agent._prepare_replay_inputs(event, config, self.root)
                self.assertEqual(config["output_dir"], output)
            return event["launch_input"]["config_sha256"]

        original = launch(self.old_session)
        self.assertEqual(original, launch(self.new_session))
        self.assertNotEqual(original, launch(self.new_session, output="output/other"))
        self.assertNotEqual(original, launch(self.new_session, batch=4))
        self.assertNotEqual(original, launch(self.new_session, devices="1"))
        self.assertNotEqual(launch(None), launch(None))
        self.assertNotEqual(launch(self.old_session, cog=False), launch(self.new_session, cog=False))

    async def test_resume_same_job_only_from_committed_checkpoint_on_new_session(self):
        _, stream, launch = await self.start()
        self.clock.now.return_value = self.now + timedelta(seconds=45)
        reconnect = workers.WorkerRegistrationRequest(
            name="host",
            persistent=True,
            gpu_info=self.gpu_info,
            session_id=self.old_session,
            max_lifetime_seconds=60,
            worker_uptime_seconds=40,
            current_job_id=self.job.job_id,
        )
        await workers.register_worker(reconnect, self.http_request, "worker-token")
        host = await self.hosts.get_worker(self.worker_id)
        self.assertEqual(host.lifetime_deadline, self.now + timedelta(seconds=60))
        await advance_worker_lifetime(host, self.jobs, self.now + timedelta(seconds=59))
        self.assertTrue(stream.empty())

        receipt = await self.checkpoint(host, stream)
        # A new orchestrator process rebuilds the same drain command from persisted state.
        await advance_worker_lifetime(host, self.jobs, self.clock.now.return_value)
        self.assertEqual(stream.get_nowait()["checkpoint_request_id"], receipt.request_id.hex)
        await workers.return_durable_checkpoint(self.job.job_id, receipt, "worker-token")
        await advance_worker_lifetime(host, self.jobs, self.clock.now.return_value)
        pause = stream.get_nowait()
        self.assertEqual(pause["type"], "job_pause_for_restart")
        self.agent.session_id = self.old_session
        self.agent.current_job = launch
        with patch.object(self.agent, "_report_job_status", new=AsyncMock()) as report:
            await self.agent._handle_sse_line("data: " + json.dumps(pause))
            report.assert_not_awaited()
        self.assertIsNone(self.agent.current_job)

        await self.manager.reconcile_on_startup()
        same_host = await self.register(self.old_session, 60)
        self.assertEqual(same_host.current_job_id, self.job.job_id)
        self.assertEqual((await self.jobs.get(self.job.job_id)).attempt, 1)

        new_host = await self.register(self.new_session, 0)
        self.assertIsNone(new_host.current_job_id)
        pending = await self.jobs.get(self.job.job_id)
        self.assertEqual((pending.status, pending.attempt), ("pending", 2))
        self.assertEqual(pending.metadata["config"], self.config)
        replacement = workers.WorkerStream(0, session_id=self.new_session)
        self.streams[self.worker_id] = replacement
        self.assertTrue(await self.manager._dispatch_job_to_worker(pending, new_host))
        event = replacement.get_nowait()
        self.assertEqual(event["worker_session_id"], self.new_session)
        self.assertEqual(event["worker_resume"]["uri"], receipt.uri)
        self.assertEqual(event["config"], self.config)
        self.assertEqual(event["dataloader"], self.datasets)

        self.agent.session_id = self.new_session
        with (
            patch.object(self.agent, "_job_directory", return_value=self.root),
            patch.object(self.agent, "_report_job_status", new=AsyncMock()),
            patch("simpletuner.worker_agent.subprocess.Popen", side_effect=RuntimeError("launch intercepted")),
        ):
            with self.assertRaisesRegex(RuntimeError, "launch intercepted"):
                await self.agent._start_job(event)
        config = json.loads((self.root / "config.json").read_text())
        self.assertEqual(config["resume_from_checkpoint"], receipt.uri)
        self.assertNotIn("--resume_from_checkpoint", config)
        self.assertEqual(config["gradient_accumulation_steps"], 4)
        self.assertEqual(json.loads((self.root / "dataloader.json").read_text()), self.datasets)

        self.agent.current_job = None
        changed = {**event, "dataloader": [{"id": "changed", "type": "local"}]}
        with (
            patch.object(self.agent, "_job_directory", return_value=self.root),
            self.assertRaisesRegex(ValueError, "launch dataset could not be verified"),
        ):
            await self.agent._start_job(changed)

        with self.assertRaises(HTTPException) as stale:
            await workers.update_job_status(
                self.job.job_id, workers.JobStatusUpdate(status="failed"), "worker-token", self.old_session
            )
        self.assertEqual(stale.exception.status_code, 409)
        self.assertFalse(await self.jobs.update(self.job.job_id, {"status": "failed"}, expected_attempt=1))
        self.assertEqual((await self.jobs.get(self.job.job_id)).status, "running")
        self.assertFalse(
            await self.jobs.finish_worker_rollover(
                self.job.job_id,
                self.worker_id,
                1,
                self.old_session,
                self.now,
                incompatibility=None,
            )
        )

    async def test_lifetime_handoff_resumes_the_existing_managed_upload(self):
        host, stream, _ = await self.start()
        root = "s3://checkpoints/managed/run"
        target = {"kind": "s3", "checkpoints": True, "uri": root}
        await self.jobs.update(self.job.job_id, {"metadata": {"output_destination": target}})
        self.clock.now.return_value = self.now + timedelta(seconds=60)
        await advance_worker_lifetime(host, self.jobs, self.clock.now.return_value)
        event = stream.get_nowait()
        self.assertEqual(event["checkpoint_base_uri"], root)
        receipt = workers.DurableCheckpointReceipt(
            request_id=event["checkpoint_request_id"], step=11, uri=root + "/checkpoint-11"
        )
        await workers.return_durable_checkpoint(self.job.job_id, receipt, "worker-token")
        await self.register(self.new_session, 0)
        pending = await self.jobs.get(self.job.job_id)
        self.assertEqual((pending.status, pending.attempt), ("pending", 2))
        self.assertEqual(pending.metadata["worker_resume"]["uri"], receipt.uri)

    async def test_cancelled_job_is_not_requeued(self):
        host, stream, _ = await self.start()
        receipt = await self.checkpoint(host, stream)
        await workers.return_durable_checkpoint(self.job.job_id, receipt, "worker-token")
        await self.jobs.update(self.job.job_id, {"status": "cancelled"})
        await self.register(self.new_session, 0)
        final = await self.jobs.get(self.job.job_id)
        self.assertEqual((final.status, final.attempt), ("cancelled", 1))

    async def test_never_restarts_fresh_when_upload_has_not_committed(self):
        host, stream, _ = await self.start()
        await self.checkpoint(host, stream)
        await self.register(self.new_session, 0)
        final = await self.jobs.get(self.job.job_id)
        self.assertEqual((final.status, final.attempt), ("failed", 1))
        self.assertIn("without saving a durable checkpoint", final.error_message)

    async def test_only_one_replacement_can_claim_the_checkpoint(self):
        host, stream, _ = await self.start()
        receipt = await self.checkpoint(host, stream)
        await workers.return_durable_checkpoint(self.job.job_id, receipt, "worker-token")
        claimed = await asyncio.gather(
            *[
                self.jobs.finish_worker_rollover(
                    self.job.job_id, self.worker_id, 1, self.old_session, self.now, incompatibility=None
                )
                for _ in range(2)
            ]
        )
        self.assertCountEqual(claimed, [True, False])
        final = await self.jobs.get(self.job.job_id)
        self.assertEqual((final.status, final.attempt), ("pending", 2))

    async def test_declines_resume_on_a_changed_gpu_topology(self):
        host, stream, _ = await self.start()
        receipt = await self.checkpoint(host, stream)
        await workers.return_durable_checkpoint(self.job.job_id, receipt, "worker-token")
        await self.register(self.new_session, 0, hardware={**self.gpu_info, "count": 2})
        final = await self.jobs.get(self.job.job_id)
        self.assertEqual(final.status, "failed")
        self.assertEqual(final.error_message, "Worker GPU topology changed.")

    async def test_older_agent_cannot_consume_the_pending_resume(self):
        host, stream, _ = await self.start()
        receipt = await self.checkpoint(host, stream)
        await workers.return_durable_checkpoint(self.job.job_id, receipt, "worker-token")
        with self.assertRaises(HTTPException) as rejected:
            await workers.register_worker(
                workers.WorkerRegistrationRequest(
                    name="host",
                    persistent=True,
                    gpu_info={"name": "A100"},
                    session_id=self.new_session,
                ),
                self.http_request,
                "worker-token",
            )
        self.assertEqual(rejected.exception.status_code, 409)
        self.assertEqual((await self.jobs.get(self.job.job_id)).attempt, 1)
        self.assertEqual((await self.hosts.get_worker(self.worker_id)).session_id, self.old_session)
        await self.register(self.new_session, 0)
        self.assertEqual((await self.jobs.get(self.job.job_id)).attempt, 2)

    async def test_expired_idle_worker_cannot_take_new_assignment(self):
        await self.register(self.old_session, 0)
        past = self.now - timedelta(seconds=1)
        await self.hosts.update_worker(
            self.worker_id, {"gpu_info": {**self.gpu_info, "lifetime_deadline": past.isoformat()}}
        )
        self.assertIsNone(await self.hosts.get_idle_worker_for_job())
        self.assertFalse(await self.hosts.reserve_group([self.worker_id], "run"))

    def test_cli_parses_fractional_hour_and_selects_persistent_worker(self):
        duration = parse_worker_lifetime("5.9h")
        self.assertEqual(duration, 21240)
        config = WorkerConfig.from_args(
            Namespace(
                orchestrator_url="https://orchestrator.example",
                worker_token="token",
                max_lifetime=duration,
            )
        )
        self.assertTrue(config.persistent)
        self.assertEqual(config.max_lifetime, duration)
        for invalid in ("-1h", "0h", "5.9", "1.1s", "NaNh", "367d"):
            with self.subTest(invalid=invalid), self.assertRaises(ArgumentTypeError):
                parse_worker_lifetime(invalid)
