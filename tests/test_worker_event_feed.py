import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
from simpletuner.simpletuner_sdk.server.services.worker_event_feed import WorkerEventFeed
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository


class WorkerEventFeedTestCase(unittest.IsolatedAsyncioTestCase):
    async def test_streams_visible_logs_with_the_reporting_worker(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        jobs = JobRepository(directory / "jobs.db")
        workers = WorkerRepository(directory / "workers.db")
        self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.services.worker_event_feed.get_job_repository", return_value=jobs)
        )
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_event_feed.get_worker_repository", return_value=workers
            )
        )
        for worker_id, owner in (("lead", 1), ("peer", 1), ("private", 2)):
            await workers.create_worker(
                Worker(worker_id, worker_id.upper(), WorkerType.PERSISTENT, WorkerStatus.BUSY, worker_id, owner)
            )

        feed = WorkerEventFeed(User(id=1, email="trainer@example.com", username="trainer"))
        self.assertIsNone(await feed.poll())

        for job_id, worker_id, owner, members in (
            ("visible", "lead", 1, ["lead", "peer"]),
            ("hidden", "private", 2, ["private"]),
        ):
            await jobs.add(
                UnifiedJob(
                    job_id,
                    JobType.LOCAL,
                    "worker",
                    "running",
                    "train",
                    datetime.now(timezone.utc).isoformat(),
                    user_id=owner,
                    metadata={"worker_id": worker_id, "worker_ids": members},
                )
            )
            await jobs.record_worker_heartbeat(job_id, worker_id, f"\x1b[32m{job_id}\x1b[0m\n")

        first = await feed.poll()
        self.assertEqual(
            first,
            {
                "type": "training.worker_logs",
                "workers": [{"id": "lead", "name": "LEAD"}],
                "logs": [{"job_id": "visible", "worker_id": "lead", "worker_name": "LEAD", "lines": ["visible"]}],
            },
        )
        self.assertIsNone(await feed.poll())

        await jobs.record_worker_heartbeat(
            "visible", "lead", "visible\nEpoch 1/2 Steps:   0%|          | 1/1000 [00:01<16:39]"
        )
        self.assertIsNone(await feed.poll())

        self.assertTrue(await jobs.finish_group_member("visible", "peer", "failed", "failed", "[ERROR] Peer failed"))
        final = await feed.poll()
        self.assertEqual(
            final["logs"],
            [{"job_id": "visible", "worker_id": "peer", "worker_name": "PEER", "lines": ["[ERROR] Peer failed"]}],
        )
        self.assertEqual(
            await jobs.get_worker_log_tails("visible"),
            {
                "lead": "visible\nEpoch 1/2 Steps:   0%|          | 1/1000 [00:01<16:39]",
                "peer": "[ERROR] Peer failed",
            },
        )
        self.assertIsNone(await feed.poll())

        self.assertFalse(await jobs.finish_group_member("visible", "lead", "failed", "late error", "origin traceback"))
        self.assertFalse(await jobs.finish_group_member("visible", "private", "failed", "other", "unassigned worker"))
        tails = await jobs.get_worker_log_tails("visible")
        self.assertEqual(tails, {"lead": "origin traceback", "peer": "[ERROR] Peer failed"})
        self.assertEqual((await jobs.get("visible")).error_message, "failed")
