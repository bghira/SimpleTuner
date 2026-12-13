import sqlite3
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from pydantic import ValidationError

from simpletuner.helpers.webhooks.events import checkpoint_event, lifecycle_stage_event, trainer_milestone
from simpletuner.helpers.webhooks.handler import WebhookHandler
from simpletuner.simpletuner_sdk.server.services.agents.event_waits import (
    WaitForEventAction,
    delete_wait,
    initialize_waits,
    match_trainer_event,
    publish_trainer_event,
    ready_wait,
    register_wait,
)
from simpletuner.simpletuner_sdk.server.services.callback_service import CallbackService
from simpletuner.simpletuner_sdk.server.services.event_store import EventStore


class EventWaitTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE jobs(job_id TEXT PRIMARY KEY,status TEXT NOT NULL,metadata TEXT)")
        initialize_waits(self.db)
        initialize_waits(self.db)
        self.db.execute("INSERT INTO jobs(job_id,status) VALUES ('training','running'),('other','queued')")

    def wait(self, event, kind="chat", target="one"):
        register_wait(
            self.db,
            kind,
            target,
            "training",
            WaitForEventAction(type="wait_for_event", event=event, timeout_seconds=60, context="Review the results"),
        )

    def test_job_transition_is_scoped_to_job_and_commits_atomically(self):
        self.wait("job.completed")
        self.wait("job.failed", kind="run")
        self.db.commit()
        self.db.execute("UPDATE jobs SET status='completed' WHERE job_id='other'")
        self.assertIsNone(ready_wait(self.db, "chat", "one"))
        self.db.execute("UPDATE jobs SET status='completed' WHERE job_id='training'")
        self.assertEqual(ready_wait(self.db, "chat", "one")["event"], "job.completed")
        self.assertIsNone(ready_wait(self.db, "run", "one"))
        self.db.rollback()
        self.assertIsNone(ready_wait(self.db, "chat", "one"))

    def test_capacity_failure_wakes_only_the_host_wait(self):
        self.wait("job.failed")
        self.wait("host.unavailable", kind="run")
        self.db.execute("""UPDATE jobs SET status='failed', metadata='{"vast_retryable":true}' WHERE job_id='training'""")
        self.assertIsNone(ready_wait(self.db, "chat", "one"))
        self.assertEqual(ready_wait(self.db, "run", "one")["event"], "host.unavailable")

    def test_same_state_is_not_an_event_and_expired_deadline_beats_event(self):
        self.wait("job.started")
        self.db.execute("UPDATE jobs SET status='training' WHERE job_id='training'")
        self.assertIsNone(ready_wait(self.db, "chat", "one"))
        self.db.execute("UPDATE agent_event_waits SET deadline=?", (time.time() - 1,))
        self.db.execute("UPDATE jobs SET status='queued' WHERE job_id='training'")
        self.db.execute("UPDATE jobs SET status='running' WHERE job_id='training'")
        self.assertEqual(
            ready_wait(self.db, "chat", "one"),
            {
                "job_id": "training",
                "event": None,
                "requested_event": "job.started",
                "reason": "timeout",
                "context": "Review the results",
            },
        )

    def test_trainer_event_must_postdate_wait_and_cannot_break_later_wait(self):
        self.wait("checkpoint_saved")
        match_trainer_event(self.db, "other", "checkpoint_saved", time.time())
        match_trainer_event(self.db, "training", "validation_completed", time.time())
        match_trainer_event(self.db, "training", "checkpoint_saved", time.time() - 1)
        self.assertIsNone(ready_wait(self.db, "chat", "one"))

        timestamp = time.time()
        match_trainer_event(self.db, "training", "checkpoint_saved", timestamp)
        self.db.execute("UPDATE agent_event_waits SET deadline=?", (time.time() - 1,))
        result = ready_wait(self.db, "chat", "one")
        self.assertEqual(result["reason"], "event")
        self.assertEqual(result["event"], "checkpoint_saved")
        self.assertEqual(ready_wait(self.db, "chat", "one"), result)
        delete_wait(self.db, "chat", "one")
        self.wait("checkpoint_saved")
        match_trainer_event(self.db, "training", "checkpoint_saved", timestamp)
        self.assertIsNone(ready_wait(self.db, "chat", "one"))

    def test_expired_trainer_wait_does_not_match_delayed_delivery(self):
        self.wait("checkpoint_saved")
        deadline = time.time() - 1
        self.db.execute("UPDATE agent_event_waits SET registered_at=?, deadline=?", (deadline - 60, deadline))
        match_trainer_event(self.db, "training", "checkpoint_saved", deadline - 2)
        self.assertEqual(ready_wait(self.db, "chat", "one")["reason"], "timeout")

    def test_trainer_delivery_survives_reopening_the_database(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        directory = self.enterContext(TemporaryDirectory())
        path = Path(directory) / "jobs.db"
        JobRepository.reset_instance()
        self.addCleanup(JobRepository.reset_instance)
        repo = JobRepository(path)
        with repo.transaction() as db:
            initialize_waits(db)
            register_wait(
                db,
                "chat",
                "one",
                "training",
                WaitForEventAction(type="wait_for_event", event="validation_completed", timeout_seconds=60),
            )

        with patch(
            "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
            return_value=repo,
        ):
            publish_trainer_event("training", "validation_completed", time.time())

        with repo.transaction() as db:
            self.assertEqual(ready_wait(db, "chat", "one")["event"], "validation_completed")

    def test_wait_action_rejects_unbounded_and_unknown_requests(self):
        for fields in ({"timeout_seconds": 0}, {"timeout_seconds": 86_401}, {"event": "training.progress"}):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                WaitForEventAction.model_validate(
                    {"type": "wait_for_event", "event": "job.started", "timeout_seconds": 60, **fields}
                )

    def test_local_callbacks_only_publish_real_completion_markers(self):
        self.wait("checkpoint_saved")
        self.wait("validation_completed", kind="run")
        service = CallbackService(EventStore(max_events=10))
        with (
            patch(
                "simpletuner.simpletuner_sdk.server.services.callback_service.publish_trainer_event",
                side_effect=lambda *args: match_trainer_event(self.db, *args),
            ) as publish,
            patch("simpletuner.simpletuner_sdk.server.services.callback_service._job_context", return_value={}),
        ):
            for event in (
                checkpoint_event(path=None, label="No saved path", job_id="training"),
                lifecycle_stage_event(key="validation", label="Validation", status="running", job_id="training"),
                lifecycle_stage_event(key="final_validation", label="Validation", status="completed", job_id="training"),
                {"type": "training.validation", "job_id": "training"},
            ):
                service.handle_incoming(event)
            publish.assert_not_called()

            service.handle_incoming(checkpoint_event(path="checkpoint-100", job_id="training"))
            service.handle_incoming(
                lifecycle_stage_event(key="validation", label="Validation", status="completed", job_id="training")
            )
        self.assertEqual(ready_wait(self.db, "chat", "one")["event"], "checkpoint_saved")
        self.assertEqual(ready_wait(self.db, "run", "one")["event"], "validation_completed")

    def test_default_worker_sends_both_milestones_with_authenticated_reliable_delivery(self):
        url = "https://example.test/api/workers/job/training/status"
        with (
            patch.dict(
                "os.environ",
                {"SIMPLETUNER_WORKER_STATUS_URL": url, "SIMPLETUNER_WORKER_TOKEN": "test-token"},
            ),
            patch("requests.Session.post") as post,
        ):
            post.return_value.status_code = 200
            handler = WebhookHandler(None, "worker")
            handler.send_raw(checkpoint_event(path="checkpoint-100", job_id="training"))
            handler.send_raw(
                lifecycle_stage_event(key="validation", label="Validation", status="completed", job_id="training")
            )
            handler.close_worker_telemetry()

        calls = [call for call in post.call_args_list if call.args == (url.removesuffix("/status") + "/milestone",)]
        self.assertEqual([call.kwargs["json"]["event"] for call in calls], ["checkpoint_saved", "validation_completed"])
        for call in calls:
            self.assertEqual(call.kwargs["headers"], {"X-Worker-Token": "test-token"})
            self.assertEqual(set(call.kwargs["json"]), {"event", "timestamp"})

    def test_milestone_classifier_does_not_publish_validation_that_was_cancelled_or_skipped(self):
        for status in ("cancelled", "skipped", "failed"):
            with self.subTest(status=status):
                self.assertIsNone(
                    trainer_milestone(lifecycle_stage_event(key="validation", label="Validation", status=status))
                )


class WorkerMilestoneTest(unittest.IsolatedAsyncioTestCase):
    async def test_receipt_requires_lead_worker(self):
        from fastapi import HTTPException

        from simpletuner.simpletuner_sdk.server.routes import workers

        now = datetime.now(timezone.utc)
        worker = Mock(worker_id="member")
        job = Mock(
            job_id="training", metadata={"worker_id": "leader"}, provider="worker", status="running", is_terminal=False
        )
        with (
            patch.object(workers, "validate_worker_token", new=AsyncMock(return_value=worker)),
            patch.object(workers, "_assigned_job", new=AsyncMock(return_value=job)),
            patch.object(workers, "publish_trainer_event") as publish,
        ):
            request = workers.WorkerMilestone(event="checkpoint_saved", timestamp=now)
            with self.assertRaises(HTTPException) as raised:
                await workers.publish_worker_milestone("training", request, "token")
            self.assertEqual(raised.exception.status_code, 403)
            publish.assert_not_called()

            worker.worker_id = "leader"
            self.assertEqual(await workers.publish_worker_milestone("training", request, "token"), {"success": True})
            publish.assert_called_once_with("training", "checkpoint_saved", now.timestamp())
