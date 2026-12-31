from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

try:
    from simpletuner.simpletuner_sdk.api_state import APIState
    from simpletuner.simpletuner_sdk.server.services import callback_service
    from simpletuner.simpletuner_sdk.server.services.callback_events import EventType
    from simpletuner.simpletuner_sdk.server.services.callback_presenter import CallbackPresenter
    from simpletuner.simpletuner_sdk.server.services.callback_service import CallbackService
    from simpletuner.simpletuner_sdk.server.services.event_store import EventStore
except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency guard
    callback_service = None  # type: ignore[assignment]
    CallbackPresenter = None  # type: ignore[assignment]
    CallbackService = None  # type: ignore[assignment]
    EventStore = None  # type: ignore[assignment]
    APIState = None  # type: ignore[assignment]
    _SKIP_REASON = str(exc)
else:
    _SKIP_REASON = ""


@unittest.skipIf(CallbackService is None or EventStore is None, f"Dependencies unavailable: {_SKIP_REASON}")
class CallbackServiceTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.store = EventStore(max_events=5)
        self.service = CallbackService(self.store)
        self._tmpdir = tempfile.TemporaryDirectory()
        if APIState is not None:
            APIState.state = {}
            APIState.state_file = os.path.join(self._tmpdir.name, "api_state.json")
            APIState._state_file_initialised = True  # type: ignore[attr-defined]

    def tearDown(self) -> None:
        if APIState is not None:
            APIState.state = {}
        if callback_service is not None:
            callback_service._job_context.cache_clear()
        self._tmpdir.cleanup()

    def test_handle_incoming_assigns_index_and_payload(self) -> None:
        event = self.service.handle_incoming(
            {
                "message_type": "_send_webhook_msg",
                "message": "Training started",
                "job_id": "job-1",
                "timestamp": 1,
            }
        )
        self.assertIsNotNone(event)
        self.assertEqual(event.index, 0)
        self.assertEqual(event.type, EventType.NOTIFICATION)
        recent = self.service.get_recent(limit=1)
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0].index, 0)

    def test_validation_steps_survive_progress_and_expire_as_groups(self):
        self.service.set_validation_history_steps(2)

        def sample(job, worker, step, delivery):
            return self.service.handle_incoming(
                {
                    "type": "training.validation",
                    "job_id": job,
                    "step": step,
                    "images": [delivery],
                    "data": {"worker_id": worker},
                },
                record_only=True,
                validation_delivery_id=delivery,
            )

        lake = sample("a", "north", 0, "lake")
        sky = sample("a", "north", 0, "sky")
        other = sample("a", "south", 0, "same-step")
        revision, history = self.service.validation_history_since(-1)
        self.assertEqual(history, [lake, sky, other])
        for n in range(10):
            self.service.handle_incoming({"type": "training.status", "step": n}, record_only=True)
        self.assertIs(sample("a", "north", 0, "lake"), lake)
        self.assertEqual(self.service.validation_history_since(revision), (revision, None))
        self.assertEqual(self.store.get_event_count(), 3 + self.store.max_events)

        latest = sample("b", "south", 0, "new-job")
        self.assertIsNone(self.service.get_by_index(lake.index))
        self.assertIsNone(self.service.get_by_index(sky.index))
        self.assertEqual(self.service.validation_history_since(revision)[1], [other, latest])
        self.assertIs(self.service.latest_for_job("a"), other)
        self.assertEqual(self.store.get_latest_event()["_index"], latest.index)
        indices = [event.index for event in self.service.stream_since(-1)]
        self.assertEqual(indices, [row["_index"] for row in self.store.get_events_since(-1)])
        self.assertEqual(indices, [event.index for event in CallbackService(self.store).stream_since(-1)])
        self.assertEqual(indices, [event.index for event in reversed(self.service.get_recent(20))])

        self.service.set_validation_history_steps(1)
        self.assertIsNone(self.service.get_by_index(other.index))
        self.assertIs(self.service.get_by_index(latest.index), latest)
        reset = self.service.handle_incoming({"type": "notification", "reset_history": True})
        self.assertGreater(reset.index, latest.index)
        self.assertEqual(self.service.stream_since(-1), [reset])
        self.assertEqual(self.store.get_event_count(), 1)
        self.assertEqual(self.service.validation_history_since(revision)[1], [])

    def test_only_completed_media_use_validation_history_and_step_less_samples_are_distinct(self):
        service = CallbackService(EventStore(max_events=1, validation_history_steps=2))
        video = service.handle_incoming({"type": "training.validation", "videos": [{"src": "one"}]})
        audio = service.handle_incoming({"type": "training.validation", "audios": ["two"]})
        service.handle_incoming({"type": "validation.image", "images": ["preview"]})
        text = service.handle_incoming({"type": "training.validation", "message": "No media"})
        self.assertEqual(service.stream_since(-1), [video, audio, text])
        photo = service.handle_incoming({"type": "training.validation", "images": ["three"]})
        self.assertEqual(service.stream_since(-1), [audio, text, photo])

    @patch("simpletuner.simpletuner_sdk.server.services.event_store.MAX_VALIDATION_EVENTS", 3)
    def test_many_prompts_cannot_grow_history_without_bound(self):
        for step in [0, 0, 1, 1]:
            self.service.handle_incoming({"type": "training.validation", "step": step, "images": ["photo"]})
        self.assertEqual([event.index for event in self.service.stream_since(-1)], [2, 3])
        for _ in range(3):
            self.service.handle_incoming({"type": "training.validation", "step": 1, "images": ["photo"]})
        self.assertEqual([event.index for event in self.service.stream_since(-1)], [4, 5, 6])
        self.assertEqual(self.store.get_event_count(), 3)

    def test_configure_webhook_clears_history(self) -> None:
        self.service.handle_incoming({"type": "notification", "message": "hello"})
        self.service.handle_incoming({"message_type": "configure_webhook", "message": "reset"})
        events = self.service.get_recent(limit=5)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].type.value, EventType.NOTIFICATION.value)

    def test_terminal_status_suppresses_future_updates(self) -> None:
        running_payload = {
            "type": "training.status",
            "job_id": "restart-job",
            "data": {"status": "running"},
            "global_step": 5,
            "total_num_steps": 10,
        }
        event = self.service.handle_incoming(running_payload)
        self.assertIsNotNone(event)

        failed_payload = {
            "type": "training.status",
            "job_id": "restart-job",
            "data": {"status": "failed"},
        }
        failed_event = self.service.handle_incoming(failed_payload)
        self.assertIsNotNone(failed_event)
        self.assertIsNone(APIState.get_state("training_progress"))

        # Training status events for the same job that's already terminal should be suppressed
        # at ingestion time - handle_incoming returns None for suppressed events
        retry_status = {
            "type": "training.status",
            "job_id": "restart-job",
            "data": {"status": "running"},
        }
        retry_event = self.service.handle_incoming(retry_status)
        # The event should be suppressed (None) because the job is already in terminal state
        self.assertIsNone(retry_event, "Events for terminal jobs should be suppressed at ingestion")

        # Verify no events for this job with running status exist
        recent_events = self.service.get_recent(limit=10)
        retry_in_recent = any(
            e.job_id == "restart-job" and e.data and isinstance(e.data, dict) and e.data.get("status") == "running"
            for e in recent_events
            if e.data
        )
        self.assertFalse(retry_in_recent, "Terminal job status updates should not appear in event history")

    def test_latest_index_tracks_highest_recorded_event(self) -> None:
        self.assertIsNone(self.service.latest_index())

        first = self.service.handle_incoming({"type": "notification", "message": "first"})
        self.assertIsNotNone(first)
        self.assertEqual(self.service.latest_index(), first.index)

        second = self.service.handle_incoming({"type": "notification", "message": "second"})
        self.assertIsNotNone(second)
        self.assertEqual(self.service.latest_index(), second.index)

    @patch("simpletuner.simpletuner_sdk.server.services.callback_service.get_sse_manager")
    def test_progress_event_broadcasts_via_sse(self, mock_get_sse_manager: Mock) -> None:
        """Test that progress events trigger SSE broadcasts with correct payload."""
        # Setup mock SSE manager with thread-safe broadcast method
        mock_sse_manager = Mock()
        mock_sse_manager.broadcast_threadsafe = Mock(return_value=True)
        mock_get_sse_manager.return_value = mock_sse_manager

        # Handle a progress event
        progress_payload = {
            "type": "training.progress",
            "job_id": "test-job-123",
            "progress": {
                "current": 100,
                "total": 1000,
                "percent": 10.0,
            },
            "data": {
                "loss": 0.5,
                "learning_rate": 0.0001,
                "epoch": 1,
                "total_epochs": 10,
            },
        }

        event = self.service.handle_incoming(progress_payload)
        self.assertIsNotNone(event)

        # Verify SSE manager was called
        mock_get_sse_manager.assert_called()

        # Verify thread-safe broadcast was called
        self.assertTrue(
            mock_sse_manager.broadcast_threadsafe.called, "SSE manager broadcast_threadsafe should have been called"
        )
        self.assertEqual(mock_sse_manager.broadcast_threadsafe.call_count, 1, "Broadcast should be called exactly once")

        # Verify the broadcast payload contains expected fields
        call_args = mock_sse_manager.broadcast_threadsafe.call_args
        self.assertIsNotNone(call_args, "Broadcast should have been called with arguments")

        args, kwargs = call_args
        payload = args[0]

        # Verify payload structure
        self.assertEqual(payload["type"], "training.progress")
        self.assertEqual(payload["job_id"], "test-job-123")
        self.assertEqual(payload["step"], 100)
        self.assertEqual(payload["total_steps"], 1000)
        self.assertEqual(payload["epoch"], 1)
        self.assertEqual(payload["total_epochs"], 10)
        self.assertEqual(payload["loss"], 0.5)
        self.assertEqual(payload["learning_rate"], 0.0001)
        self.assertEqual(kwargs.get("event_type"), "training.progress")

    @patch("simpletuner.simpletuner_sdk.server.services.callback_service.get_sse_manager")
    def test_lifecycle_stage_broadcasts_via_sse(self, mock_get_sse_manager: Mock) -> None:
        """Test that lifecycle stage events trigger SSE broadcasts."""
        # Setup mock SSE manager with thread-safe broadcast method
        mock_sse_manager = Mock()
        mock_sse_manager.broadcast_threadsafe = Mock(return_value=True)
        mock_get_sse_manager.return_value = mock_sse_manager

        # Handle a lifecycle stage event
        stage_payload = {
            "type": "lifecycle.stage",
            "job_id": "test-job-456",
            "stage": {
                "key": "model_loading",
                "label": "Loading Model",
                "status": "running",
                "progress": {
                    "current": 5,
                    "total": 10,
                    "percent": 50,
                },
            },
        }

        event = self.service.handle_incoming(stage_payload)
        self.assertIsNotNone(event)

        # Verify SSE manager was called
        mock_get_sse_manager.assert_called()

        # Verify thread-safe broadcast was called
        self.assertTrue(
            mock_sse_manager.broadcast_threadsafe.called, "SSE manager broadcast_threadsafe should have been called"
        )
        self.assertEqual(mock_sse_manager.broadcast_threadsafe.call_count, 1, "Broadcast should be called exactly once")

        # Verify the broadcast payload
        call_args = mock_sse_manager.broadcast_threadsafe.call_args
        self.assertIsNotNone(call_args, "Broadcast should have been called with arguments")

        args, kwargs = call_args
        payload = args[0]

        # Verify lifecycle stage payload structure
        self.assertEqual(payload["type"], "lifecycle.stage")
        self.assertEqual(payload["job_id"], "test-job-456")
        self.assertIn("stage", payload)
        self.assertEqual(payload["stage"]["key"], "model_loading")
        self.assertEqual(kwargs.get("event_type"), "lifecycle.stage")

    @patch("simpletuner.simpletuner_sdk.server.services.callback_service.get_sse_manager")
    def test_error_status_broadcasts_progress_reset(self, mock_get_sse_manager: Mock) -> None:
        """Test that error status events trigger progress reset broadcasts."""
        # Setup mock SSE manager with thread-safe broadcast method
        mock_sse_manager = Mock()
        mock_sse_manager.broadcast_threadsafe = Mock(return_value=True)
        mock_get_sse_manager.return_value = mock_sse_manager

        # Handle an error status event
        error_payload = {
            "type": "training.status",
            "job_id": "test-job-789",
            "data": {"status": "failed"},
            "message": "Training failed due to error",
        }

        event = self.service.handle_incoming(error_payload)
        self.assertIsNotNone(event)

        # Verify SSE manager was called for progress reset
        mock_get_sse_manager.assert_called()

        # Verify thread-safe broadcast was called
        self.assertTrue(
            mock_sse_manager.broadcast_threadsafe.called, "SSE manager broadcast_threadsafe should have been called"
        )
        self.assertEqual(mock_sse_manager.broadcast_threadsafe.call_count, 1, "Broadcast should be called exactly once")

        # Verify the broadcast payload for progress reset
        call_args = mock_sse_manager.broadcast_threadsafe.call_args
        self.assertIsNotNone(call_args, "Broadcast should have been called with arguments")

        args, kwargs = call_args
        payload = args[0]

        # Verify progress reset payload structure
        self.assertEqual(payload["type"], "training_progress")
        self.assertEqual(payload["job_id"], "test-job-789")
        self.assertEqual(payload["status"], "failed")
        self.assertTrue(payload.get("reset"), "Reset flag should be True")
        self.assertEqual(payload["percent"], 0)
        self.assertEqual(payload["step"], 0)
        self.assertEqual(kwargs.get("event_type"), "training_progress")

        # Verify training_progress state was cleared
        self.assertIsNone(APIState.get_state("training_progress"))

    def test_error_severity_without_failure_status_does_not_mark_failed(self) -> None:
        """Error severity notifications should not mark training failed without a failure status."""
        APIState.set_state("training_status", "running")
        APIState.set_state("training_progress", {"percent": 50})

        payload = {
            "type": "notification",
            "job_id": "test-job-nonfatal",
            "severity": "error",
            "message": "Upload failed due to quota",
            "data": {"status": "uploading_model"},
        }

        event = self.service.handle_incoming(payload)
        self.assertIsNotNone(event)
        self.assertEqual(APIState.get_state("training_status"), "running")
        self.assertEqual(APIState.get_state("training_progress"), {"percent": 50})

    def test_error_severity_with_failure_status_marks_failed(self) -> None:
        """Error severity notifications with failure status should mark training failed."""
        APIState.set_state("current_job_id", "test-job-fatal")
        APIState.set_state("training_status", "running")
        APIState.set_state("training_progress", {"percent": 50})

        payload = {
            "type": "notification",
            "job_id": "test-job-fatal",
            "severity": "error",
            "message": "Training failed",
            "data": {"status": "failed"},
        }

        event = self.service.handle_incoming(payload)
        self.assertIsNotNone(event)
        self.assertEqual(APIState.get_state("training_status"), "error")
        self.assertIsNone(APIState.get_state("training_progress"))

    def test_local_controls_and_partial_progress_are_isolated_by_job(self):
        APIState.set_state("current_job_id", "local-run")

        def report(job, status, progress=None, **data):
            return self.service.handle_incoming(
                {"type": "training.status", "job_id": job, "data": {"status": status, **data}, "progress": progress}
            )

        report("local-run", "running", {"current": 0, "total": 20, "metrics": {"loss": 0}})
        report("remote-run", "running", {"current": 60, "total": 100, "metrics": {"step_speed_seconds": 3}}, worker="L40S")
        report(None, "failed")
        report("remote-run", "failed", {"metrics": {"learning_rate": 0}})
        self.assertIsNone(report("remote-run", "running", {"current": 65}))
        report("local-run", "running", {"current": 2})
        report("local-run", "running", {"current": 1, "metrics": {"loss": 99}})
        _, snapshots = self.service.training_runs_since(-1)
        local, remote = snapshots
        self.assertEqual((local["worker"], local["status"], local["progress"]["loss"]), ("Local", "running", 0))
        self.assertEqual((remote["worker"], remote["status"], remote["progress"]["step"]), ("L40S", "failed", 60))
        self.assertEqual(local["progress"]["percent"], 10)
        self.assertEqual(remote["progress"]["metrics"]["step_speed_seconds"], 3)
        self.assertIsNone(remote["progress"]["loss"])
        self.assertEqual(APIState.get_state("current_job_id"), "local-run")
        self.assertEqual(APIState.get_state("training_progress")["step"], local["progress"]["step"])

    def test_training_eta_belongs_to_the_reported_step(self):
        def report(**progress):
            self.service.handle_incoming({"type": "training.progress", "job_id": "eta", "progress": progress})
            (run,) = self.service.training_runs_since(-1)[1]
            return run["progress"].get("eta_seconds")

        self.assertIsNone(report(current=0, total=20))
        self.assertEqual(report(current=3, eta_seconds=3900), 3900)
        self.assertEqual(report(metrics={"loss": 0.5}), 3900)
        self.assertEqual(report(current=2, eta_seconds=4200), 3900)
        self.assertIsNone(report(current=4))
        self.assertEqual(report(current=20, eta_seconds=0), 0)

    def test_run_freshness_tracks_receipt_per_job_and_survives_event_replay(self):
        context = {"assigned_worker": True, "worker": "H200"}
        event = {"type": "training.progress", "timestamp": 10, "progress": {"step": 1, "total": 20}}

        for job_id, received_at in (("quiet", 100), ("busy", 101), ("busy", 110)):
            with patch.object(callback_service.time, "time", return_value=received_at):
                self.service.handle_incoming({**event, "job_id": job_id}, assigned_worker=context)

        with patch.object(callback_service, "_job_context", return_value=context):
            replayed = CallbackService(self.store)
        for service in (self.service, replayed):
            _, runs = service.training_runs_since(-1)
            self.assertEqual({run["job_id"]: run["received_at"] for run in runs}, {"quiet": 100, "busy": 110})
            self.assertEqual({run["updated_at"] for run in runs}, {10})

    @patch("simpletuner.simpletuner_sdk.server.services.callback_service.get_sse_manager")
    def test_last_sampling_step_does_not_end_the_validation_stage(self, get_manager):
        self.service.handle_incoming(
            {
                "type": "lifecycle.stage",
                "job_id": "sample",
                "stage": {"key": "validation", "status": "running", "progress": {"current": 5, "total": 5}},
            }
        )
        stage = get_manager.return_value.broadcast_threadsafe.call_args.args[0]["stage"]
        self.assertEqual((stage["status"], stage["percent"]), ("running", 100))

    def test_validation_previews_preserve_the_round_across_steps_and_text_streams(self):
        def stage(status, **progress):
            self.service.handle_incoming(
                {
                    "type": "lifecycle.stage",
                    "job_id": "sample",
                    "stage": {"key": "validation", "status": status, "progress": progress},
                }
            )

        stage("running", metrics={"prompts_completed": 1, "prompts_total": 4}, eta_seconds=45)
        for event, step in (("validation.image", 10), ("validation.image", 1), ("validation.text", 7)):
            self.service.handle_incoming(
                {"type": event, "job_id": "sample", "data": {"step": step, "total_steps": 10, "done": step == 7}}
            )
            (row,) = self.service.training_runs_since(-1)[1]
            self.assertEqual(row["validation"]["current"], step)
            self.assertEqual(row["validation"]["prompts"], {"completed": 1, "total": 4, "eta_seconds": 45})
        stage("completed")
        stage("running")
        (row,) = self.service.training_runs_since(-1)[1]
        self.assertNotIn("prompts", row["validation"])

    def test_validation_can_precede_training_and_ends_on_skip_cancel_or_training(self):
        def stage(status):
            self.service.handle_incoming(
                {"type": "lifecycle.stage", "job_id": "sample", "stage": {"key": "validation", "status": status}}
            )

        for status in ("skipped", "cancelled", "failed", "completed"):
            stage("running")
            (row,) = self.service.training_runs_since(-1)[1]
            self.assertEqual(row["validation"], {"current": None, "total": None, "percent": None})
            stage(status)
            self.assertEqual(self.service.training_runs_since(-1)[1], [])

        self.service.handle_incoming(
            {"type": "training.progress", "job_id": "sample", "progress": {"step": 12, "total": 20}}
        )
        stage("running")
        self.service.handle_incoming(
            {"type": "validation.image", "job_id": "sample", "data": {"step": 3, "step_label": "3/10"}}
        )
        (row,) = self.service.training_runs_since(-1)[1]
        self.assertEqual(row["validation"], {"current": 3, "total": 10, "percent": 30})
        self.assertEqual(row["progress"]["step"], 12)
        self.service.handle_incoming({"type": "training.progress", "job_id": "sample", "progress": {"step": 13}})
        self.assertIsNone(self.service.training_runs_since(-1)[1][0]["validation"])
        for status in ("completed", "cancelled"):
            stage("running")
            stage(status)
            (row,) = self.service.training_runs_since(-1)[1]
            self.assertEqual(row["validation_status"], status)

    def test_local_startup_is_visible_before_the_first_step(self):
        stage = {"type": "lifecycle.stage", "stage": {"key": "loading_model", "status": "running"}}
        with patch.object(callback_service, "_job_context", return_value={"local_worker": True}):
            self.service.handle_incoming({**stage, "job_id": "new-local"})
        self.service.handle_incoming(
            {"type": "training.progress", "job_id": "remote", "progress": {"step": 1}},
            assigned_worker={"assigned_worker": True, "worker": "Local"},
        )
        local, remote = self.service.training_runs_since(-1)[1]
        self.assertEqual((local["worker"], local["status"], local["is_local"]), ("Local", "starting", True))
        self.assertEqual(local["stage"]["key"], "loading_model")
        self.assertIsNone(local["stage"]["percent"])
        self.assertIsNone(remote["stage"])
        self.assertEqual((remote["worker"], remote["is_local"]), ("Local", False))

    def test_startup_row_stays_visible_between_loading_and_training(self):
        for status in ("running", "completed"):
            self.service.handle_incoming(
                {"type": "lifecycle.stage", "job_id": "remote", "stage": {"key": "init_vae", "status": status}},
                assigned_worker={"assigned_worker": True, "worker": "GPU"},
            )
        (row,) = self.service.training_runs_since(-1)[1]
        self.assertEqual((row["job_id"], row["status"], row["stage"]), ("remote", "starting", None))

    def test_cache_progress_is_separate_from_steps_and_ignores_late_updates(self):
        def send(timestamp, **payload):
            self.service.handle_incoming(
                {"type": "lifecycle.stage", "job_id": "remote", "timestamp": timestamp, **payload},
                assigned_worker={"assigned_worker": True, "worker": "H200"},
            )

        def snapshot():
            return self.service.training_runs_since(-1)[1][0]

        cache = {
            "key": "init_vae_cache",
            "label": "Caching latents",
            "status": "running",
            "progress": {"current": 3, "total": 12},
        }
        send(10, stage=cache)
        self.assertEqual(
            snapshot()["stage"],
            {"key": "init_vae_cache", "label": "Caching latents", "current": 3, "total": 12, "percent": 25},
        )
        self.assertEqual(snapshot()["progress"]["step"], 0)
        send(11, stage={"key": "init_vae", "status": "completed"})
        self.assertEqual(snapshot()["stage"]["key"], "init_vae_cache")
        send(12, type="training.progress", progress={"step": 1, "total": 50})
        send(10, stage=cache)
        self.assertIsNone(snapshot()["stage"])
        self.assertEqual(snapshot()["progress"]["step"], 1)
        send(13, stage={**cache, "progress": {"current": 999, "total": 1000}})
        self.assertEqual(snapshot()["stage"]["percent"], 99.9)
        send(14, stage={**cache, "status": "completed"})
        self.assertIsNone(snapshot()["stage"])

    def test_active_snapshots_outlive_event_history_and_respect_ownership(self):
        owner = Mock(id=9)
        owner.has_permission.return_value = False
        payload = {"type": "training.progress", "progress": {"step": 1, "total": 50}}
        with patch.object(callback_service, "_job_context", side_effect=lambda job: {"user_id": 9 if job == "quiet" else 3}):
            self.service.handle_incoming({**payload, "job_id": "quiet"})
            for _ in range(self.store.max_events + 1):
                self.service.handle_incoming({**payload, "job_id": "busy"})
        revision, rows = self.service.training_runs_since(-1, owner)
        self.assertEqual([row["job_id"] for row in rows], ["quiet"])
        self.assertIsNone(self.service.training_runs_since(revision, owner)[1])
        self.assertIsNone(self.service.latest_for_job("quiet"))

    def test_assigned_worker_final_status_overrides_training_summary(self):
        context = {"assigned_worker": True, "worker": "H200"}
        with patch.object(callback_service, "_job_context", return_value=context):
            self.service.handle_incoming({"type": "training.progress", "job_id": "assigned", "progress": {"step": 5}})
            self.service.handle_incoming({"type": "training.summary", "job_id": "assigned"})
            self.service.handle_incoming(
                {"type": "training.status", "job_id": "assigned", "status": "failed"}, assigned_worker=context
            )
            self.assertIsNone(
                self.service.handle_incoming({"type": "training.status", "job_id": "assigned", "status": "running"})
            )
            for service in (self.service, CallbackService(self.store)):
                (row,) = service.training_runs_since(-1)[1]
                self.assertEqual((row["status"], row["progress"]["step"]), ("failed", 5))

    def test_captionflow_job_detection_is_cached(self) -> None:
        calls = []

        class FakeRepository:
            async def get(self, job_id: str):
                calls.append(job_id)
                job = Mock()
                job.provider = "local"
                job.metadata = {"handler": "captionflow"}
                return job

        with patch(
            "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
            return_value=FakeRepository(),
        ):
            self.assertTrue(callback_service._job_context("caption-job")["captionflow"])
            self.assertTrue(callback_service._job_context("caption-job")["captionflow"])

        self.assertEqual(calls, ["caption-job"])


@unittest.skipIf(
    CallbackPresenter is None or CallbackService is None or EventStore is None,
    f"Dependencies unavailable: {_SKIP_REASON}",
)
class CallbackPresenterTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        if APIState is not None:
            APIState.state = {}
            APIState.state_file = os.path.join(self._tmpdir.name, "api_state.json")
            APIState._state_file_initialised = True  # type: ignore[attr-defined]

    def tearDown(self) -> None:
        if APIState is not None:
            APIState.state = {}
        self._tmpdir.cleanup()

    def test_to_sse_returns_expected_shape(self) -> None:
        service = CallbackService(EventStore())
        event = service.handle_incoming({"message_type": "warning", "message": "Heads up"})
        self.assertIsNotNone(event)
        event_type, payload = CallbackPresenter.to_sse(event)
        self.assertEqual(event_type, "notification")
        self.assertIn("title", payload)
        self.assertIn("severity", payload)

    def test_htmx_tile_renders_base64_images(self) -> None:
        service = CallbackService(EventStore())
        event = service.handle_incoming(
            {"message_type": "validation_log", "message": "Validation sample", "images": ["ZmFrZS1iYXNlNjQ="]}
        )
        self.assertIsNotNone(event)
        html_snippet = CallbackPresenter.to_htmx_tile(event)
        self.assertIn("<img", html_snippet)
        self.assertIn("data:image/png;base64,ZmFrZS1iYXNlNjQ=", html_snippet)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
