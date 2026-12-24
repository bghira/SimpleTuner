import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from simpletuner.simpletuner_sdk.server import ServerMode
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
from simpletuner.simpletuner_sdk.server.services.training_metrics_service import (
    TRAINING_METRICS_SERVICE,
    TrainingMetricsServiceError,
)
from simpletuner.simpletuner_sdk.server.services.worker_run_metrics import DatasetRuntimeSample, WorkerRunMetrics
from tests.unittest_support import APITestCase


class TrainingMetricsRoutesTests(APITestCase, unittest.TestCase):

    def test_non_model_local_config_does_not_hide_worker_history(self):
        store = Mock()
        store.list_configs.return_value = [{"name": "unrelated"}]
        for data in (None, [], "dataset.json"):
            with self.subTest(data=data), patch.object(TRAINING_METRICS_SERVICE, "_get_config_store", return_value=store):
                store.load_config.return_value = (data, None)
                self.assertEqual(TRAINING_METRICS_SERVICE.list_runs()["runs"], [])
                with self.assertRaises(TrainingMetricsServiceError) as error:
                    TRAINING_METRICS_SERVICE._environment("unrelated")
                self.assertEqual(error.exception.status_code, 422)

    def test_training_run_routes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            report = root / "training_report.html"
            report.write_text("<html>report</html>", encoding="utf-8")
            media = root / "validation.webp"
            media.write_bytes(b"RIFF")
            run_payload = {
                "run": {"environment": "anima", "last_step": 2},
                "records": [{"step": 2, "metrics": {"loss": 0.5}}],
                "media": [],
                "available_metrics": ["loss"],
            }

            with (
                patch.object(TRAINING_METRICS_SERVICE, "list_runs", return_value={"runs": [], "count": 0}),
                patch.object(TRAINING_METRICS_SERVICE, "get_run", return_value=run_payload) as get_run,
                patch.object(TRAINING_METRICS_SERVICE, "report_path", return_value=report),
                patch.object(TRAINING_METRICS_SERVICE, "media_path", return_value=media),
                self.client_session(ServerMode.UNIFIED) as client,
            ):
                self.assertEqual(client.get("/api/metrics/training/runs").json(), {"runs": [], "count": 0})

                response = client.get(
                    "/api/metrics/training/runs/anima",
                    params={"start_step": 1, "end_step": 2, "max_points": 25, "metric": ["loss"]},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["run"]["environment"], "anima")
                get_run.assert_called_once_with(
                    "anima",
                    start_step=1,
                    end_step=2,
                    max_points=25,
                    metric_names=["loss"],
                )

                report_response = client.get("/api/metrics/training/runs/anima/report")
                self.assertEqual(report_response.status_code, 200)
                self.assertEqual(report_response.headers["content-type"], "text/html; charset=utf-8")
                self.assertNotIn("attachment", report_response.headers.get("content-disposition", ""))

                media_response = client.get("/api/metrics/training/runs/anima/media/validation_images/validation.webp")
                self.assertEqual(media_response.status_code, 200)
                self.assertEqual(media_response.content, b"RIFF")

    def test_jpeg_xl_media_has_explicit_content_type(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve()
            validation_dir = output / "validation_images"
            validation_dir.mkdir()
            image = validation_dir / "validation.jxl"
            image.write_bytes(b"\xff\x0a")
            (output / "validation_media.jsonl").write_text(
                json.dumps({"path": "validation_images/validation.jxl"}) + "\n", encoding="utf-8"
            )

            with (
                patch.object(TRAINING_METRICS_SERVICE, "_environment", return_value=({}, output)),
                self.client_session(ServerMode.UNIFIED) as client,
            ):
                response = client.get("/api/metrics/training/runs/anima/media/validation_images/validation.jxl")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "image/jxl")
            self.assertEqual(response.content, b"\xff\x0a")

    def test_training_run_rejects_reversed_step_range(self):
        with self.client_session(ServerMode.UNIFIED) as client:
            response = client.get(
                "/api/metrics/training/runs/anima",
                params={"start_step": 10, "end_step": 1},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("start_step", response.json()["detail"])


class WorkerTrainingMetricsTests(unittest.IsolatedAsyncioTestCase):
    def test_active_worker_history_keeps_early_and_recent_samples(self):
        job = UnifiedJob(
            job_id="long-worker-run",
            job_type=JobType.LOCAL,
            provider="worker",
            status="running",
            config_name="shared",
            created_at=datetime.now(timezone.utc).isoformat(),
            metadata={"worker_id": "worker"},
        )
        history = WorkerRunMetrics()
        with patch("simpletuner.simpletuner_sdk.server.services.worker_run_metrics.monotonic") as clock:
            for step in range(1, 3001):
                clock.return_value = step * 5
                history.record(job, "Worker", {"current": step, "metrics": {"loss": 0.3}})
            worker_name, records = history.snapshot(job)
            steps = [record["step"] for record in records]
            self.assertEqual(worker_name, "Worker")
            self.assertEqual(steps[0], 1)
            self.assertEqual(steps[-360:], list(range(2641, 3001)))
            self.assertEqual(steps, sorted(set(steps)))
            self.assertLessEqual(len(steps), 720)
            clock.return_value += 1801
            self.assertEqual(history.job_ids(), [])
            self.assertIsNone(history.snapshot(job))

    async def test_visible_job_series_is_sampled_and_scoped_to_dispatch(self):
        job = UnifiedJob(
            job_id="worker-run",
            job_type=JobType.LOCAL,
            provider="worker",
            status="running",
            config_name="shared",
            created_at=datetime.now(timezone.utc).isoformat(),
            started_at="2026-01-01T00:00:00+00:00",
            user_id=1,
            metadata={"worker_id": "worker"},
        )
        history = WorkerRunMetrics()
        store = AsyncMock()
        store.get.return_value = job
        store.get_worker_run_history.return_value = {}
        store.list_worker_history_jobs.return_value = [(job, {})]
        owner = Mock(id=1)
        owner.has_permission.return_value = False
        other_user = Mock(id=2)
        other_user.has_permission.return_value = False
        report = {"current": 1, "metrics": {"loss": 0.3, "learning_rate": 0.0001, "ignored": 1}}
        with (
            patch("simpletuner.simpletuner_sdk.server.services.worker_run_metrics.monotonic") as clock,
            patch("simpletuner.simpletuner_sdk.server.services.training_metrics_service.WORKER_RUN_METRICS", history),
            patch(
                "simpletuner.simpletuner_sdk.server.services.training_metrics_service.get_job_repository", return_value=store
            ),
        ):
            clock.return_value = 0
            history.record(job, "Worker", report)
            history.record(job, "Worker", {**report, "current": 3})
            clock.return_value = 6
            history.record(job, "Worker", {"current": 2, "metrics": {"loss": 0.2, "hdit_grid_loss": 0.0}})
            result = await TRAINING_METRICS_SERVICE.get_worker_run(job.job_id, owner)
            self.assertEqual([row["step"] for row in result["records"]], [1, 2])
            self.assertEqual(result["available_metrics"], ["hdit_grid_loss", "learning_rate", "loss"])
            self.assertNotIn("hdit_grid_loss", result["records"][0]["metrics"])
            self.assertEqual(result["records"][1]["metrics"]["hdit_grid_loss"], 0.0)
            self.assertEqual(result["run"]["workers"], [{"id": "worker", "name": "Worker"}])
            job.metadata.update(worker_ids=["worker", "node-2"], worker_names=["Worker", "Another worker"])
            group = await TRAINING_METRICS_SERVICE.get_worker_run(job.job_id, owner)
            self.assertEqual(
                group["run"]["workers"], [{"id": "worker", "name": "Worker"}, {"id": "node-2", "name": "Another worker"}]
            )
            self.assertEqual(group["records"], result["records"])
            self.assertEqual([run["job_id"] for run in await TRAINING_METRICS_SERVICE.list_worker_runs(owner)], [job.job_id])
            store.list_worker_history_jobs.assert_awaited_once_with("metrics", owner.id)
            with self.assertRaises(TrainingMetricsServiceError) as error:
                await TRAINING_METRICS_SERVICE.get_worker_run(job.job_id, other_user)
            self.assertEqual(error.exception.status_code, 404)
            job.started_at = "2026-01-01T00:10:00+00:00"
            self.assertIsNone(history.snapshot(job))
            history.record(job, "Worker", report)
            self.assertEqual(len(history.snapshot(job)[1]), 1)
            clock.return_value = 3600
            self.assertEqual(history.job_ids(), [])

    async def test_finished_metrics_survive_restart_and_stay_scoped_to_job_and_dispatch(self):
        now = datetime.now(timezone.utc).isoformat()
        job = UnifiedJob(
            job_id="original",
            job_type=JobType.LOCAL,
            provider="worker",
            status="running",
            config_name="shared",
            created_at=now,
            started_at=now,
            user_id=1,
            metadata={"worker_id": "worker"},
        )
        newer = replace(job, job_id="newer")
        owner = Mock(id=1, has_permission=Mock(return_value=False))
        other = Mock(id=2, has_permission=Mock(return_value=False))
        with tempfile.TemporaryDirectory() as directory, patch.dict(JobRepository._instances, clear=True):
            database = Path(directory) / "jobs.db"
            jobs = JobRepository(database)
            await jobs.add(job)
            await jobs.add(newer)
            live = WorkerRunMetrics()
            timings = {
                "iterations_per_minute_overall": 30.0,
                "iterations_per_minute_5m": 31.0,
                "iterations_per_minute_15m": 32.0,
                "iterations_per_minute_30m": 33.0,
                "iterations_per_minute_60m": 34.0,
                "samples_per_second": 12.0,
            }
            report = {
                "current": 1,
                "eta_seconds": 3600,
                "metrics": {"loss": 0.3, "iteration_step_time_seconds": 0.25, "unrecognized_timing": 1.0, **timings},
            }
            dataset_runtime = DatasetRuntimeSample.model_validate(
                {
                    "dataset_id": "images",
                    "shard_cache": {"by_reason": {}, "recent": [], "evictions": 2, "evicted_bytes": 4096},
                }
            )
            with patch("simpletuner.simpletuner_sdk.server.services.worker_run_metrics.monotonic") as clock:
                clock.return_value = 5
                await live.capture(jobs, job, "Worker", report)
                clock.return_value = 6
                await live.capture(jobs, job, "Worker", report, dataset_runtime=[dataset_runtime])
                clock.return_value = 10
                await live.capture(jobs, job, "Worker", {**report, "current": 2})
                clock.return_value = 11
                updated = {**report["metrics"], "validation_interval_median_seconds": 75}
                await live.capture(jobs, job, "Worker", {"current": 2, "metrics": updated})
                await live.capture(jobs, newer, "Worker", {**report, "current": 7})
                await jobs.update(job.job_id, {"status": "failed"})
                await live.finish(jobs, job)
            JobRepository.reset_instance()
            reopened = JobRepository(database)
            with (
                patch(
                    "simpletuner.simpletuner_sdk.server.services.training_metrics_service.WORKER_RUN_METRICS",
                    WorkerRunMetrics(),
                ),
                patch(
                    "simpletuner.simpletuner_sdk.server.services.training_metrics_service.get_job_repository",
                    return_value=reopened,
                ),
            ):
                result = await TRAINING_METRICS_SERVICE.get_worker_run(job.job_id, owner)
                self.assertEqual(result["run"]["status"], "failed")
                self.assertEqual(result["dataset_runtime"], [dataset_runtime.model_dump(mode="json")])
                self.assertEqual([row["step"] for row in result["records"]], [1, 2])
                self.assertEqual(
                    result["records"][0]["metrics"],
                    {**timings, "loss": 0.3, "eta_seconds": 3600.0, "step_speed_seconds": 0.25},
                )
                self.assertEqual(result["records"][1]["metrics"]["validation_interval_median_seconds"], 75)
                self.assertEqual((await TRAINING_METRICS_SERVICE.get_worker_run(newer.job_id, owner))["run"]["last_step"], 7)
                self.assertEqual(await TRAINING_METRICS_SERVICE.list_worker_runs(other), [])
                with self.assertRaises(TrainingMetricsServiceError):
                    await TRAINING_METRICS_SERVICE.get_worker_run(job.job_id, other)
                await reopened.update(job.job_id, {"started_at": "2099-01-01T00:00:00+00:00"})
                with self.assertRaises(TrainingMetricsServiceError):
                    await TRAINING_METRICS_SERVICE.get_worker_run(job.job_id, owner)
                await reopened.delete(newer.job_id)
                self.assertIsNone(await reopened.get_worker_run_history(newer, "metrics"))


if __name__ == "__main__":
    unittest.main()
