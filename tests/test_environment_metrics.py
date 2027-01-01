import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simpletuner.helpers.training.local_metrics import (
    MANIFEST_FILENAME,
    MEDIA_FILENAME,
    METRICS_FILENAME,
    TIMESTEP_DISTRIBUTION_FILENAME,
    LocalMetricsTracker,
    read_manifest,
    read_metric_records,
)
from simpletuner.simpletuner_sdk.server.services.environment_metrics import merge_local_metrics
from simpletuner.simpletuner_sdk.server.services.training_metrics_service import TrainingMetricsService


def _snapshot(directory):
    return {path.relative_to(directory): path.read_bytes() if path.is_file() else None for path in directory.rglob("*")}


class EnvironmentMetricsTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name).resolve()
        self.first = self.root / "first"
        self.second = self.root / "second"
        for output, metric in [(self.first, "loss"), (self.second, "lr")]:
            tracker = LocalMetricsTracker(output.name, str(output), "common-project")
            tracker.store_init_configuration({})
            tracker.log({metric: 1.25}, step=7)
            tracker.finish()
            timestamp = read_manifest(output)["updated_at"]
            media = output / "validation_images" / "same.png"
            media.parent.mkdir()
            media.write_text(metric)
            for filename, item in [
                (MEDIA_FILENAME, {"path": "validation_images/same.png"}),
                (TIMESTEP_DISTRIBUTION_FILENAME, {"timesteps": [2]}),
            ]:
                row = {"timestamp": timestamp, "step": 7, **item}
                (output / filename).write_text(json.dumps(row) + "\n")

    def test_merge_preserves_steps_reports_and_indexed_validation_media(self):
        original = _snapshot(self.first)
        with merge_local_metrics([self.second, self.first, self.first], self.second):
            pass

        self.assertEqual(_snapshot(self.first), original)
        service = TrainingMetricsService()
        with patch.object(service, "_get_config_store") as store:
            store.return_value.load_config.return_value = ({"output_dir": str(self.second)}, None)
            run = service.get_run("second")
            self.assertEqual(run["run"]["run_name"], "second")
            self.assertEqual(run["run"]["record_count"], 2)
            self.assertEqual(run["available_metrics"], ["loss", "lr"])
            self.assertEqual([row["step"] for row in run["records"]], [7, 7])
            self.assertEqual([row["metrics"] for row in run["records"]], [{"loss": 1.25}, {"lr": 1.25}])
            self.assertEqual(len(run["timesteps"]), 2)
            media = [service.media_path("second", record["path"]).read_text() for record in run["media"]]
            self.assertEqual(media, ["loss", "lr"])
            report = service.report_path("second").read_text()
            self.assertIn(run["media"][0]["path"], report)
            self.assertIn('"record_count":2', report)

        resumed = LocalMetricsTracker("second", str(self.second), "common-project")
        resumed.store_init_configuration({})
        resumed.log({"loss": 1}, step=8)
        self.assertEqual(read_manifest(self.second)["record_count"], 3)

    def test_untracked_destination_uses_the_source_identity(self):
        target = self.root / "new"
        (self.first / MANIFEST_FILENAME).write_text('{"run_name": "first"}')
        with merge_local_metrics([self.first, target], target):
            pass
        self.assertEqual(read_manifest(target)["run_name"], "first")
        self.assertEqual(read_metric_records(target), read_metric_records(self.first))

    def test_same_directory_or_no_source_metrics_does_not_rewrite(self):
        before = _snapshot(self.root)
        with merge_local_metrics([self.first, self.first, self.root / "empty"], self.first):
            pass
        self.assertEqual(_snapshot(self.root), before)

    def test_failure_after_install_restores_original_outputs(self):
        before = _snapshot(self.root)
        for target in [self.second, self.root / "new" / "output"]:
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "save failed"):
                    with merge_local_metrics([self.first, target], target):
                        self.assertTrue(read_metric_records(target))
                        raise ValueError("save failed")
                self.assertEqual(_snapshot(self.root), before)

    def test_report_failure_restores_preexisting_history(self):
        before = _snapshot(self.root)
        with patch("simpletuner.simpletuner_sdk.server.services.environment_metrics.render_static_report") as render:
            render.side_effect = OSError("disk full")
            with self.assertRaisesRegex(OSError, "disk full"):
                with merge_local_metrics([self.first, self.second], self.second):
                    self.fail("report not generated")
        self.assertEqual(_snapshot(self.root), before)

    def test_rejects_symlinks_and_external_media(self):
        for path in (self.first / MANIFEST_FILENAME, self.first / "validation_images" / "same.png"):
            with self.subTest(path=path):
                original = path.rename(path.with_name("original"))
                path.symlink_to(self.second / path.relative_to(self.first))
                before = _snapshot(self.root)
                with self.assertRaises(ValueError):
                    with merge_local_metrics([self.first, self.second], self.second):
                        self.fail("unsafe merge")
                self.assertEqual(_snapshot(self.root), before)
                original.replace(path)

    def test_refuses_to_truncate_incomplete_history(self):
        with (self.second / METRICS_FILENAME).open("a") as handle:
            handle.write('{"step":')
        before = _snapshot(self.root)
        with self.assertRaises(ValueError):
            with merge_local_metrics([self.first, self.second], self.second):
                self.fail("incomplete merge")
        self.assertEqual(_snapshot(self.root), before)
