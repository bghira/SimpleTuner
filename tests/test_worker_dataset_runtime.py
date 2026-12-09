import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simpletuner.helpers.webhooks.worker_telemetry import WorkerTelemetrySender


class DatasetRuntimeTelemetryTests(unittest.TestCase):
    def test_optional_provider_stats_use_the_background_progress_sender(self):
        sender = WorkerTelemetrySender("http://localhost/api/workers/job/example/status", "worker-token")
        stats = {"shard_cache": {"by_reason": {}, "recent": [], "evictions": 1, "evicted_bytes": 12}}
        reporter = Mock(return_value=stats)
        sender.watch_datasets(
            {
                "source": SimpleNamespace(data_backend=SimpleNamespace(worker_runtime_stats=reporter)),
                "unsupported": SimpleNamespace(data_backend=object()),
            }
        )
        session = object()
        with (
            patch.object(sender, "_post") as post,
            patch("simpletuner.helpers.webhooks.worker_telemetry.monotonic") as clock,
        ):
            clock.return_value = 10
            sender._send_batch(session, {"validation": {"validation": {}}})
            reporter.assert_not_called()
            sender._send_batch(session, {"progress": {"progress": {"current": 1}}})
            self.assertEqual(post.call_args.args[-1]["dataset_runtime"], [{"dataset_id": "source", **stats}])
            clock.return_value = 11
            sender._send_batch(session, {"progress": {"progress": {"current": 2}}})
            self.assertNotIn("dataset_runtime", post.call_args.args[-1])
            reporter.assert_called_once_with()
