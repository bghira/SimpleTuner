import tempfile
import unittest
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, call, patch

from simpletuner.helpers.metadata.backends import webshart_window_cache as cache
from simpletuner.helpers.metadata.backends.webshart import WebshartMetadataBackend


class TestTrainingWindowShardRevision(unittest.TestCase):
    def setUp(self):
        self.backend = WebshartMetadataBackend.__new__(WebshartMetadataBackend)
        self.entries = {"sample.jpg": {"offset": 512, "length": 42}}
        self.load = Mock(return_value=self.entries)
        self.backend.data_backend = Mock(format="tar", loader=Mock(get_metadata=self.load))
        self.sleep = self.enterContext(patch("simpletuner.helpers.metadata.backends.webshart.time.sleep"))
        self.transport_error = Exception(
            "HTTP request error: error sending request for url (https://example.test/shard.json)"
        )

    def test_tar_revision_recovers_after_transport_errors(self):
        expected = self.backend._window_shard_revision(7)
        self.load.reset_mock(side_effect=True)
        self.load.side_effect = [self.transport_error, self.transport_error, self.entries]

        self.assertEqual(self.backend._window_shard_revision(7), expected)
        self.assertEqual(self.load.call_args_list, [call(7)] * 3)
        self.assertEqual(self.sleep.call_args_list, [call(0.5), call(1.0)])

    def test_tar_revision_propagates_persistent_transport_error(self):
        self.load.side_effect = self.transport_error

        with self.assertRaises(Exception) as caught:
            self.backend._window_shard_revision(7)

        self.assertIs(caught.exception, self.transport_error)
        self.assertEqual(self.load.call_args_list, [call(7)] * 3)
        self.assertEqual(self.sleep.call_args_list, [call(0.5), call(1.0)])

    def test_tar_revision_does_not_retry_non_transport_errors(self):
        for message in (
            "HTTP request error: HTTP status client error (403 Forbidden) for url (https://example.test/shard.json)",
            "HTTP request error: HTTP status client error (404 Not Found) for url (https://example.test/shard.json)",
            "JSON parsing error: invalid shard index",
        ):
            with self.subTest(message=message):
                error = Exception(message)
                self.load.reset_mock()
                self.load.side_effect = error
                with self.assertRaises(Exception) as caught:
                    self.backend._window_shard_revision(7)

                self.assertIs(caught.exception, error)
                self.load.assert_called_once_with(7)
                self.sleep.assert_not_called()


class TestPreparedTarShards(unittest.TestCase):
    def test_reopen_across_ranks_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            captures = []
            pin = "original"
            path = "https://huggingface.co/datasets/org/data/resolve/" + "a" * 40 + "/"
            source = Mock(format="tar", caption_key=["short", "long"], metadata_cache_dir=tmp, shard_cache_gb=1)
            source.dataset.get_shard_info.side_effect = AssertionError("mutable lookup during caption read")
            source.shard_size.return_value = 1024
            source.num_shards.return_value = 3
            source.get_shard_metadata.return_value = {"sample": {"json_path": "sample.json"}}
            source.loader.get_metadata.side_effect = lambda i: {"sample": {"pin": pin}}

            def make():
                backend = WebshartMetadataBackend.__new__(WebshartMetadataBackend)
                backend.data_backend = source
                backend.id = "photos"
                backend._tar_paths = tuple(path + str(i) for i in range(3))
                backend._window_revision = "recipe"
                backend._recent_windows = OrderedDict()
                backend._window_recipe = object()
                backend._window_require_captions = True
                backend._window_transforms = None
                backend.delete_problematic_images = False
                backend.window_shards = 1
                backend._allows_native_aspect = lambda *args: True

                def scan(*args, shard_indices, window_captions, **kwargs):
                    (shard,) = shard_indices
                    captures.append(shard)
                    ref = f"webshart://{shard}/0/sample.jpg"
                    window_captions[ref] = ["short", "long"]
                    yield "128x128", ref, {"target_size": (128, 128), "json_metadata": {"nested": [1, 2]}}

                backend._scan_rows = scan
                return backend

            first, peer = make(), make()
            with ThreadPoolExecutor(2) as pool:
                results = list(pool.map(lambda b: b._open_training_partition(0), [first, peer]))
            self.assertEqual(results[0], results[1])
            for i in (1, 2):
                first._open_training_partition(i)
            self.assertNotIn(0, first._recent_windows)
            self.assertEqual(first._open_training_partition(0), results[0])
            self.assertEqual(make()._open_training_partition(0), results[0])
            source.shard_of.side_effect = lambda ref: int(ref.removeprefix("webshart://").split("/")[0])
            source.normalize_sample_id.side_effect = lambda ref: ref
            source.read_caption_batch.side_effect = AssertionError("reread TAR sidecars")
            self.assertEqual(
                first.read_caption_batch([f"webshart://{i}/0/sample.jpg" for i in (2, 0, 1)]),
                [["short", "long"]] * 3,
            )
            self.assertEqual(captures, [0, 1, 2])
            self.assertEqual(source.dataset._prefill_acquire.call_count, 3)
            pin = "changed"
            self.assertNotEqual(make()._open_training_partition(0).revision, results[0].revision)
            changed = make()
            changed._window_revision = "another recipe"
            changed._open_training_partition(0)
            self.assertEqual(captures, [0, 1, 2, 0, 0])

    def test_independent_shards_can_prepare_concurrently(self):
        from threading import Event

        started, release = Event(), Event()

        def slow_build():
            started.set()
            self.assertTrue(release.wait(10))
            return [], {}, True

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool:
            root = Path(tmp)
            first = pool.submit(cache.prepared_shard, root, [8], slow_build, geometry_slot=["photos", 8])
            try:
                self.assertTrue(started.wait(5))
                second = pool.submit(cache.prepared_shard, root, [9], lambda: ([], {}, True), geometry_slot=["photos", 9])
                self.assertEqual(second.result(timeout=5), ([], {}))
            finally:
                release.set()
            self.assertEqual(first.result(timeout=5), ([], {}))

    def test_incomplete_builds_are_retried_and_oversize_entries_are_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = Mock(side_effect=[([1], {}, False), ([2], {}, True)])
            self.assertEqual(cache.prepared_shard(root, [0], build)[0], [1])
            self.assertEqual(cache.prepared_shard(root, [0], build)[0], [2])
            read = Mock(side_effect=AssertionError("rescanned"))
            self.assertEqual(cache.prepared_shard(root, [0], read)[0], [2])
            limit = next(root.glob("*.rows")).stat().st_size
            with patch.object(cache, "_CACHE_LIMIT", limit):
                cache.prepared_shard(root, [1], lambda: ([3], {}, True))
                self.assertEqual(len(list(root.glob("*.rows"))), 1)
                cache.prepared_shard(root, [2], lambda: (list(range(1000)), {}, True))
                self.assertEqual(len(list(root.glob("*.rows"))), 1)

    def test_evicted_payload_uses_geometry_and_reads_only_requested_json(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geometry = {"target_size": [128, 128], "json_metadata": {"long": "caption"}}
            build = Mock(return_value=([["square", "a", geometry], ["square", "b", geometry]], {"a": "caption"}, True))
            slot = ["photos", 2]
            with patch.object(cache, "_CACHE_LIMIT", 0):
                cache.prepared_shard(root, ["original-pin"], build, geometry_slot=slot)
                rows, captions = cache.prepared_shard(root, ["original-pin"], build, geometry_slot=slot)
            build.assert_called_once()
            self.assertEqual(captions, {})
            self.assertEqual(len(list(root.glob("*.geometry"))), 1)
            self.assertFalse(list(root.glob("*.rows")))
            backend = WebshartMetadataBackend.__new__(WebshartMetadataBackend)
            backend._window_recipe = object()
            backend.window_shards = 1
            backend.validate_read_view = Mock()
            backend.data_backend = Mock()
            backend.data_backend.normalize_sample_id.side_effect = lambda ref: ref
            backend.data_backend.shard_of.return_value = 2
            backend.data_backend.get_sample_metadata.return_value = {"json_metadata": {"long": "caption"}}
            window = SimpleNamespace(records={ref: record for _, ref, record in rows})
            backend._open_training_partition = Mock(return_value=window)
            view = SimpleNamespace(epoch=1, partition=2)
            self.assertEqual(backend.get_view_metadata(["b", "b"], view), [geometry, geometry])
            backend.data_backend.get_sample_metadata.assert_called_once_with("b")
            cache.prepared_shard(root, ["new-pin"], build, geometry_slot=slot)
            self.assertEqual(build.call_count, 2)
            self.assertEqual(len(list(root.glob("*.geometry"))), 1)

    def test_range_reads_continue_while_demanded_tar_prefills(self):
        from concurrent.futures import Future
        from contextlib import closing
        from types import SimpleNamespace

        from simpletuner.helpers.metadata.backends.webshart_prefill import AspectBatchPrefill, BatchShardSchedule

        with tempfile.TemporaryDirectory() as directory:
            transport = SimpleNamespace(directory=Path(directory), parallelism=1, shard_size=lambda _: 100)
            plan = BatchShardSchedule()
            plan.add(0, [9])
            with closing(AspectBatchPrefill(transport, 100, range_read_on_miss=True)) as prefill:
                fetch = Future()
                self.assertTrue(fetch.set_running_or_notify_cancel())
                prefill.futures[9] = fetch
                with patch.object(fetch, "result", side_effect=AssertionError("waited for the complete TAR")):
                    prefill.advance(plan, 0, [9])
                    self.assertFalse(prefill.leases)
                fetch.set_result("lease")
                prefill.advance(plan, 1, [9])
                self.assertEqual(prefill.leases, {9: "lease"})

    def test_carried_tar_members_do_not_request_historical_shard_leases(self):
        from types import SimpleNamespace

        from simpletuner.helpers.data_backend.webshart import WebshartDataBackend
        from simpletuner.helpers.metadata.backends.webshart_epoch import ShardLocalBatches

        source = WebshartDataBackend.__new__(WebshartDataBackend)
        source.format = "tar"
        cursor = SimpleNamespace(
            sparse_payload_reads=source.supports_sparse_payload_reads,
            shard_of=lambda ref: int(ref.split("/")[0]),
            partition=97,
            window_shards=1,
        )
        self.assertEqual(list(ShardLocalBatches._prefill_shards(cursor, ["1/old", "97/current"])), [97])
        self.assertEqual(list(ShardLocalBatches._prefill_shards(cursor, ["1/old"])), [])

    def test_mutable_source_uses_existing_reader(self):
        self.assertFalse(cache.pinned_tar("https://huggingface.co/data/resolve/main/a.tar"))
        self.assertFalse(cache.pinned_tar("/datasets/local.tar"))
