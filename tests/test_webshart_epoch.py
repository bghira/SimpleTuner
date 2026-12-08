import json
import sqlite3
import unittest
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from simpletuner.helpers.metadata.backends.webshart_epoch import (
    EpochSpec,
    ShardLocalBatches,
    WebshartEpoch,
    WindowedWebshartEpoch,
)
from simpletuner.helpers.metadata.backends.webshart_exclusions import Exclusions, _publish
from simpletuner.helpers.metadata.backends.webshart_geometry import snapshot_path, stage_geometry
from simpletuner.helpers.metadata.backends.webshart_membership import (
    IndexedMembership,
    MembershipPages,
    publish_indexed_membership,
    shard_runs_path,
    write_membership,
)
from simpletuner.helpers.metadata.backends.webshart_prefill import AspectBatchPrefill, BatchShardSchedule


def publish_geometry(path, buckets, shard_of, *, shards_per_partition=None):
    geometry = path.with_name("geometry.json")
    with stage_geometry(geometry, shards_per_partition=shards_per_partition) as (writer, staged):
        ordered = sorted(
            ((bucket, ref) for bucket, refs in buckets.items() for ref in refs),
            key=lambda item: shard_of(item[1]),
        )
        if shards_per_partition is None:
            for bucket, ref in ordered:
                writer.add(bucket, ref, {"ref": ref}, shard=shard_of(ref))
        else:
            for partition, rows in groupby(ordered, key=lambda row: shard_of(row[1]) // shards_per_partition):
                with writer.stage_partition(partition) as (group_writer, part):
                    for bucket, ref in rows:
                        group_writer.add(bucket, ref, {"ref": ref}, shard=shard_of(ref))
                writer.adopt_partition(partition, part)
        counts = writer.finish()
        writer.db.commit()
        digest = writer.digest.hexdigest()
        destination = snapshot_path(geometry, digest)
        if shards_per_partition is not None:
            writer.publish(geometry)
        staged.replace(destination)
    publish_indexed_membership(
        path,
        {
            "view_revision": digest,
            "source_revision": "capture",
            "geometry_sha256": digest,
            "geometry_name": geometry.name,
            "geometry_format": "sqlite-v1",
            "geometry_partition_shards": shards_per_partition,
            "bucket_counts": counts,
        },
    )
    return destination


def _run_rank_owned_stream(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist

    from simpletuner.helpers.data_backend.runtime.shard_availability import DistributedShardReaders

    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        # Rank zero can supply seven batches, rank one only four, at different aspect ratios.
        def members(shard):
            n = (6, 2, 8, 6)[shard]
            return str(shard), {str(shard % 2): [f"{shard}/{i}" for i in range(n)]}

        def opened():
            spec = EpochSpec("test", "rank_shard_local", 0, 1, 2, 2, rank, 4, 0, False, (), sampling_order="sequential")
            return ShardLocalBatches(spec, "s", "v", 4, members, window_shards=1, prefill=None, shard_at=None)

        backend = SimpleNamespace(
            sampler=SimpleNamespace(),
            metadata_backend=SimpleNamespace(native_policy="rank_shard_local", training_count_is_exact=False),
        )
        saved = None
        for resume in (False, True):
            readers = DistributedShardReaders.attach({"test": backend})
            with closing(opened()) as cursor:
                if resume:
                    cursor.load_state_dict(saved)
                result = []
                while backend.sampler.shard_availability.can_fetch(cursor):
                    result.append(cursor.next_batch())
                    if not resume and cursor.position == 2:
                        saved = json.loads(json.dumps(cursor.state_dict()))
                if cursor.position != 4:
                    raise AssertionError(f"Data rank {rank} stopped at {cursor.position}")
                if resume and result != expected[2:]:
                    raise AssertionError("Restored a different rank-owned suffix")
                expected = result
                if any(key != str(rank) for key, _ in result):
                    raise AssertionError("Rank sampled its peer's shard")
            backend.sampler.shard_availability.start_pass(1)
            with closing(opened()) as repeated:
                while backend.sampler.shard_availability.can_fetch(repeated):
                    repeated.next_batch()
                if repeated.position != 4:
                    raise AssertionError("Auxiliary dataset restarted with stale peer availability")
            readers.stop.set()

        readers = DistributedShardReaders.attach({"test": backend})
        if rank == 1:

            def fail():
                raise OSError("truncated shard read")

            with unittest.TestCase().assertRaisesRegex(OSError, "truncated shard read"):
                readers.fetch(fail)
        else:
            with closing(opened()) as cursor, unittest.TestCase().assertRaises(RuntimeError) as peer:
                readers.fetch(backend.sampler.shard_availability.can_fetch, cursor)
            assert "Original traceback from rank 1" in str(peer.exception)
            assert "OSError: truncated shard read" in str(peer.exception)
            assert "in fail" in str(peer.exception)
        readers.stop.set()
    finally:
        dist.destroy_process_group()


class WindowPrefillTests(unittest.TestCase):
    def test_prefill_resumes_at_first_shard_of_saved_window(self):
        spec = EpochSpec("data", "shard_local", 42, 1, 1, 1, 0, 1, 0, False, (), sampling_order="sequential")

        def window(index):
            return str(index), {"bucket": [f"{index}/0", f"{index}/1"]}

        with closing(WindowedWebshartEpoch(spec, "source", "view", 8, window)) as original:
            for _ in range(7):
                original.next_batch()
            saved = original.state_dict()
            expected = [original.next_batch() for _ in range(3)]

        prefill = Mock()
        with closing(WindowedWebshartEpoch(spec, "source", "view", 8, window, window_shards=4, prefill=prefill)) as resumed:
            prefill.advance.assert_not_called()
            resumed.load_state_dict(saved)
            prefill.advance.assert_called_once_with(12)
            self.assertEqual(resumed.state_dict(), saved)
            self.assertEqual([resumed.next_batch() for _ in range(3)], expected)
            self.assertEqual(prefill.advance.call_args.args, (16,))
        prefill.close.assert_called_once()

    def test_shuffled_window_read_ahead_tracks_saved_order_without_changing_batches(self):
        from simpletuner.helpers.metadata.backends.webshart import WebshartMetadataBackend

        spec = EpochSpec("dalle3-512", "shard_local", 25261138, 1, 1, 1, 0, 1, 0, False, ())

        def open_epoch():
            return WindowedWebshartEpoch(
                spec,
                "source",
                "view",
                69,
                lambda i: (str(i), {"bucket": [i, i]}),
                window_shards=1,
            )

        with closing(open_epoch()) as baseline:
            for _ in range(31):
                baseline.next_batch()
            state = baseline.state_dict()
            expected = list(iter(baseline.next_batch, None))
        with TemporaryDirectory() as directory:
            transport = SimpleNamespace(
                directory=Path(directory),
                parallelism=1,
                count=69,
                budget=128,
                max_bytes=16,
                shard_size=lambda i: 10,
                acquire=Mock(side_effect=int),
            )
            prefill = AspectBatchPrefill(transport, 128)
            backend = object.__new__(WebshartMetadataBackend)
            backend._bound_config = {"webshart": {}}
            backend.data_backend = Mock(format="tar")
            backend.data_backend.num_shards.return_value = 69
            backend.data_backend.sequential_prefill.return_value = transport
            backend.data_backend.aspect_batch_prefill.return_value = prefill
            backend._window_recipe = {}
            backend._window_revision = "view"
            backend.window_shards = 1
            backend._source_description = lambda: {"source_revision": "source"}
            backend._window_buckets = lambda i: (str(i), {"bucket": [i, i]})
            with closing(
                backend.open_checkpoint_epoch(replace(spec, sampling_order="sequential"), state["version"])
            ) as resumed:
                resumed.load_state_dict(state)
                self.assertEqual(resumed.state_dict(), state)
                self.assertEqual(resumed.partition, 67)
                self.assertEqual(prefill.futures[49].result(), 49)
                self.assertEqual(resumed.next_batch(), expected[0])
                self.assertEqual(resumed.next_batch(), expected[1])
                self.assertEqual(prefill.futures[5].result(), 5)
                self.assertIn(49, prefill.futures)
                self.assertEqual(list(iter(resumed.next_batch, None)), expected[2:])

    def test_shuffled_window_prefill_respects_shared_disk_and_speculative_limits(self):
        with TemporaryDirectory() as directory:
            transport = SimpleNamespace(
                directory=Path(directory),
                parallelism=1,
                count=5,
                budget=25,
                max_bytes=20,
                shard_size=lambda i: 10,
                acquire=Mock(side_effect=int),
            )
            with closing(AspectBatchPrefill(transport, 25)) as owner, closing(AspectBatchPrefill(transport, 25)) as peer:
                owner.prefetch_next_window(0, 1, 2)
                self.assertFalse(owner.futures)  # Active shards occupy 20 of 25 bytes.
                owner.prefetch_next_window(2, 0, 2)  # The last physical window is partial.
                self.assertEqual(owner.futures[0].result(), 0)
                self.assertEqual(set(owner.futures), {0})
                peer.prefetch_next_window(2, 0, 2)
                self.assertFalse(peer.futures)
                transport.max_bytes = 0
                owner.prefetch_next_window(0, 1, 2)
                self.assertEqual(set(owner.futures), {0})
                owner.prefetch_next_window(1, None, 2)
                self.assertFalse(owner.futures)
                transport.acquire.assert_called_once_with(0)


class WebshartEpochTests(unittest.TestCase):
    def test_pass_seed_stride_is_part_of_the_initial_checkpoint_layout(self):
        spec = EpochSpec("ds", "shard_local", 19, 1, 2, 1, 0, 1, 0, False, (1,))
        self.assertNotIn("pass_seed_stride", spec.checkpoint_layout())
        self.assertEqual(replace(spec, pass_seed_stride=100).checkpoint_layout()["pass_seed_stride"], 100)
        for invalid in (0, -1, True, 1.5, 2**53):
            with self.subTest(stride=invalid), self.assertRaisesRegex(ValueError, "pass seed stride"):
                replace(spec, pass_seed_stride=invalid)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "buckets.json"
        self.buckets = {
            "wide": [f"{shard}/{row}" for shard in range(12) for row in range(4)],
            "square": [f"{shard}/{row}" for shard in range(12) for row in range(4, 12)],
        }
        write_membership(self.path, self.buckets, {"source_revision": "source-1"})
        self.spec = EpochSpec("data", "global", 17, 2, 2, 2, 0, 1, 0, False, (2, 1))

    @staticmethod
    def shard(ref):
        return int(ref.split("/")[0])

    def open(self, spec):
        return WebshartEpoch(self.path.open("rb"), spec, self.shard)

    @staticmethod
    def drain(cursor):
        return list(iter(lambda: cursor.next_batch(), None))

    def test_prefill_tracks_global_aspect_dependencies_and_resume_without_advancing_the_sampler(self):
        buckets = {
            "common": [f"{shard}/{row}" for shard in range(12) for row in range(12)],
            "rare": [f"{shard}/99" for shard in range(12)],
        }
        write_membership(self.path, buckets, {"source_revision": "source-2"})
        for indexed in (False, True):
            if indexed:
                publish_geometry(self.path, buckets, self.shard)
            for repeats, pad in ((0, False), (1, True)):
                spec = replace(
                    self.spec, policy="shard_local", sampling_order="sequential", accumulation=2, pad=pad, repeats=repeats
                )
                with closing(self.open(spec)) as plain, closing(self.open(replace(spec, dp_rank=1))) as peer:
                    expected = self.drain(plain)
                    others = self.drain(peer)
                for rank, reference in enumerate((expected, others)):
                    pf = Mock()
                    with closing(
                        WebshartEpoch(self.path.open("rb"), replace(spec, dp_rank=rank), self.shard, prefill=pf)
                    ) as cursor:
                        for step, (bucket, refs) in enumerate(reference):
                            state = cursor.state_dict()
                            cursor.load_state_dict(state)
                            self.assertEqual(cursor.next_batch(), (bucket, refs))
                            plan, position, local = pf.advance.call_args.args
                            self.assertEqual(list(local), list(map(self.shard, refs)))
                            self.assertEqual(position, step)
                            group = plan.groups[bisect_right(plan.starts, step) - 1]
                            self.assertEqual(
                                group, tuple(dict.fromkeys(self.shard(ref) for ref in expected[step][1] + others[step][1]))
                            )
                        self.assertTrue(any(len(group) > 1 for group in plan.groups))

    def test_foreground_lease_timing_includes_the_acquisition(self):
        transport = SimpleNamespace(
            directory=self.path.parent, parallelism=1, shard_size=lambda shard: 1, acquire=Mock(return_value=9)
        )
        plan = BatchShardSchedule()
        plan.add(0, [9])
        with closing(AspectBatchPrefill(transport, 4)) as prefill:
            with (
                patch.object(prefill, "_owns_cache_lock", return_value=False),
                patch("simpletuner.helpers.metadata.backends.webshart_prefill.logger.isEnabledFor", return_value=True),
                patch("simpletuner.helpers.metadata.backends.webshart_prefill.perf_counter", side_effect=[10.0, 12.5]),
            ):
                prefill.advance(plan, 0, [9])
            self.assertEqual(prefill.foreground_lease_seconds, 2.5)
            self.assertEqual(prefill.leases, {9: 9})
            transport.acquire.assert_called_once_with(9)

    def test_prefetched_shard_recovers_from_truncated_xet_range(self):
        lease = object()
        acquire = Mock(side_effect=[Exception("Xet download error: Truncated Xet multipart range"), lease])
        transport = SimpleNamespace(
            directory=self.path.parent, parallelism=1, budget=4, count=2, shard_size=lambda shard: 1, acquire=acquire
        )
        plan = BatchShardSchedule()
        plan.add(0, [1])
        with patch("time.sleep") as sleep, closing(AspectBatchPrefill(transport, 4)) as prefill:
            prefill.prefetch_next_window(0, 1, 1)
            wait([prefill.futures[1]])
            prefill.advance(plan, 0, [1])
            self.assertIs(prefill.leases[1], lease)
        self.assertEqual(acquire.call_args_list, [call(1), call(1)])
        sleep.assert_called_once_with(0.25)

    def test_foreground_shard_acquisition_limits_retries_to_truncated_xet_ranges(self):
        plan = BatchShardSchedule()
        plan.add(0, [1])
        for message, delays in (
            ("Xet download error: Truncated Xet multipart range", [call(0.25), call(0.5)]),
            ("Xet download error: Xet SHA-256 mismatch", []),
        ):
            with self.subTest(message=message):
                error = Exception(message)
                acquire = Mock(side_effect=error)
                transport = SimpleNamespace(
                    directory=self.path.parent, parallelism=1, shard_size=lambda shard: 1, acquire=acquire
                )
                with (
                    patch("time.sleep") as sleep,
                    closing(AspectBatchPrefill(transport, 4)) as prefill,
                    patch.object(prefill, "_owns_cache_lock", return_value=False),
                ):
                    with self.assertRaises(Exception) as failure:
                        prefill.advance(plan, 0, [1])
                    self.assertIs(failure.exception, error)
                    self.assertFalse(prefill.leases)
                self.assertEqual(acquire.call_args_list, [call(1)] * (1 + len(delays)))
                self.assertEqual(sleep.call_args_list, delays)

    def test_carried_window_prefill_includes_earlier_partitions_after_resume(self):
        for width in (1, 2):
            spec = replace(self.spec, policy="shard_local", sampling_order="sequential", pad=True)

            def members(window):
                start = window * width
                return str(window), {
                    key: [f"{shard}/{row}" for shard in range(start, start + width) for row in range(count)]
                    for key, count in (("common", 8), ("rare", 1))
                }

            def open_cursor(lookahead=None):
                transport = SimpleNamespace(
                    directory=self.path.parent,
                    parallelism=1,
                    budget=12,
                    count=12,
                    shard_size=lambda shard: 1,
                    acquire=lambda shard: shard,
                    acquire_with_reason=Mock(side_effect=lambda shard, reason: shard),
                    shard_at=int,
                )
                if lookahead is not None:
                    transport.prefetch_positions = lambda first: range(first, min(first + (1 + lookahead) * width, 12))
                return ShardLocalBatches(
                    spec,
                    "source",
                    "view",
                    12 // width,
                    members,
                    window_shards=width,
                    prefill=AspectBatchPrefill(transport, 12),
                    shard_at=None,
                    shard_of=self.shard,
                )

            for horizon in (None, 0, 1, 2):
                with closing(open_cursor(horizon)) as cursor:
                    cursor.next_batch()
                    expected_windows = 2 if horizon is None else 1 + horizon
                    self.assertEqual(cursor.prefill.selected, set(range(expected_windows * width)))
            with closing(open_cursor()) as cursor:
                for _ in range(3):
                    cursor.next_batch()
                state = cursor.state_dict()
            with closing(open_cursor()) as cursor:
                cursor.load_state_dict(state)
                rare = []
                for key, refs in iter(cursor.next_batch, None):
                    plan, slot = cursor.prefill.slot
                    dependencies = {self.shard(ref) for ref in cursor.global_batch()}
                    self.assertEqual(set(plan.groups[slot]), dependencies)
                    self.assertEqual(set(cursor.prefill.leases), {self.shard(ref) for ref in refs})
                    if key == "rare":
                        rare.append(dependencies)
                self.assertIn({0, 1, 2, 3}, rare)
                acquisitions = cursor.prefill.transport.acquire_with_reason.call_args_list
                self.assertIn(call(0, "carry_over"), acquisitions)

    def test_sparse_parquet_carry_preserves_batches_without_leasing_old_shards(self):
        spec = replace(self.spec, policy="shard_local", sampling_order="sequential", pad=True)

        def members(shard):
            return str(shard), {"common": [f"{shard}/{i}" for i in range(8)], "rare": [f"{shard}/8"]}

        transport = SimpleNamespace(
            directory=self.path.parent,
            parallelism=1,
            budget=32,
            count=8,
            shard_size=lambda shard: 1,
            acquire=lambda shard: shard,
            shard_at=int,
        )

        def open_cursor(sparse):
            return ShardLocalBatches(
                spec,
                "source",
                "view",
                8,
                members,
                window_shards=1,
                shard_at=None,
                shard_of=self.shard,
                prefill=AspectBatchPrefill(transport, 32) if sparse else None,
                sparse_payload_reads=sparse,
            )

        with closing(open_cursor(False)) as original:
            original.next_batch()
            state = original.state_dict()
            expected = list(iter(original.next_batch, None))
        with closing(open_cursor(True)) as sparse:
            sparse.load_state_dict(state)
            actual = []
            for batch in iter(sparse.next_batch, None):
                actual.append(batch)
                self.assertTrue(sparse.prefill.selected <= {sparse.partition, sparse.partition + 1})
            self.assertEqual(actual, expected)
            self.assertTrue(any(len({self.shard(ref) for ref in refs}) > 1 for _, refs in actual))

    def test_uneven_online_shards_end_together_with_gloo_and_resume(self):
        import torch.multiprocessing as mp

        mp.spawn(_run_rank_owned_stream, args=(str(self.path.with_suffix(".gloo")),), nprocs=2, join=True)

    def test_rank_owned_rotation_carry_prefill_and_resume(self):
        def members(shard):
            sizes = (97, 65, 33) if shard < 32 else (31, 31, 31)
            return str(shard), {k: [f"{shard}/{k}/{i}" for i in range(n)] for k, n in zip("abc", sizes)}

        all_refs = set()
        for rank in range(32):
            spec = replace(
                self.spec, policy="rank_shard_local", batch_size=32, dp_size=32, dp_rank=rank, sampling_order="sequential"
            )

            def opened(prefill=None):
                return ShardLocalBatches(
                    spec, "s", "v", 64, members, window_shards=1, prefill=prefill, shard_at=None, shard_of=self.shard
                )

            transport = SimpleNamespace(
                directory=self.path.parent, parallelism=1, shard_size=lambda _: 1, acquire=lambda shard: shard, count=64
            )
            with closing(opened(AspectBatchPrefill(transport, 2, rank=rank))) as cursor:
                batches, states = [], []
                for bucket, refs in iter(cursor.next_batch, None):
                    self.assertEqual(len(refs), 32)
                    self.assertTrue(all(r.split("/")[1] == bucket for r in refs))
                    self.assertTrue(all(self.shard(r) % 32 == rank for r in refs))
                    self.assertEqual(cursor.prefill.selected, {rank, rank + 32})
                    batches.append((bucket, refs))
                    states.append(json.loads(json.dumps(cursor.state_dict())))
            self.assertEqual("".join(k for k, _ in batches), "abcabaabc")
            for (key, refs), original_size in zip(batches[-3:], (97, 65, 33)):
                self.assertEqual(refs[0], f"{rank}/{key}/{original_size-1}")
                self.assertEqual(refs[1:], [f"{rank+32}/{key}/{i}" for i in range(31)])
            for offset, state in enumerate(states):
                with closing(opened()) as cursor:
                    cursor.load_state_dict(state)
                    self.assertEqual(self.drain(cursor), batches[offset + 1 :])
            refs = {r for _, batch in batches for r in batch}
            self.assertEqual(len(refs), 9 * 32)
            self.assertTrue(refs.isdisjoint(all_refs))
            all_refs.update(refs)

    def test_legacy_carry_checkpoint_keeps_bucket_major_order(self):
        spec = replace(self.spec, policy="shard_local", dp_size=1, sampling_order="sequential")

        def opened(legacy):
            return ShardLocalBatches(
                spec,
                "s",
                "v",
                1,
                lambda _: ("revision", {"a": range(6), "b": range(4)}),
                window_shards=1,
                prefill=None,
                shard_at=None,
                legacy=legacy,
            )

        with closing(opened(True)) as cursor:
            cursor.next_batch()
            saved = cursor.state_dict()
            self.assertEqual(saved["version"], "shard-carry-v1")
        with closing(opened(True)) as cursor:
            cursor.load_state_dict(saved)
            self.assertEqual([key for key, _ in self.drain(cursor)], list("aabb"))
        with closing(opened(False)) as cursor:
            self.assertEqual([key for key, _ in self.drain(cursor)], list("ababa"))

    def test_shared_cache_pins_an_older_shard_for_an_upcoming_batch(self):
        acquired = []
        transport = SimpleNamespace(
            directory=self.path.parent,
            parallelism=1,
            shard_size=lambda shard: 10,
            acquire=lambda shard: acquired.append(shard) or object(),
        )
        plan = BatchShardSchedule()
        plan.add(0, [8])
        plan.add(1, [2, 8, 9])
        plan.add(2, [10])
        with closing(AspectBatchPrefill(transport, 30)) as leader, closing(AspectBatchPrefill(transport, 30)) as peer:
            leader.advance(plan, 0, [8])
            earlier = leader.futures[2].result()
            self.assertEqual(leader.selected, {8, 2, 9})
            self.assertNotIn(10, leader.futures)
            peer.advance(plan, 0, [8])
            self.assertFalse(peer.futures)
            leader.advance(plan, 1, [2, 8])
            peer.advance(plan, 1, [9])
            self.assertIs(leader.leases[2], earlier)
            self.assertEqual(acquired.count(2), 1)
            self.assertEqual(set(peer.leases), {9})
            leader.advance(plan, 2, [10])
            self.assertEqual(set(leader.leases), {10})
            self.assertEqual(set(leader.futures), {10})

    def test_same_coverage_distinct_rank_assignment_and_shard_locality(self):
        reference = Counter(ref for members in self.buckets.values() for ref in members)
        mixed = {}
        for policy in ("shard_local", "global"):
            data = []
            for rank in range(2):
                with closing(self.open(replace(self.spec, policy=policy, dp_rank=rank))) as cursor:
                    data.append(self.drain(cursor))
                    self.assertEqual(len(data[-1]), cursor.batches)
            self.assertEqual([b for b, _ in data[0]], [b for b, _ in data[1]])
            self.assertEqual(Counter(ref for batches in data for _, refs in batches for ref in refs), reference)
            mixed[policy] = sum(len({self.shard(ref) for ref in left[1] + right[1]}) > 1 for left, right in zip(*data))
        self.assertEqual(mixed["shard_local"], 0)
        self.assertGreater(mixed["global"], 12)

    def test_sequential_order_is_physical_and_resume_rejects_a_different_order(self):
        spec = replace(self.spec, policy="shard_local", sampling_order="sequential")
        for indexed in (False, True):
            with self.subTest(indexed=indexed):
                if indexed:
                    publish_geometry(self.path, self.buckets, self.shard)
                with closing(self.open(spec)) as cursor:
                    bucket, refs = cursor.next_batch()
                    self.assertEqual(refs, self.buckets[bucket][: spec.batch_size])
                    checkpoint = cursor.state_dict()
                    remaining = self.drain(cursor)
                    all_batches = [(bucket, refs), *remaining]
                    shards = [self.shard(ref) for _, batch in all_batches for ref in batch]
                    self.assertEqual(shards, sorted(shards))
                with closing(self.open(spec)) as cursor:
                    cursor.load_state_dict(checkpoint)
                    self.assertEqual(self.drain(cursor), remaining)
                with closing(self.open(replace(spec, sampling_order="shuffled"))) as cursor:
                    self.assertNotIn("sampling_order", cursor.state_dict()["layout"])
                    with self.assertRaisesRegex(ValueError, "unchanged source"):
                        cursor.load_state_dict(checkpoint)

    def test_cursor_resume_and_index_reuse(self):
        for policy in ("global", "shard_local"):
            spec = replace(self.spec, policy=policy)
            with closing(self.open(spec)) as first:
                first.next_batch()
                first.next_batch()
                state = json.loads(json.dumps(first.state_dict()))
                rest = self.drain(first)
            with (
                patch.object(self, "shard", side_effect=AssertionError("rebuilt shard index")),
                closing(self.open(spec)) as resumed,
            ):
                resumed.load_state_dict(state)
                self.assertEqual(self.drain(resumed), rest)
            with closing(self.open(replace(spec, batch_size=1))) as changed:
                with self.assertRaisesRegex(ValueError, "unchanged"):
                    changed.load_state_dict(state)

    def test_published_shard_ranges_reopen_without_membership_traversal(self):
        spec = replace(self.spec, policy="shard_local", dp_size=8, topology=(8, 1))
        original = {"wide": [f"4/{i}" for i in range(300)] + ["3/1", "4/300"], "empty": [], "square": ["1/0"]}
        write_membership(self.path, original, {"source_revision": "source-1"})
        baseline = []
        for rank in range(spec.dp_size):
            with closing(self.open(replace(spec, dp_rank=rank))) as cursor:
                baseline.append(self.drain(cursor))

        write_membership(self.path, original, {"source_revision": "source-1"}, shard_of=self.shard)
        with self.path.open("rb") as source:
            pages = MembershipPages.open(source)
            index = shard_runs_path(self.path, pages.header["view_revision"])
        self.assertTrue(index.is_file())

        for rank in range(spec.dp_size):
            with (
                patch.object(MembershipPages, "iter_refs", side_effect=AssertionError("scanned membership")),
                patch.object(self, "shard", side_effect=AssertionError("parsed a sample reference")),
            ):
                cursor = self.open(replace(spec, dp_rank=rank))
            with closing(cursor):
                self.assertEqual(
                    cursor.db.execute("SELECT shard,bucket,start,n FROM runs ORDER BY bucket,start").fetchall(),
                    [(4, 0, 0, 300), (3, 0, 300, 1), (4, 0, 301, 1), (1, 2, 0, 1)],
                )
                self.assertEqual(self.drain(cursor), baseline[rank])

        with self.assertRaisesRegex(ValueError, "invalid literal"):
            write_membership(self.path, {"wide": ["bad/1"]}, {"source_revision": "source-1"}, shard_of=self.shard)
        with self.path.open("rb") as source:
            self.assertEqual(MembershipPages.open(source).header["view_revision"], pages.header["view_revision"])

        index.unlink()
        with (
            patch.object(MembershipPages, "iter_refs", side_effect=AssertionError("fell back to a membership scan")),
            self.assertRaisesRegex(FileNotFoundError, "shard ranges"),
        ):
            self.open(spec)

    def test_indexed_shard_local_schedule_is_shared_and_pinned(self):
        spec = replace(self.spec, policy="shard_local", dp_size=8, topology=(8, 1), pad=True)
        expected = []
        for rank in range(spec.dp_size):
            with closing(self.open(replace(spec, dp_rank=rank))) as cursor:
                expected.append(self.drain(cursor))

        buckets = {bucket: [f"webshart://{ref}/image.jpg" for ref in refs] for bucket, refs in self.buckets.items()}
        publish_geometry(self.path, buckets, lambda ref: self.shard(ref.removeprefix("webshart://")), shards_per_partition=2)
        build = WebshartEpoch._order_shards

        def read_rank(rank):
            with closing(self.open(replace(spec, dp_rank=rank))) as cursor:
                schedule = Path(cursor.db.execute("PRAGMA database_list").fetchone()[2])
                batches = [
                    (bucket, [ref.split("//", 1)[1].rsplit("/", 1)[0] for ref in refs])
                    for bucket, refs in self.drain(cursor)
                ]
                return schedule, batches

        with (
            patch.object(WebshartEpoch, "_order_shards", autospec=True, side_effect=build) as builds,
            ThreadPoolExecutor(max_workers=spec.dp_size) as pool,
        ):
            ranks = list(pool.map(read_rank, range(spec.dp_size)))
        self.assertEqual(builds.call_count, 1)
        self.assertEqual(len({path for path, _ in ranks}), 1)
        self.assertEqual([batches for _, batches in ranks], expected)

        schedule = ranks[0][0]
        next_spec = replace(spec, epoch=spec.epoch + 1)
        with patch(
            "simpletuner.helpers.metadata.backends.webshart_epoch.FileLock",
            side_effect=AssertionError("warm schedule took a write lock"),
        ):
            pinned = self.open(spec)
        with closing(pinned):
            pinned.next_batch()
            state = pinned.state_dict()
            old_inode = schedule.stat().st_ino
            with (
                patch.object(WebshartEpoch, "_order_shards", side_effect=RuntimeError("interrupted schedule build")),
                self.assertRaisesRegex(RuntimeError, "interrupted schedule build"),
            ):
                self.open(next_spec)
            self.assertEqual(schedule.stat().st_ino, old_inode)
            with closing(self.open(next_spec)) as next_epoch:
                self.assertNotEqual(schedule.stat().st_ino, old_inode)
                self.assertEqual(next_epoch.batches, pinned.batches)
            remaining = self.drain(pinned)
        with closing(self.open(spec)) as resumed:
            resumed.load_state_dict(state)
            self.assertEqual(self.drain(resumed), remaining)

    def test_resume_validates_the_complete_fixed_layout_with_bounded_state(self):
        with closing(self.open(self.spec)) as cursor:
            start = cursor.state_dict()
            for _ in range(cursor.batches):
                cursor.next_batch()
            end = cursor.state_dict()
            self.assertEqual({**end, "position": 0}, start)
            self.assertEqual(len(json.dumps(start)), len(json.dumps(end)) - len(str(end["position"])) + 1)
        changes = (
            {"batch_size": 1},
            {"dp_size": 3},
            {"dp_rank": 1},
            {"accumulation": 3},
            {"repeats": 2},
            {"pad": True},
            {"policy": "shard_local"},
            {"topology": (2, 2)},
            {"seed": 3},
            {"occurrence_revision": "changed"},
            {"epoch": 3},
        )
        for change in changes:
            with self.subTest(change=change), closing(self.open(replace(self.spec, **change))) as cursor:
                with self.assertRaisesRegex(ValueError, "unchanged"):
                    cursor.load_state_dict(end)

    def test_sparse_buckets_repeats_accumulation_padding_and_publication_replacement(self):
        write_membership(self.path, {"a": ["4/1", "3/2", "4/3"], "b": []}, {"source_revision": "source-1"})
        for policy in ("global", "shard_local"):
            spec = replace(self.spec, policy=policy, repeats=1, accumulation=2, pad=True)
            outputs = []
            for rank in range(2):
                with closing(self.open(replace(spec, dp_rank=rank))) as cursor:
                    outputs.extend(ref for _, refs in self.drain(cursor) for ref in refs)
            self.assertEqual(len(outputs), 8)
            self.assertTrue(all(outputs.count(ref) >= 2 for ref in ("4/1", "3/2", "4/3")))
            with closing(self.open(replace(spec, pad=False))) as cursor:
                self.assertEqual(cursor.batches, 0)
        with closing(self.open(self.spec)) as first:
            state = first.state_dict()
        write_membership(self.path, {"a": ["1/1"]}, {"source_revision": "source-1"})
        with closing(self.open(self.spec)) as new:
            with self.assertRaisesRegex(ValueError, "unchanged"):
                new.load_state_dict(state)


def distributed_filter(rank, path, rendezvous, transport):
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist

    from simpletuner.helpers.metadata.backends.webshart_exclusions import collect_exclusions
    from simpletuner.helpers.metadata.backends.webshart_membership import MembershipPages

    if transport == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(transport, rank=rank, world_size=2, init_method=rendezvous)
    try:

        def describe():
            with path.open("rb") as file:
                return MembershipPages.open(file).describe()

        backend = SimpleNamespace(
            cache_file=path,
            data_backend=SimpleNamespace(_cache_path=Path, shard_of=lambda ref: int(ref) // 100),
            accelerator=SimpleNamespace(is_local_main_process=rank == 0),
            describe=describe,
            reload_cache=lambda **kwargs: None,
        )
        with collect_exclusions(backend) as changes:
            for row in range(rank, 301, 2):
                changes.add(str(row), "wide", "nsfw")
        assert describe().accepted_samples == 1
        with path.open("rb") as file:
            assert MembershipPages.open(file).read_page("wide", 0, 2) == (["301"], 1)
        try:
            with collect_exclusions(backend) as changes:
                changes.add("301", "wide", "decode")
                if rank == 1:
                    raise OSError("decode failed")
        except (RuntimeError, OSError):
            pass
        else:
            raise AssertionError("failure on one rank did not abort the transaction")
        assert describe().accepted_samples == 1
    finally:
        dist.destroy_process_group()


class FilterPublicationTests(unittest.TestCase):
    def test_sparse_exclusions_preserve_index_and_pinned_readers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "membership.json"
            from simpletuner.helpers.data_backend.webshart import WebshartDataBackend
            from simpletuner.helpers.metadata.backends.webshart_geometry import geometry_lookup

            def shard_of(ref):
                return WebshartDataBackend.parse_sample_id(ref).shard_idx

            wide = [f"webshart://{shard}/{row}/wide.jpg" for shard in range(3) for row in range(300)]
            square = ["webshart://0/301/square.jpg", "webshart://0/302/square.jpg"]
            original = publish_geometry(path, {"wide": wide, "square": square}, shard_of, shards_per_partition=1)
            original_stat = original.stat()
            rejected = {wide[0], wide[1], wide[298], wide[-1], *wide[300:600]}
            with path.open("rb") as old, closing(sqlite3.connect("")) as db:
                pinned = MembershipPages.open(old)
                ledger = Exclusions(db)
                for ref in rejected:
                    ledger.add(ref, "wide", "decode")
                for ref in square:
                    ledger.add(ref, "square", "nsfw")
                expected = pinned.header["view_revision"]
                with patch.object(IndexedMembership, "iter_refs", side_effect=AssertionError("scanned base refs")):
                    _publish(path, expected, db)
                    _publish(path, expected, db)
                self.assertEqual(pinned.read_page("wide", 298, 3), (wide[298:301], 900))
            self.assertEqual(original.stat().st_ino, original_stat.st_ino)
            self.assertEqual(original.stat().st_mtime_ns, original_stat.st_mtime_ns)

            kept = [ref for ref in wide if ref not in rejected]
            with path.open("rb") as current:
                view = MembershipPages.open(current)
                self.assertEqual(view.read_page(None, 294, 9), (kept[294:303], len(kept)))
                self.assertEqual(view.read_page("square", 0, 1), ([], 0))
                positions = [300, 0, len(kept) - 1, 300]
                selected = [kept[i] for i in positions]
                self.assertEqual(view.read_positions("wide", positions), selected)
                with closing(view.open_geometry()) as db:
                    self.assertEqual(db.execute("SELECT id FROM partitions ORDER BY id").fetchall(), [(0,), (1,), (2,)])
                    lookup = geometry_lookup(path, view.header, db)
                    self.assertEqual(lookup.get_metadata_batch(selected), [{"ref": ref} for ref in selected])
                all_workers = [ref for worker in range(3) for ref in view.partition(worker, 3)]
                self.assertEqual(all_workers, kept)
                revision = view.header["view_revision"]

            for policy in ("global", "shard_local"):
                spec = EpochSpec("data", policy, 7, 2, 2, 1, 0, 1, 0, False, (1, 1))
                with (
                    patch.object(IndexedMembership, "iter_refs", side_effect=AssertionError("scanned base refs")),
                    closing(WebshartEpoch(path.open("rb"), spec, shard_of)) as epoch,
                ):
                    produced = [ref for _, refs in WebshartEpochTests.drain(epoch) for ref in refs]
                    self.assertEqual(Counter(produced), Counter(kept))

            with closing(sqlite3.connect("")) as db:
                ledger = Exclusions(db)
                ledger.add(kept[0], "wide", "nsfw")
                ledger.add("wrong/0", "wide", "decode")
                with self.assertRaisesRegex(ValueError, "outside"):
                    _publish(path, revision, db)
                with path.open("rb") as current:
                    self.assertEqual(MembershipPages.open(current).header["view_revision"], revision)
                db.execute("DELETE FROM exclusions WHERE ref='wrong/0'")
                _publish(path, revision, db)
                with path.open("rb") as current:
                    view = MembershipPages.open(current)
                    self.assertEqual(view.read_page(None, 0, 3), (kept[1:4], len(kept) - 1))
                    self.assertEqual(view.header["exclusion_counts"], {"decode": len(rejected), "nsfw": 3})

    def test_routing_index_adopts_independently_built_shard_groups(self):
        from contextlib import ExitStack

        with TemporaryDirectory() as directory, ExitStack() as stack:
            target = Path(directory) / "metadata.json"
            prepared = {}
            for shard in (1, 0):
                writer, path = stack.enter_context(stage_geometry(target))
                writer.pin_shard(shard, f"pin-{shard}")
                writer.add("square", f"webshart://{shard}/0/image.jpg", {}, shard=shard)
                writer.finish()
                writer.db.commit()
                prepared[shard] = path

            adopted, _ = stack.enter_context(stage_geometry(target, shards_per_partition=1))
            with self.assertRaisesRegex(ValueError, "outside its partition"):
                adopted.adopt_partition(0, prepared[1])
            for shard in (0, 1):
                adopted.adopt_partition(shard, prepared[shard])
            self.assertEqual(adopted.finish(), {"square": 2})

            self.assertEqual(
                adopted.db.execute("SELECT * FROM bucket_partitions ORDER BY start").fetchall(),
                [("square", 0, 1, 0), ("square", 1, 1, 1)],
            )
            self.assertEqual(
                adopted.db.execute("SELECT * FROM runs ORDER BY shard").fetchall(),
                [(0, "square", 0, 1), (1, "square", 1, 1)],
            )
            self.assertEqual(
                adopted.db.execute("SELECT * FROM shards ORDER BY position").fetchall(), [(0, "pin-0"), (1, "pin-1")]
            )

    def test_unmodified_partition_files_are_reused_when_publishing_a_new_view(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "membership.json"
            from simpletuner.helpers.data_backend.webshart import WebshartDataBackend

            def shard_of(ref):
                return WebshartDataBackend.parse_sample_id(ref).shard_idx

            buckets = {"wide": ["webshart://0/0/a.jpg", "webshart://4/0/b.jpg"]}
            first = publish_geometry(path, buckets, shard_of, shards_per_partition=4)
            with closing(sqlite3.connect(first)) as db:
                parts = dict(db.execute("SELECT id,digest FROM partitions"))
            retained = snapshot_path(path.with_name("geometry.json"), parts[0])
            inode = retained.stat().st_ino
            buckets["wide"][1] = "webshart://4/0/c.jpg"
            second = publish_geometry(path, buckets, shard_of, shards_per_partition=4)
            self.assertNotEqual(first, second)
            with closing(sqlite3.connect(second)) as db:
                replaced = dict(db.execute("SELECT id,digest FROM partitions"))
            self.assertEqual(replaced[0], parts[0])
            self.assertNotEqual(replaced[1], parts[1])
            self.assertEqual(retained.stat().st_ino, inode)

    def test_ranks_agree_after_success_and_rollback(self):
        import os

        import torch.distributed as dist
        from torch.multiprocessing import spawn

        if not dist.is_available():
            self.skipTest("PyTorch distributed unavailable")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "membership.json"
            publish_geometry(path, {"wide": list(map(str, range(302)))}, lambda ref: int(ref) // 100)
            spawn(
                distributed_filter,
                args=(path, (path.parent / "rendezvous").as_uri(), os.environ.get("WEBSHART_TEST_TRANSPORT", "gloo")),
                nprocs=2,
            )

    def test_pinned_readers_atomic_failure_and_sparse_page(self):
        from simpletuner.helpers.metadata.backends.webshart_exclusions import read_exclusion_page
        from simpletuner.helpers.metadata.backends.webshart_membership import MembershipPages

        with TemporaryDirectory() as directory:
            path = Path(directory) / "membership.json"
            write_membership(path, {"wide": ["a", "b"], "square": ["c", "d"]}, {"source_revision": "capture"})
            with path.open("rb") as source, closing(sqlite3.connect("")) as db:
                pinned = MembershipPages.open(source)
                ledger = Exclusions(db)
                ledger.add("a", "wide", "nsfw")
                ledger.add("a", "wide", "nsfw")
                _publish(path, pinned.header["view_revision"], db)
                _publish(path, pinned.header["view_revision"], db)
                self.assertEqual(pinned.read_page(None, 0, 4)[0], ["a", "b", "c", "d"])
                with path.open("rb") as new:
                    revision = MembershipPages.open(new).header["view_revision"]
                db.execute("DELETE FROM exclusions")
                ledger.add("x", "wide", "decode")
                with self.assertRaisesRegex(ValueError, "outside"):
                    _publish(path, revision, db)
                with path.open("rb") as new:
                    self.assertEqual(MembershipPages.open(new).header["view_revision"], revision)
                db.execute("DELETE FROM exclusions")
                ledger.add("c", "square", "decode")
                _publish(path, revision, db)
                with path.open("rb") as new:
                    view = MembershipPages.open(new)
                    self.assertEqual(view.read_page(None, 0, 4), (["b", "d"], 2))
                    self.assertEqual(
                        read_exclusion_page(path, view.header, None, 1, 1), ({"nsfw": 1, "decode": 1}, [("c", "decode")])
                    )
                    self.assertEqual(read_exclusion_page(path, view.header, "nsfw", 5, 0), ({"nsfw": 1}, [("a", "nsfw")]))
