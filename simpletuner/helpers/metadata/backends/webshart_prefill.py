"""Keep Webshart leases for the shards an aspect-bucket schedule consumes next."""

import logging
import os
import time
from bisect import bisect_right
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import chain
from time import perf_counter

from filelock import FileLock, Timeout

logger = logging.getLogger(__name__)
logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "NOTSET"))


class BatchShardSchedule:
    def __init__(self):
        self.starts = []
        self.groups = []

    def add(self, step, shards):
        group = tuple(dict.fromkeys(shards))
        if not self.groups or group != self.groups[-1]:
            self.starts.append(step)
            self.groups.append(group)

    @classmethod
    def from_index(cls, db, counts, repeats, batch_size, batches):
        """Project the existing global batch schedule onto its physical shard runs."""
        plan = cls()
        starts = [[] for _ in counts]
        shards = [[] for _ in counts]
        for bucket, logical, shard in db.execute("SELECT bucket,logical,shard FROM segments ORDER BY bucket,logical"):
            starts[bucket].append(logical)
            shards[bucket].append(shard)
        runs = list(db.execute("SELECT step,bucket,first_batch FROM batches ORDER BY step"))
        for i, (step, bucket, batch) in enumerate(runs):
            stop = runs[i + 1][0] if i + 1 < len(runs) else batches
            total = counts[bucket] * (1 + repeats)
            boundaries = starts[bucket]
            while step < stop:
                first = (batch * batch_size) % total
                slot = bisect_right(boundaries, first) - 1
                end = boundaries[slot + 1] if slot + 1 < len(boundaries) else total
                # Skip consecutive batches wholly inside the same physical shard run.
                stride = min(stop - step, max(1, (end - first) // batch_size))
                take = min(batch_size, total)
                group = []
                while take:
                    group.append(shards[bucket][slot])
                    n = min(take, end - first)
                    take -= n
                    first = (first + n) % total
                    slot = (slot + 1) % len(boundaries)
                    end = boundaries[slot + 1] if slot + 1 < len(boundaries) else total
                plan.add(step, group)
                step += stride
                batch += stride
        return plan


class AspectBatchPrefill:
    """One cache owner reads ahead. Each rank leases its own inputs through the paired read."""

    def __init__(self, transport, budget, *, rank=None, shared_ranks=1, range_read_on_miss=False):
        self.transport = transport
        self.acquire_with_reason = getattr(transport, "acquire_with_reason", None)
        self.budget = budget
        self.shared_ranks = shared_ranks
        self.range_read_on_miss = range_read_on_miss
        lock_name = ".webshart-prefill.lock" if rank is None else f".webshart-prefill-rank-{rank}.lock"
        self.lock = FileLock(transport.directory / lock_name, thread_local=False)
        self.pool = ThreadPoolExecutor(max_workers=transport.parallelism, thread_name_prefix="webshart-aspect")
        self.futures = {}
        self.leases = {}
        self.slot = None
        self.selected = set()
        self.foreground_lease_seconds = None

    def _owns_cache_lock(self):
        if not self.lock.is_locked:
            try:
                self.lock.acquire(timeout=0)
            except Timeout:
                return False
        return True

    def _acquire(self, shard, reason="prefill"):
        def acquire():
            if self.acquire_with_reason is not None:
                return self.acquire_with_reason(shard, reason)
            return self.transport.acquire(shard)

        for delay in (0.25, 0.5):
            try:
                return acquire()
            except Exception as exc:
                if str(exc) != "Xet download error: Truncated Xet multipart range":
                    raise
                logger.warning("Retrying Webshart shard %s in %.2fs after a truncated Xet range.", shard, delay)
                time.sleep(delay)
        return acquire()

    def _schedule(self, shards, carry_over=()):
        for shard in self.futures.keys() - shards.keys():
            self.futures.pop(shard).cancel()
        for shard in shards:
            if shard not in self.futures:
                reason = "carry_over" if shard in carry_over else "prefill"
                self.futures[shard] = self.pool.submit(self._acquire, shard, reason)

    def prefetch_next_window(self, active, following, width):
        if not self._owns_cache_lock():
            return

        def members(window):
            start = window * width
            return range(start, min(start + width, self.transport.count))

        active = members(active)
        # Keep incoming leases through consumption and count retired downloads until they finish.
        selected = {}
        inflight = 0
        for shard, future in list(self.futures.items()):
            if shard in active:
                selected[shard] = None
                if future.done():
                    future.result()
            elif not future.done():
                if future.cancel():
                    del self.futures[shard]
                else:
                    selected[shard] = None
                    inflight += self.transport.shard_size(shard)
        if following is not None and getattr(self.transport, "lookahead_windows", 1) != 0:
            remaining = self.transport.budget - sum(self.transport.shard_size(shard) for shard in active)
            limit = getattr(self.transport, "max_bytes", None)
            remaining = (remaining if limit is None else min(remaining, limit)) - inflight
            for shard in members(following):
                if shard in selected:
                    continue
                size = self.transport.shard_size(shard)
                if size > remaining:
                    break
                selected[shard] = None
                remaining -= size
        self._schedule(selected)

    def advance(self, plan, step, local_shards, following=None, *, carry_over=()):
        slot = bisect_right(plan.starts, step) - 1
        if self.slot != (plan, slot):
            initial = self.slot is None
            self.slot = (plan, slot)
            self._owns_cache_lock()
            stop = slot + 1
            if self.lock.is_locked:
                # Window plans cover a single active window. An indexed epoch plan spans the entire dataset.
                stop = len(plan.groups) if following is not None else min(len(plan.groups), slot + 2)
            groups = (plan.groups[index] for index in range(slot, stop))
            upcoming = chain(chain.from_iterable(groups), following if self.lock.is_locked and following is not None else ())
            limit = self.budget
            max_bytes = getattr(self.transport, "max_bytes", None)
            if max_bytes is not None or self.shared_ranks > 1:
                active_bytes = sum(self.transport.shard_size(shard) for shard in plan.groups[slot])
                speculative = limit if max_bytes is None else min(limit, max_bytes)
                limit = min(limit, max(active_bytes, speculative // self.shared_ranks))
            selected = {}
            used = 0
            for shard in upcoming:
                if shard in selected:
                    continue
                size = self.transport.shard_size(shard)
                if size > self.budget:
                    continue
                if used + size > limit:
                    break
                used += size
                selected[shard] = None
            if initial and self.lock.is_locked:
                logger.debug(
                    "Prefilling %d scheduled Webshart shards from batch %d (%d of %d bytes).",
                    len(selected),
                    step,
                    used,
                    limit,
                )
            self.selected = set(selected)
            if self.lock.is_locked:
                self._schedule(selected, carry_over)

        started = perf_counter() if logger.isEnabledFor(logging.DEBUG) else None
        local = dict.fromkeys(shard for shard in local_shards if shard in self.selected)
        for shard in self.leases.keys() - local:
            del self.leases[shard]
        for shard in local:
            if shard not in self.leases:
                reason = "carry_over" if shard in carry_over else "read"
                future = self.futures.get(shard)
                if self.range_read_on_miss and (future is None or not future.done()):
                    # The TAR reader leases cached members and can read missing ones while prefill runs.
                    continue
                # A demanded shard takes precedence over speculative work queued before it.
                if future is not None and future.cancel():
                    lease = self._acquire(shard, reason)
                    future = Future()
                    future.set_result(lease)
                    self.futures[shard] = future
                self.leases[shard] = future.result() if future is not None else self._acquire(shard, reason)
        self.foreground_lease_seconds = None if started is None else perf_counter() - started

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.futures.clear()
        self.leases.clear()
        self.lock.release()
