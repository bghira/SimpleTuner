"""Keep Webshart leases for the shards an aspect-bucket schedule consumes next."""

import logging
from bisect import bisect_right
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import chain

from filelock import FileLock, Timeout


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

    def __init__(self, transport, budget, *, rank=None, shared_ranks=1):
        self.transport = transport
        self.budget = budget
        self.shared_ranks = shared_ranks
        lock_name = ".webshart-prefill.lock" if rank is None else f".webshart-prefill-rank-{rank}.lock"
        self.lock = FileLock(transport.directory / lock_name, thread_local=False)
        self.pool = ThreadPoolExecutor(max_workers=transport.parallelism, thread_name_prefix="webshart-aspect")
        self.futures = {}
        self.leases = {}
        self.slot = None
        self.selected = set()

    def advance(self, plan, step, local_shards, following=None):
        slot = bisect_right(plan.starts, step) - 1
        if self.slot != (plan, slot):
            initial = self.slot is None
            self.slot = (plan, slot)
            if not self.lock.is_locked:
                try:
                    self.lock.acquire(timeout=0)
                except Timeout:
                    pass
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
                logging.getLogger(__name__).info(
                    "Prefilling %d scheduled Webshart shards from batch %d (%d of %d bytes).",
                    len(selected),
                    step,
                    used,
                    limit,
                )
            self.selected = set(selected)
            for shard in self.futures.keys() - self.selected:
                self.futures.pop(shard).cancel()
            if self.lock.is_locked:
                for shard in selected:
                    if shard not in self.futures:
                        self.futures[shard] = self.pool.submit(self.transport.acquire, shard)

        local = dict.fromkeys(shard for shard in local_shards if shard in self.selected)
        for shard in self.leases.keys() - local:
            del self.leases[shard]
        for shard in local:
            if shard not in self.leases:
                future = self.futures.get(shard)
                # A demanded shard takes precedence over speculative work queued before it.
                if future is not None and future.cancel():
                    lease = self.transport.acquire(shard)
                    future = Future()
                    future.set_result(lease)
                    self.futures[shard] = future
                self.leases[shard] = future.result() if future is not None else self.transport.acquire(shard)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.futures.clear()
        self.leases.clear()
        self.lock.release()
