"""Agree on the ready prefix of an on-demand dataset without a collective in the fetch thread."""

from dataclasses import dataclass
from threading import Event
from traceback import format_exception
from uuid import uuid4

import torch.distributed as dist


def format_batch_error(error: Exception) -> str:
    trace = "".join(format_exception(error))[-16384:]
    return f"Original traceback from rank {dist.get_rank()}:\n{trace}"


class ShardAvailability:
    def __init__(self, store, name, stop):
        self.store = store
        self.name = name
        self.stop = stop
        self.limit = 0
        self.published = None
        self.mixing_pass = 0

    def start_pass(self, number):
        self.mixing_pass = number
        self.limit = 0
        self.published = None

    def can_fetch(self, cursor):
        if cursor.position < self.limit:
            return True
        ready = cursor.ready_in_window()
        horizon = cursor.position + ready
        keys = [f"{self.name}/{self.mixing_pass}/{rank}" for rank in range(cursor.spec.dp_size)]
        # A negative value encodes a final length, including a zero-length rank.
        value = horizon if ready else -1 - horizon
        if value != self.published:
            self.store.set(keys[cursor.spec.dp_rank], str(value))
            self.published = value
        while not self.stop.is_set():
            if self.store.check(["failed"]):
                origin = self.store.get("failed").decode()
                raise RuntimeError(f"Another training rank failed while preparing a dataset batch.\n{origin}")
            if self.store.check(keys):
                values = list(map(int, self.store.multi_get(keys)))
                self.limit = min(n if n >= 0 else -1 - n for n in values)
                if cursor.position < self.limit:
                    return True
                if any(n < 0 and -1 - n <= cursor.position for n in values):
                    return False
            self.stop.wait(0.05)
        return False


@dataclass
class DistributedShardReaders:
    store: dist.Store
    stop: Event

    def report_failure(self, error: Exception) -> None:
        if not self.store.check(["failed"]):
            self.store.compare_set("failed", "", format_batch_error(error))

    def fetch(self, iterator, *args):
        try:
            return iterator(*args)
        except Exception as error:
            self.report_failure(error)
            raise

    @classmethod
    def attach(cls, backends):
        samplers = {
            name: backend.sampler
            for name, backend in backends.items()
            if getattr(getattr(backend, "metadata_backend", None), "native_policy", None) == "rank_shard_local"
            and backend.metadata_backend.training_count_is_exact is False
        }
        if not samplers or not dist.is_initialized() or dist.get_world_size() == 1:
            return None
        # Each training epoch owns its namespace, including when resuming the same epoch and step.
        namespace = [str(uuid4()) if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(namespace, src=0)
        store = dist.PrefixStore(namespace[0], dist.distributed_c10d._get_default_store())
        stop = Event()
        for name, sampler in samplers.items():
            sampler.shard_availability = ShardAvailability(store, name, stop)
        return cls(store, stop)
