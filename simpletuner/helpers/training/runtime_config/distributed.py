"""Only the global leader touches the runtime journal."""

import torch
import torch.distributed as dist

from ..multi_process import agree_process_failure, broadcast_object_from_main, gather_across_processes


class DistributedChannel:
    def __init__(self, journal, accelerator):
        self.journal = journal
        self.rank = dist.get_rank()
        self.pending = torch.zeros(1, dtype=torch.uint8, device=accelerator.device)

    def receive(self):
        request = None
        if self.rank == 0:
            try:
                request = self.journal.receive()
                self.pending.fill_(int(request is not None))
            except Exception:
                self.pending.fill_(2)
                dist.broadcast(self.pending, src=0)
                raise
        dist.broadcast(self.pending, src=0)
        flag = self.pending.item()
        if flag == 2:
            raise RuntimeError("Leader could not read runtime commands")
        if flag:
            return broadcast_object_from_main(request)

    def agree(self, value):
        return gather_across_processes(value)

    def complete(self, result, snapshot):
        with agree_process_failure("Recording runtime config", self.rank):
            if self.rank == 0:
                self.journal.complete(result, snapshot)

    def close(self):
        if self.journal:
            self.journal.close()
