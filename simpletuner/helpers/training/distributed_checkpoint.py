"""Collect DDP rank state when workers write checkpoints to node-local disks."""

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch.distributed as dist
from accelerate.utils import DistributedType

from simpletuner.helpers.training.multi_process import (
    agree_process_failure,
    broadcast_object_from_main,
    gather_across_processes,
)


def is_multinode_ddp(accelerator):
    return (
        dist.is_available()
        and dist.is_initialized()
        and accelerator.distributed_type in (DistributedType.MULTI_CPU, DistributedType.MULTI_GPU)
        and dist.get_world_size() > int(os.environ.get("LOCAL_WORLD_SIZE", dist.get_world_size()))
    )


@contextmanager
def checkpoint_workspace(path, accelerator):
    """Use the published directory on shared storage and a fresh scratch directory on private storage."""
    if not is_multinode_ddp(accelerator):
        yield path
        return

    rank = dist.get_rank()
    parent = Path(path).parent
    with ExitStack() as stack:
        with agree_process_failure("Probing checkpoint storage", rank):
            parent.mkdir(parents=True, exist_ok=True)
            marker = stack.enter_context(TemporaryDirectory(dir=parent)) if rank == 0 else None
        marker_name = broadcast_object_from_main(Path(marker).name if marker else None)
        private = not (parent / marker_name).is_dir()
        if not any(gather_across_processes(private)):
            yield path
            return

        with agree_process_failure("Preparing rank checkpoint storage", rank):
            local = stack.enter_context(TemporaryDirectory(dir=parent)) if private else path
        yield local
        collect_checkpoint_files(Path(local), Path(path), private)


def collect_checkpoint_files(local, published, private):
    """Transfer only the files absent on the publisher, with bounded memory even for large sampler states."""
    rank = dist.get_rank()
    with agree_process_failure("Listing checkpoint files", rank):
        local_files = (
            [(str(f.relative_to(local)), f.stat().st_size) for f in local.rglob("*") if f.is_file()] if private else []
        )
    inventories = gather_across_processes(local_files)
    with agree_process_failure("Planning checkpoint transfers", rank):
        transfers = []
        if rank == 0:
            paths = set()
            for source, files in enumerate(inventories):
                for name, size in files:
                    if (published / name).is_file():
                        continue
                    if name in paths:
                        raise ValueError(f"Multiple ranks wrote a private checkpoint file named {name}")
                    paths.add(name)
                    transfers.append((source, name, size))

    for source, name, size in broadcast_object_from_main(transfers):
        with ExitStack() as stack:
            with agree_process_failure(f"Opening checkpoint file {name}", rank):
                if rank == source:
                    reader = stack.enter_context((local / name).open("rb"))
                if rank == 0:
                    dest = published / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    writer = stack.enter_context(dest.open("xb", buffering=0))
            remaining = size
            while remaining:
                count = min(remaining, 4 * 1024 * 1024)
                with agree_process_failure(f"Reading checkpoint file {name}", rank):
                    chunk = reader.read(count) if rank == source else None
                    if rank == source and len(chunk) != count:
                        raise OSError(f"Checkpoint file changed during transfer: {name}")
                if rank == source:
                    dist.send_object_list([chunk], dst=0)
                elif rank == 0:
                    received = [None]
                    dist.recv_object_list(received, src=source)
                with agree_process_failure(f"Writing checkpoint file {name}", rank):
                    if rank == 0:
                        writer.write(received[0])
                remaining -= count
