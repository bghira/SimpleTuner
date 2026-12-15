"""Dispatch dataset checks to selected, authorized training hosts."""

import asyncio
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import BaseModel, Field

from simpletuner.worker_dataset_preflight import PREFLIGHT_WORKER_TIMEOUT, DatasetProbeResult, ProbeError, ProbeTopology
from simpletuner.worker_latency import MAX_WORKERS
from simpletuner.worker_protocol import bundled_dataloader

from .cloud.vast_volume import volume_event
from .dataset_credentials import DatasetCredentialError, dataset_token_environment
from .worker_config import resolve_worker_dataset_snapshot
from .worker_groups import launch_inventory, worker_processes_per_node


class DatasetPreflightRequest(BaseModel):
    environment: str = Field(min_length=1, max_length=160)
    worker_ids: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(min_length=1, max_length=MAX_WORKERS)


class DatasetPreflightReply(BaseModel):
    request_id: UUID
    result: DatasetProbeResult


# One pending request per host. The stream object binds a reply to the original connection.
_pending: dict[str, tuple[UUID, asyncio.Queue, str, asyncio.Future]] = {}
_CONFIG_KEYS = {
    "data_backend_config",
    "output_dir",
    "model_family",
    "model_flavour",
    "cache_dir",
    "cache_dir_text",
    "cache_dir_vae",
    "vae_cache_disable",
    "hf_dataset_token_names",
}


def accept_dataset_preflight_reply(worker_id: str, reply: DatasetPreflightReply) -> None:
    from ..routes.workers import worker_streams

    pending = _pending.get(worker_id)
    if pending is None:
        raise HTTPException(409, "No pending dataset check for this worker.")
    request_id, stream, source, future = pending
    if reply.request_id != request_id or worker_streams.get(worker_id) is not stream or future.done():
        raise HTTPException(409, "No pending dataset check for this worker connection.")
    if reply.result.source != source:
        raise HTTPException(422, "Dataset check result does not match the assigned source.")
    future.set_result(reply.result)


def disconnect_dataset_preflight(worker_id: str, stream: asyncio.Queue) -> None:
    pending = _pending.get(worker_id)
    if pending and pending[1] is stream and not pending[3].done():
        pending[3].set_result(None)


async def _check_host(
    rank: int, worker, config: dict, dataloader: list | None, credentials: dict, nnodes: int, nproc: int
) -> dict:
    from ..routes.workers import worker_streams

    source = "managed" if dataloader is not None else "worker"
    host = {"worker_id": worker.worker_id, "name": worker.name, "rank": rank, "source": source, "datasets": []}
    stream = worker_streams.get(worker.worker_id)
    if stream is None:
        return {**host, "status": "unavailable", "message": "Worker is disconnected."}
    if not stream.dataset_preflight:
        return {**host, "status": "unavailable", "message": "Update the worker agent to run dataset checks."}
    if worker.worker_id in _pending:
        return {**host, "status": "unavailable", "message": "A dataset check is already running on this worker."}

    topology = ProbeTopology(node_rank=rank, nnodes=nnodes, nproc_per_node=nproc) if nnodes > 1 or nproc > 1 else None
    request_id = uuid4()
    future = asyncio.get_running_loop().create_future()
    _pending[worker.worker_id] = request_id, stream, source, future
    try:
        stream.put_nowait(
            {
                "type": "dataset_preflight",
                "request_id": str(request_id),
                "config": config,
                "dataloader": dataloader,
                "topology": topology.model_dump() if topology else None,
                "dataset_token_env": credentials,
            }
        )
        result = await asyncio.wait_for(future, PREFLIGHT_WORKER_TIMEOUT + 8)
    except TimeoutError:
        result = DatasetProbeResult(source=source, error=ProbeError.TIMED_OUT)
    finally:
        del _pending[worker.worker_id]

    if result is None:
        return {
            **host,
            "status": "unavailable",
            "message": "Worker disconnected during the check. Retry after it reconnects.",
        }
    if result.error:
        status = "error" if result.error in {ProbeError.MISSING_CONFIG, ProbeError.INVALID_CONFIG} else "unavailable"
        return {**host, "status": status, "message": result.error.value}

    statuses = {
        check.status for dataset in result.datasets for check in (dataset.input, *(cache.check for cache in dataset.caches))
    }
    status = next((value for value in ("error", "unavailable", "ok") if value in statuses), "skipped")
    return {**host, "status": status, "message": None, "datasets": [dataset.describe() for dataset in result.datasets]}


async def preflight_worker_datasets(body: DatasetPreflightRequest, user) -> dict:
    """Check one saved environment on the selected workers, in machine-rank order."""
    from .training_service import get_config_store

    if not user.is_active or not user.has_permission("job.submit") or not user.has_permission("config.view"):
        raise HTTPException(403, "Dataset checks require permission to view configurations and submit jobs.")
    if len(set(body.worker_ids)) != len(body.worker_ids):
        raise HTTPException(422, "Select each worker only once.")
    by_id = {worker.worker_id: worker for worker in await launch_inventory(user, include_offline=True)}
    for rank, worker_id in enumerate(body.worker_ids):
        if worker_id not in by_id:
            raise HTTPException(404, f"No accessible worker at rank {rank}.")

    environment = body.environment.strip()
    if not environment or environment in {".", ".."} or "/" in environment or "\\" in environment or "\x00" in environment:
        raise HTTPException(422, "Specify a saved environment name.")
    store = get_config_store()
    config_path = store._get_config_path(store._normalize_name(environment))
    if not Path(config_path).resolve().is_relative_to(Path(store.config_dir).resolve()):
        raise HTTPException(404, "Saved environment was not found.")
    try:
        config, _ = store.load_config(environment)
        config, dataloader = resolve_worker_dataset_snapshot(config, store.config_dir)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Saved environment was not found.") from exc
    except (OSError, TypeError, ValueError) as exc:
        raise HTTPException(422, "The saved environment or managed dataset configuration could not be read.") from exc
    if dataloader is None:
        dataloader = bundled_dataloader({"config": config})
    try:
        credentials = await dataset_token_environment(config, user.id)
    except DatasetCredentialError as exc:
        raise HTTPException(422, "Could not resolve the saved dataset credentials.") from exc
    config = {key: value for key, value in config.items() if key in _CONFIG_KEYS}
    selected = [by_id[worker_id] for worker_id in body.worker_ids]
    nnodes = len(selected)
    nproc = worker_processes_per_node(selected)
    checks = []
    for rank, worker in enumerate(selected):
        paths = volume_event(worker, {"config": config, "dataloader": dataloader}, user.id, environment)
        checks.append(_check_host(rank, worker, paths["config"], paths["dataloader"], credentials, nnodes, nproc))
    hosts = await asyncio.gather(*checks)
    return {"environment": environment, "hosts": hosts}
