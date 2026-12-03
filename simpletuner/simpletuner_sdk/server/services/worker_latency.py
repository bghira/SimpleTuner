"""Dispatch peer latency probes over the workers' existing command streams."""

import asyncio
from math import ceil
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import BaseModel, Field, FiniteFloat, field_validator

from simpletuner.worker_latency import MAX_WORKERS, PING_CONCURRENCY, PING_TIMEOUT, ProbeStatus
from simpletuner.worker_protocol import normalize_worker_address

from .worker_repository import get_worker_repository


class WorkerSelection(BaseModel):
    worker_ids: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(min_length=2, max_length=MAX_WORKERS)

    @field_validator("worker_ids")
    @classmethod
    def unique_ids(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("Select each worker only once.")
        return value


class LatencyRequest(WorkerSelection):
    """Workers selected for ICMP latency measurements."""


class LatencyResult(BaseModel):
    request_id: UUID
    results: dict[str, Annotated[FiniteFloat, Field(ge=0, strict=True)] | ProbeStatus] = Field(max_length=MAX_WORKERS)


_pending: dict[tuple[UUID, str], tuple[set[str], asyncio.Future]] = {}


def accept_latency_result(worker_id: str, result: LatencyResult) -> None:
    pending = _pending.get((result.request_id, worker_id))
    if pending is None or pending[1].done():
        raise HTTPException(409, "No pending latency test for this worker.")
    targets, future = pending
    if result.results.keys() != targets:
        raise HTTPException(422, "Results must match the assigned targets.")
    future.set_result(result.results)


def peer_address(worker):
    try:
        return normalize_worker_address(worker.distributed_address or worker.gpu_info.get("hostname"))
    except ValueError:
        return None


async def measure_worker_latency(worker_ids: list[str]) -> dict:
    from ..routes.workers import is_worker_connected, latency_test_workers, push_to_worker

    workers = {w.worker_id: w for w in await get_worker_repository().list_workers(limit=-1)}
    if any(worker_id not in workers for worker_id in worker_ids):
        raise HTTPException(404, "A selected worker is no longer registered.")
    if _pending:
        raise HTTPException(409, "A latency test is already running.")

    addresses = {}
    for worker_id in worker_ids:
        worker = workers[worker_id]
        address = peer_address(worker)
        if address:
            addresses[worker_id] = address

    request_id = uuid4()
    matrix = {source: {peer: "No address" for peer in worker_ids if peer != source} for source in worker_ids}

    async def measure(source, targets, future):
        row = matrix[source]
        try:
            if await push_to_worker(source, {"type": "latency_test", "request_id": str(request_id), "targets": targets}):
                timeout = ceil(len(targets) / PING_CONCURRENCY) * PING_TIMEOUT + 10
                row.update(await asyncio.wait_for(future, timeout))
            else:
                row.update(dict.fromkeys(targets, "Disconnected"))
        except TimeoutError:
            row.update(dict.fromkeys(targets, "No response"))

    probes = []
    try:
        for source, row in matrix.items():
            if not is_worker_connected(source):
                row.update(dict.fromkeys(row, "Disconnected"))
            elif source not in latency_test_workers:
                row.update(dict.fromkeys(row, "Update agent"))
            elif targets := {peer: addresses[peer] for peer in row if peer in addresses}:
                future = asyncio.get_running_loop().create_future()
                _pending[request_id, source] = set(targets), future
                probes.append(measure(source, targets, future))
        await asyncio.gather(*probes)
    finally:
        for source in worker_ids:
            _pending.pop((request_id, source), None)
    return matrix
