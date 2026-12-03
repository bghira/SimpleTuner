"""Coordinate temporary worker listeners and schedule directional throughput measurements."""

import asyncio
import secrets
from itertools import combinations
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import BaseModel, Field, FiniteFloat

from simpletuner.worker_latency import MAX_WORKERS
from simpletuner.worker_throughput import IO_TIMEOUT

from .worker_latency import WorkerSelection, peer_address
from .worker_repository import get_worker_repository


class ThroughputRequest(WorkerSelection):
    duplex: Literal["half", "full"]


Rate = Annotated[FiniteFloat, Field(ge=0, strict=True)]
Port = Annotated[int, Field(ge=1, le=65535, strict=True)]
Measurement = tuple[Rate, Rate | None] | Literal["Timed out", "Transfer failed", "Listener expired"]


class ThroughputReply(BaseModel):
    request_id: UUID
    result: Port | Literal["Listener unavailable"] | Annotated[dict[str, Measurement], Field(max_length=MAX_WORKERS)]


_busy: set[str] = set()
_pending: dict[UUID, tuple[str, set[str] | None, bool, asyncio.Future]] = {}


def accept_reply(worker_id: str, reply: ThroughputReply) -> None:
    pending = _pending.get(reply.request_id)
    if pending is None or pending[0] != worker_id or pending[3].done():
        raise HTTPException(409, "No pending throughput command for this worker.")
    _, targets, full, future = pending
    result = reply.result
    if targets is None:
        valid = isinstance(result, int) or result == "Listener unavailable"
    else:
        valid = (
            isinstance(result, dict)
            and result.keys() == targets
            and all(isinstance(pair, str) or (pair[1] is not None) == full for pair in result.values())
        )
    if not valid:
        raise HTTPException(422, "Result does not match the assigned throughput command.")
    future.set_result(result)


async def _command(worker, stream, session, action, full, **payload):
    request_id = uuid4()
    future = asyncio.get_running_loop().create_future()
    targets = set(payload["targets"]) if action == "measure" else None
    _pending[request_id] = worker, targets, full, future
    try:
        stream.put_nowait(
            {
                "type": "throughput_test",
                "action": action,
                "session": session,
                "request_id": str(request_id),
                "full": full,
                **payload,
            }
        )
        return await asyncio.wait_for(future, IO_TIMEOUT + 5)
    except TimeoutError:
        return "No response"
    finally:
        del _pending[request_id]


def throughput_rounds(workers, full):
    pairs = list(combinations(workers, 2))
    if full:
        return [pairs] if pairs else []
    # Group by the highest differing bit. Every host has only one role per round.
    index = {worker: i for i, worker in enumerate(workers)}
    rounds = [[] for _ in range((len(workers) - 1).bit_length())]
    for a, b in pairs:
        bit = (index[a] ^ index[b]).bit_length() - 1
        rounds[bit].append((a, b))
    return [wave for edges in rounds for wave in (edges, [(b, a) for a, b in edges]) if wave]


async def _open_listeners(streams, addresses, rounds, session, full, errors):
    incoming = {w: {} for w in streams}
    for wave in rounds:
        for a, b in wave:
            incoming[b][a] = secrets.token_hex(32)
    lifetime = (len(rounds) + 2) * (IO_TIMEOUT + 5)
    ports = dict(
        zip(
            streams,
            await asyncio.gather(
                *(
                    _command(w, stream, session, "listen", full, tickets=list(incoming[w].values()), lifetime=lifetime)
                    for w, stream in streams.items()
                )
            ),
        )
    )
    errors.update({w: port for w, port in ports.items() if isinstance(port, str)})
    return {
        (sender, receiver): {"address": addresses[receiver], "port": ports[receiver], "ticket": ticket}
        for receiver, tickets in incoming.items()
        if receiver not in errors
        for sender, ticket in tickets.items()
    }


async def _measure_round(wave, streams, targets, session, full, errors, matrix):
    sends = {}
    for a, b in wave:
        if a not in errors and b not in errors:
            sends.setdefault(a, {})[b] = targets[a, b]
    responses = await asyncio.gather(
        *(_command(a, streams[a], session, "measure", full, targets=peers) for a, peers in sends.items())
    )
    for a, result in zip(sends, responses):
        if isinstance(result, str):
            errors[a] = result
        for b in sends[a]:
            pair = result if isinstance(result, str) else result[b]
            matrix[a][b] = pair if isinstance(pair, str) else pair[0]
            if full:
                matrix[b][a] = pair if isinstance(pair, str) else pair[1]


async def measure_throughput(body: ThroughputRequest) -> dict:
    from ..routes.workers import worker_streams

    ids = body.worker_ids
    workers = {w.worker_id: w for w in await get_worker_repository().list_workers(limit=-1)}
    if any(w not in workers for w in ids):
        raise HTTPException(404, "A selected worker is no longer registered.")
    if _busy.intersection(ids):
        raise HTTPException(409, "A selected worker already has a throughput test in progress.")

    addresses = {w: peer_address(workers[w]) for w in ids}
    streams = {}
    errors = {}
    for w in ids:
        stream = worker_streams.get(w)
        if stream is None:
            errors[w] = "Disconnected"
        elif not stream.throughput_test:
            errors[w] = "Update agent"
        elif not addresses[w]:
            errors[w] = "No address"
        else:
            streams[w] = stream

    full = body.duplex == "full"
    session = str(uuid4())
    rounds = throughput_rounds(list(streams), full)
    matrix = {w: {} for w in ids}
    _busy.update(ids)
    try:
        if rounds:
            targets = await _open_listeners(streams, addresses, rounds, session, full, errors)
            for wave in rounds:
                await _measure_round(wave, streams, targets, session, full, errors, matrix)
        for a in ids:
            for b in ids:
                if a != b and (a in errors or b in errors):
                    matrix[a].setdefault(b, errors.get(a) or errors[b])
        return matrix
    finally:
        for stream in streams.values():
            stream.put_nowait({"type": "throughput_test", "action": "close", "session": session})
        _busy.difference_update(ids)
