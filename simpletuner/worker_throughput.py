"""Short, authenticated TCP goodput measurements between worker agents."""

import asyncio
import hmac
import socket
import struct
from time import monotonic

from simpletuner.worker_latency import MAX_WORKERS

TRANSFER_SECONDS = 1.0
IO_TIMEOUT = 8
_CHUNK = 128 * 1024
_DATA = b"D" + bytes(_CHUNK)
_RATE = struct.Struct("!d")


async def _send(writer):
    end = monotonic() + TRANSFER_SECONDS
    while monotonic() < end:
        writer.write(_DATA)
        await writer.drain()
        await asyncio.sleep(0)
    writer.write(b"E")
    await writer.drain()


def gigabits_per_second(size: int, elapsed: float) -> float:
    return size * 8 / elapsed / 1e9


async def _receive(reader):
    size = 0
    tag = await reader.readexactly(1)
    started = monotonic()
    while tag == b"D":
        await reader.readexactly(_CHUNK)
        size += _CHUNK
        tag = await reader.readexactly(1)
    if tag != b"E" or not size:
        raise ValueError("Incomplete throughput measurement")
    return gigabits_per_second(size, monotonic() - started)


async def _transfer(reader, writer, *, send, receive):
    try:
        async with asyncio.TaskGroup() as tasks:
            if send:
                tasks.create_task(_send(writer))
            if receive:
                measurement = tasks.create_task(_receive(reader))
    except* (OSError, EOFError, ValueError) as exc:
        raise ConnectionError("Incomplete throughput transfer") from exc
    return measurement.result() if receive else None


class ThroughputEndpoint:
    def __init__(self):
        self.session = None
        self.server = None
        self.expiry = None
        self.tasks = set()

    def close(self):
        self.session = None
        if self.expiry is not None:
            self.expiry.cancel()
            self.expiry = None
        if self.server is not None:
            self.server.close()
            self.server = None
        for task in self.tasks:
            task.cancel()

    async def listen(self, session, tickets, full, lifetime):
        self.close()
        # Each ticket contains independent proofs for the caller and listener.
        proofs = {ticket[:32].encode(): ticket[32:].encode() for ticket in tickets}

        async def accept(reader, writer):
            if self.session != session or len(self.tasks) >= 2 * MAX_WORKERS:
                writer.close()
                return
            task = asyncio.current_task()
            self.tasks.add(task)
            try:
                async with asyncio.timeout(IO_TIMEOUT):
                    caller = await reader.readexactly(32)
                    proof = proofs.pop(caller, None)
                    if proof is None or self.session != session:
                        return
                    writer.write(proof)
                    await writer.drain()
                    # Both ends start after the caller verifies the listener.
                    if await reader.readexactly(1) != b"G":
                        return
                    rate = await _transfer(reader, writer, send=full, receive=True)
                    writer.write(_RATE.pack(rate))
                    await writer.drain()
            except (OSError, EOFError):
                pass  # The initiating worker reports a failed transfer.
            finally:
                writer.close()
                self.tasks.discard(task)

        dual = socket.has_dualstack_ipv6()
        family = socket.AF_INET6 if dual else socket.AF_INET
        sock = socket.create_server(("::" if dual else "0.0.0.0", 0), family=family, dualstack_ipv6=dual, backlog=128)
        try:
            self.server = await asyncio.start_server(accept, sock=sock, backlog=128)
        except BaseException:
            sock.close()
            raise
        self.session = session
        self.expiry = asyncio.get_running_loop().call_later(lifetime, self.close)
        return sock.getsockname()[1]

    async def measure(self, target, full):
        reader, writer = await asyncio.open_connection(target["address"], target["port"])
        try:
            ticket = target["ticket"].encode()
            writer.write(ticket[:32])
            await writer.drain()
            if not hmac.compare_digest(await reader.readexactly(32), ticket[32:]):
                raise ValueError("Peer did not authenticate")
            writer.write(b"G")
            reverse = await _transfer(reader, writer, send=True, receive=full)
            (forward,) = _RATE.unpack(await reader.readexactly(_RATE.size))
            return [forward, reverse]
        finally:
            writer.close()

    async def measure_targets(self, session, targets, full):
        async def one(target):
            if session != self.session:
                return "Listener expired"
            task = asyncio.current_task()
            self.tasks.add(task)
            try:
                async with asyncio.timeout(IO_TIMEOUT):
                    return await self.measure(target, full)
            except TimeoutError:
                return "Timed out"
            except (OSError, EOFError, ValueError):
                return "Transfer failed"
            finally:
                self.tasks.discard(task)

        return dict(zip(targets, await asyncio.gather(*(one(target) for target in targets.values()))))
