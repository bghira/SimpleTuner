"""One ICMP echo per peer, executed on the source worker."""

import asyncio
import os
import re
import sys
from typing import Literal

from simpletuner.worker_protocol import normalize_worker_address

MAX_WORKERS = 100
PING_CONCURRENCY = 8
PING_TIMEOUT = 3
ProbeStatus = Literal["No reply", "Ping unavailable", "No address", "RTT unavailable", "<1 ms"]


async def ping_peer(address: str) -> float | ProbeStatus:
    address = normalize_worker_address(address)
    if not address:
        return "No address"
    if sys.platform == "win32":
        command = ["ping", "-n", "1"]
    else:
        command = ["ping6" if sys.platform == "darwin" and ":" in address else "ping", "-n", "-c", "1"]
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            address,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (FileNotFoundError, PermissionError):
        return "Ping unavailable"
    try:
        output, _ = await asyncio.wait_for(process.communicate(), PING_TIMEOUT)
    except TimeoutError:
        return "No reply"
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode:
        if any(message in output.lower() for message in (b"operation not permitted", b"permission denied")):
            return "Ping unavailable"
        return "No reply"
    match = re.search(rb"\btime([=<])\s*([\d.]+)\s*ms", output, re.I)
    if not match:
        return "RTT unavailable"
    return "<1 ms" if match[1] == b"<" else float(match[2])


async def ping_peers(targets: dict[str, str]) -> dict:
    limit = asyncio.Semaphore(PING_CONCURRENCY)

    async def measure(address):
        async with limit:
            return await ping_peer(address)

    return dict(zip(targets, await asyncio.gather(*(measure(address) for address in targets.values()))))
