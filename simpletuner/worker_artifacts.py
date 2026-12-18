"""Return a finished training directory directly or through signed R2 parts."""

import asyncio
import tarfile
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import httpx

ARTIFACT_CHUNK_BYTES = 4 * 1024 * 1024


def wants_worker_outputs(config: dict) -> bool:
    value = config.get("--return_worker_outputs", config.get("return_worker_outputs"))
    return str(value).lower() in {"true", "1", "yes", "on"}


def archive_chunks(directory: Path, *, members: list[str] | None = None) -> Iterator[bytes]:
    if not directory.is_dir():
        raise FileNotFoundError("The training output directory does not exist.")

    def sources():
        paths = sorted(directory.rglob("*")) if members is None else (directory / name for name in members)
        for path in paths:
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as handle:
                yield path.relative_to(directory).as_posix(), path.stat().st_size, handle

    yield from tar_chunks(sources())


def tar_chunks(sources) -> Iterator[bytes]:
    """Stream regular files without staging an archive on either host."""

    def blocks():
        found = False
        for name, size, handle in sources:
            found = True
            info = tarfile.TarInfo(name)
            info.size = size
            yield info.tobuf(format=tarfile.PAX_FORMAT)
            remaining = size
            while remaining:
                block = handle.read(min(1024 * 1024, remaining))
                if not block:
                    raise OSError("A file changed during archive creation.")
                yield block
                remaining -= len(block)
            if padding := (-size) % tarfile.BLOCKSIZE:
                yield bytes(padding)
        if not found:
            raise FileNotFoundError("The training output directory has no regular files.")
        yield bytes(2 * tarfile.BLOCKSIZE)

    pending = bytearray()
    for block in blocks():
        pending.extend(block)
        if len(pending) >= ARTIFACT_CHUNK_BYTES:
            yield bytes(pending[:ARTIFACT_CHUNK_BYTES])
            del pending[:ARTIFACT_CHUNK_BYTES]
    if pending:
        yield bytes(pending)


async def _send(client: httpx.AsyncClient, method: str, url: str, **kwargs) -> None:
    for attempt in range(3):
        try:
            response = await client.request(method, url, **kwargs)
            response.raise_for_status()
            return
        except httpx.HTTPError as exc:
            if attempt == 2:
                raise
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.is_client_error and exc.response.status_code != 429:
                raise
            await asyncio.sleep(2**attempt)


async def return_worker_outputs(
    directory: Path,
    *,
    orchestrator: str,
    worker_token: str,
    job_id: str,
    still_assigned: Callable[[], bool],
    relay_headers: dict | None = None,
) -> None:
    url = f"{orchestrator}/api/workers/job/{quote(job_id, safe='')}/output-archive/{uuid4().hex}"
    chunks = archive_chunks(directory)
    offset = 0
    async with httpx.AsyncClient(headers={"X-Worker-Token": worker_token, **(relay_headers or {})}, timeout=60) as client:
        committed = False
        try:
            while still_assigned():
                chunk = await asyncio.to_thread(next, chunks, None)
                if chunk is None:
                    await _send(client, "POST", url, json={"size": offset})
                    committed = True
                    return
                if relay_headers:
                    signed = await client.post(url, json={"offset": offset})
                    signed.raise_for_status()
                    async with httpx.AsyncClient(timeout=60) as storage:
                        await _send(storage, "PUT", signed.json()["url"], content=chunk)
                    await _send(client, "POST", url, json={"offset": offset, "commit": True})
                else:
                    await _send(client, "PUT", url, params={"offset": offset}, content=chunk)
                offset += len(chunk)
        finally:
            chunks.close()
            if not committed:
                with suppress(httpx.HTTPError):
                    if relay_headers:
                        await client.post(url, json={"discard": True}, timeout=5)
                    else:
                        await client.delete(url, timeout=5)
