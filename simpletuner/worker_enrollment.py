"""Exchange a chat-issued enrollment file on the worker before ordinary registration."""

import ipaddress
import json
import os
import re
import secrets
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from atomicwrites import atomic_write
from filelock import FileLock


class WorkerEnrollmentError(ValueError):
    """A permanent enrollment error that requires operator action."""


def _save(path: Path, record: dict) -> None:
    # atomic_write creates a private temporary file, fsyncs it and replaces the original.
    with atomic_write(path, overwrite=True) as stream:
        json.dump(record, stream)


async def worker_token_from_file(path: Path, origin: str, client: httpx.AsyncClient) -> str:
    url = urlsplit(origin)
    host = url.hostname or ""
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if (
        not host
        or url.username
        or url.password
        or url.query
        or url.fragment
        or not (url.scheme == "https" or url.scheme == "http" and loopback)
    ):
        raise WorkerEnrollmentError("Worker enrollment requires HTTPS or a loopback HTTP tunnel")
    if not path.is_file():
        raise WorkerEnrollmentError("Worker credential file is missing")
    with FileLock(str(path) + ".lock", timeout=0):
        with path.open() as stream:
            if os.name == "posix" and os.fstat(stream.fileno()).st_mode & 0o077:
                raise WorkerEnrollmentError("Worker credential file must be private (chmod 600)")
            data = stream.read().strip()
        if re.fullmatch(r"st_enroll_[A-Za-z0-9_-]{43}", data):
            record = {"origin": origin, "ticket": data, "claim": secrets.token_hex(32)}
            _save(path, record)
        else:
            try:
                record = json.loads(data)
            except ValueError:
                raise WorkerEnrollmentError("Invalid worker credential file") from None
            if not isinstance(record, dict) or record.get("origin") != origin:
                raise WorkerEnrollmentError("Worker credential file does not match the orchestrator")
            if record.get("worker_token"):
                return record["worker_token"]
            if not record.get("ticket") or not record.get("claim"):
                raise WorkerEnrollmentError("Incomplete worker enrollment file")

        response = await client.post(
            f"{origin}/api/workers/enroll",
            headers={"X-Worker-Token": record["ticket"], "X-Worker-Claim": record["claim"]},
            timeout=30,
        )
        if response.status_code == 401:
            raise WorkerEnrollmentError(
                "Enrollment expired or already claimed. Request a fresh ticket for this worker in chat."
            )
        response.raise_for_status()
        token = response.json()["worker_token"]
        _save(path, {"origin": origin, "worker_token": token})
        return token
