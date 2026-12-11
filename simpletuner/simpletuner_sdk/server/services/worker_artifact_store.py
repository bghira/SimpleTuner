"""Stage and seal a worker archive without exposing partial files to downloads."""

import hashlib
from pathlib import Path
from threading import Lock
from uuid import UUID

from .cloud.storage.base import get_default_config_dir

_write_lock = Lock()


class ArchiveConflict(ValueError):
    """An archive chunk or receipt disagrees with the staged file."""


def archive_path(job_id: str, archive_id: UUID) -> Path:
    job_key = hashlib.sha256(job_id.encode()).hexdigest()
    return get_default_config_dir() / "worker_outputs" / job_key / f"{archive_id.hex}.tar"


def append_archive_chunk(path: Path, offset: int, chunk: bytes | bytearray) -> None:
    staged = path.with_suffix(".part")
    with _write_lock:
        if path.exists():
            raise ArchiveConflict("The archive is already sealed.")
        if offset == 0:
            staged.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            staged.touch(mode=0o600, exist_ok=True)
        if not staged.is_file():
            raise ArchiveConflict("The archive must start at offset zero.")
        with staged.open("r+b") as handle:
            end = handle.seek(0, 2)
            if offset < end:
                handle.seek(offset)
                if offset + len(chunk) <= end and handle.read(len(chunk)) == chunk:
                    return
            if offset != end:
                raise ArchiveConflict("The archive chunk does not match the next offset.")
            handle.write(chunk)


def seal_archive(path: Path, size: int) -> None:
    staged = path.with_suffix(".part")
    with _write_lock:
        if path.is_file() and path.stat().st_size == size:
            return
        if not staged.is_file() or staged.stat().st_size != size:
            raise ArchiveConflict("The archive has not received all its bytes.")
        staged.replace(path)


def discard_archive(path: Path) -> None:
    with _write_lock:
        path.with_suffix(".part").unlink(missing_ok=True)


def received_archive(job_id: str, metadata: dict) -> Path | None:
    receipt = metadata.get("worker_output_archive")
    if not receipt:
        return None
    path = archive_path(job_id, UUID(receipt["id"]))
    try:
        return path if path.stat().st_size == receipt["size"] else None
    except FileNotFoundError:
        return None
