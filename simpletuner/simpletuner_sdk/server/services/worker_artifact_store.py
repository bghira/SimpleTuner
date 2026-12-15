"""Stage and seal a worker archive without exposing partial files to downloads."""

import hashlib
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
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


def install_worker_output(archive: Path, root: Path, job_id: str) -> str:
    """Publish only complete, regular files under a fresh per-job directory."""
    if not root.is_absolute() or root.resolve() != root or Path(job_id).name != job_id or job_id in ("", ".."):
        raise ArchiveConflict("Invalid worker output directory.")
    destination = root / job_id
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            raise ArchiveConflict("The job output directory already exists.")
        with TemporaryDirectory(dir=root) as staging, tarfile.open(archive, "r:") as files:
            count = 0
            for member in files:
                name = Path(member.name)
                if not member.isfile() or member.issparse() or name.is_absolute() or ".." in name.parts:
                    raise ArchiveConflict("Only regular files inside the output directory are allowed.")
                target = Path(staging) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with files.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                count += 1
            if not count:
                raise ArchiveConflict("The worker returned no files.")
            Path(staging).rename(destination)
    except (tarfile.TarError, OSError) as exc:
        raise ArchiveConflict("Could not unpack the worker outputs. Check disk space and permissions.") from exc
    return str(destination)
