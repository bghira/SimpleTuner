"""Install approved training inputs in a private, expiring worker cache."""

import copy
import hashlib
import json
import logging
import os
import re
import shutil
import tarfile
import time
from pathlib import Path
from urllib.parse import quote

import httpx
from filelock import FileLock, Timeout

logger = logging.getLogger(__name__)


def cache_root():
    return Path.home() / ".cache" / "simpletuner" / "worker-datasets"


def _lock(directory):
    return FileLock(directory.with_suffix(".lock"), thread_local=False, timeout=0)


def _expires(directory):
    marker = directory / "expires"
    return marker.stat().st_mtime if marker.exists() else 0


def expire_dataset_copies():
    """An interrupted download or agent exit leaves an unlocked directory without a deadline."""
    root = cache_root()
    try:
        directories = list(root.glob("copy-*"))
    except OSError:
        logger.exception("Could not inspect the dataset cache")
        return
    for directory in directories:
        if not re.fullmatch("copy-[0-9a-f]{64}", directory.name) or directory.is_symlink() or not directory.is_dir():
            continue
        try:
            with _lock(directory):
                if directory.is_dir() and _expires(directory) <= time.time():
                    shutil.rmtree(directory)
        except Timeout:
            continue
        except OSError:
            logger.exception("Could not remove an expired worker dataset copy")


class _Reader:
    """Feed a streamed HTTP response to tarfile without a second on-disk copy."""

    def __init__(self, response, cancelled):
        self.chunks = response.iter_bytes(chunk_size=1024 * 1024)
        self.cancelled = cancelled
        self.pending = b""

    def read(self, size):
        if self.cancelled():
            raise InterruptedError("Dataset copy cancelled.")
        if not self.pending:
            self.pending = next(self.chunks, b"")
        data, self.pending = self.pending[:size], self.pending[size:]
        return data


def _unpack(response, directory, plan, cancelled):
    remaining = plan["bytes"]
    files = {}
    slots = set(map(str, plan["slots"].values()))
    found = set()
    reader = _Reader(response, cancelled)
    with tarfile.open(fileobj=reader, mode="r|", bufsize=1024 * 1024) as archive:
        for member in archive:
            name = Path(member.name)
            if (
                not member.isfile()
                or member.issparse()
                or len(name.parts) < 2
                or name.parts[0] not in slots
                or ".." in name.parts
                or "\\" in member.name
                or member.size < 0
                or member.size > remaining
                or len(files) >= plan["count"]
            ):
                raise ValueError("Unexpected dataset archive member.")
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            files[member.name] = _identity(target)
            found.add(name.parts[0])
            remaining -= member.size
    # Consume the HTTP terminator so a source read error cannot publish a partial copy.
    for _ in reader.chunks:
        pass
    if remaining or len(files) != plan["count"] or slots != found:
        raise ValueError("Incomplete dataset copy.")
    return files


def _identity(path):
    info = path.stat(follow_symlinks=False)
    return [info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _unchanged(directory):
    files = json.loads((directory / "files.json").read_text())
    return all((directory / name).is_file() and _identity(directory / name) == stamp for name, stamp in files.items())


class DatasetCopy:
    def __init__(self, origin, worker_id, plan):
        key = json.dumps([origin, worker_id, plan["owner"], plan["fingerprint"]])
        self.directory = cache_root() / ("copy-" + hashlib.sha256(key.encode()).hexdigest())
        self.lock = _lock(self.directory)
        self.plan = plan

    def prepare(self, config, job_id, datasets, cancelled):
        directory = self.directory
        directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock.acquire()
        try:
            if directory.is_symlink():
                raise ValueError("Invalid dataset cache directory.")
            if directory.exists() and (_expires(directory) <= time.time() or not _unchanged(directory)):
                shutil.rmtree(directory)
            if not directory.exists():
                if shutil.disk_usage(directory.parent).free < self.plan["bytes"]:
                    raise ValueError("Insufficient free space for the local dataset copy.")
                directory.mkdir(mode=0o700)
                url = f"{config.orchestrator_url}/api/workers/job/{quote(job_id, safe='')}/dataset-copy"
                headers = {"X-Worker-Token": config.worker_token}
                with httpx.stream("GET", url, headers=headers, timeout=60) as response:
                    if response.status_code == 409:
                        raise ValueError("Dataset unavailable or changed. Review the worker launch again.")
                    response.raise_for_status()
                    files = _unpack(response, directory, self.plan, cancelled)
                (directory / "files.json").write_text(json.dumps(files))
            (directory / "expires").unlink(missing_ok=True)
            rewritten = copy.deepcopy(datasets)
            for index, slot in self.plan["slots"].items():
                rewritten[int(index)]["instance_data_dir"] = str(directory / str(slot))
            return rewritten
        except BaseException:
            try:
                if directory.is_dir() and not directory.is_symlink() and not (directory / "expires").exists():
                    shutil.rmtree(directory)
            finally:
                self.lock.release()
            raise

    def release(self):
        try:
            deadline = time.time() + self.plan["hours"] * 3600
            marker = self.directory / "expires"
            marker.touch()
            os.utime(marker, (deadline, deadline))
        except OSError:
            logger.exception("Could not set worker dataset expiry")
        finally:
            self.lock.release()
