"""A reviewed set of local training files that an assigned worker can pull."""

import hashlib
import json
import os
import stat
import time
from pathlib import Path

from simpletuner.helpers.data_backend.records import (
    RECORD_TYPES,
    parse_record,
    record_lines,
    referenced_media,
    selected_file,
)
from simpletuner.helpers.disk_use_estimator import MEDIA_TYPES, active_datasets
from simpletuner.helpers.training import image_file_extensions
from simpletuner.worker_artifacts import tar_chunks

from .output_storage import StorageConflict

CHANGED = "The local dataset changed or is unavailable. Review the worker launch again."


def check_copy_workers(workers, owner, *, starting=False):
    if not workers or any(worker.user_id != owner for worker in workers):
        raise StorageConflict("Dataset copies require workers owned by the submitting user.")
    if not starting and not all(worker.gpu_info.get("dataset_copy") for worker in workers):
        raise StorageConflict("Update all selected worker agents to copy local datasets.")


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class DatasetInventory:
    """Measure local folders once. Persist only the fingerprint and dataset mapping."""

    def __init__(self, datasets, root, *, unrestricted=False):
        self.local_bytes = 0
        self.complete = True
        self.paths = {}
        self.slots = {}
        self.media_counts = {}
        self.files = {}
        self.error = None
        record_slots = {}
        for index, dataset in active_datasets(datasets):
            if dataset.get("type") not in ("local", None, ""):
                continue
            kind = dataset.get("dataset_type", "image")
            if kind not in RECORD_TYPES and kind not in MEDIA_TYPES:
                continue
            directory = dataset.get("instance_data_dir")
            if not directory:
                continue
            if not isinstance(directory, str):
                self.error = "Copying requires one folder per local dataset."
                self.complete = False
                continue
            path = Path(directory).expanduser()
            self.slots[str(index)] = self.paths.setdefault(path, len(self.paths))
            if kind in RECORD_TYPES:
                slot = self.slots[str(index)]
                record_type, files = record_slots.setdefault(slot, (kind, []))
                if record_type != kind:
                    self.error = "Use a single record type per dataset folder."
                    self.complete = False
                    continue
                files.append(dataset.get("record_file"))

        self.remaining = 20000
        self.deadline = time.monotonic() + 1
        for directory, slot in self.paths.items():
            try:
                path = directory.resolve(strict=True)
                permitted = root and path.is_relative_to(root)
                if not permitted:
                    self.error = "Only folders under the configured datasets directory can be copied."
                    if not unrestricted:
                        self.complete = False
                        continue
                if permitted and (
                    directory.is_symlink()
                    or path == root
                    or any(name.startswith(".") for name in path.relative_to(root).parts)
                ):
                    self.error = "Choose a visible dataset subfolder without symbolic links."
                record_type, files = record_slots.get(slot, (None, []))
                self._scan(path, slot, record_type, sources={selected_file(path, name) for name in files})
            except ValueError as exc:
                self.error = str(exc)
            except (OSError, RuntimeError):
                self.complete = False
        if not self.complete:
            self.error = "Copy unavailable. The folder scan was incomplete or found a link or inaccessible path."
        self.size = sum(identity[2] for _, identity in self.files.values())

    def _scan(self, directory, slot, record_type, *, sources):
        pending = [directory]
        media = set()
        count = 0
        captions = {}
        while pending:
            current = pending.pop()
            with os.scandir(current) as entries:
                for entry in entries:
                    self.remaining -= 1
                    if self.remaining < 0 or time.monotonic() > self.deadline:
                        self.complete = False
                        return
                    if entry.name.startswith("."):
                        continue
                    path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(path)
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        self.complete = False
                        continue
                    info = entry.stat(follow_symlinks=False)
                    self.local_bytes += info.st_size
                    extension = path.suffix.lower().lstrip(".")
                    name = f"{slot}/{path.relative_to(directory).as_posix()}"
                    if sources:
                        if path not in sources and not (None in sources and path.suffix == ".jsonl"):
                            continue
                        self.files[name] = path, _identity(info)
                        count += self._scan_records(path, directory, slot, record_type)
                        if not self.complete or self.error:
                            return
                    elif extension in image_file_extensions:
                        count += 1
                        media.add(path.with_suffix(""))
                        self.files[name] = path, _identity(info)
                    elif extension in ("txt", "caption"):
                        captions[name] = path, _identity(info)
        if self.complete:
            self.media_counts[slot] = count
        if sources:
            if not count:
                self.error = "No records found in the dataset folder."
            return
        if not media:
            self.error = "No supported media found in one or more local dataset folders."
        for name, (path, identity) in captions.items():
            if path.with_suffix("") in media:
                self.files[name] = path, identity

    def _scan_records(self, path, directory, slot, record_type):
        count = 0
        try:
            for _, _, line in record_lines(path):
                if time.monotonic() > self.deadline:
                    self.complete = False
                    break
                if not line.strip():
                    continue
                record = parse_record(line, kind=record_type, root=directory)
                for asset in referenced_media(record):
                    key = f"{slot}/{asset.relative_to(directory).as_posix()}"
                    if key not in self.files:
                        self.files[key] = asset, _identity(asset.stat())
                count += 1
        except ValueError:
            self.error = "Invalid record or unavailable media. Check the dataset preview."
        return count

    def plan(self):
        if self.error or not self.files:
            return None
        digest = hashlib.sha256()
        digest.update(json.dumps(self.slots, sort_keys=True).encode())
        for name, (path, identity) in sorted(self.files.items()):
            digest.update(json.dumps([name, str(path), identity]).encode())
        return {"fingerprint": digest.hexdigest(), "bytes": self.size, "count": len(self.files), "slots": self.slots}

    def archive(self):
        def sources():
            for name, (path, identity) in sorted(self.files.items()):
                with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode) or _identity(info) != identity:
                        raise OSError(CHANGED)
                    yield name, info.st_size, stream
                    if _identity(os.fstat(stream.fileno())) != identity:
                        raise OSError(CHANGED)

        return tar_chunks(sources())


def approved_inventory(datasets, fingerprint):
    from ..routes.datasets import _dataset_browse_scope

    directory, _ = _dataset_browse_scope()
    if not directory:
        raise StorageConflict(CHANGED)
    inventory = DatasetInventory(datasets, Path(directory).expanduser().resolve())
    plan = inventory.plan()
    if not plan or plan["fingerprint"] != fingerprint:
        raise StorageConflict(CHANGED)
    return inventory
