"""Merge local tracker histories without moving the selected environments' other outputs."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from simpletuner.helpers.training.local_metrics import (
    MANIFEST_FILENAME,
    MEDIA_FILENAME,
    METRICS_FILENAME,
    REPORT_FILENAME,
    SCHEMA_VERSION,
    TIMESTEP_DISTRIBUTION_FILENAME,
    read_jsonl,
    read_manifest,
    render_static_report,
)

_HISTORY_FILES = (METRICS_FILENAME, TIMESTEP_DISTRIBUTION_FILENAME, MEDIA_FILENAME)
METRICS_ENTRIES = {*_HISTORY_FILES, MANIFEST_FILENAME, REPORT_FILENAME, "validation_images"}


def ensure_directory(path: Path, rollback: ExitStack) -> None:
    for folder in (*reversed(path.parents), path):
        if not folder.exists():
            folder.mkdir()
            rollback.callback(folder.rmdir)


def has_metrics(source: Path) -> bool:
    return any((source / name).is_file() for name in (*_HISTORY_FILES, MANIFEST_FILENAME))


def _copy_media(records: list[dict], source: Path, destination: Path, undo: ExitStack) -> None:
    source_root = source / "validation_images"
    target_root = destination / "validation_images"
    ensure_directory(target_root, undo)
    folder = Path(mkdtemp(prefix="merged-", dir=target_root))
    undo.callback(shutil.rmtree, folder)
    for record in records:
        relative = Path(record.get("path") or "")
        if ".." in relative.parts or not relative.is_relative_to("validation_images"):
            raise ValueError("Validation media must be inside validation_images.")
        original = source / relative
        if not original.resolve().is_relative_to(source_root):
            raise ValueError("Validation media cannot link outside validation_images.")
        target = folder / relative.relative_to("validation_images")
        if original.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
        record["path"] = target.relative_to(destination).as_posix()


def _stage_history(directories: list[Path], destination: Path, staging: Path, undo: ExitStack) -> None:
    manifests = [read_manifest(directory) for directory in directories]
    latest = max((item for item in manifests if item), key=lambda item: item.get("updated_at") or "", default={})
    manifest = {"schema_version": SCHEMA_VERSION, **(manifests[0] or latest)}
    for key in ("updated_at", "status"):
        if key in latest:
            manifest[key] = latest[key]
    created = [item["created_at"] for item in manifests if item.get("created_at")]
    if created:
        manifest["created_at"] = min(created)

    for filename in _HISTORY_FILES:
        combined = []
        for directory in directories:
            try:
                records = read_jsonl(directory / filename, allow_incomplete=False)
            except ValueError as exc:
                raise ValueError(f"Repair incomplete or invalid records in {filename} before merging.") from exc
            if filename == MEDIA_FILENAME and directory != destination and records:
                _copy_media(records, directory, destination, undo)
            combined.extend(records)
        combined.sort(key=lambda record: (record.get("timestamp") or "", record.get("step", 0)))
        if filename == METRICS_FILENAME:
            manifest["record_count"] = len(combined)
            manifest["metric_names"] = sorted({name for row in combined for name in row.get("metrics", {})})
            if combined:
                manifest["last_step"] = combined[-1].get("step")
        if combined:
            with (staging / filename).open("w", encoding="utf-8") as handle:
                for record in combined:
                    handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    (staging / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


@contextmanager
def merge_local_metrics(output_dirs: list[Path], destination: Path) -> Iterator[None]:
    """Install merged metrics in a validated output directory until the environment save commits."""
    directories = [destination]
    for path in output_dirs:
        if has_metrics(path) and not any(other.exists() and path.samefile(other) for other in directories):
            directories.append(path)
    if len(directories) == 1:
        yield
        return

    for directory in directories:
        for name in METRICS_ENTRIES:
            if (directory / name).is_symlink():
                raise ValueError(f"Cannot merge metrics through a symbolic link ({name}).")
    report = destination / REPORT_FILENAME
    temporary_report = report.with_suffix(".html.tmp")
    if temporary_report.exists() or temporary_report.is_symlink():
        raise ValueError("Finish writing the training report before merging environments.")
    if report.exists() and not has_metrics(destination):
        raise ValueError("Cannot replace a training report without its original metrics.")

    with ExitStack() as folders:
        ensure_directory(destination, folders)
        with TemporaryDirectory(dir=destination) as temporary, ExitStack() as undo:
            staging = Path(temporary)
            _stage_history(directories, destination, staging, undo)
            for filename in (*_HISTORY_FILES, MANIFEST_FILENAME, REPORT_FILENAME):
                staged = staging / filename
                if filename != REPORT_FILENAME and not staged.exists():
                    continue
                target = destination / filename
                if target.exists():
                    if not target.is_file():
                        raise ValueError(f"Expected a regular file for {filename}.")
                    backup = target.rename(staging / f"original-{filename}")
                    undo.callback(backup.replace, target)
                else:
                    undo.callback(target.unlink, missing_ok=True)
                if filename == REPORT_FILENAME:
                    undo.callback(temporary_report.unlink, missing_ok=True)
                    render_static_report(destination)
                else:
                    staged.replace(target)
            yield
            undo.pop_all()
        folders.pop_all()
