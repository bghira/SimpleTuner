"""Reversible consolidation of local training outputs."""

import errno
import os
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from itertools import count
from pathlib import Path

from .environment_metrics import METRICS_ENTRIES, ensure_directory
from .webui_state import WebUIStateStore


def resolve_output_dir(value: str) -> Path:
    """Resolve a saved output_dir the same way as TrainingMetricsService."""
    if not isinstance(value, str) or not value.strip() or "://" in value:
        raise ValueError("Choose a local output directory.")
    return Path(os.path.expanduser(value)).resolve()


def validate_output_dir(value: str) -> Path:
    """Only mutate dedicated subdirectories of the server's output root."""
    path = resolve_output_dir(value)
    original = Path(os.path.expanduser(value))
    # Newly created environments use output/<name> until the training form is saved.
    if original.is_relative_to("output"):
        root = Path.cwd() / "output"
    else:
        root = Path(WebUIStateStore().get_defaults_bundle()["resolved"]["output_dir"]).expanduser().resolve()
    original = original.absolute()
    if root not in path.parents or ".." in original.parts:
        raise ValueError("Choose an output directory below the server output root.")
    for entry in (original, *original.parents):
        if entry.resolve() == root:
            break
        if entry.is_symlink():
            raise ValueError("Choose an output directory without symbolic links.")
    if path.exists() and not path.is_dir():
        raise ValueError("The configured output directory is a file.")
    return path


def check_unshared(paths: Iterable[Path], other_outputs: Iterable[str]) -> None:
    """Don't move or change another environment's directory or its parent."""
    selected = set(paths)
    for value in other_outputs:
        if value and "://" not in value:
            other = resolve_output_dir(value)
            if any(other.is_relative_to(path) for path in selected):
                raise ValueError("An unselected environment shares an output directory. Review the selection.")


def _available_name(path: Path) -> Path:
    if not os.path.lexists(path):
        return path
    for index in count(2):
        candidate = path.with_name(f"{path.stem}-merged-{index}{path.suffix}")
        if not os.path.lexists(candidate):
            return candidate


@contextmanager
def move_environment_outputs(
    outputs: dict[str, str | None], destination: str, *, other_outputs: Iterable[str] = ()
) -> Iterator[dict[Path, Path]]:
    """Move each distinct directory's contents once. Undo on any later merge failure."""
    if not destination or destination not in outputs.values():
        raise ValueError("Choose an output directory from the selected environments.")
    target = validate_output_dir(destination)
    selected = dict.fromkeys(validate_output_dir(value) for value in outputs.values() if value)
    if any(parent in selected for path in selected for parent in path.parents):
        raise ValueError("Nested output directories cannot be merged. Leave outputs in place.")
    check_unshared(selected, other_outputs)

    moved = {}
    with ExitStack() as rollback:
        for source in selected:
            if not source.exists() or (target.exists() and source.samefile(target)):
                continue
            for entry in sorted(source.iterdir()):
                if entry.name in METRICS_ENTRIES:
                    continue
                if entry.is_symlink() or (entry.is_dir() and any(item.is_symlink() for item in entry.rglob("*"))):
                    raise ValueError("Outputs contain symbolic links. Leave outputs in place.")
                if entry.name.startswith("checkpoint-") and entry.name.endswith("-tmp"):
                    raise ValueError("An incomplete checkpoint is present. Wait for it to finish or leave outputs in place.")
                if not target.exists():
                    ensure_directory(target, rollback)
                new_path = _available_name(target / entry.name)
                try:
                    entry.rename(new_path)
                except OSError as exc:
                    if exc.errno == errno.EXDEV:
                        raise ValueError("Cannot move outputs across filesystems. Leave outputs in place.") from exc
                    raise
                rollback.callback(new_path.rename, entry)
                moved[entry] = new_path
        yield moved
        rollback.pop_all()
