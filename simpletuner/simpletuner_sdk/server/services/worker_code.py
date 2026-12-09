"""Compare a worker's reported code identity to the running orchestrator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from packaging.version import InvalidVersion, Version

from simpletuner.code_version import CodeVersion, get_code_version, run_local_git
from simpletuner.worker_update import REVISION_PATTERN

CodeStatus = Literal["outdated", "current", "different", "unknown"]


@dataclass(frozen=True)
class WorkerCode:
    code_status: CodeStatus
    worker_code: str | None
    orchestrator_code: str | None


@lru_cache(maxsize=1024)
def _compare_commits(root: Path, worker: str, orchestrator: str) -> CodeStatus:
    objects = run_local_git(
        ["git", "rev-parse", f"{worker}^{{commit}}", f"{worker}^{{tree}}", f"{orchestrator}^{{tree}}"], cwd=root
    )
    if objects is None:
        return "different"
    commit, worker_tree, orchestrator_tree = objects.splitlines()
    if commit != worker:
        return "different"
    if worker_tree == orchestrator_tree:
        return "current"
    if run_local_git(["git", "merge-base", "--is-ancestor", worker, orchestrator], cwd=root) is not None:
        return "outdated"
    return "different"


def _version(value: str | None) -> Version | None:
    if value:
        try:
            return Version(value)
        except InvalidVersion:
            pass
    return None


def compare_worker_code(revision: str | None, version: str | None, orchestrator: CodeVersion) -> WorkerCode:
    revision = revision if revision and re.fullmatch(REVISION_PATTERN, revision) else None
    worker_version = _version(version)
    orchestrator_version = _version(orchestrator.version)
    worker_label = revision[:12] if revision else str(worker_version) if worker_version is not None else None
    orchestrator_label = (
        orchestrator.revision[:12]
        if orchestrator.revision
        else str(orchestrator_version) if orchestrator_version is not None else None
    )
    status: CodeStatus = "unknown"

    if revision and orchestrator.revision:
        if orchestrator.source_dirty:
            orchestrator_label = f"{orchestrator.revision[:12]} (modified)"
        if revision == orchestrator.revision:
            status = "current"
        elif orchestrator.git_root:
            status = _compare_commits(orchestrator.git_root, revision, orchestrator.revision)
        else:
            status = "different"
        if status == "current" and orchestrator.source_dirty is not False:
            status = "different" if orchestrator.source_dirty else "unknown"
    elif worker_version is not None and orchestrator_version is not None:
        if worker_version < orchestrator_version:
            status = "outdated"
        elif worker_version > orchestrator_version:
            status = "different"
        elif not revision and not orchestrator.source:
            status = "current"
        if status != "unknown":
            worker_label, orchestrator_label = str(worker_version), str(orchestrator_version)

    return WorkerCode(status, worker_label, orchestrator_label)


def compare_worker_codes(identities: list[tuple[str | None, str | None]]) -> list[WorkerCode]:
    orchestrator = get_code_version()
    return [compare_worker_code(revision, version, orchestrator) for revision, version in identities]
