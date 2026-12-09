"""Release and local source identity for the running SimpleTuner process."""

from __future__ import annotations

import functools
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import simpletuner
from simpletuner.worker_update import REVISION_PATTERN

_UNTRACKED_CODE_SUFFIXES = {".py", ".pyi", ".so", ".pyd", ".js", ".css", ".html"}


def run_local_git(args: list[str], cwd: Path) -> str | None:
    """Run a git command and return stdout, or None on failure."""
    try:
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        env.update(
            GIT_ALLOW_PROTOCOL="",
            GIT_TERMINAL_PROMPT="0",
            GIT_NO_REPLACE_OBJECTS="1",
            GIT_GRAFT_FILE=os.devnull,
            GIT_NO_LAZY_FETCH="1",
            GIT_OPTIONAL_LOCKS="0",
        )
        result = subprocess.run(
            args,
            cwd=str(cwd),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="surrogateescape",
            env=env,
            timeout=5,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


@dataclass(frozen=True)
class CodeVersion:
    version: str | None
    source: bool
    git_root: Path | None = None
    revision: str | None = None
    source_dirty: bool | None = None
    git_dirty: bool | None = None
    git_short_commit: str | None = None


@functools.lru_cache(maxsize=1)
def get_code_version() -> CodeVersion:
    """Capture the identity of the code being loaded, not the server's current directory."""
    version = getattr(simpletuner, "__version__", None)
    root = simpletuner._get_package_dir().resolve().parent
    source = (root / "pyproject.toml").is_file()
    if not (root / ".git").exists():
        return CodeVersion(version, source)

    top_level = run_local_git(["git", "rev-parse", "--show-toplevel"], cwd=root)
    if not top_level or Path(top_level).resolve() != root:
        return CodeVersion(version, source=True)
    tracked = run_local_git(["git", "ls-files", "--error-unmatch", "--", "simpletuner/__init__.py"], cwd=root)
    if not tracked:
        return CodeVersion(version, source=True)

    revision = run_local_git(["git", "rev-parse", "--verify", "HEAD^{commit}"], cwd=root)
    if revision and not re.fullmatch(REVISION_PATTERN, revision):
        revision = None
    git_dirty = run_local_git(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=root)
    code_modified = False if git_dirty == "" else None
    if git_dirty:
        # Avoid listing user datasets and configs just to check for new source files.
        tracked_changes = run_local_git(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", "simpletuner", "pyproject.toml"], cwd=root
        )
        if tracked_changes:
            code_modified = True
        elif tracked_changes == "":
            patterns = [f":(glob)simpletuner/**/*{suffix}" for suffix in sorted(_UNTRACKED_CODE_SUFFIXES)]
            untracked = run_local_git(["git", "ls-files", "--others", "--exclude-standard", "--", *patterns], cwd=root)
            code_modified = bool(untracked) if untracked is not None else None
    short = run_local_git(["git", "rev-parse", "--short", revision], cwd=root) if revision else None
    return CodeVersion(
        version,
        source=True,
        git_root=root,
        revision=revision,
        source_dirty=code_modified,
        git_dirty=bool(git_dirty) if git_dirty is not None else None,
        git_short_commit=short,
    )
