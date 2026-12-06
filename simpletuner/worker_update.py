"""Local source checkout verification and updates for an opted-in worker."""

import json
import os
import re
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.parse import unquote, urlsplit

REVISION_PATTERN = r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$"
BRANCH_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$"


def _git(root: Path, *args: str) -> str:
    # Do not let an inherited Git environment redirect operations to another checkout.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_NO_REPLACE_OBJECTS="1")
    result = subprocess.run(
        ["git", "-C", str(root), "-c", f"core.hooksPath={os.devnull}", "-c", "submodule.recurse=false", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode:
        raise ValueError(f"Git {args[0]} failed in the worker checkout.")
    return result.stdout.strip()


def clean_revision(root: Path) -> str:
    if _git(root, "status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none"):
        raise ValueError("The worker checkout has local changes or untracked files.")
    revision = _git(root, "rev-parse", "--verify", "HEAD")
    if not re.fullmatch(REVISION_PATTERN, revision):
        raise ValueError("The worker checkout does not have a supported Git revision.")
    return revision


def _editable_root() -> Path:
    try:
        metadata = distribution("simpletuner").read_text("direct_url.json")
    except PackageNotFoundError as exc:
        raise ValueError("Worker updates require an editable SimpleTuner installation.") from exc
    origin = json.loads(metadata or "{}")
    url = urlsplit(origin.get("url", ""))
    if not origin.get("dir_info", {}).get("editable") or url.scheme != "file" or url.netloc not in ("", "localhost"):
        raise ValueError("Worker updates require an editable SimpleTuner installation.")
    return Path(unquote(url.path)).resolve()


def worker_checkout(source: Path, configured: str | None) -> tuple[Path | None, str | None]:
    """Identify the exact source checkout, never the worker's current directory."""
    root = source.resolve().parent.parent
    if configured is not None:
        if Path(configured).expanduser().resolve() != root or _editable_root() != root:
            raise ValueError("The configured checkout must be the editable installation running this worker.")
    try:
        if Path(_git(root, "rev-parse", "--show-toplevel")).resolve() != root:
            raise ValueError("The worker source is not at the root of a Git checkout.")
        _git(root, "ls-files", "--error-unmatch", "--", source.resolve().relative_to(root).as_posix())
        revision = clean_revision(root)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        if configured is not None:
            raise
        return None, None
    return (root if configured is not None else None), revision


def update_worker_checkout(root: Path, branch: str, expected_revision: str, loaded_revision: str) -> None:
    """Switch to the exact tip of an explicitly named branch on the local origin."""
    if not re.fullmatch(BRANCH_PATTERN, branch) or not re.fullmatch(REVISION_PATTERN, expected_revision):
        raise ValueError("A valid origin branch and full Git SHA are required.")
    ref = f"refs/heads/{branch}"
    _git(root, "check-ref-format", "--branch", branch)
    if clean_revision(root) != loaded_revision:
        raise ValueError("The worker checkout changed after this process started.")
    _git(root, "remote", "get-url", "origin")
    _git(root, "fetch", "--no-tags", "--no-recurse-submodules", "--", "origin", ref)
    if _git(root, "rev-parse", "--verify", "FETCH_HEAD") != expected_revision:
        raise ValueError("The origin branch tip does not match the expected revision.")
    if clean_revision(root) != loaded_revision:
        raise ValueError("The worker checkout changed while fetching.")
    local_revision = _git(root, "branch", "--format=%(objectname)", "--list", branch)
    if local_revision:
        branch_worktree = _git(root, "branch", "--format=%(worktreepath)", "--list", branch)
        if branch_worktree and Path(branch_worktree).resolve() != root.resolve():
            raise ValueError("The requested local branch is already checked out in another worktree.")
        try:
            _git(root, "merge-base", "--is-ancestor", local_revision, expected_revision)
        except ValueError as exc:
            raise ValueError("The local worker branch has commits not on the requested origin branch.") from exc
        _git(root, "switch", "--no-guess", "--no-overwrite-ignore", "--", branch)
        _git(root, "merge", "--ff-only", "--no-autostash", "--no-overwrite-ignore", expected_revision)
    else:
        _git(root, "switch", "--no-track", "--no-overwrite-ignore", "--create", branch, expected_revision)
    if _git(root, "symbolic-ref", "HEAD") != ref or clean_revision(root) != expected_revision:
        raise ValueError("The worker checkout did not switch cleanly to the requested branch and revision.")


def restart_worker() -> None:
    """Replace this process with the same Python invocation under its existing supervisor."""
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
