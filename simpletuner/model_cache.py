"""Model-only operations on this machine's Hugging Face Hub cache."""

import hashlib
import os
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

_cache_lock = threading.Lock()


class CacheTarget(BaseModel, extra="forbid"):
    model: str = Field(min_length=1, max_length=256)
    revision: str = Field(min_length=1, max_length=128)


class CacheAction(BaseModel, extra="forbid"):
    action: Literal["list", "preview", "delete"] = "list"
    model: str = Field(default="", max_length=256)
    revision: str = Field(default="", max_length=128)
    targets: list[CacheTarget] | None = Field(default=None, min_length=1, max_length=100)
    confirmation: str = Field(default="", max_length=64)


def _selected_revisions(cache, action: CacheAction):
    if action.targets is not None and (action.model or action.revision):
        raise ValueError("Specify a single revision or a selection.")
    targets = action.targets or [CacheTarget(model=action.model, revision=action.revision)]
    requested = {target.revision: target.model for target in targets}
    if len(requested) != len(targets):
        raise ValueError("Duplicate revision.")

    # The Hub deletion API identifies revisions by hash alone, across all repository types.
    selected = {}
    for repo in cache.repos:
        for rev in repo.revisions:
            if rev.commit_hash not in requested:
                continue
            if rev.commit_hash in selected or repo.repo_type != "model" or repo.repo_id != requested[rev.commit_hash]:
                raise ValueError("Changed or ambiguous model revision.")
            selected[rev.commit_hash] = (repo.repo_id, rev)
    if selected.keys() != requested.keys():
        raise ValueError("Missing revision.")
    return [selected[key] for key in sorted(selected)]


def model_cache(action: CacheAction):
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(os.environ.get("HF_HUB_CACHE", HF_HUB_CACHE)).expanduser().resolve()
    with _cache_lock:
        if not root.exists():
            if action.action == "list":
                return {"revisions": [], "warnings": 0, "supports_bulk": True}
            raise ValueError("Cache no longer exists.")
        cache = scan_cache_dir(root)
        if action.action == "list":
            rows = [
                {"model": repo.repo_id, "revision": rev.commit_hash, "refs": sorted(rev.refs), "size": rev.size_on_disk}
                for repo in cache.repos
                if repo.repo_type == "model"
                for rev in repo.revisions
            ]
            return {
                "revisions": sorted(rows, key=lambda r: (r["model"], r["revision"])),
                "warnings": len(cache.warnings),
                "supports_bulk": True,
            }
        selected = _selected_revisions(cache, action)
        strategy = cache.delete_revisions(*(rev.commit_hash for _, rev in selected))
        paths = strategy.repos | strategy.snapshots | strategy.refs | strategy.blobs
        if any(not path.resolve().is_relative_to(root) or path.resolve() == root for path in paths):
            raise ValueError("Deletion would leave the Hub cache.")
        revisions = [
            (model, rev.commit_hash, sorted(rev.refs), sorted((str(f.file_path), f.size_on_disk) for f in rev.files))
            for model, rev in selected
        ]
        plan = (str(root), revisions, sorted(map(str, paths)), strategy.expected_freed_size)
        digest = hashlib.sha256(repr(plan).encode()).hexdigest()
        if action.action == "preview":
            return {"bytes": strategy.expected_freed_size, "confirmation": digest}
        if action.confirmation != digest:
            raise ValueError("Cache changed after preview.")
        strategy.execute()
        if any(rev.snapshot_path.exists() for _, rev in selected):
            raise OSError("Some cached revisions could not be removed.")
        return {"deleted": True}
