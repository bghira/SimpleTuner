"""Model-only operations on this machine's Hugging Face Hub cache."""

import hashlib
import os
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

_cache_lock = threading.Lock()


class CacheAction(BaseModel, extra="forbid"):
    action: Literal["list", "preview", "delete"] = "list"
    model: str = Field(default="", max_length=256)
    revision: str = Field(default="", max_length=128)
    confirmation: str = Field(default="", max_length=64)


def model_cache(action: CacheAction):
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(os.environ.get("HF_HUB_CACHE", HF_HUB_CACHE)).expanduser().resolve()
    with _cache_lock:
        if not root.exists():
            if action.action == "list":
                return {"revisions": [], "warnings": 0}
            raise ValueError("Cache no longer exists.")
        cache = scan_cache_dir(root)
        if action.action == "list":
            rows = [
                {"model": repo.repo_id, "revision": rev.commit_hash, "refs": sorted(rev.refs), "size": rev.size_on_disk}
                for repo in cache.repos
                if repo.repo_type == "model"
                for rev in repo.revisions
            ]
            return {"revisions": sorted(rows, key=lambda r: (r["model"], r["revision"])), "warnings": len(cache.warnings)}
        matches = [(repo, rev) for repo in cache.repos for rev in repo.revisions if rev.commit_hash == action.revision]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous revision.")
        repo, rev = matches[0]
        if repo.repo_type != "model" or repo.repo_id != action.model:
            raise ValueError("The selected model changed.")
        strategy = cache.delete_revisions(rev.commit_hash)
        paths = strategy.repos | strategy.snapshots | strategy.refs | strategy.blobs
        if any(not path.resolve().is_relative_to(root) or path.resolve() == root for path in paths):
            raise ValueError("Deletion would leave the Hub cache.")
        digest = hashlib.sha256(
            repr(
                (
                    str(root),
                    repo.repo_id,
                    rev.commit_hash,
                    sorted(rev.refs),
                    sorted(map(str, paths)),
                    strategy.expected_freed_size,
                    sorted((str(f.file_path), f.size_on_disk) for f in rev.files),
                )
            ).encode()
        ).hexdigest()
        if action.action == "preview":
            return {"bytes": strategy.expected_freed_size, "confirmation": digest}
        if action.confirmation != digest:
            raise ValueError("Cache changed after preview.")
        strategy.execute()
        if rev.snapshot_path.exists():
            raise OSError("The cached revision could not be removed.")
        return {"deleted": True}
