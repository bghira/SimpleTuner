"""Version metadata API endpoint."""

from __future__ import annotations

import asyncio
import functools
from typing import Any, Dict, Optional

from fastapi import APIRouter

from simpletuner.code_version import get_code_version

router = APIRouter(prefix="/api", tags=["version"])


@functools.lru_cache(maxsize=1)
def _compute_version_payload() -> Dict[str, Any]:
    """Gather version information, caching the result for future calls."""
    code = get_code_version()
    version = code.version
    major: Optional[int] = None
    if isinstance(version, str):
        parts = version.split(".")
        if parts:
            try:
                major = int(parts[0])
            except ValueError:
                major = None

    return {
        "version": version,
        "major": major,
        "git_install": code.git_root is not None,
        "git_commit": code.git_short_commit,
        "git_dirty": code.git_dirty,
    }


@router.get("/version")
async def get_version() -> Dict[str, Any]:
    """Return SimpleTuner version metadata."""
    # Copy the cached payload to ensure callers can't mutate shared state.
    return dict(await asyncio.to_thread(_compute_version_payload))
