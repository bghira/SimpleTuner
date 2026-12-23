"""Credential creation shared by manual and provisioned GPU workers."""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from ..models.worker import Worker, WorkerStatus, WorkerType


@dataclass(frozen=True, slots=True)
class WorkerCredentials:
    """A persisted Worker and its one-time plaintext token."""

    worker: Worker
    token: str


def hash_token(token: str) -> str:
    """Hash a worker token using SHA-256.

    Args:
        token: Plaintext Worker token.

    Returns:
        Hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_worker_token() -> str:
    """Generate a cryptographically secure Worker token.

    Returns:
        URL-safe plaintext token.
    """
    return secrets.token_urlsafe(32)


async def create_worker_credentials(
    worker_repository,
    *,
    worker_id: str,
    name: str,
    user_id: int,
    worker_type: WorkerType = WorkerType.EPHEMERAL,
    provider: Optional[str] = None,
    current_job_id: Optional[str] = None,
    labels: Optional[dict[str, str]] = None,
    bound_job_id: str | None = None,
    transport: str = "inherit",
) -> WorkerCredentials:
    """Create a Worker record and return its plaintext startup token.

    Args:
        worker_repository: Repository used to persist the Worker.
        worker_id: Stable Worker identifier.
        name: Human-readable Worker name.
        user_id: Owning SimpleTuner user identifier.
        worker_type: Persistent or ephemeral Worker type.
        provider: Infrastructure provider that owns the Worker.
        current_job_id: Initial assignment, if any.
        bound_job_id: Permanent assignment for a provider-managed worker.
        transport: Connection preference for this worker.
        labels: Provider metadata for this worker.

    Returns:
        Persisted Worker and its plaintext token.
    """
    if bound_job_id is not None and (worker_type != WorkerType.EPHEMERAL or not provider or current_job_id is not None):
        raise ValueError("Only a provider-managed ephemeral worker can have a permanent job binding.")
    token = generate_worker_token()
    worker = Worker(
        worker_id=worker_id,
        name=name,
        worker_type=worker_type,
        status=WorkerStatus.CONNECTING,
        token_hash=hash_token(token),
        user_id=user_id,
        provider=provider,
        current_job_id=bound_job_id or current_job_id,
        bound_job_id=bound_job_id,
        labels=labels or {},
        transport=transport,
        created_at=datetime.now(timezone.utc),
    )
    await worker_repository.create_worker(worker)
    return WorkerCredentials(worker=worker, token=token)
