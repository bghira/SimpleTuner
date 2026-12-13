"""Replay recorded worker launches without re-reading the saved environment."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import HTTPException
from pydantic import ValidationError

from simpletuner.worker_update import REVISION_PATTERN

from ..models.worker import WorkerLaunchInput
from .cloud.base import JobType, UnifiedJob


async def retry_worker_job(
    job_id, user, *, require_revision=None, idempotency_key=None, agent_run_id=None, bound_job_id=None
):
    from .worker_manager import get_worker_manager

    if agent_run_id is not None:
        if job_id != bound_job_id:
            raise HTTPException(403, "This agent run is bound to a different job.")
        if require_revision is None:
            raise HTTPException(422, "Agent retries require a full worker revision.")
        if idempotency_key is not None and idempotency_key != agent_run_id:
            raise HTTPException(422, "The retry key must match the bound agent run.")
        idempotency_key = agent_run_id

    if require_revision is not None and not re.fullmatch(REVISION_PATTERN, require_revision):
        raise HTTPException(422, "Expected a full worker Git revision.")
    if not user.has_permission("job.submit"):
        raise HTTPException(403, "Training submission permission required.")

    manager = get_worker_manager()
    if manager is None:
        raise HTTPException(503, "Worker scheduler unavailable.")
    store = manager.job_store
    parent = await store.get_job(job_id)
    if parent is None:
        raise HTTPException(404, "Job not found.")
    if not (user.is_admin or agent_run_id is not None or parent.user_id == user.id):
        raise HTTPException(403, "Only the job owner or an administrator can retry this job.")
    if parent.provider != "worker" or parent.status not in {"failed", "cancelled"}:
        raise HTTPException(409, "Only failed or cancelled worker jobs can be retried.")

    original = parent.metadata
    if original.get("group_check") or original.get("retry_count") or (agent_run_id and original.get("parent_job_id")):
        raise HTTPException(409, "This job is not eligible for this retry.")
    workers = original.get("worker_ids") or ([original["worker_id"]] if original.get("worker_id") else [])
    launch = original.get("worker_launch")
    inputs = original.get("launch_inputs", {})
    if (
        original.get("target") != "worker"
        or not isinstance(original.get("config"), dict)
        or not workers
        or not isinstance(launch, dict)
        or launch.get("workers") != workers
        or not isinstance(inputs, dict)
        or set(inputs) != set(workers)
        or parent.user_id is None
    ):
        raise HTTPException(409, "The original job lacks a verifiable worker launch record for every rank.")

    try:
        recorded = [WorkerLaunchInput.model_validate(inputs[worker_id]) for worker_id in workers]
    except ValidationError as exc:
        raise HTTPException(409, "The recorded worker launch evidence is incomplete.") from exc
    if any(rank.checkpoint_kind == "local" and not rank.checkpoint_path_sha256 for rank in recorded):
        raise HTTPException(409, "The original checkpoint path could not be verified.")
    checkpoint_inputs = {rank.checkpoint_kind for rank in recorded}
    if len(checkpoint_inputs) != 1 or "unverifiable" in checkpoint_inputs:
        raise HTTPException(409, "The original checkpoint input is ambiguous or cannot be verified.")
    if any(not rank.dataset_sha256 for rank in recorded):
        raise HTTPException(409, "The original dataset configuration could not be verified.")
    config = original["config"]
    normalized = {key.removeprefix("--"): value for key, value in config.items()}
    push_to_hub = normalized.get("push_to_hub")
    if isinstance(push_to_hub, str) and push_to_hub.strip().lower() == "false":
        push_to_hub = False
    if push_to_hub not in (None, False, "", "None") or normalized.get("publishing_config") not in (
        None,
        False,
        "",
        "None",
        [],
        {},
    ):
        raise HTTPException(409, "This job publishes to an external destination that cannot be isolated for replay.")

    child_id = f"wjob-{uuid4().hex}"
    now = datetime.now(timezone.utc).isoformat()
    metadata = {
        key: original[key]
        for key in (
            "config",
            "output_destination",
            "target",
            "dataloader",
            "dataset_copy",
            "allow_mixed_gpu_models",
            "saved_config_revision",
        )
        if key in original
    }
    metadata.update(
        parent_job_id=job_id,
        target_worker_id=workers[0],
        replay_launch=launch,
        replay_inputs=inputs,
        replay_output_nonce=uuid4().hex,
        max_retries=0,
    )
    if len(workers) > 1:
        metadata["target_worker_ids"] = workers
    if require_revision is not None:
        metadata["required_worker_revision"] = require_revision
    if agent_run_id is not None:
        metadata["agent_run_id"] = agent_run_id

    child = UnifiedJob(
        job_id=child_id,
        job_type=JobType.LOCAL,
        provider="worker",
        status="pending",
        config_name=parent.config_name,
        created_at=now,
        queued_at=now,
        user_id=parent.user_id,
        team_id=parent.team_id,
        org_id=parent.org_id,
        metadata=metadata,
    )
    principal = f"agent:{agent_run_id}" if agent_run_id else f"user:{user.id}"
    try:
        new_job_id, created = await store.create_worker_retry(parent, child, principal, idempotency_key, require_revision)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if created:
        await manager.dispatch_pending_jobs()
    current = await store.get_job(new_job_id)
    return {
        "success": True,
        "job_id": new_job_id,
        "parent_job_id": job_id,
        "status": current.status if current else "deleted",
        "checkpoint_verification": "not_requested" if checkpoint_inputs == {"none"} else "path_only",
    }
