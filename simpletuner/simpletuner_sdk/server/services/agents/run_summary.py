"""Run-scoped evidence for the read-only Agent chat action."""

import asyncio
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..cloud.storage.job_repository import get_job_repository


class RunSummaryAction(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    type: Literal["run_summary"]
    job_id: str | None = Field(default=None, min_length=1, max_length=160)


def _current_revision(environment):
    from ..config_store import config_revision
    from ..configs_service import CONFIGS_SERVICE, ConfigServiceError

    if not environment or any(
        part in {"", ".", ".."} or not re.fullmatch(r"[\w .+-]+", part) for part in environment.split("/")
    ):
        return None
    try:
        return config_revision(CONFIGS_SERVICE.get_config(environment)["config"])
    except ConfigServiceError:
        return None


async def run_summary(job_id: str | None = None):
    repo = get_job_repository()
    if job_id is None:
        jobs = [job for job in await repo.list_active_training_jobs() if job.provider != "captionflow"]
        if len(jobs) != 1:
            return {
                "active_count": len(jobs),
                "runs": [{"job_id": j.job_id, "environment": j.config_name, "status": j.status} for j in jobs],
            }
        job = jobs[0]
    else:
        job = await repo.get(job_id)
        if job is None or job.provider == "captionflow" or (job.metadata or {}).get("group_check"):
            return None
    metadata = job.metadata or {}
    revision = metadata.get("saved_config_revision")
    current = await asyncio.to_thread(_current_revision, job.config_name) if revision else None
    ranks = await asyncio.to_thread(repo.rank_observations, job.job_id)
    return {
        "job_id": job.job_id,
        "environment": job.config_name,
        "status": job.status,
        "provider": job.provider,
        "started_at": job.started_at,
        "saved_config_sha256_at_submission": revision,
        "matches_current_saved_config": current == revision if current is not None else None,
        "allocated_local_gpu_ids": job.allocated_gpus,
        "ranks": ranks,
    }


def render_summary(summary) -> str:
    if summary is None:
        return "No training run found for that ID."
    if "runs" in summary:
        if not summary["active_count"]:
            return "No training runs are currently recorded as starting or running."
        return "\n".join(
            [
                f"{summary['active_count']} active training runs. Choose a run ID for details.",
                *[f"{j['job_id']} · {j['environment'] or 'unnamed'} · {j['status']}" for j in summary["runs"][:32]],
                *(["Showing the first 32 active runs."] if summary["active_count"] > 32 else []),
            ]
        )
    revision = summary["saved_config_sha256_at_submission"]
    match = summary["matches_current_saved_config"]
    comparison = {True: "matches current save", False: "environment has changed", None: "current save unavailable"}[match]
    lines = [
        f"Run {summary['job_id']} · {summary['status']} · {summary['provider'] or 'unknown provider'}",
        f"Environment: {summary['environment'] or 'unknown'}",
        (
            f"Saved configuration at submission: {revision} ({comparison})"
            if revision
            else "Saved configuration at submission: not recorded"
        ),
    ]
    if summary["allocated_local_gpu_ids"]:
        lines.append("Scheduler allocation: " + ", ".join(map(str, summary["allocated_local_gpu_ids"])))
    if not summary["ranks"]:
        lines.append("Trainer topology and loaded checkpoint: not reported.")
    if summary["ranks"]:
        world_sizes = {r["world_size"] for r in summary["ranks"]}
        if len(world_sizes) == 1:
            count = len({r["rank"] for r in summary["ranks"]})
            lines.append(f"Trainer reports available for {count} of {world_sizes.pop()} ranks.")
    for rank in summary["ranks"][:64]:
        device = rank["device"]
        if rank.get("gpu_model"):
            device += f" {rank['gpu_model']}"
        if rank.get("visible_device") is not None:
            device += f" (visible device {rank['visible_device']})"
        resume = {"pending": "resume not yet reported", "fresh": "no training checkpoint loaded", "loaded": ""}[
            rank["resume"]
        ]
        if rank["resume"] == "loaded":
            resume = f"loaded {rank['checkpoint']} at step {rank['resume_step']}"
        lines.append(
            f"Rank {rank['rank']} of {rank['world_size']} · {rank['worker_id'] or 'local'} (local rank {rank['local_rank']}) · {device} · {resume}"
        )
    if len(summary["ranks"]) > 64:
        lines.append("Showing the first 64 reported ranks.")
    return "\n".join(lines)
