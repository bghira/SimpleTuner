"""Pin a remote resume to the submitting user's last run on the same storage."""

import asyncio
from pathlib import Path

from simpletuner.checkpoint_storage import LocalCheckpointStore, is_checkpoint_name, verified_members

from .output_storage import StorageConflict


def target_identity(destination, worker_id):
    kind = destination.get("kind")
    if kind == "directory":
        return kind, worker_id, destination["path"]
    if kind == "return":
        return kind, destination.get("return_root")
    if kind == "hub":
        return kind, destination["repo"]
    if kind == "s3":
        return kind, destination["endpoint"].rstrip("/"), destination["bucket"], destination["path"].strip("/")
    return None


def returned_checkpoint(source, name):
    root = Path(source.metadata["output_destination"]["return_root"]) / source.job_id
    if (
        not source.metadata.get("worker_output_archive")
        or source.metadata.get("output_directory") != str(root)
        or root.resolve() != root
    ):
        raise ValueError("The previous job did not return a usable output directory.")
    selected = LocalCheckpointStore(root).select(name)
    verified_members(root / selected)
    return root / selected


async def prepare_worker_resume(store, metadata, owner, environment, worker_id):
    config = metadata["config"]
    requested = config.get("--resume_from_checkpoint", config.get("resume_from_checkpoint"))
    destination = metadata["output_destination"]
    kind = destination["kind"]
    if requested in (None, "", "None", False) or kind == "environment":
        return
    if requested != "latest" and not is_checkpoint_name(str(requested)):
        if kind == "s3" and str(requested).startswith(("s3://", "r2://", "https://")):
            return
        raise StorageConflict("Select a checkpoint name from this target or choose None to start from scratch.")
    source = await store.worker_resume_source(owner, environment, target_identity(destination, worker_id))
    if source is None:
        # Latest is the WebUI default for a new environment.
        if requested == "latest":
            return
        raise StorageConflict("No previous run matches this environment and destination. Choose None to start from scratch.")
    plan = {"kind": kind, "job_id": source.job_id, "name": requested}
    if kind == "return":
        try:
            path = await asyncio.to_thread(returned_checkpoint, source, requested)
        except (ValueError, OSError) as exc:
            raise StorageConflict(f"Cannot restore the returned checkpoint. {exc}") from exc
        plan["name"] = path.name
    elif kind == "directory":
        plan["path"] = str(Path(destination["path"]) / source.job_id)
    elif kind == "hub":
        plan["repo"] = destination["repo"]
    elif kind == "s3":
        plan["prefix"] = "/".join(p for p in (destination["path"].strip("/"), source.job_id) if p)
    metadata["checkpoint_source"] = plan
