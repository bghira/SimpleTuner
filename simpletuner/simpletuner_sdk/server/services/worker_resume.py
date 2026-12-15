"""Resolve managed checkpoints against the submitting user's training history."""

import asyncio
from pathlib import Path

import httpx
from botocore.exceptions import BotoCoreError, ClientError

from simpletuner.checkpoint_storage import LocalCheckpointStore, cloud_checkpoint_store, is_checkpoint_name, verified_members

from .output_storage import OutputStore, StorageConflict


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


def returned_store(source):
    root = Path(source.metadata["output_destination"]["return_root"]) / source.job_id
    if (
        not source.metadata.get("worker_output_archive")
        or source.metadata.get("output_directory") != str(root)
        or root.resolve() != root
    ):
        raise ValueError("The previous job did not return a usable output directory.")
    return LocalCheckpointStore(root)


def returned_checkpoint(source, name):
    store = returned_store(source)
    root = store.root
    selected = store.select(name)
    verified_members(root / selected)
    return root / selected


def source_target(owner, destination):
    settings = OutputStore().read(owner)
    identity = target_identity(destination, None)
    for target in sorted(settings.destinations, key=lambda d: d.name != destination.get("name")):
        if target_identity(target.model_dump(), None) == identity:
            return target
    raise StorageConflict("Save this run’s original storage target and read credentials in Storage.")


def cloud_names(source, requested=None):
    destination = source.metadata["output_destination"]
    target = source_target(source.user_id, destination)
    try:
        store = cloud_checkpoint_store(destination, source.job_id, OutputStore().keys(source.user_id, target))
        names = ordered_names(store.names())
        if requested and names:
            name = names[0] if requested == "latest" else requested
            if name in names:
                store.verify_remote(name)
        return names
    except (BotoCoreError, ClientError, httpx.HTTPError, OSError, ValueError) as exc:
        raise StorageConflict(
            "Cannot read this run’s checkpoint. Check the saved target, files and read permissions."
        ) from exc


def ordered_names(names):
    return sorted(
        (name for name in names if is_checkpoint_name(name)), key=lambda name: (int(name.split("-")[1]), name), reverse=True
    )


async def checkpoint_names(source, requested=None):
    from .checkpoints_service import CheckpointsServiceError
    from .worker_checkpoint_service import get_worker_checkpoints

    kind = source.metadata["output_destination"]["kind"]
    if kind == "directory":
        try:
            names = [entry["name"] for entry in await get_worker_checkpoints(source, names_only=True)]
        except CheckpointsServiceError as exc:
            raise StorageConflict(exc.message) from exc
    elif kind == "return":
        try:
            names = await asyncio.to_thread(lambda: returned_store(source).names())
        except (OSError, ValueError) as exc:
            raise StorageConflict(str(exc)) from exc
    else:
        return await asyncio.to_thread(cloud_names, source, requested)
    return ordered_names(names)


def check_source_workers(workers, owner):
    if any(w.user_id != owner or not w.gpu_info.get("independent_checkpoint_source") for w in workers):
        raise StorageConflict("Choose updated workers you own to read from a different cloud target.")


def verify_s3_uri(owner, destination, uri):
    target = source_target(owner, destination)
    try:
        store = cloud_checkpoint_store(destination, "", OutputStore().keys(owner, target))
        prefix = store.provider.resolve_key_prefix(uri)
        if not is_checkpoint_name(prefix.split("/")[-1]):
            raise ValueError("Expected a checkpoint directory.")
        store.provider.verify_checkpoint_prefix(prefix)
    except (BotoCoreError, ClientError, OSError, ValueError) as exc:
        raise StorageConflict(
            "Cannot read the configured checkpoint URI. Check the bucket, files and read permissions."
        ) from exc


async def prepare_worker_resume(store, metadata, owner, environment, worker_id, *, source_id=None, workers=()):
    config = metadata["config"]
    requested = config.get("--resume_from_checkpoint", config.get("resume_from_checkpoint"))
    destination = metadata["output_destination"]
    kind = destination["kind"]
    if requested in (None, "", "None", False) or (kind == "environment" and source_id is None):
        return
    if requested != "latest" and not is_checkpoint_name(str(requested)):
        if kind == "s3" and str(requested).startswith(("s3://", "r2://", "https://")):
            await asyncio.to_thread(verify_s3_uri, owner, destination, requested)
            return
        raise StorageConflict("Select a checkpoint name from this target or choose None to start from scratch.")
    runs = await store.worker_resume_runs(owner, environment, source_id)
    target = target_identity(destination, worker_id)
    source = next(
        (
            run
            for run in runs
            if source_id or target_identity(run.metadata["output_destination"], run.metadata.get("worker_id")) == target
        ),
        None,
    )
    if source is None:
        # Latest is the WebUI default for a new environment.
        if requested == "latest" and source_id is None:
            return
        raise StorageConflict("No previous run matches this environment and destination. Choose None to start from scratch.")
    destination = source.metadata["output_destination"]
    kind = destination["kind"]
    if kind == "directory" and source.metadata.get("worker_id") != worker_id:
        raise StorageConflict("Select the original lead worker to read this directory.")
    if kind in ("s3", "hub") or (kind == "directory" and source_id is not None):
        names = await checkpoint_names(source, requested)
        if requested == "latest" and names:
            requested = names[0]
        if requested not in names:
            raise StorageConflict("This run has no matching checkpoint. Choose an earlier run or start fresh.")
    if kind in ("s3", "hub") and target_identity(destination, worker_id) != target:
        check_source_workers(workers, owner)
        metadata["checkpoint_input_target"] = source_target(owner, destination).model_dump()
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
