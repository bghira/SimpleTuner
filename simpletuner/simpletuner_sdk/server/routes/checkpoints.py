"""Checkpoint management routes for SimpleTuner WebUI."""

from __future__ import annotations

import base64
import re
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from simpletuner.simpletuner_sdk.server.services.checkpoint_inference_service import (
    CHECKPOINT_INFERENCE_SERVICE,
    CheckpointInferenceServiceError,
)
from simpletuner.simpletuner_sdk.server.services.checkpoints_service import (
    ASSET_MIMES,
    CHECKPOINTS_SERVICE,
    GALLERY_CHUNK_SIZE,
    GALLERY_PAGE_SIZE,
    CheckpointsServiceError,
)
from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import get_current_user
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType
from simpletuner.simpletuner_sdk.server.services.huggingface_service import HUGGINGFACE_SERVICE, HuggingfaceServiceError
from simpletuner.simpletuner_sdk.server.services.worker_checkpoint_service import (
    get_checkpoint_asset_source,
    get_checkpoint_assets,
)

from . import worker_inference

router = APIRouter(prefix="/api/checkpoints", tags=["checkpoints"])


class ValidateCheckpointRequest(BaseModel):
    """Request model for checkpoint validation."""

    environment: str = Field(..., description="Environment ID (config name)")


class CleanupRequest(BaseModel):
    """Request model for checkpoint cleanup operations."""

    environment: str = Field(..., description="Environment ID (config name)")
    limit: int = Field(..., description="Maximum number of checkpoints to keep", ge=1)


class RetentionConfigUpdate(BaseModel):
    """Request model for updating retention configuration."""

    environment: str = Field(..., description="Environment ID (config name)")
    retention_limit: int = Field(..., description="Maximum number of checkpoints to keep", ge=1)


class UploadCheckpointRequest(BaseModel):
    """Request model for uploading a single checkpoint."""

    environment: str = Field(..., description="Environment ID (config name)")
    repo_id: Optional[str] = Field(None, description="Target repository ID (overrides config)")
    branch: Optional[str] = Field(None, description="Target branch (None for main)")
    subfolder: Optional[str] = Field(None, description="Subfolder path in repo")
    callback_url: Optional[str] = Field(None, description="Webhook URL for progress callbacks")


class UploadCheckpointsRequest(BaseModel):
    """Request model for uploading multiple checkpoints."""

    environment: str = Field(..., description="Environment ID (config name)")
    checkpoint_names: List[str] = Field(..., description="List of checkpoint names to upload")
    repo_id: Optional[str] = Field(None, description="Target repository ID (overrides config)")
    upload_mode: str = Field("single_commit", description="Upload mode: 'single_commit' or 'separate_branches'")
    callback_url: Optional[str] = Field(None, description="Webhook URL for progress callbacks")


class InferenceSettings(BaseModel):
    seed: Optional[int] = None
    num_inference_steps: Optional[int] = Field(None, ge=1, le=1000)
    guidance_scale: Optional[float] = Field(None, ge=0, le=100)
    validation_resolution: Optional[str] = Field(None, min_length=1, max_length=256)


class StartInferenceRequest(BaseModel):
    environment: str
    worker_id: str | None = None
    checkpoint_names: List[str] = Field(..., min_length=1)
    use_configured_prompt: bool = True
    use_builtin_library: bool = False
    user_library_filename: Optional[str] = None
    custom_prompts: List[str] = Field(default_factory=list)
    filename_style: str = "descriptive"
    keep_loaded: bool = False
    streaming_preview: bool = False
    idle_timeout_minutes: int = Field(15, ge=1, le=1440)
    settings: InferenceSettings = Field(default_factory=InferenceSettings)


class GenerateInferenceRequest(BaseModel):
    environment: str
    custom_prompts: List[str] = Field(..., min_length=1)
    filename_style: Optional[str] = None
    settings: InferenceSettings = Field(default_factory=InferenceSettings)


class InferenceSessionRequest(BaseModel):
    environment: str


class DeleteInferenceHistoryRequest(BaseModel):
    environment: str
    media_paths: List[str] = Field(..., min_length=1, max_length=100)


def _call_service(func, *args, **kwargs):
    """Execute a service call and translate domain errors to HTTP errors."""
    try:
        return func(*args, **kwargs)
    except CheckpointsServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except HuggingfaceServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except CheckpointInferenceServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.get("")
async def list_checkpoints(
    environment: str = Query(..., description="Environment ID (config name)"),
    sort_by: str = Query("step-desc", description="Sort order: step-desc, step-asc, size-desc"),
    user: User = Depends(get_current_user),
    job_id: str | None = Query(None),
    names_only: bool = False,
) -> Dict[str, Any]:
    """
    List all checkpoints for an environment.

    Args:
        environment: Environment ID (config name).
        sort_by: Sort order - one of "step-desc", "step-asc", "size-desc".

    Returns:
        Dictionary with checkpoint list and metadata.
    """
    valid_sort_options = ["step-desc", "step-asc", "size-desc"]
    if sort_by not in valid_sort_options:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid sort_by value. Must be one of: {', '.join(valid_sort_options)}",
        )

    if names_only and sort_by == "size-desc":
        raise HTTPException(status_code=400, detail="Size sorting requires checkpoint details.")

    return await _list_checkpoints(environment, sort_by, user, job_id=job_id, names_only=names_only)


async def _list_checkpoints(
    environment: str,
    sort_by: str,
    user: User,
    *,
    job_id: str | None = None,
    for_resume: bool = False,
    names_only: bool = False,
) -> dict:
    from ..services.worker_checkpoint_service import (
        get_checkpoint_job,
        get_worker_checkpoints,
        has_returned_output,
        lead_checkpoint_worker,
    )
    from ..services.worker_resume import StorageConflict, checkpoint_names

    names_only = names_only or for_resume
    try:
        job = await get_checkpoint_job(environment, user, job_id, for_resume=for_resume and job_id is not None)
        if for_resume and job_id is None and job and job.user_id != user.id and job.metadata.get("output_destination"):
            job = await get_checkpoint_job(environment, user, for_resume=True)
        if (
            for_resume
            and job
            and job.provider == "worker"
            and job.is_terminal
            and (job.metadata.get("output_destination") or {}).get("kind") in ("return", "hub", "s3", "directory")
        ):
            kind = job.metadata["output_destination"]["kind"]
            source = {"return": "returned", "directory": "worker"}.get(kind, kind)
            checkpoints = [{"name": name, "step": int(name.split("-")[1])} for name in await checkpoint_names(job)]
        elif job is not None and lead_checkpoint_worker(job):
            from ..services.cloudflare_media import fetch_job_validation_manifests, flatten_validation_assets
            from .workers import is_worker_connected

            checkpoints = []
            if not for_resume and not is_worker_connected(lead_checkpoint_worker(job)):
                manifests = await fetch_job_validation_manifests(job.job_id, user_id=job.user_id)
                sizes = {}
                for asset in flatten_validation_assets(manifests):
                    step = asset["step"]
                    if isinstance(step, int) and asset["key"].startswith(f"validations/{job.job_id}/"):
                        sizes[step] = sizes.get(step, 0) + (asset["size"] or 0)
                checkpoints = [
                    {"name": f"checkpoint-{step}", "step": step, "size_bytes": size, "validation_only": True}
                    for step, size in sizes.items()
                ]
            if checkpoints:
                source = "cloudflare_r2"
            else:
                checkpoints = await get_worker_checkpoints(job, names_only=names_only)
                source = "worker"
        elif job is not None and has_returned_output(job):
            checkpoints = await run_in_threadpool(CHECKPOINTS_SERVICE.list_local_job_checkpoints, job, names_only=names_only)
            source = "returned"
        elif job_id is None:
            if for_resume:
                return await run_in_threadpool(_call_service, CHECKPOINTS_SERVICE.get_checkpoints_for_resume, environment)
            if not names_only:
                return _call_service(CHECKPOINTS_SERVICE.list_checkpoints, environment, sort_by)
            checkpoints = await run_in_threadpool(CHECKPOINTS_SERVICE.list_environment_checkpoint_names, environment)
            source = "local"
        elif job is not None and job.provider in (None, "local") and job.job_type == JobType.LOCAL:
            checkpoints = await run_in_threadpool(CHECKPOINTS_SERVICE.list_local_job_checkpoints, job, names_only=names_only)
            source = "local"
        else:
            raise CheckpointsServiceError("Checkpoint inventory is unavailable for this training run.", 409)
    except StorageConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except CheckpointsServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    if for_resume:
        checkpoints = CHECKPOINTS_SERVICE.resume_choices(checkpoints)
    else:
        field = "size_bytes" if sort_by == "size-desc" else "step"
        checkpoints.sort(key=lambda checkpoint: checkpoint[field], reverse=sort_by != "step-asc")
    return {
        "environment": environment,
        "checkpoints": checkpoints,
        "count": len(checkpoints),
        "sort_by": sort_by,
        "source": source,
        "scope": "output-directory",
        "job_id": job.job_id if job else None,
    }


@router.get("/inference/prompt-sources")
async def inference_prompt_sources(
    environment: str = Query(...),
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    return _call_service(CHECKPOINT_INFERENCE_SERVICE.prompt_sources, environment)


@router.get("/{checkpoint_name}/assets")
async def checkpoint_gallery(
    checkpoint_name: str,
    environment: str = Query(...),
    job_id: str | None = Query(None),
    offset: int = Query(0, ge=0),
    limit: int = Query(GALLERY_PAGE_SIZE, ge=1, le=GALLERY_PAGE_SIZE),
    user: User = Depends(get_current_user),
) -> dict:
    try:
        return await get_checkpoint_assets(environment, user, checkpoint_name, job_id=job_id, offset=offset, limit=limit)
    except CheckpointsServiceError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc


@router.get("/{checkpoint_name}/asset")
async def checkpoint_gallery_asset(
    checkpoint_name: str,
    environment: str = Query(...),
    name: str = Query(...),
    job_id: str | None = Query(None),
    assignment: str | None = Query(None),
    byte_range: str | None = Header(None, alias="Range"),
    user: User = Depends(get_current_user),
) -> StreamingResponse:
    try:
        read = await get_checkpoint_asset_source(environment, user, job_id, checkpoint_name, name, assignment)
        first = await read(0)
    except CheckpointsServiceError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc

    size = first["size"]
    if first["mime"] not in ASSET_MIMES.values():
        raise HTTPException(502, "Invalid checkpoint asset media type.")
    start, stop = 0, size
    headers = {"Accept-Ranges": "bytes", "X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"}
    if byte_range is not None:
        match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", byte_range)
        head, tail = match.groups() if match else ("", "")
        if head:
            start = int(head)
            stop = min(size, int(tail) + 1) if tail else size
        elif tail:
            start = max(0, size - int(tail))
        if not (head or tail) or not 0 <= start < stop:
            raise HTTPException(416, "Invalid range.", headers={"Content-Range": f"bytes */{size}"})
        headers["Content-Range"] = f"bytes {start}-{stop - 1}/{size}"

    def decode(chunk, offset):
        try:
            data = base64.b64decode(chunk["data"], validate=True)
        except ValueError as exc:
            raise CheckpointsServiceError("Invalid checkpoint asset data.", 502) from exc
        if chunk["size"] != size or chunk["mime"] != first["mime"] or len(data) != min(GALLERY_CHUNK_SIZE, size - offset):
            raise CheckpointsServiceError("Checkpoint asset changed while reading.", 409)
        return data

    try:
        initial = decode(first if start == 0 else await read(start), start)
    except CheckpointsServiceError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc

    async def chunks():
        position = start
        data = initial
        while position < stop:
            yield data[: stop - position]
            position += len(data)
            if position < stop:
                data = decode(await read(position), position)

    headers["Content-Length"] = str(stop - start)
    return StreamingResponse(
        chunks(), status_code=206 if byte_range is not None else 200, media_type=first["mime"], headers=headers
    )


@router.get("/inference/active")
async def active_inference_session(
    environment: str = Query(...),
    user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    return {
        "session": worker_inference.current(user, environment)
        or _call_service(CHECKPOINT_INFERENCE_SERVICE.active_environment_session, environment),
        "local_start_blocker": CHECKPOINT_INFERENCE_SERVICE.local_start_blocker(),
        "workers": [
            {"worker_id": worker.worker_id, "name": worker.name, "gpu": worker.gpu_info.get("name")}
            for worker in (await worker_inference.targets(user)).values()
        ],
    }


@router.post("/inference/worker-check")
async def check_inference_worker(environment: str, worker_id: str, user: User = Depends(get_current_user)):
    try:
        return await worker_inference.check(user, worker_id, environment)
    except CheckpointInferenceServiceError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc


@router.post("/inference/start")
async def start_inference(
    request: StartInferenceRequest,
    user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    if worker_inference.current(user, request.environment):
        raise HTTPException(409, "A worker is already running inference for this environment.")
    options = request.model_dump(exclude={"worker_id", "settings"})
    options["settings"] = request.settings.model_dump(exclude_none=True)
    if request.worker_id is not None:
        try:
            return await worker_inference.start(user, request.worker_id, options)
        except CheckpointInferenceServiceError as exc:
            raise HTTPException(exc.status_code, exc.message) from exc
    return _call_service(CHECKPOINT_INFERENCE_SERVICE.start, **options)


@router.get("/inference/{session_id}/status")
async def inference_status(
    session_id: str,
    environment: str = Query(...),
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    state = _call_service(CHECKPOINT_INFERENCE_SERVICE.status, environment, session_id)
    if (
        state.get("worker_id")
        and session_id not in worker_inference.active
        and state["status"] not in {"completed", "failed", "cancelled"}
    ):
        state.update(status="failed", message="The orchestrator lost the worker inference session.")
    return state


@router.post("/inference/{session_id}/generate")
async def generate_inference(
    session_id: str,
    request: GenerateInferenceRequest,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    return _call_service(
        CHECKPOINT_INFERENCE_SERVICE.generate,
        environment=request.environment,
        session_id=session_id,
        custom_prompts=request.custom_prompts,
        filename_style=request.filename_style,
        settings=request.settings.model_dump(exclude_none=True),
    )


@router.post("/inference/{session_id}/unload")
async def unload_inference(
    session_id: str,
    request: InferenceSessionRequest,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    return _call_service(CHECKPOINT_INFERENCE_SERVICE.stop, request.environment, session_id, cancel=False)


@router.post("/inference/{session_id}/cancel")
async def cancel_inference(
    session_id: str,
    request: InferenceSessionRequest,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    return worker_inference.cancel(_user, request.environment, session_id) or _call_service(
        CHECKPOINT_INFERENCE_SERVICE.stop, request.environment, session_id, cancel=True
    )


@router.get("/inference/history")
async def inference_history(
    environment: str = Query(...),
    page: int = Query(1, ge=1),
    page_size: int = Query(24, ge=1, le=100),
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    return _call_service(CHECKPOINT_INFERENCE_SERVICE.history, environment, page=page, page_size=page_size)


@router.delete("/inference/history")
async def delete_inference_history(
    request: DeleteInferenceHistoryRequest,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    return _call_service(CHECKPOINT_INFERENCE_SERVICE.delete_history, request.environment, request.media_paths)


@router.get("/inference/media/{media_path:path}")
async def inference_media(
    media_path: str,
    environment: str = Query(...),
    _user: User = Depends(get_current_user),
):
    path = _call_service(CHECKPOINT_INFERENCE_SERVICE.media_path, environment, media_path)
    return FileResponse(path)


@router.post("/{checkpoint_name}/validate")
async def validate_checkpoint(
    checkpoint_name: str,
    request: ValidateCheckpointRequest,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Validate a checkpoint for resuming training.

    Args:
        checkpoint_name: Name of the checkpoint (e.g., "checkpoint-1000").
        request: Validation request with environment ID.

    Returns:
        Dictionary with validation results.
    """
    return _call_service(
        CHECKPOINTS_SERVICE.validate_checkpoint,
        request.environment,
        checkpoint_name,
    )


@router.post("/cleanup/preview")
async def preview_cleanup(
    request: CleanupRequest,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Preview what checkpoints would be deleted by cleanup operation.

    Args:
        request: Cleanup request with environment ID and limit.

    Returns:
        Dictionary with checkpoints that would be removed.
    """
    return _call_service(
        CHECKPOINTS_SERVICE.preview_cleanup,
        request.environment,
        request.limit,
    )


@router.post("/cleanup/execute")
async def execute_cleanup(
    request: CleanupRequest,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Execute cleanup operation to remove old checkpoints.

    Args:
        request: Cleanup request with environment ID and limit.

    Returns:
        Dictionary with cleanup results.
    """
    return _call_service(
        CHECKPOINTS_SERVICE.execute_cleanup,
        request.environment,
        request.limit,
    )


@router.delete("/{checkpoint_name}")
async def delete_checkpoint(
    checkpoint_name: str,
    environment: str = Query(..., description="Environment ID (config name)"),
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Remove a checkpoint directory for an environment."""
    return _call_service(
        CHECKPOINTS_SERVICE.delete_checkpoint,
        environment,
        checkpoint_name,
    )


@router.get("/for-resume")
async def get_checkpoints_for_resume(
    environment: str = Query(..., description="Environment ID (config name)"),
    user: User = Depends(get_current_user),
    job_id: str | None = None,
) -> Dict[str, Any]:
    """List checkpoint name and step for the resume dropdown."""
    return await _list_checkpoints(environment, "step-desc", user, job_id=job_id, for_resume=True)


@router.get("/retention")
async def get_retention_config(
    environment: str = Query(..., description="Environment ID (config name)"),
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Get checkpoint retention configuration for an environment.

    Args:
        environment: Environment ID (config name).

    Returns:
        Dictionary with retention configuration.
    """
    return _call_service(CHECKPOINTS_SERVICE.get_retention_config, environment)


@router.put("/retention")
async def update_retention_config(
    request: RetentionConfigUpdate,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Update checkpoint retention configuration for an environment.

    Args:
        request: Retention configuration update request.

    Returns:
        Dictionary with updated retention configuration.
    """
    return _call_service(
        CHECKPOINTS_SERVICE.update_retention_config,
        request.environment,
        request.retention_limit,
    )


@router.post("/{checkpoint_name}/upload")
async def upload_checkpoint(
    checkpoint_name: str,
    request: UploadCheckpointRequest,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Upload a single checkpoint to HuggingFace Hub.

    Args:
        checkpoint_name: Name of the checkpoint to upload.
        request: Upload request with configuration.

    Returns:
        Dictionary with upload task information.
    """
    return _call_service(
        HUGGINGFACE_SERVICE.upload_checkpoint,
        request.environment,
        checkpoint_name,
        request.repo_id,
        request.branch,
        request.subfolder,
        request.callback_url,
    )


@router.post("/upload")
async def upload_checkpoints(
    request: UploadCheckpointsRequest,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Upload multiple checkpoints to HuggingFace Hub.

    Args:
        request: Upload request with list of checkpoints and configuration.

    Returns:
        Dictionary with upload task information.
    """
    return _call_service(
        HUGGINGFACE_SERVICE.upload_checkpoints,
        request.environment,
        request.checkpoint_names,
        request.repo_id,
        request.upload_mode,
        request.callback_url,
    )


@router.get("/upload/{task_id}/status")
async def get_upload_status(
    task_id: str,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Get the status of an upload task.

    Args:
        task_id: The upload task ID.

    Returns:
        Dictionary with task status information.
    """
    return _call_service(HUGGINGFACE_SERVICE.get_task_status, task_id)


@router.post("/upload/{task_id}/cancel")
async def cancel_upload(
    task_id: str,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Cancel an upload task.

    Args:
        task_id: The upload task ID.

    Returns:
        Dictionary with cancellation status.
    """
    return _call_service(HUGGINGFACE_SERVICE.cancel_task, task_id)
