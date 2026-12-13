"""Training control routes for HTMX interface."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Literal, Mapping
from urllib.parse import unquote

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect

try:  # pragma: no cover - optional dependency
    from websockets.exceptions import ConnectionClosed, ConnectionClosedOK
except Exception:  # websockets may not be installed in all environments
    ConnectionClosed = ConnectionClosedOK = RuntimeError
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from simpletuner.helpers.utils.checkpoint_manager import CheckpointManager
from simpletuner.simpletuner_sdk import process_keeper
from simpletuner.simpletuner_sdk.api_state import APIState
from simpletuner.simpletuner_sdk.server.services import runtime_config_service, training_service
from simpletuner.simpletuner_sdk.server.services.callback_service import get_default_callback_service
from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import get_current_user, get_current_user_ws
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User

from ..services.worker_groups import launch_inventory as _launch_workers
from ..services.worker_groups import launch_status, resolve_worker_group

logger = logging.getLogger(__name__)


def _json_default(obj: Any):
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="ignore")
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serialisable")


router = APIRouter(prefix="/api/training", tags=["training"])


class TrainingConfig(BaseModel):
    """Training configuration model."""

    model_name: str
    output_dir: str
    pretrained_model_name_or_path: str
    learning_rate: float = 0.0001
    train_batch_size: int = 1
    num_train_epochs: int = 10
    mixed_precision: str = "bf16"


@router.post("/validate", response_class=HTMLResponse)
async def validate_config(request: Request, _user: User = Depends(get_current_user)):
    """Validate training configuration and return feedback."""
    form_data = await request.form()

    bundle = training_service.build_config_bundle(form_data)
    validation_result = training_service.validate_training_config(
        bundle.store,
        bundle.complete_config,
        bundle.config_dict,
        strict_epoch_exclusivity=True,
    )

    errors = validation_result.errors
    warnings = validation_result.warnings
    suggestions = validation_result.suggestions

    if errors:
        return f"""
        <div class="alert alert-danger">
            <h6><i class="fas fa-exclamation-triangle"></i> Validation Failed</h6>
            <ul class="mb-0">
                {''.join(f'<li>{error}</li>' for error in errors)}
            </ul>
        </div>
        """

    if warnings or suggestions:
        html = '<div class="alert alert-warning">'
        html += '<h6><i class="fas fa-exclamation-circle"></i> Validation Warnings</h6>'
        if warnings:
            html += '<ul class="mb-2">'
            html += "".join(f"<li>{warning}</li>" for warning in warnings)
            html += "</ul>"
        if suggestions:
            html += "<h6>Suggestions:</h6>"
            html += '<ul class="mb-0">'
            html += "".join(f"<li>{suggestion}</li>" for suggestion in suggestions)
            html += "</ul>"
        html += '<small class="text-muted">You can proceed but review these items.</small>'
        html += "</div>"
        return html

    if request.headers.get("HX-Request") == "true":
        return HTMLResponse("", headers={"X-Success-Message": "Configuration valid. Ready to train."})

    return """
    <div class="alert alert-success">
        <h6><i class="fas fa-check-circle"></i> Configuration Valid</h6>
        <p class="mb-0">All settings look good! Ready to start training.</p>
    </div>
    """


@router.post("/configuration/check", response_class=HTMLResponse)
async def configuration_check(request: Request, _user: User = Depends(get_current_user)):
    """Compatibility endpoint for legacy clients expecting configuration/check."""
    return await validate_config(request)


@router.post("/config", response_class=HTMLResponse)
async def save_config(request: Request, _user: User = Depends(get_current_user)):
    """Save training configuration."""
    form_data = await request.form()

    try:
        bundle = training_service.build_config_bundle(form_data, destination="save")
        if bundle.default_worker_ids:
            resolve_worker_group(
                bundle.default_worker_ids,
                await _launch_workers(_user),
                allow_mixed_gpu_models=bundle.allow_mixed_gpu_models,
            )
        training_service.persist_config_bundle(bundle)
        return """
        <div class="text-success" x-data="{ show: true }" x-show="show" x-init="setTimeout(() => show = false, 3000)" x-transition.opacity.duration.500ms>
            <i class="fas fa-check"></i> Configuration saved
        </div>
        """
    except ValueError as exc:
        return HTMLResponse(f'<div class="text-danger">{escape(str(exc))}</div>', status_code=422)
    except Exception as exc:
        return HTMLResponse(f'<div class="text-danger">Failed to save: {escape(str(exc))}</div>', status_code=500)


@router.get("/launch-workers")
async def list_launch_workers(
    _user: User = Depends(get_current_user), include_offline: bool = False, environment: str | None = None
):
    from ..services.output_storage import OutputStore

    settings = OutputStore().read(_user.id)
    workers = []
    for worker in await _launch_workers(_user, include_offline=include_offline, allow_on_demand=True):
        status = launch_status(worker, _user)
        workers.append(
            {
                "id": worker.worker_id,
                "output_default": settings.label(worker.provider or "worker", worker.worker_id),
                "name": worker.name,
                "gpu": worker.gpu_info.get("name"),
                "status": status,
                "multinode_gpus": 0 if status in ("on_demand", "starting") else worker.multinode_gpus,
                "address": worker.distributed_address,
                "group_check": bool(worker.gpu_info.get("nccl_group_check")),
            }
        )
    if environment is None:
        return workers
    store = training_service.get_config_store()
    if environment != (store.get_active_config() or "default"):
        raise HTTPException(409, "The active environment changed. Reload this page.")
    try:
        _, metadata = store.load_config(environment)
        ids = metadata.default_worker_ids
        mixed_models = metadata.allow_mixed_gpu_models
    except FileNotFoundError:
        ids, mixed_models = [], False
    return {
        "workers": workers,
        "default_worker_ids": ids,
        "allow_mixed_gpu_models": mixed_models,
        "local_output_default": settings.label("local"),
    }


class WorkerGroupCheck(BaseModel):
    worker_ids: list[str] = Field(min_length=2)
    allow_mixed_gpu_models: bool = False
    port: int = Field(default=29500, ge=1, le=65535)


@router.post("/worker-group-checks")
async def check_worker_group(body: WorkerGroupCheck, user: User = Depends(get_current_user)):
    from .queue import submit_worker_job

    try:
        hosts = resolve_worker_group(
            body.worker_ids, await _launch_workers(user), allow_mixed_gpu_models=body.allow_mixed_gpu_models
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if any(w.status.value != "idle" or w.current_job_id for w in hosts):
        raise HTTPException(409, "The group check requires every selected worker to be idle.")
    if not all(w.gpu_info.get("nccl_group_check") for w in hosts):
        raise HTTPException(422, "Update all selected agents to a version with NCCL group check support.")
    result = await submit_worker_job(
        "NCCL group check",
        {"main_process_port": body.port},
        user,
        target_worker_id=body.worker_ids[0],
        target_worker_ids=body.worker_ids,
        group_check=True,
        allow_mixed_gpu_models=body.allow_mixed_gpu_models,
    )
    if not result.success:
        raise HTTPException(503, result.error)
    return {"job_id": result.job_id}


@router.get("/worker-group-checks/{job_id}")
async def worker_group_check_status(job_id: str, user: User = Depends(get_current_user)):
    from ..services.cloud.storage.job_repository import get_job_repository

    job = await get_job_repository().get(job_id)
    if (
        not job
        or not (job.metadata or {}).get("group_check")
        or (job.user_id != user.id and not user.has_permission("job.view.all"))
    ):
        raise HTTPException(404, "Group check not found")
    names = job.metadata.get("worker_names") or []
    results = job.metadata.get("check_results", {})
    return {
        "status": job.status,
        "terminal": job.is_terminal,
        "error": job.error_message,
        "hosts": [
            {
                "rank": rank,
                "name": names[rank] if rank < len(names) else worker_id,
                "status": results.get(worker_id, "No result" if job.is_terminal else "Waiting"),
            }
            for rank, worker_id in enumerate(job.metadata["target_worker_ids"])
        ],
    }


def _vast_repair_action(worker_id: str, worker_name: str, *, hidden: bool = False) -> str:
    return (
        f'<div data-vast-repair class="mt-2"{" hidden" if hidden else ""}>'
        f'<button type="button" class="btn btn-sm btn-primary" data-worker-id="{escape(worker_id)}" '
        f'data-worker-name="{escape(worker_name)}" @click="repairVastWorker($el)">Repair worker</button>'
        '<small class="ms-2" role="status"></small></div>'
    )


def _vast_quote_action(
    job_id: str, worker_name: str, quote_id: str | None = None, details: dict[str, str] | None = None
) -> str:
    return f"""
        <div data-vast-replacement {"" if quote_id else "hidden"}
             data-details="{escape(json.dumps(details or {}, ensure_ascii=False))}"
             x-data="{{ details: JSON.parse($el.dataset.details) }}" @vast-quote="details = $event.detail">
            <h6>Review replacement for {escape(worker_name)}</h6>
            <p>The previous rental was deleted. Files on its disk cannot be recovered.</p>
            <dl>
                <template x-for="(value, label) in details" :key="label">
                    <div><dt x-text="label"></dt><dd x-text="value"></dd></div>
                </template>
            </dl>
            <p>You also approve future replacements on this machine at these rates or lower.</p>
            <div class="d-flex flex-wrap gap-2 align-items-center">
                <button type="button" class="btn btn-sm btn-primary" data-job="{escape(job_id)}"
                        data-quote="{escape(quote_id or "")}" @click="approveVastReplacement($el)">Recreate and run</button>
                <small role="status"></small>
            </div>
        </div>
    """


def _vast_capacity_actions(job_id: str, worker_id: str, worker_name: str, *, hidden: bool = False) -> str:
    return f"""
        <div data-vast-capacity{" hidden" if hidden else ""}>
            <button type="button" class="btn btn-sm btn-primary" aria-haspopup="dialog" aria-controls="vast-retry-dialog"
                    data-job="{escape(job_id)}" data-worker-name="{escape(worker_name)}"
                    @click="$dispatch('queue-vast')">Queue</button>
            <button type="button" class="btn btn-sm btn-outline-secondary" aria-haspopup="dialog"
                    data-worker-id="{escape(worker_id)}"
                    @click="$dispatch('select-vast-host', $el.dataset.workerId)">Select another host</button>
        </div>
    """


def _vast_launch_failure(
    worker_id: str,
    worker_name: str,
    error: str,
    repair_required: bool,
    job_id=None,
    quote_id=None,
    details=None,
    *,
    retryable: bool = False,
) -> str:
    if quote_id and details:
        return (
            '<div class="alert alert-warning" role="alert">'
            f"{_vast_quote_action(job_id, worker_name, quote_id, details)}</div>"
        )
    action = ""
    if repair_required:
        action = _vast_repair_action(worker_id, worker_name)
    elif retryable:
        action = _vast_capacity_actions(job_id, worker_id, worker_name)
    return (
        '<div class="alert alert-danger" role="alert">'
        f"<span><strong>Training did not start on {escape(worker_name)}.</strong> {escape(error)}</span> "
        f"{action}</div>"
    )


def _vast_launch_notice(job_id: str, worker_name: str, worker_id: str, *, waiting: bool = False) -> str:
    return (
        f'<div class="alert alert-info alert-dismissible" role="status" data-vast-launch="{escape(job_id)}">'
        f"<span><strong>{escape(worker_name)}</strong> "
        f'<span data-vast-waiting{"" if waiting else " hidden"}>is queued for a Vast.ai capacity check.</span>'
        f'<span data-vast-starting{" hidden" if waiting else ""}>is starting on Vast.ai. '
        "Training is queued until the worker connects.</span></span>"
        f"{_vast_capacity_actions(job_id, worker_id, worker_name, hidden=True)}"
        f"{_vast_repair_action(worker_id, worker_name, hidden=True)}"
        f"{_vast_quote_action(job_id, worker_name)}"
        f'<br><small>Job ID: {escape(job_id)} · <a class="alert-link" href="#job_queue">Job Queue</a></small>'
        '<button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Dismiss"></button></div>'
    )


async def _failed_vast_launch(job_id: str, user: User):
    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.worker_manager import get_worker_manager

    manager = get_worker_manager()
    if not manager:
        raise HTTPException(503, "Worker scheduler unavailable.")
    job = await manager.job_store.get_job(job_id)
    if not job or job.user_id != user.id or job.provider != "worker":
        raise HTTPException(404, "Job not found.")
    meta = job.metadata
    if job.status != "failed" or not meta.get("on_demand_instance"):
        raise HTTPException(409, "This launch is no longer awaiting a decision.")
    workers = await _launch_workers(user, allow_on_demand=True)
    worker = next((w for w in workers if w.worker_id == meta["target_worker_id"]), None)
    if not worker or worker.power_session or worker.on_demand_instance(user) != meta["on_demand_instance"]:
        raise HTTPException(409, "The worker changed. Submit again to check availability.")
    if await get_job_repository().list_active_training_jobs(job.config_name):
        raise HTTPException(409, "This environment already has an active training run.")
    return manager, worker, job


class VastRetryRequest(BaseModel):
    interval_minutes: int = Field(strict=True, gt=0)
    limit: Literal["minutes", "attempts"]
    value: int = Field(strict=True, gt=0)


@router.post("/vast-retry/{job_id}", response_class=HTMLResponse)
async def queue_vast_retry(job_id: str, request: VastRetryRequest, user: User = Depends(get_current_user)):
    manager, worker, job = await _failed_vast_launch(job_id, user)
    if not job.metadata.get("vast_retryable"):
        raise HTTPException(409, "Only a launch blocked by GPU availability can be queued.")
    now = time.time()
    retry = {"interval_minutes": request.interval_minutes, "next_at": now + request.interval_minutes * 60, "attempts": 0}
    if request.limit == "minutes":
        if request.value < request.interval_minutes:
            raise HTTPException(422, "Allow enough time for at least one retry.")
        retry["deadline"] = now + request.value * 60
    else:
        retry["max_attempts"] = request.value
    if not await manager.job_store.update_job(
        job_id,
        {"status": "pending", "error_message": None, "metadata": {"vast_retryable": None, "vast_retry": retry}},
        expected_status="failed",
    ):
        raise HTTPException(409, "This request was already processed.")
    manager.schedule_vast_retry(retry["next_at"])
    return _vast_launch_notice(job_id, worker.name, worker.worker_id, waiting=True)


@router.post("/vast-replacement/{job_id}/{quote_id}", response_class=HTMLResponse)
async def approve_vast_replacement(job_id: str, quote_id: str, user: User = Depends(get_current_user)):
    """Apply one server-side quote to the original, unlaunched training snapshot."""
    manager, worker, job = await _failed_vast_launch(job_id, user)
    meta = job.metadata
    if meta.get("vast_quote_id") != quote_id or not meta.get("vast_quote"):
        raise HTTPException(409, "This quote is no longer current. Submit again for a fresh quote.")
    if not await manager.job_store.update_job(
        job_id,
        {
            "status": "pending",
            "error_message": None,
            "metadata": {
                "approved_vast_rental": meta["vast_quote"],
                "vast_quote": None,
                "vast_quote_id": None,
                "vast_quote_details": None,
            },
        },
        expected_status="failed",
    ):
        raise HTTPException(409, "This request was already processed.")
    await manager.dispatch_pending_jobs()
    job = await manager.job_store.get_job(job_id)
    if job.status == "failed":
        return _vast_launch_failure(
            worker.worker_id,
            worker.name,
            job.error_message,
            job.metadata.get("vast_repair_required"),
            job_id,
            job.metadata.get("vast_quote_id"),
            job.metadata.get("vast_quote_details"),
            retryable=job.metadata.get("vast_retryable", False),
        )
    return _vast_launch_notice(job_id, worker.name, worker.worker_id)


class WorkerDiskInputs(BaseModel):
    provider: Literal["vast"] | None = None
    environment: str | None = Field(None, max_length=255, pattern=r"^[\w .-]+$")
    model_gb: float | None = Field(None, gt=0, le=10**6)
    trainable_millions: float | None = Field(None, gt=0, le=10**7)
    extra_gb: float = Field(0, ge=0, le=10**6)

    @field_validator("environment")
    @classmethod
    def validate_environment(cls, name: str | None) -> str | None:
        if name is not None and (not name.strip(" .") or name.rstrip().lower().endswith(".json")):
            raise ValueError("Use a saved environment name without a .json extension.")
        return name


async def _worker_disk(config, store, inputs, user):
    from ..services.cloud.credential_resolver import get_credential_resolver
    from ..services.worker_disk import WorkerDiskEstimator
    from .datasets import _dataset_browse_scope

    directory, unrestricted = _dataset_browse_scope()

    def estimate():
        root = Path(directory).expanduser().resolve() if directory else None
        return WorkerDiskEstimator(config, store.config_dir, root, unrestricted=unrestricted).estimate(
            hf_token=token, **inputs
        )

    token = None
    if not inputs.get("model_gb") or not inputs.get("trainable_millions"):
        token = await get_credential_resolver().get_worker_hf_token(user.id)
    try:
        return await asyncio.to_thread(estimate)
    except (ValueError, OSError, TypeError, OverflowError) as exc:
        logger.info("Worker disk preview unavailable: %s", exc)
        return {"error": "Could not estimate disk usage. Check model and dataset settings."}


@router.post("/worker-disk")
async def estimate_worker_disk(inputs: WorkerDiskInputs, _user: User = Depends(get_current_user)):
    store = training_service.get_config_store()
    environment = inputs.environment or store.get_active_config() or "default"
    try:
        config, _ = store.load_config(environment)
    except FileNotFoundError:
        raise HTTPException(404, "Save your training environment before estimating disk usage.") from None
    values = inputs.model_dump(exclude={"provider", "environment"})
    if inputs.provider == "vast":
        from ..services.cloud.vast_client import VAST_WORKER_IMAGE

        values["vast_images"] = [VAST_WORKER_IMAGE]
    return {"environment": environment, **await _worker_disk(config, store, values, _user)}


async def review_worker_launch(user, workers, environment, config, store):
    from simpletuner.worker_artifacts import wants_worker_outputs

    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.cloud.vast_client import VAST_WORKER_IMAGE
    from ..services.output_storage import OutputStore, StorageConflict, return_directory
    from ..services.worker_resume import target_identity

    lead = workers[0]
    provider = lead.provider or "worker"
    settings = OutputStore().read(user.id)
    choice = settings.resolve(provider, lead.worker_id)
    if not choice or choice == "@environment" and (provider != "worker" or wants_worker_outputs(config)):
        choice = "@return"
    runs = await get_job_repository().worker_resume_runs(user.id, environment)
    target = settings.destination(choice)
    identity = target_identity(target.model_dump(), lead.worker_id) if target else None
    output_error = ""
    if choice == "@return":
        try:
            identity = ("return", str(return_directory(config.get("output_dir"))))
        except StorageConflict as exc:
            output_error = str(exc)
    suggested = next(
        (
            run.job_id
            for run in runs
            if target_identity(run.metadata["output_destination"], run.metadata.get("worker_id")) == identity
        ),
        None,
    )
    images = [
        (worker.vast_rental or {}).get("image") or VAST_WORKER_IMAGE for worker in workers if worker.provider == "vast"
    ]
    disk = await _worker_disk(config, store, {"vast_images": images}, user)
    if disk.get("copy"):
        from ..services.worker_dataset_copy import check_copy_workers

        try:
            check_copy_workers(workers, user.id, starting=bool(lead.on_demand_instance(user)))
        except StorageConflict as exc:
            disk["copy"] = None
            disk["copy_error"] = str(exc)
        else:
            disk["copy"]["workers"] = len(workers)
    disk["allocations"] = []
    for worker in workers:
        if worker.provider == "vast":
            filters = (worker.vast_rental or {}).get("filters") or {}
            capacity = filters.get("disk_gb") or worker.labels.get("vast_disk_gb")
            if capacity:
                disk["allocations"].append({"name": worker.name, "gb": capacity})
    review = {
        "disk": disk,
        "output": choice,
        "output_error": output_error,
        "source": suggested,
        "requested": config.get("resume_from_checkpoint", "latest"),
        "runs": [
            {
                "id": run.job_id,
                "status": run.status,
                "started": run.started_at,
                "target": run.metadata["output_destination"].get("name") or run.metadata["output_destination"]["kind"],
            }
            for run in runs
            if run.metadata["output_destination"]["kind"] != "directory" or run.metadata.get("worker_id") == lead.worker_id
        ],
    }
    return HTMLResponse(
        f'<span data-launch-review="{escape(json.dumps(review))}">Review the worker launch.</span>',
        headers={"X-Worker-Storage": provider},
    )


@router.post("/start", response_class=HTMLResponse)
async def start_training(request: Request, _user: User = Depends(get_current_user)):
    """Start training with current configuration."""
    destination = request.headers.get("X-Training-Destination", "environment")
    form_data = await request.form()
    try:
        bundle = training_service.build_config_bundle(form_data, destination=destination)
    except ValueError as error:
        return HTMLResponse(escape(str(error)), status_code=422)
    environment = request.headers.get("X-Training-Environment")
    if environment and environment != bundle.active_config:
        return HTMLResponse("The active environment changed. Retry from the current environment.", status_code=409)
    if environment:
        from ..services.cloud.storage.job_repository import get_job_repository

        if await get_job_repository().list_active_training_jobs(environment):
            return '<div class="alert alert-warning">This environment already has an active training run.</div>'

    selected = []
    if destination in ("environment", "saved-group", "local-only"):
        ids = bundle.saved_worker_ids
        if destination == "saved-group" and not ids:
            return '<div class="alert alert-warning">The default workers changed. Run again to choose a destination.</div>'
        if destination == "local-only" and (ids or await _launch_workers(_user)):
            return '<div class="alert alert-warning">Worker choices changed. Run again to choose a destination.</div>'
    else:
        ids = [] if destination == "local" else destination.split(",")
    if ids:
        on_demand = ids == [destination] and request.headers.get("X-On-Demand-Worker") == destination
        try:
            selected = resolve_worker_group(
                ids,
                await _launch_workers(_user, allow_on_demand=on_demand),
                allow_mixed_gpu_models=bundle.allow_mixed_gpu_models,
            )
        except ValueError as exc:
            return f'<div class="alert alert-danger">{escape(str(exc))}</div>'

    validation_result = training_service.validate_training_config(
        bundle.store,
        bundle.complete_config,
        bundle.config_dict,
    )

    errors = list(validation_result.errors)
    if not validation_result.raw_validation.is_valid and not errors:
        errors.append("Configuration validation failed. Please review your settings.")

    if errors:
        error_list = "".join(f"<li>{error}</li>" for error in errors)
        return f"""
        <div class="alert alert-danger">
            <h6><i class="fas fa-exclamation-triangle"></i> Cannot Start Training</h6>
            <ul class="mb-0">
                {error_list}
            </ul>
        </div>
        """

    try:
        if selected:
            from .queue import submit_selected_worker_job

            config = {key.removeprefix("--"): value for key, value in bundle.complete_config.items()}
            # The local launcher injects a loopback webhook into the form snapshot.
            config["webhook_config"] = bundle.save_config.get("webhook_config", [])
            review = request.headers.get("X-Worker-Launch")
            if review == "review":
                return await review_worker_launch(_user, selected, bundle.active_config, config, bundle.store)
            launch = None
            if review:
                from ..services.output_storage import WorkerLaunchChoice

                try:
                    launch = WorkerLaunchChoice.model_validate_json(unquote(review))
                except ValueError:
                    return HTMLResponse("Invalid launch selection.", status_code=422)
                if launch.remember == "vast" and selected[0].provider != "vast":
                    return HTMLResponse("Choose a worker default for this provider.", status_code=422)
                if (
                    launch.mode == "configured"
                    and launch.output != "@environment"
                    and not str(config.get("resume_from_checkpoint")).startswith(("s3://", "r2://", "https://"))
                ):
                    return HTMLResponse("Choose a source run or start fresh.", status_code=422)
            result = await submit_selected_worker_job(
                bundle.active_config,
                config,
                bundle.store,
                _user,
                ids,
                on_demand_instance=selected[0].on_demand_instance(_user) if on_demand else None,
                allow_mixed_gpu_models=bundle.allow_mixed_gpu_models,
                saved_config_revision=bundle.saved_config_revision,
                launch=launch,
            )
            if not result.success:
                if launch and not result.job_id:
                    return HTMLResponse(
                        escape(result.error or "Review the launch settings."), headers={"X-Launch-Error": "1"}
                    )
                if result.storage_required:
                    return HTMLResponse(
                        f'<div class="alert alert-warning" data-output-required>{escape(result.error)}</div>',
                        headers={"X-Worker-Storage": selected[0].provider or "worker"},
                    )
                if on_demand and selected[0].provider == "vast":
                    return _vast_launch_failure(
                        selected[0].worker_id,
                        selected[0].name,
                        result.error,
                        result.vast_repair_required,
                        result.job_id,
                        result.vast_quote_id,
                        result.vast_quote_details,
                        retryable=result.vast_retryable,
                    )
                return f'<div class="alert alert-danger">{escape(result.error)}</div>'
            preference_message = ""
            if launch and launch.remember != "run":
                from ..services.output_storage import OutputStore

                try:
                    OutputStore().remember_output(_user.id, ids[0], launch)
                except ValueError as exc:
                    preference_message = f'<p role="alert">Job submitted. Default was not saved. {escape(str(exc))}</p>'
            if on_demand and result.status == "queued" and selected[0].provider == "vast":
                return _vast_launch_notice(result.job_id, selected[0].name, selected[0].worker_id) + preference_message
            names = ", ".join(escape(w.name) for w in selected)
            state = "queued for" if result.status == "queued" else "submitted to"
            return (
                f'<div class="alert alert-info">Training {state} <strong>{names}</strong>.'
                f"<br><small>Job ID: {escape(result.job_id)}</small></div>{preference_message}"
            )

        result = training_service.start_training_job(
            bundle.complete_config,
            env_name=bundle.active_config,
            saved_config_revision=bundle.saved_config_revision,
            user_id=_user.id,
            org_id=_user.org_id,
        )

        if result.status == "rejected":
            return f"""
            <div class="alert alert-warning">
                <h6><i class="fas fa-exclamation-triangle"></i> Training Rejected</h6>
                <p>{result.reason or "Required GPUs unavailable"}</p>
            </div>
            """

        if result.status == "queued":
            return f"""
            <div class="alert alert-info">
                <h6><i class="fas fa-clock"></i> Training Queued</h6>
                <p>Your job is queued on Local at position {result.queue_position}.</p>
                <p class="mb-0"><small>Job ID: {result.job_id}</small></p>
            </div>
            """

        return f"""
        <div class="alert alert-info" data-local-training-started>
            <h6><i class="fas fa-cog fa-spin"></i> Training Starting</h6>
            <p>Your training job is being initialized.</p>
            <p class="mb-0"><small>Job ID: {result.job_id}</small></p>
        </div>
        """
    except Exception as exc:
        return f"""
        <div class="alert alert-danger">
            <h6><i class="fas fa-exclamation-triangle"></i> Failed to Start Training</h6>
            <p>{escape(str(exc))}</p>
        </div>
        """


@router.post("/configuration/run", response_class=HTMLResponse)
async def configuration_run(request: Request, _user: User = Depends(get_current_user)):
    """Compatibility endpoint mapping to the legacy configuration/run URL."""
    return await start_training(request, _user)


@router.post("/stop")
async def stop_training(_user: User = Depends(get_current_user)):
    """Stop current training."""
    try:
        job_id = APIState.get_state("current_job_id")
        if training_service.terminate_training_job(job_id, status="stopped", clear_job_id=False):
            return {"message": f"Training job {job_id} stop requested"}
        return {"message": "No active training job to stop"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


async def _manual_targets(user: User) -> list[dict]:
    from ..models.worker import WorkerStatus
    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.worker_repository import get_worker_repository
    from .workers import is_worker_connected, manual_control_workers

    jobs = get_job_repository()
    workers = get_worker_repository()
    targets = []
    can_manage_all = user.has_permission("job.cancel.all")
    can_manage_own = user.has_permission("job.submit")
    can_view_all = can_manage_all or user.has_permission("job.view.all")
    can_stop_own = user.has_permission("job.cancel.own")
    for job_id, process in process_keeper.list_processes(target=training_service.run_trainer_job).items():
        if not process["alive"] or process["status"] != "running":
            continue
        job = await jobs.get(job_id)
        if job and job.is_terminal:
            continue
        if not can_manage_all and not (can_manage_own and job and job.user_id == user.id):
            continue
        targets.append(
            {
                "job_id": job_id,
                "worker_id": None,
                "name": "Local",
                "worker_count": 1,
                "config_name": job.config_name if job else None,
                "gpu": None,
                "available": True,
                "show_manual_actions": True,
                "can_stop": True,
                "is_current": job_id == APIState.get_state("current_job_id"),
            }
        )
    for job in await jobs.list_active_training_jobs():
        if job.provider not in {"worker", "kubeflow"} or (not can_view_all and job.user_id != user.id):
            continue
        metadata = job.metadata or {}
        worker_id = metadata.get("worker_id")
        worker = await workers.get_worker(worker_id) if worker_id else None
        worker_names = metadata.get("worker_names") or []
        own = job.user_id == user.id
        show_manual_actions = (
            worker is not None
            and worker.current_job_id == job.job_id
            and worker.status in (WorkerStatus.BUSY, WorkerStatus.DRAINING)
            and is_worker_connected(worker.worker_id)
            and (can_manage_all or (own and can_manage_own))
        )
        targets.append(
            {
                "job_id": job.job_id,
                "worker_id": worker_id,
                "provider": job.provider,
                "name": ", ".join(worker_names) or (worker.name if worker else "Remote worker"),
                "worker_count": len(worker_names) or 1,
                "config_name": job.config_name,
                "gpu": (worker.gpu_info or {}).get("name") if worker else None,
                "available": show_manual_actions and worker_id in manual_control_workers,
                "show_manual_actions": show_manual_actions,
                "can_stop": can_manage_all or (own and can_stop_own),
                "is_current": False,
            }
        )
    return targets


@router.get("/jobs/{job_id}/runtime-config")
async def runtime_settings(job_id: str, user: User = Depends(get_current_user)):
    with await runtime_config_service.open_journal(job_id, user, active=True) as journal:
        try:
            return journal.snapshot()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc


@router.patch("/jobs/{job_id}/runtime-config", status_code=202)
async def update_runtime_settings(
    job_id: str, patch: runtime_config_service.RuntimePatch, user: User = Depends(get_current_user)
):
    return await runtime_config_service.submit(job_id, patch, user)


@router.get("/jobs/{job_id}/runtime-config/changes")
async def runtime_history(job_id: str, user: User = Depends(get_current_user)):
    with await runtime_config_service.open_journal(job_id, user) as journal:
        return journal.history()


@router.get("/jobs/{job_id}/runtime-config/changes/{request_id}")
async def runtime_change(job_id: str, request_id: str, user: User = Depends(get_current_user)):
    with await runtime_config_service.open_journal(job_id, user) as journal:
        result = journal.lookup(request_id)
    if not result:
        raise HTTPException(404, "Runtime request not found")
    return result


@router.get("/control-targets")
async def list_manual_targets(_user: User = Depends(get_current_user)):
    return await _manual_targets(_user)


async def _trigger_manual_action(
    action: Literal["checkpoint", "validation"],
    job_id: str | None,
    worker_id: str | None,
    user: User,
    *,
    durable: bool = False,
):
    from .workers import manual_control_workers, push_to_worker

    selected = job_id if job_id is not None else APIState.get_state("current_job_id")
    if not selected:
        raise HTTPException(status_code=400, detail="No active training job")
    targets = await _manual_targets(user)
    target = next((item for item in targets if item["job_id"] == selected and item["worker_id"] == worker_id), None)
    if target is None or (target.get("provider") is not None and not target["worker_id"]):
        raise HTTPException(status_code=409, detail="This training job is no longer available.")
    if durable and not worker_id:
        raise HTTPException(400, "Durable checkpoint requests are only supported on workers.")
    if durable and action != "checkpoint":
        raise ValueError("Only a checkpoint can be durable.")
    if worker_id:
        from .workers import is_worker_connected

        if not is_worker_connected(worker_id):
            raise HTTPException(status_code=409, detail="The training worker disconnected.")
        if worker_id not in manual_control_workers:
            raise HTTPException(status_code=409, detail="Update the worker agent to enable manual actions.")
        if not target["available"]:
            raise HTTPException(status_code=409, detail="This training job is no longer available.")
        if durable:
            from ..services.checkpoints_service import CheckpointsServiceError
            from ..services.worker_checkpoint_service import request_durable_worker_checkpoint

            try:
                request_id = await request_durable_worker_checkpoint(selected, worker_id)
            except CheckpointsServiceError as exc:
                raise HTTPException(exc.status_code, str(exc)) from exc
            return {"job_id": selected, "checkpoint_request_id": request_id, "message": "Durable checkpoint queued."}
        if not await push_to_worker(worker_id, {"type": "job_manual_action", "job_id": selected, "action": action}):
            raise HTTPException(status_code=409, detail="The training worker disconnected.")
    else:
        request_action = (
            training_service.request_manual_checkpoint
            if action == "checkpoint"
            else training_service.request_manual_validation
        )
        try:
            request_action(selected)
        except Exception:
            if process_keeper.get_process_status(selected) != "running":
                raise HTTPException(status_code=409, detail="The selected training process has stopped.")
            raise
    return {
        "job_id": selected,
        "message": f"{action.capitalize()} queued for {target['name']} at the next gradient sync.",
    }


@router.post("/validation/run")
async def trigger_manual_validation(
    job_id: str | None = None, worker_id: str | None = None, _user: User = Depends(get_current_user)
):
    return await _trigger_manual_action("validation", job_id, worker_id, _user)


@router.post("/checkpoint/run")
async def trigger_manual_checkpoint(
    job_id: str | None = None,
    worker_id: str | None = None,
    durable: bool = False,
    _user: User = Depends(get_current_user),
):
    return await _trigger_manual_action("checkpoint", job_id, worker_id, _user, durable=durable)


@router.post("/cancel", response_class=HTMLResponse)
async def cancel_training(request: Request, _user: User = Depends(get_current_user)):
    """Cancel current training and return HTML response for HTMX."""
    try:
        form_data = await request.form()
        job_id = form_data.get("job_id", APIState.get_state("current_job_id"))

        local_ids = {
            target["job_id"]
            for target in await _manual_targets(_user)
            if target["worker_id"] is None and not target.get("provider")
        }
        if job_id in local_ids and training_service.terminate_training_job(job_id, status="cancelled", clear_job_id=True):
            return f"""
            <div class="alert alert-warning" data-local-training-cancelled>
                <h6><i class="fas fa-hand-paper"></i> Training Cancelled</h6>
                <p>Training job has been cancelled successfully.</p>
                <p class="mb-0"><small>Job ID: {escape(job_id)}</small></p>
            </div>
            """
        return f"""
            <div class="alert alert-info">
                <h6><i class="fas fa-info-circle"></i> No Active Training</h6>
                <p>The selected local training job is no longer active.</p>
            </div>
            """
    except Exception as exc:
        return f"""
        <div class="alert alert-danger">
            <h6><i class="fas fa-exclamation-triangle"></i> Failed to Cancel Training</h6>
            <p>{str(exc)}</p>
        </div>
        """


@router.get("/status")
async def get_training_status(_user: User = Depends(get_current_user)):
    """Get current training status."""
    status = APIState.get_state("training_status") or "idle"
    config = APIState.get_state("training_config") or {}
    job_id = APIState.get_state("current_job_id")
    active_job_id = job_id
    progress = APIState.get_state("training_progress") or None

    # Get detailed job status if available
    job_info = None
    if job_id:
        try:
            # Get process status
            job_status = str(process_keeper.get_process_status(job_id) or "").strip()
            if job_status:
                job_info = {"status": job_status}

                normalized_status = job_status.lower()
                mapped_status = None

                if normalized_status in {"failed", "error", "fatal", "crashed"}:
                    mapped_status = "error"
                elif normalized_status == "completed":
                    mapped_status = "completed"
                elif normalized_status == "terminated":
                    mapped_status = "cancelled"
                elif normalized_status == "running":
                    mapped_status = "running"
                elif normalized_status in {"pending", "starting"}:
                    mapped_status = "starting"

                if mapped_status and mapped_status != status:
                    status = mapped_status
                    APIState.set_state("training_status", status)
                    if mapped_status in {"error", "cancelled"}:
                        APIState.set_state("training_progress", None)
                    if mapped_status in {"error", "cancelled", "completed"}:
                        APIState.set_state("training_startup_stages", {})
                        logger.info(
                            "Clearing current_job_id=%s due to terminal status=%s (process_status=%s)",
                            job_id,
                            mapped_status,
                            normalized_status,
                        )
                        APIState.set_state("current_job_id", None)
                        job_id = None
                    if mapped_status == "completed":
                        progress_state = APIState.get_state("training_progress") or {}
                        if isinstance(progress_state, Mapping):
                            progress_state = dict(progress_state)
                            progress_state["percent"] = 100
                            APIState.set_state("training_progress", progress_state)
            else:
                job_info = {"status": job_status or "unknown"}
        except Exception:
            # Process keeper might not have this job
            pass

        if job_info and status == "error":
            try:
                events = process_keeper.get_process_events(active_job_id) if active_job_id else []
            except Exception:
                events = []

            latest_error: dict | None = None
            for event in reversed(events):
                if not isinstance(event, Mapping):
                    continue
                event_type = str(event.get("type") or "").lower()
                if event_type == "error":
                    latest_error = event
                    break
                if event_type == "state":
                    data = event.get("data") or {}
                    state_text = str(data.get("status") or "").lower()
                    if state_text in {"failed", "error", "fatal"}:
                        latest_error = {"data": data}
                        break

            if latest_error and isinstance(latest_error, Mapping):
                error_payload = latest_error.get("data") if isinstance(latest_error.get("data"), Mapping) else {}
                message = str(error_payload.get("message") or error_payload.get("error") or "").strip()
                job_info["status_detail"] = "error_with_details"
                job_info["error"] = dict(error_payload)
                if message:
                    job_info["message"] = message
            else:
                job_info["status_detail"] = "crashed_without_details"

    raw_startup_stages = APIState.get_state("training_startup_stages") or {}
    startup_stages = (
        {key: value for key, value in raw_startup_stages.items() if isinstance(value, Mapping)}
        if isinstance(raw_startup_stages, Mapping)
        else {}
    )

    if startup_stages:
        stage_statuses = {
            str(stage.get("status", "")).lower() for stage in startup_stages.values() if isinstance(stage, Mapping)
        }
        if any(status_name in {"failed", "error"} for status_name in stage_statuses):
            status = "error"
        elif status not in {"failed", "error", "fatal", "cancelled", "stopped", "completed", "success", "running"}:
            status = "starting"

    return {
        "status": status,
        "config": config,
        "job_id": job_id,
        "job_info": job_info,
        "progress": progress,
        "startup_progress": startup_stages,
    }


@router.get("/events")
async def get_training_events(request: Request, since_index: int = 0, _user: User = Depends(get_current_user)):
    """Get training events since a given index."""
    job_id = APIState.get_state("current_job_id")

    result = {"events": [], "job_id": job_id}
    if request.app.state.mode.value == "trainer":
        _, result["training_runs"] = await get_default_callback_service().training_progress_since(-1, _user)
    if not job_id:
        return result

    try:
        events = process_keeper.get_process_events(job_id, since_index)
        return {**result, "events": events, "next_index": since_index + len(events)}
    except Exception as e:
        # Job might not exist
        return {**result, "error": str(e)}


@router.websocket("/events/stream")
async def stream_training_events(websocket: WebSocket, _user: User = Depends(get_current_user_ws)):
    """Stream training events via WebSocket."""
    await websocket.accept()

    try:
        last_index = 0
        runs_revision = -1
        while True:
            if websocket.app.state.mode.value == "trainer":
                runs_revision, runs = await get_default_callback_service().training_progress_since(runs_revision, _user)
                if runs is not None:
                    await websocket.send_json({"training_runs": runs})

            job_id = APIState.get_state("current_job_id")

            if job_id:
                try:
                    # Get new events since last index
                    events = process_keeper.get_process_events(job_id, last_index)

                    if events:
                        # Send each event
                        for event in events:
                            try:
                                serialisable_event = json.loads(json.dumps(event, default=_json_default))
                                await websocket.send_json({"job_id": job_id, "event": serialisable_event})
                            except (WebSocketDisconnect, ConnectionClosed, ConnectionClosedOK, RuntimeError):
                                return

                        last_index += len(events)
                except Exception as e:
                    # Send error but continue streaming
                    try:
                        await websocket.send_json({"error": str(e), "job_id": job_id})
                    except (WebSocketDisconnect, ConnectionClosed, ConnectionClosedOK, RuntimeError):
                        return

            # Wait a bit before checking for new events
            await asyncio.sleep(0.5)

    except WebSocketDisconnect:
        # Client disconnected
        pass
    except (ConnectionClosed, ConnectionClosedOK):
        # Underlying websocket library already closed
        pass
    except asyncio.CancelledError:
        # Event loop shutting down – exit quietly without logging stack traces
        try:
            await websocket.close()
        except Exception:
            pass
        return
    except Exception as e:
        # Send error and close
        try:
            await websocket.send_json({"error": str(e)})
        except (WebSocketDisconnect, ConnectionClosed, ConnectionClosedOK, RuntimeError):
            pass
        try:
            await websocket.close()
        except Exception:
            pass


@router.get("/checkpoints")
async def list_checkpoints(output_dir: str = None, _user: User = Depends(get_current_user)):
    """List available checkpoints in the output directory.

    Args:
        output_dir: Output directory path. If not provided, uses current config.

    Returns:
        List of checkpoint information
    """
    try:
        # If no output_dir provided, try to get from current config
        if not output_dir:
            config = APIState.get_state("training_config", {})
            output_dir = config.get("--output_dir")

        if not output_dir:
            return {"error": "No output directory specified", "checkpoints": []}

        # Initialize CheckpointManager
        checkpoint_manager = CheckpointManager(output_dir)

        # Get list of checkpoints with metadata
        checkpoints = checkpoint_manager.list_checkpoints(include_metadata=True)

        # Add latest flag to the most recent checkpoint
        if checkpoints:
            checkpoints[0]["is_latest"] = True

        return {"output_dir": output_dir, "checkpoints": checkpoints, "total": len(checkpoints)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/checkpoints/validate/{checkpoint_name}")
async def validate_checkpoint(checkpoint_name: str, output_dir: str = None, _user: User = Depends(get_current_user)):
    """Validate a specific checkpoint for resuming training.

    Args:
        checkpoint_name: Name of the checkpoint (e.g., "checkpoint-1000")
        output_dir: Output directory path. If not provided, uses current config.

    Returns:
        Validation result with status and message
    """
    try:
        # If no output_dir provided, try to get from current config
        if not output_dir:
            config = APIState.get_state("training_config", {})
            output_dir = config.get("--output_dir")

        if not output_dir:
            return {"valid": False, "message": "No output directory specified"}

        # Initialize CheckpointManager
        checkpoint_manager = CheckpointManager(output_dir)

        # Validate the checkpoint
        is_valid, error_message = checkpoint_manager.validate_checkpoint(checkpoint_name)

        return {
            "checkpoint": checkpoint_name,
            "valid": is_valid,
            "message": error_message or "Checkpoint is valid and ready for resuming",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
