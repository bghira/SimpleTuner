"""One-shot inference on an idle worker, independent of the local trainer."""

import asyncio
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from huggingface_hub.utils import HFValidationError, validate_repo_id
from pydantic import BaseModel, Field, FiniteFloat

from simpletuner.checkpoint_storage import is_checkpoint_name, verified_members
from simpletuner.worker_artifacts import ARTIFACT_CHUNK_BYTES
from simpletuner.worker_protocol import redact_dataset_config
from simpletuner.worker_throughput import IO_TIMEOUT

from ..models.worker import WorkerStatus, WorkerType
from ..services.checkpoint_inference_service import CHECKPOINT_INFERENCE_SERVICE as service
from ..services.configs_service import ConfigsService
from ..services.worker_repository import get_worker_repository

router = APIRouter(prefix="/inference")


class ProbeResult(BaseModel):
    request_id: UUID
    access: Literal["cached", "accessible", "unavailable"]
    gbps: FiniteFloat = Field(gt=0)


@dataclass
class Assignment:
    owner: int
    stream: asyncio.Queue
    directory: Path
    files: list[Path]
    state: dict

    def update(self, **changes):
        self.state.update(changes, updated_at=datetime.now(timezone.utc).isoformat())
        service._write_session_state(self.directory / "session.json", self.state)
        if self.state["status"] in ("failed", "completed", "cancelled"):
            active.pop(self.state["session_id"], None)


active: dict[str, Assignment] = {}
_probes: dict[UUID, tuple[str, asyncio.Queue, asyncio.Future]] = {}


def disconnect(stream):
    for _, assigned, future in _probes.values():
        if assigned is stream and not future.done():
            future.set_exception(HTTPException(409, "Worker disconnected during the check."))
    for run in list(active.values()):
        if run.stream is stream:
            run.update(status="failed", message="The inference worker disconnected.")


def current(user, environment):
    for run in active.values():
        if run.owner == user.id and run.state["environment"] == environment:
            return run.state
    return None


def holds_worker(worker, finished_id):
    run = active.get(worker.current_job_id)
    if not run or run.state["worker_id"] != worker.worker_id:
        return False
    if finished_id != worker.current_job_id:
        return True
    run.update(status="failed", message="The worker finished without returning a final inference status.")
    return False


def cancel(user, environment, session_id):
    run = active.get(session_id)
    if not run:
        return None
    if run.owner != user.id or run.state["environment"] != environment:
        raise HTTPException(404, "Inference session not found.")
    if run.state["status"] != "cancelling":
        run.update(status="cancelling")
        run.stream.put_nowait({"type": "job_cancel", "job_id": session_id})
    return run.state


async def targets(user):
    from .workers import worker_streams

    if not worker_streams or not user.has_permission("admin.workers") or not user.has_permission("job.submit"):
        return {}
    workers = await get_worker_repository().list_workers(user_id=user.id, status=WorkerStatus.IDLE, limit=-1)
    return {
        worker.worker_id: worker
        for worker in workers
        if worker.worker_type != WorkerType.PEER
        and not worker.is_job_bound
        and not worker.current_job_id
        and worker.scheduling_status == WorkerStatus.IDLE
        and (stream := worker_streams.get(worker.worker_id)) is not None
        and stream.checkpoint_inference
        and stream.session_id == worker.session_id
    }


async def _target(user, worker_id):
    from .workers import worker_streams

    worker = (await targets(user)).get(worker_id)
    if not worker:
        raise HTTPException(409, "Choose an available inference worker.")
    return worker, worker_streams[worker_id]


def _model(config):
    value = service._config_value
    repo = value(config, "pretrained_model_name_or_path") or ConfigsService._resolve_pretrained_path(
        value(config, "model_family"), value(config, "model_flavour")
    )
    try:
        validate_repo_id(repo)
    except HFValidationError as exc:
        raise HTTPException(400, "Worker inference requires a Hugging Face base model ID.") from exc
    return repo, value(config, "revision") or "main"


async def check(user, worker_id, environment):
    worker, stream = await _target(user, worker_id)
    stream.inference_check = None
    config, _ = service._load_environment(environment)
    repo, revision = _model(config)
    request_id = uuid4()
    future = asyncio.get_running_loop().create_future()
    _probes[request_id] = worker.worker_id, stream, future
    try:
        stream.put_nowait({"type": "inference_check", "request_id": str(request_id), "repo": repo, "revision": revision})
        result = await asyncio.wait_for(future, IO_TIMEOUT + 12)
        if result.access == "unavailable":
            raise HTTPException(409, f"This worker cannot access {repo} at {revision}. Check its Hub credentials.")
        stream.inference_check = (user.id, environment, repo, revision, monotonic())
        return {"repo": repo, "access": result.access, "gbps": result.gbps}
    except TimeoutError as exc:
        raise HTTPException(504, "Worker access and transfer check timed out.") from exc
    finally:
        del _probes[request_id]


def _plan(root, names):
    files, manifest = [], []
    for name in names:
        path = root / name
        for member in verified_members(path):
            item = path / member
            with item.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            manifest.append({"path": f"{name}/{member}", "size": item.stat().st_size, "sha256": digest})
            files.append(item)
    return files, manifest


def _worker_config(config, repo):
    # Only send model settings. The worker owns its credentials, caches and output paths.
    fields = {
        "model_family",
        "model_flavour",
        "model_type",
        "revision",
        "variant",
        "prediction_type",
        "mixed_precision",
        "base_model_precision",
        "base_model_precision_default",
        "vae_dtype",
        "lora_type",
        "lora_rank",
        "lora_alpha",
        "lora_dropout",
        "lora_init_type",
        "lora_target",
        "use_ema",
        "ema_validation",
        "validation_seed",
        "validation_resolution",
        "validation_guidance",
        "validation_num_inference_steps",
        "validation_noise_scheduler",
        "validation_negative_prompt",
        "validation_num_video_frames",
        "framerate",
        "resolution",
        "resolution_type",
        "seed",
        "controlnet",
        "distillation_method",
        "distillation_config",
        "attention_mechanism",
        "gradient_accumulation_steps",
        "train_batch_size",
        "train_text_encoder",
        "flux_lora_target",
        "flow_schedule_shift",
        "flow_schedule_auto_shift",
        "optimizer",
        "quantize_via",
        "dynamo_mode",
    }
    result = {key: service._config_value(config, key) for key in fields if key in config or f"--{key}" in config}
    result["pretrained_model_name_or_path"] = repo
    return redact_dataset_config(result)


async def start(user, worker_id, options):
    from .workers import worker_streams

    worker, stream = await _target(user, worker_id)
    if options["keep_loaded"] or options["streaming_preview"]:
        raise HTTPException(400, "Worker inference returns finished outputs and unloads the model.")
    root, payload, count = await asyncio.to_thread(service.prepare, **options)
    names = payload["checkpoint_names"]
    if len(set(names)) != len(names) or not all(is_checkpoint_name(name) for name in names):
        raise HTTPException(400, "Select distinct completed checkpoints.")
    config = payload["trainer_config"]
    repo, revision = _model(config)
    environment = payload["environment"]
    checked = stream.inference_check
    if not checked or checked[:4] != (user.id, environment, repo, revision) or monotonic() - checked[-1] > 300:
        raise HTTPException(409, "Check this worker again before starting inference.")
    try:
        files, manifest = await asyncio.to_thread(_plan, root, names)
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "Transfer requires complete checkpoints with a valid manifest and guard.") from exc
    payload["trainer_config"] = _worker_config(config, repo)
    session_id = f"infer-{uuid4().hex}"
    directory = root / "inference" / session_id
    workers = get_worker_repository()
    if not await workers.reserve_group([worker_id], session_id, expected_session_id=worker.session_id):
        raise HTTPException(409, "Worker is no longer idle.")
    try:
        if (
            worker_streams.get(worker_id) is not stream
            or current(user, environment)
            or service.active_environment_session(environment)
        ):
            raise HTTPException(409, "Worker changed or another inference session started. Refresh and try again.")
        directory.mkdir(parents=True, mode=0o700)
        state = {
            "environment": environment,
            "worker_id": worker_id,
            "worker_name": worker.name,
            "session_id": session_id,
            "checkpoint_names": names,
            "generation_count": count,
            "total_prompts": len(payload["prompt_entries"]) * len(names),
            "transfer_total": sum(entry["size"] for entry in manifest),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        run = Assignment(user.id, stream, directory, files, state)
        run.update(status="transferring")
        active[session_id] = run
        stream.put_nowait(
            {
                "type": "checkpoint_inference",
                "job_id": session_id,
                "payload": payload,
                "manifest": manifest,
                "gpu_ids": worker.gpu_ids,
            }
        )
        return state
    except BaseException:
        active.pop(session_id, None)
        await workers.update_worker(
            worker_id, {"status": WorkerStatus.IDLE, "current_job_id": None}, expected_job_id=session_id
        )
        raise


async def _worker(x_worker_token: str = Header(..., alias="X-Worker-Token")):
    from .workers import validate_worker_token

    return await validate_worker_token(x_worker_token)


def _probe(request_id, worker):
    pending = _probes.get(request_id)
    if not pending or pending[0] != worker.worker_id or pending[2].done():
        raise HTTPException(409, "No pending check for this worker.")
    return pending[2]


@router.get("/probe/{request_id}")
async def probe_data(request_id: UUID, worker=Depends(_worker)):
    _probe(request_id, worker)
    return Response(
        os.urandom(ARTIFACT_CHUNK_BYTES), media_type="application/octet-stream", headers={"Cache-Control": "no-store"}
    )


@router.post("/probe")
async def probe_reply(reply: ProbeResult, worker=Depends(_worker)):
    _probe(reply.request_id, worker).set_result(reply)


async def _assigned(session_id: str, worker=Depends(_worker)):
    run = active.get(session_id)
    if (
        not run
        or worker.current_job_id != session_id
        or run.state["worker_id"] != worker.worker_id
        or worker.session_id != run.stream.session_id
    ):
        raise HTTPException(409, "No active assignment for this worker.")
    return run


@router.get("/{session_id}/file/{index}")
async def checkpoint_file(index: int, run=Depends(_assigned)):
    if not 0 <= index < len(run.files) or run.state["status"] != "transferring":
        raise HTTPException(409, "Checkpoint transfer is no longer active.")
    path = run.files[index]
    if path.resolve() != path or not path.is_file():
        raise HTTPException(409, "Checkpoint file changed during transfer.")
    return FileResponse(path, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


class Progress(BaseModel):
    status: Literal["transferring", "loading", "running", "returning", "completed", "failed", "cancelled"]
    completed_prompts: int | None = Field(default=None, ge=0)
    transferred: int | None = Field(default=None, ge=0)
    cache_hit: bool | None = None
    message: str | None = Field(default=None, max_length=512)


@router.post("/{session_id}/status")
async def report(progress: Progress, run=Depends(_assigned)):
    if run.state["status"] == "cancelling":
        if progress.status in ("completed", "failed", "cancelled"):
            run.update(status="cancelled")
        return
    run.update(**progress.model_dump(exclude_none=True))


def _save_output(run, file, metadata):
    if run.state["status"] != "returning":
        raise HTTPException(409, "Session is not accepting media.")
    checkpoint, name = metadata["checkpoint"], metadata["filename"]
    if (
        checkpoint not in run.state["checkpoint_names"]
        or not isinstance(name, str)
        or Path(name).name != name
        or name.startswith(".")
        or Path(name).suffix not in service.MEDIA_SUFFIXES
    ):
        raise HTTPException(400, "Invalid inference output.")
    folder = run.directory / checkpoint
    if folder.resolve() != folder:
        raise HTTPException(400, "Invalid inference output directory.")
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / name
    digest = hashlib.sha256()
    with TemporaryDirectory(dir=folder) as staging:
        temporary = Path(staging) / "output"
        with temporary.open("xb") as handle:
            while chunk := file.read(ARTIFACT_CHUNK_BYTES):
                digest.update(chunk)
                handle.write(chunk)
        if metadata["sha256"] != digest.hexdigest():
            raise HTTPException(400, "Invalid inference output checksum.")
        if run.state["status"] != "returning":
            raise HTTPException(409, "Session is no longer accepting media.")
        temporary.replace(path)
    metadata["session_id"] = run.state["session_id"]
    service._write_session_state(path.with_suffix(path.suffix + ".json"), metadata)


@router.post("/{session_id}/output")
async def output(metadata: str = Form(...), media: UploadFile = File(...), run=Depends(_assigned)):
    try:
        await asyncio.to_thread(_save_output, run, media.file, json.loads(metadata))
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "Invalid inference output metadata.") from exc
