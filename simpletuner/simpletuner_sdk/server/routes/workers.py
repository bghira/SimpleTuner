"""Worker API routes for GPU worker management.

Two sets of endpoints:
1. Worker-facing (token auth via X-Worker-Token header)
2. Admin-facing (session auth, existing patterns)
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import shlex
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Dict, Literal, Optional
from uuid import UUID, uuid4
from weakref import WeakValueDictionary

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    field_validator,
    model_validator,
)

from simpletuner.helpers.training.run_observation import RankObservation
from simpletuner.helpers.webhooks.events import TrainerEvent
from simpletuner.worker_artifacts import ARTIFACT_CHUNK_BYTES, wants_worker_outputs
from simpletuner.worker_protocol import (
    MAX_WORKER_LIFETIME_SECONDS,
    WORKER_JOB_ACTIVE_STATUSES,
    WORKER_JOB_PROVIDERS,
    WORKER_LOG_TAIL_SIZE,
    normalize_worker_address,
    redact_dataset_config,
)
from simpletuner.worker_update import BRANCH_PATTERN, REVISION_PATTERN

from ..models.worker import Worker, WorkerLaunchInput, WorkerStatus, WorkerType
from ..services.agents.event_waits import publish_trainer_event
from ..services.callback_events import EventType, StageStatus
from ..services.callback_service import get_default_callback_service
from ..services.checkpoints_service import GALLERY_CHUNK_SIZE, GALLERY_PAGE_SIZE
from ..services.cloud.auth import User, get_optional_user, require_permission
from ..services.runtime_config_service import RuntimeReport, worker_report
from ..services.worker_artifact_store import (
    ArchiveConflict,
    append_archive_chunk,
    archive_path,
    discard_archive,
    seal_archive,
)
from ..services.worker_code import CodeStatus, WorkerCode, compare_worker_codes
from ..services.worker_credentials import generate_worker_token, hash_token
from ..services.worker_dataset_preflight import (
    DatasetPreflightReply,
    accept_dataset_preflight_reply,
    disconnect_dataset_preflight,
)
from ..services.worker_latency import LatencyRequest, LatencyResult, accept_latency_result, measure_worker_latency
from ..services.worker_run_metrics import WORKER_RUN_METRICS, DatasetRuntimeSample
from ..services.worker_throughput import ThroughputReply, ThroughputRequest, accept_reply, measure_throughput
from . import worker_inference
from .output_storage import CacheReply, accept_cache_reply

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/workers", tags=["workers"])
admin_router = APIRouter(prefix="/api/admin/workers", tags=["admin-workers"])
router.include_router(worker_inference.router)


class WorkerStream(asyncio.Queue):

    def __init__(
        self,
        worker_uptime_seconds: float | None,
        throughput_test: bool = False,
        dataset_preflight: bool = False,
        session_id: str | None = None,
        checkpoint_gallery: bool = False,
        model_cache: bool = False,
        checkpoint_inference: bool = False,
        model_inventory: bool = False,
        transport: str = "direct",
        command_dispatcher: Any | None = None,
    ):
        super().__init__()
        self.session_id = session_id
        self.checkpoint_gallery = checkpoint_gallery
        self.model_cache = model_cache
        self.checkpoint_inference = checkpoint_inference
        self.model_inventory = model_inventory
        self.inference_check = None
        self.update_request_id: str | None = None
        self.throughput_test = throughput_test
        self.dataset_preflight = dataset_preflight
        self.opened_at = time.monotonic()
        self.worker_uptime_at_connect = worker_uptime_seconds
        self.transport = transport
        self._command_dispatcher = command_dispatcher

    def put_nowait(self, item: Any) -> None:
        if self._command_dispatcher is not None:
            if not self._command_dispatcher(item):
                raise RuntimeError("Cloudflare relay dispatcher is unavailable")
            return
        super().put_nowait(item)

    async def put(self, item: Any) -> None:
        if self._command_dispatcher is not None:
            if not self._command_dispatcher(item):
                raise RuntimeError("Cloudflare relay dispatcher is unavailable")
            return
        await super().put(item)


worker_streams: Dict[str, WorkerStream] = {}

runtime_config_workers: set[str] = set()
manual_control_workers: set[str] = set()
dataset_config_workers: set[str] = set()
checkpoint_browsing_workers: set[str] = set()
latency_test_workers: set[str] = set()


# Request/Response Models


class WorkerRegistrationRequest(BaseModel):
    """Worker registration request."""

    name: str
    gpu_info: Dict[str, Any] = Field(default_factory=dict)
    persistent: bool = False
    provider: Optional[str] = None
    labels: Dict[str, str] = Field(default_factory=dict)
    current_job_id: Optional[str] = None
    revision: Annotated[str, StringConstraints(pattern=REVISION_PATTERN)] | None = None
    package_version: str | None = Field(default=None, max_length=128)
    code_revision: Annotated[str, StringConstraints(pattern=REVISION_PATTERN)] | None = None
    session_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")] | None = None
    update_enabled: bool = False
    max_lifetime_seconds: int | None = Field(default=None, ge=1, le=MAX_WORKER_LIFETIME_SECONDS)
    worker_uptime_seconds: FiniteFloat | None = Field(default=None, ge=0)


class WorkerRegistrationResponse(BaseModel):
    """Worker registration response."""

    worker_id: str
    sse_url: str
    resume_job: Optional[Dict[str, Any]] = None
    abandon_job: Optional[str] = None


class HeartbeatRequest(BaseModel):
    """Worker heartbeat request."""

    worker_id: str
    status: str
    current_job_id: Optional[str] = None
    finished_inference_id: str | None = None
    session_id: str | None = None
    job_progress: Optional[Dict[str, Any]] = None
    log_tail: str | None = Field(default=None, max_length=WORKER_LOG_TAIL_SIZE)
    gpu_utilization: Optional[float] = None
    vram_used_gb: Optional[float] = None
    system_metrics: dict[Annotated[str, Field(max_length=80)], Annotated[FiniteFloat, Field(ge=-1e12, le=1e12)]] | None = (
        Field(default=None, max_length=512)
    )


class WorkerStageUpdate(BaseModel):
    key: str = Field(pattern=r"^[a-z0-9_]+$", max_length=128)
    label: str | None = Field(default=None, max_length=512)
    status: StageStatus
    progress: Optional[Dict[str, Any]] = None
    timestamp: datetime

    @field_validator("key")
    @classmethod
    def check_stage_key(cls, key: str) -> str:
        if key in {"training_complete", "training_abort"}:
            raise ValueError("Report job completion through the worker status field.")
        return key


class WorkerValidationUpdate(WorkerStageUpdate):
    key: Literal["validation"] = "validation"


class JobStatusUpdate(BaseModel):
    """Job status update from worker."""

    attempt: int | None = None

    status: str | None = None
    progress: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    log_tail: str | None = Field(default=None, max_length=WORKER_LOG_TAIL_SIZE)
    validation: WorkerValidationUpdate | None = None
    stage: WorkerStageUpdate | None = None
    dataloader: list[dict[str, Any]] | None = None
    dataset_runtime: list[DatasetRuntimeSample] | None = Field(default=None, max_length=8)

    launch_input: WorkerLaunchInput | None = None
    rank_observation: RankObservation | None = None

    @field_validator("status")
    @classmethod
    def normalize_status(cls, status: str | None) -> str | None:
        return "running" if status == "training" else status


class WorkerDatasets(BaseModel):
    request_id: UUID
    dataloader: list[dict[str, Any]] | None


class WorkerCheckpointAsset(BaseModel):
    name: str
    mime: str
    data: str = Field(
        max_length=12 * 1024 * 1024,
        pattern=r"^data:(image|video)/[a-z0-9.+-]+;base64,[A-Za-z0-9+/]+={0,2}$",
    )
    size: int = Field(ge=0)


class WorkerCheckpointName(BaseModel, extra="forbid"):
    name: str
    step: int = Field(ge=0)


class WorkerCheckpoint(WorkerCheckpointName, extra="ignore"):
    path: str
    modified_at: FiniteFloat
    size_bytes: int = Field(ge=0)
    files: list[str] = Field(max_length=25)
    file_count: int = Field(ge=0)
    assets: list[WorkerCheckpointAsset] | None = Field(None, max_length=4)
    readme: dict[str, str | None] | None = None
    validation: dict[str, bool | str | None] | None = None


class WorkerCheckpoints(BaseModel):
    request_id: UUID
    checkpoints: list[WorkerCheckpoint | WorkerCheckpointName] | None


class ModelInventory(BaseModel):
    model_bytes: int = Field(gt=0)
    trainable_parameters: int = Field(gt=0)


class WorkerModelInventory(BaseModel):
    request_id: UUID
    model_inventory: ModelInventory | None


CheckpointMime = Literal[
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "image/jxl",
    "video/mp4",
    "video/x-msvideo",
    "video/quicktime",
    "video/webm",
]


class WorkerGalleryAsset(BaseModel):
    name: str = Field(min_length=1, max_length=255, pattern=r"^[^/\\]+$")
    mime: CheckpointMime
    size: int = Field(ge=0)
    data: str | None = Field(
        None, max_length=2 * GALLERY_CHUNK_SIZE, pattern=r"^data:image/jpeg;base64,[A-Za-z0-9+/]+={0,2}$"
    )


class WorkerGalleryPage(BaseModel):
    assets: list[WorkerGalleryAsset] = Field(max_length=GALLERY_PAGE_SIZE)
    next_offset: int | None = Field(ge=0)


class WorkerGalleryChunk(BaseModel):
    mime: CheckpointMime
    size: int = Field(ge=0)
    data: str = Field(max_length=4 * ((GALLERY_CHUNK_SIZE + 2) // 3), pattern=r"^[A-Za-z0-9+/]*={0,2}$")


class WorkerCheckpointGallery(BaseModel):
    request_id: UUID
    page: WorkerGalleryPage | None = None
    chunk: WorkerGalleryChunk | None = None

    @model_validator(mode="after")
    def validate_operation(self):
        if self.model_fields_set.intersection({"page", "chunk"}) not in ({"page"}, {"chunk"}):
            raise ValueError("Provide exactly one gallery result")
        return self


class WorkerValidationVideo(BaseModel):
    src: Annotated[str, StringConstraints(pattern=r"^data:video/(mp4|webm);base64,[A-Za-z0-9+/]+={0,2}$")]
    mime_type: Literal["video/mp4", "video/webm"]


class WorkerValidationAudio(BaseModel):
    src: Annotated[str, StringConstraints(pattern=r"^data:audio/(wav|mpeg|ogg|flac);base64,[A-Za-z0-9+/]+={0,2}$")]
    mime_type: Literal["audio/wav", "audio/mpeg", "audio/ogg", "audio/flac"]


class WorkerValidationOutput(BaseModel):
    message: str | None = None
    timestamp: datetime
    step: int | None = Field(default=None, ge=0, strict=True)
    delivery_id: UUID | None = None
    images: list[Annotated[str, StringConstraints(pattern=r"^iVBORw0KGgo[A-Za-z0-9+/]*={0,2}$")]] = Field(
        default_factory=list
    )
    videos: list[WorkerValidationVideo] = Field(default_factory=list)
    audios: list[WorkerValidationAudio] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_output(self) -> WorkerValidationOutput:
        if not (self.images or self.videos or self.audios):
            raise ValueError("Expected at least one validation output")
        return self


class CreateWorkerRequest(BaseModel):
    """Create worker request."""

    name: str
    output_destination: str = ""
    worker_type: Literal["persistent", "ephemeral", "peer"] = "persistent"
    job_id: str | None = None
    labels: Dict[str, str] = Field(default_factory=dict)
    transport: Literal["inherit", "direct", "cloudflare"] = "inherit"


class CreateWorkerResponse(BaseModel):
    """Create worker response."""

    worker_id: str
    token: str
    connection_command: str


class ConfigureWorkerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    distributed_address_override: Annotated[str, StringConstraints(strip_whitespace=True, max_length=253)] | None = None
    gpu_ids: Annotated[list[Annotated[int, Field(strict=True, ge=0)]], Field(min_length=1)] | None = None
    gpu_circuit_breaker_enabled: Annotated[bool, Field(strict=True)] = True
    gpu_slowdown_polls: Annotated[int, Field(strict=True, ge=1, le=2**53 - 1)] = 1
    delete_stopped: Annotated[bool, Field(strict=True)] = False
    transport: Literal["inherit", "direct", "cloudflare"] = "inherit"

    @field_validator("gpu_ids")
    @classmethod
    def unique_ids(cls, value: list[int] | None) -> list[int] | None:
        if value and len(set(value)) != len(value):
            raise ValueError("Select each GPU only once.")
        return value

    @field_validator("distributed_address_override")
    @classmethod
    def validate_address(cls, value: str | None) -> str | None:
        return normalize_worker_address(value)


class WorkerListItem(BaseModel):
    """Worker list item."""

    worker_id: str
    name: str
    worker_type: str
    status: str
    gpu_info: Dict[str, Any]
    provider: Optional[str]
    labels: Dict[str, str]
    current_job_id: Optional[str]
    last_heartbeat: Optional[str]
    connected_at: Optional[str]
    created_at: str
    connected: bool
    gpu_ids: list[int] | None = None
    uptime_seconds: Optional[float] = None
    connection_uptime_seconds: float | None = None
    worker_uptime_seconds: float | None = None
    distributed_address_override: str | None = None
    gpu_circuit_breaker_enabled: bool = True
    gpu_slowdown_polls: int = 1
    can_manage_vast_image: bool = False
    delete_stopped: bool | None = None
    code_status: CodeStatus = "unknown"
    worker_code: str | None = None
    orchestrator_code: str | None = None
    transport: str = "inherit"
    effective_transport: str = "direct"
    active_transport: str | None = None


class WorkerListResponse(BaseModel):
    """Worker list response."""

    workers: list[WorkerListItem]
    total: int


class TokenRotationResponse(BaseModel):
    """Token rotation response."""

    worker_id: str
    token: str
    connection_command: str


# Helper Functions


async def _resolve_default_worker_transport() -> str:
    from ..services.cloud.async_job_store import AsyncJobStore
    from ..services.cloudflare_config import get_cloudflare_config

    return (await get_cloudflare_config(await AsyncJobStore.get_instance()))["default_worker_transport"]


async def _relay_connection():
    from ..services.cloud.container import get_job_store
    from ..services.cloudflare_relay import get_relay_connection_config

    relay = await get_relay_connection_config(get_job_store())
    if not relay:
        raise HTTPException(409, "Configure a Cloudflare relay before connecting workers through it.")
    return relay


def _panel_url(request: Request) -> str:
    remote = getattr(request.app.state, "remote_access", None)
    return (remote.advertised_url if remote else None) or str(request.base_url).rstrip("/")


async def _enrollment_command(request: Request, token: str, worker: Worker) -> str:
    cmd = ["simpletuner", "worker"]
    if worker.effective_transport(await _resolve_default_worker_transport()) == "cloudflare":
        relay = await _relay_connection()
        cmd.extend(
            [
                "--transport",
                "cloudflare",
                "--relay-url",
                relay["url"],
                f"--relay-token={relay['worker_secret']}",
                "--worker-id",
                worker.worker_id,
                f"--name={worker.name}",
            ]
        )
        if worker.persistent:
            cmd.append("--persistent")
    else:
        cmd.extend(["--orchestrator-url", _panel_url(request)])
    return shlex.join([*cmd, f"--worker-token={token}"])


async def _switch_transport(worker: Worker, stream: WorkerStream, *, panel_url: str | None = None) -> bool:
    if stream.transport == worker.transport:
        return False
    target = worker.effective_transport(await _resolve_default_worker_transport())
    if stream.transport == target:
        return False
    command = {"type": "switch_transport", "transport": target}
    if target == "cloudflare":
        relay = await _relay_connection()
        command.update(relay_url=relay["url"], relay_token=relay["worker_secret"])
    else:
        from ..services.cloud.async_job_store import AsyncJobStore

        if not panel_url:
            store = await AsyncJobStore.get_instance()
            panel_url = (await store.get_provider_config("cloudflare")).get("direct_worker_url")
        if panel_url:
            command["orchestrator_url"] = panel_url
    return await push_to_worker(worker.worker_id, command)


async def validate_worker_token(token: str) -> Any:
    """Validate X-Worker-Token header and return worker.

    Args:
        token: The worker token from the header

    Returns:
        Worker object if valid

    Raises:
        HTTPException: 401 if token is invalid
    """
    from ..services.worker_repository import get_worker_repository

    worker_repo = get_worker_repository()
    token_hash = hash_token(token)
    worker = await worker_repo.get_worker_by_token_hash(token_hash)

    if not worker:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid worker token",
        )

    return worker


async def push_to_worker(worker_id: str, event: Dict[str, Any]) -> bool:
    """Push event to worker's SSE stream.

    Args:
        worker_id: The worker ID
        event: The event data to send

    Returns:
        True if event was pushed, False if worker not connected
    """
    stream = worker_streams.get(worker_id)
    expected_session = event.get("worker_session_id")
    if stream is not None and (expected_session is None or expected_session == stream.session_id):
        try:
            await stream.put(event)
            return True
        except Exception as exc:
            logger.warning("Failed to push event to worker %s: %s", worker_id, exc)
            return False
    return False


def push_group_commands(commands: dict[str, dict]) -> bool:
    """Check and enqueue the complete group without yielding between workers."""
    if any(worker_id not in worker_streams or worker_streams[worker_id].full() for worker_id in commands):
        return False
    for worker_id, command in commands.items():
        worker_streams[worker_id].put_nowait(command)
    return True


def is_worker_connected(worker_id: str) -> bool:
    """Check if worker is connected to SSE stream.

    Args:
        worker_id: The worker ID

    Returns:
        True if worker has an active SSE connection
    """
    return worker_id in worker_streams


def get_client_ip(request: Request) -> str:
    """Extract client IP from request.

    Args:
        request: The FastAPI request

    Returns:
        The client IP address
    """
    if request.client:
        return request.client.host
    return "unknown"


# Worker-facing endpoints


async def _reported_worker_job(job_repo, job_id, worker):
    job = await job_repo.get(job_id)
    if (
        job
        and job.status == "pending"
        and job.provider == "worker"
        and not worker.is_job_bound
        and worker.current_job_id in (None, job_id)
        and (job.metadata or {}).get("worker_id") == worker.worker_id
        and job.metadata.get("retry_count", 0) > 0
    ):
        # The reporting worker kept training through a disconnect. A redispatch
        # or cancellation may have won since we read the pending record.
        await job_repo.update(
            job_id,
            {
                "status": "running",
                "completed_at": None,
                "error_message": None,
                "metadata": {"needs_reconciliation": None, "retry_count": job.metadata["retry_count"] - 1},
            },
            expected_status="pending",
            worker_id=worker.worker_id,
        )
        job = await job_repo.get(job_id)
    return job


async def _check_peer_binding(worker, reported_job_id: str | None) -> None:
    """Keep a peer attached only to the job selected by its administrator."""
    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.worker_repository import get_worker_repository

    if reported_job_id is not None and reported_job_id != worker.current_job_id:
        raise HTTPException(status_code=409, detail="Peer is bound to another job")
    job = await get_job_repository().get(worker.current_job_id) if worker.current_job_id else None
    if job is None or job.is_terminal:
        await get_worker_repository().update_worker(
            worker.worker_id,
            {"status": WorkerStatus.OFFLINE, "current_job_id": None},
            expected_job_id=worker.current_job_id,
        )
        await push_to_worker(worker.worker_id, {"type": "shutdown", "reason": "Peer job ended"})
        raise HTTPException(status_code=410, detail="Peer job ended")


@router.post("/enroll")
async def exchange_enrollment(
    response: Response,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
    claim: str = Header(..., alias="X-Worker-Claim"),
):
    from ..services.worker_repository import get_worker_repository

    if not re.fullmatch(r"st_enroll_[A-Za-z0-9_-]{43}", x_worker_token) or not re.fullmatch(r"[0-9a-f]{64}", claim):
        raise HTTPException(401, "Invalid worker enrollment")
    token = await asyncio.to_thread(get_worker_repository().exchange_enrollment, x_worker_token, claim)
    if token is None:
        raise HTTPException(401, "Worker enrollment expired or already claimed")
    response.headers["Cache-Control"] = "no-store"
    return {"worker_token": token}


@router.post("/register", response_model=WorkerRegistrationResponse)
async def register_worker(
    request: WorkerRegistrationRequest,
    http_request: Request,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> WorkerRegistrationResponse:
    """Worker self-registers on startup or reconnection.

    Args:
        request: The registration request
        http_request: The HTTP request for IP extraction
        x_worker_token: Worker authentication token

    Returns:
        Registration response with SSE URL and job instructions

    Raises:
        HTTPException: 401 if token is invalid
    """
    from ..services.worker_repository import get_worker_repository

    worker = await validate_worker_token(x_worker_token)
    remote_access = getattr(http_request.app.state, "remote_access", None)
    if remote_access:
        remote_access.observe_worker(worker.worker_id, http_request.url.hostname)
    worker_repo = get_worker_repository()
    client_ip = get_client_ip(http_request)

    logger.info(
        "Worker %s registering from IP %s (name=%s, persistent=%s)",
        worker.worker_id,
        client_ip,
        request.name,
        request.persistent,
    )

    now = datetime.now(timezone.utc)
    gpu_info = dict(request.gpu_info)
    gpu_info.pop("lifetime_deadline", None)
    if request.max_lifetime_seconds is not None:
        if (
            not request.persistent
            or not request.session_id
            or request.worker_uptime_seconds is None
            or worker.is_job_bound
            or worker.worker_type == WorkerType.PEER
            or gpu_info.get("worker_rollover_protocol") != 1
        ):
            raise HTTPException(422, "A lifetime limit requires a persistent worker with checkpoint support.")
        deadline = now + timedelta(seconds=max(0, request.max_lifetime_seconds - request.worker_uptime_seconds))
        if worker.session_id == request.session_id and worker.lifetime_deadline:
            deadline = min(deadline, worker.lifetime_deadline)
        gpu_info["lifetime_deadline"] = deadline.isoformat()

    if worker.worker_type == WorkerType.PEER:
        await _check_peer_binding(worker, request.current_job_id)
        await worker_repo.update_worker(
            worker.worker_id,
            {
                "gpu_info": gpu_info,
                "revision": request.revision,
                "package_version": request.package_version,
                "code_revision": request.code_revision,
                "status": WorkerStatus.BUSY,
                "connected_at": now,
                "last_heartbeat": now,
            },
            expected_job_id=worker.current_job_id,
        )
        return WorkerRegistrationResponse(
            worker_id=worker.worker_id, sse_url=f"/api/workers/stream?worker_id={worker.worker_id}"
        )

    if worker.is_job_bound and request.current_job_id is not None and request.current_job_id != worker.bound_job_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(f"Worker {worker.worker_id} is bound to job " f"{worker.bound_job_id}, not {request.current_job_id}"),
        )

    worker_type = (
        WorkerType.EPHEMERAL
        if worker.is_job_bound
        else WorkerType.PERSISTENT if request.persistent else WorkerType.EPHEMERAL
    )

    # Update worker with registration info
    updates = {
        "name": worker.name if worker.provider == "vast" and request.name == worker.worker_id else request.name,
        "gpu_info": gpu_info,
        "revision": request.revision,
        "package_version": request.package_version,
        "code_revision": request.code_revision,
        "session_id": request.session_id,
        "update_enabled": bool(
            request.update_enabled and request.revision and request.session_id and worker_type == WorkerType.PERSISTENT
        ),
        "status": WorkerStatus.CONNECTING if worker.is_job_bound else WorkerStatus.IDLE,
        "worker_type": worker_type,
        "labels": (
            {**request.labels, **worker.labels}
            if worker.provider == "vast" or "worker_pool" in worker.labels
            else request.labels
        ),
        "last_heartbeat": now,
        "connected_at": now,
    }

    updates["current_job_id"] = worker.bound_job_id
    if not worker.is_job_bound and request.provider:
        updates["provider"] = request.provider

    # Handle reconnection reconciliation
    resume_job = None
    abandon_job = None
    released_job = None

    if not request.current_job_id and worker.current_job_id and not worker.is_job_bound:
        from ..services.cloud.storage.job_repository import get_job_repository
        from ..services.worker_manager import get_worker_manager

        assigned = await get_job_repository().get(worker.current_job_id)
        if (
            assigned
            and assigned.status in WORKER_JOB_ACTIVE_STATUSES
            and worker.session_id
            and assigned.metadata.get("worker_session_id") == worker.session_id
            and worker.lifetime_elapsed(now)
        ):
            if request.session_id == worker.session_id:
                updates["status"] = WorkerStatus.BUSY
                updates["current_job_id"] = assigned.job_id
            elif request.session_id and request.persistent and gpu_info.get("worker_rollover_protocol") == 1:
                from ..services.worker_checkpoint_service import worker_hardware

                topology_changed = assigned.metadata.get("worker_lifetime_hardware") != worker_hardware(
                    gpu_info, worker.gpu_ids
                )
                await get_job_repository().finish_worker_rollover(
                    assigned.job_id,
                    worker.worker_id,
                    assigned.attempt,
                    worker.session_id,
                    now,
                    incompatibility="Worker GPU topology changed." if topology_changed else None,
                )
            else:
                raise HTTPException(409, "Restart this worker with a lifetime-aware agent.")
        elif assigned and worker.worker_id in (assigned.metadata or {}).get("worker_ids", []):
            manager = get_worker_manager()
            if manager:
                await manager._handle_orphaned_job(worker.current_job_id, worker)
        elif assigned and assigned.status in WORKER_JOB_ACTIVE_STATUSES:
            released_job = assigned

    if request.current_job_id:
        # Worker thinks it's running a job - verify if it should continue
        from ..services.cloud.storage.job_repository import get_job_repository

        job_repo = get_job_repository()
        job = await _reported_worker_job(job_repo, request.current_job_id, worker)

        if worker.is_job_bound and job and job.status in ["pending", "queued"]:
            # The SSE connection triggers the first and only dispatch.
            pass
        elif (
            job
            and job.status in {"running", "starting", "training"}
            and (
                worker.worker_id == (job.metadata or {}).get("worker_id")
                or worker.worker_id in (job.metadata or {}).get("worker_ids", [])
            )
        ):
            updates["status"] = WorkerStatus.BUSY
            updates["current_job_id"] = job.job_id
            # Job is still active - worker should resume
            resume_job = {
                "job_id": job.job_id,
                "config_name": job.config_name,
                "status": job.status,
            }
            logger.info("Worker %s reconnected, resuming job %s", worker.worker_id, request.current_job_id)
        else:
            # Job was cancelled or completed while worker was offline
            abandon_job = request.current_job_id
            logger.info("Worker %s reconnected, abandoning stale job %s", worker.worker_id, request.current_job_id)

    if not await worker_repo.update_worker(
        worker.worker_id, updates, expected_job_id=worker.current_job_id, expected_session_id=worker.session_id
    ):
        raise HTTPException(409, "Worker assignment or process session changed. Reconnect to register.")

    if released_job and (manager := get_worker_manager()):
        await manager.reconcile_released_job(released_job, worker)

    # Build SSE URL
    sse_url = f"/api/workers/stream?worker_id={worker.worker_id}"

    return WorkerRegistrationResponse(
        worker_id=worker.worker_id,
        sse_url=sse_url,
        resume_job=resume_job,
        abandon_job=abandon_job,
    )


@router.get("/stream")
async def worker_stream(
    worker_id: str,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
    latency_test: bool = False,
    manual_controls: bool = False,
    runtime_config: bool = False,
    dataset_config: bool = False,
    checkpoint_browsing: bool = False,
    worker_uptime_seconds: Annotated[FiniteFloat | None, Query(ge=0)] = None,
    throughput_test: bool = False,
    dataset_preflight: bool = False,
    session_id: str | None = None,
    checkpoint_gallery: bool = False,
    model_cache: bool = False,
    checkpoint_inference: bool = False,
    model_inventory: bool = False,
) -> StreamingResponse:
    """SSE stream for commands to worker.

    Args:
        worker_id: The worker ID
        x_worker_token: Worker authentication token

    Returns:
        SSE streaming response

    Raises:
        HTTPException: 401 if token is invalid, 400 if worker_id mismatch
    """
    worker = await validate_worker_token(x_worker_token)

    if worker.worker_id != worker_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Worker ID mismatch",
        )

    if session_id != worker.session_id:
        raise HTTPException(409, "Worker stream does not match the registered process session.")

    logger.info("Worker %s connected to SSE stream", worker_id)

    # Create queue for this worker
    queue = WorkerStream(
        worker_uptime_seconds,
        throughput_test,
        dataset_preflight and worker.worker_type != WorkerType.PEER,
        session_id,
        checkpoint_gallery=checkpoint_gallery and worker.worker_type != WorkerType.PEER,
        model_cache=model_cache and worker.worker_type != WorkerType.PEER,
        checkpoint_inference=checkpoint_inference and worker.worker_type != WorkerType.PEER,
        model_inventory=model_inventory and worker.worker_type != WorkerType.PEER,
    )
    previous = worker_streams.get(worker_id)
    if previous is not None:
        disconnect_dataset_preflight(worker_id, previous)
        worker_inference.disconnect(previous)
        previous.put_nowait(None)
    worker_streams[worker_id] = queue
    if latency_test:
        latency_test_workers.add(worker_id)
    else:
        latency_test_workers.discard(worker_id)

    if runtime_config and worker.worker_type != WorkerType.PEER:
        runtime_config_workers.add(worker_id)
    else:
        runtime_config_workers.discard(worker_id)

    if manual_controls and worker.worker_type != WorkerType.PEER:
        manual_control_workers.add(worker_id)
    else:
        manual_control_workers.discard(worker_id)

    if dataset_config and worker.worker_type != WorkerType.PEER:
        dataset_config_workers.add(worker_id)
    else:
        dataset_config_workers.discard(worker_id)

    if checkpoint_browsing and worker.worker_type != WorkerType.PEER:
        checkpoint_browsing_workers.add(worker_id)
    else:
        checkpoint_browsing_workers.discard(worker_id)

    from ..services.worker_manager import get_worker_manager

    if session_id is not None:
        from ..services.worker_repository import get_worker_repository

        # The update can be committed while the worker is reconnecting, or the
        # orchestrator can restart after committing it but before publishing SSE.
        current = await get_worker_repository().get_worker(worker_id)
        if current is not None and worker_streams.get(worker_id) is queue:
            _enqueue_pending_update(current, queue)

    switching = worker.status == WorkerStatus.IDLE and not worker.is_job_bound and await _switch_transport(worker, queue)
    worker_manager = get_worker_manager()
    if worker_manager and not switching:
        if worker.is_job_bound:
            await worker_manager.dispatch_bound_job(worker_id)
        else:
            if worker.lifetime_elapsed(datetime.now(timezone.utc)):
                from ..services.cloud.storage.job_repository import get_job_repository
                from ..services.worker_checkpoint_service import advance_worker_lifetime

                await advance_worker_lifetime(worker, get_job_repository(), datetime.now(timezone.utc))
            if worker.status == WorkerStatus.IDLE:
                await worker_manager.dispatch_pending_jobs()

    async def event_generator():
        """Generate SSE events for the worker."""
        try:
            while True:
                # Wait for events with timeout to allow cleanup check
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=30.0)

                    if event is None or worker_streams.get(worker_id) is not queue:
                        return

                    # Format as SSE - send full event payload as JSON
                    event_type = event.get("type", "message")
                    data = json.dumps(event)

                    yield f"event: {event_type}\ndata: {data}\n\n"

                except asyncio.TimeoutError:
                    # Send keepalive ping
                    yield "event: ping\ndata: {}\n\n"

        except asyncio.CancelledError:
            logger.info("SSE stream cancelled for worker %s", worker_id)
        except Exception as exc:
            logger.error("SSE stream error for worker %s: %s", worker_id, exc)
        finally:
            # Clean up queue
            if worker_streams.get(worker_id) is queue:
                latency_test_workers.discard(worker_id)
                del worker_streams[worker_id]
                manual_control_workers.discard(worker_id)
                runtime_config_workers.discard(worker_id)
                dataset_config_workers.discard(worker_id)
                checkpoint_browsing_workers.discard(worker_id)
            disconnect_dataset_preflight(worker_id, queue)
            worker_inference.disconnect(queue)
            logger.info("Worker %s disconnected from SSE stream", worker_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _assigned_job(job_repo, job_id: str, worker, *, reports_progress: bool):
    worker_id = worker.worker_id
    job = await _reported_worker_job(job_repo, job_id, worker) if reports_progress else await job_repo.get(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job not found: {job_id}",
        )

    # Verify worker is assigned to this job
    metadata = job.metadata or {}
    if metadata.get("worker_id") != worker_id and worker_id not in metadata.get("worker_ids", []):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Worker not assigned to this job",
        )

    return job


async def _record_worker_stats(
    job,
    worker,
    status: str,
    progress: dict | None,
    stage: WorkerStageUpdate | None = None,
    *,
    dataset_runtime=None,
):
    from ..services.cloud.storage.job_repository import get_job_repository

    if progress and status in WORKER_JOB_ACTIVE_STATUSES:
        await WORKER_RUN_METRICS.capture(get_job_repository(), job, worker.name, progress, dataset_runtime=dataset_runtime)
    if status in {"completed", "failed", "cancelled"}:
        await WORKER_RUN_METRICS.finish(get_job_repository(), job)
    event = {
        "type": "training.status",
        "job_id": job.job_id,
        "data": {"status": status, "worker": worker.name},
        "progress": progress,
    }
    if stage is not None:
        event.update(
            type="lifecycle.stage",
            timestamp=stage.timestamp.isoformat(),
            stage=stage.model_dump(exclude={"timestamp"}),
        )
    get_default_callback_service().handle_incoming(
        event,
        assigned_worker={
            "assigned_worker": True,
            "worker": (job.metadata or {}).get("worker_names", [worker.name])[0],
            "worker_names": (job.metadata or {}).get("worker_names"),
            "gpu": (worker.gpu_info or {}).get("name") or job.hardware_type,
            "config_name": job.config_name,
            "user_id": job.user_id,
        },
    )


@router.post("/job/{job_id}/runtime-config")
async def worker_runtime_report(
    job_id: str, report: RuntimeReport, x_worker_token: str = Header(..., alias="X-Worker-Token")
):
    return await worker_report(job_id, await validate_worker_token(x_worker_token), report)


@router.post("/heartbeat")
async def worker_heartbeat(
    request: HeartbeatRequest,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> Dict[str, Any]:
    """Periodic keepalive from worker.

    Args:
        request: The heartbeat request
        x_worker_token: Worker authentication token

    Returns:
        Success response

    Raises:
        HTTPException: 401 if token is invalid, 400 if worker_id mismatch
    """
    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.worker_repository import get_worker_repository

    worker = await validate_worker_token(x_worker_token)

    if worker.worker_id != request.worker_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Worker ID mismatch",
        )

    if worker.lifetime_deadline is not None and request.session_id != worker.session_id:
        raise HTTPException(409, "Worker heartbeat belongs to a different process session.")
    worker_repo = get_worker_repository()

    now = datetime.now(timezone.utc)
    updates = {"last_heartbeat": now}
    if request.system_metrics:
        updates["system_sample"] = {"sampled_at": now.isoformat(), "metrics": request.system_metrics}

    if worker.worker_type == WorkerType.PEER:
        await _check_peer_binding(worker, request.current_job_id)
        if request.job_progress is not None or request.log_tail is not None:
            raise HTTPException(status_code=403, detail="Only the assigned worker can report job progress or logs")
        updates["status"] = WorkerStatus.BUSY
        await worker_repo.update_worker(worker.worker_id, updates, expected_job_id=worker.current_job_id)
        return {"success": True}

    # Update worker with heartbeat info
    if worker.is_job_bound and request.current_job_id is not None and request.current_job_id != worker.bound_job_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(f"Worker {worker.worker_id} is bound to job " f"{worker.bound_job_id}, not {request.current_job_id}"),
        )

    if request.job_progress or request.log_tail is not None:
        if not request.current_job_id:
            raise HTTPException(status_code=422, detail="Job progress and logs require a job ID")
        job = await _assigned_job(
            get_job_repository(), request.current_job_id, worker, reports_progress=request.status == WorkerStatus.BUSY
        )
        if request.job_progress and not job.is_terminal and (job.metadata or {}).get("worker_id") == worker.worker_id:
            await _record_worker_stats(job, worker, "running", request.job_progress)

    if (
        request.status == WorkerStatus.BUSY
        and request.current_job_id
        and (not worker.is_job_bound or request.log_tail is not None)
    ):
        await get_job_repository().record_worker_heartbeat(request.current_job_id, worker.worker_id, request.log_tail)

    updates["status"] = request.status
    if worker.is_job_bound:
        updates["status"] = WorkerStatus.BUSY if request.status == WorkerStatus.BUSY.value else WorkerStatus.CONNECTING
        updates["current_job_id"] = worker.bound_job_id
    if worker.connected_at is None:
        updates["connected_at"] = now

    if request.current_job_id and not worker.is_job_bound:
        updates["current_job_id"] = request.current_job_id

    ready = request.status == WorkerStatus.IDLE and not worker.is_job_bound and not request.current_job_id
    if ready and worker.current_job_id:
        # An idle heartbeat can cross a newly dispatched command on the wire.
        assigned = await get_job_repository().get(worker.current_job_id)
        ready = not worker_inference.holds_worker(worker, request.finished_inference_id) and (
            assigned is None or assigned.is_terminal
        )
        if ready:
            updates["current_job_id"] = None
        else:
            updates.pop("status")
    updated = await worker_repo.update_worker(
        worker.worker_id,
        updates,
        expected_job_id=worker.current_job_id,
        **({"expected_session_id": worker.session_id} if worker.lifetime_deadline is not None else {}),
    )
    if updated and worker.lifetime_deadline is not None and worker.lifetime_elapsed(now):
        from ..services.worker_checkpoint_service import advance_worker_lifetime

        await advance_worker_lifetime(updated, get_job_repository(), now)

    if ready and updated:
        stream = worker_streams.get(worker.worker_id)
        if stream is not None and not worker.is_job_bound and await _switch_transport(updated, stream):
            return {"success": True}
        from ..services.worker_manager import get_worker_manager

        manager = get_worker_manager()
        if manager:
            await manager.dispatch_pending_jobs()

    logger.debug(
        "Heartbeat from worker %s: status=%s, job=%s",
        worker.worker_id,
        request.status,
        request.current_job_id,
    )

    return {"success": True}


@router.get("/queue")
async def worker_has_pending_jobs(worker_id: str, x_worker_token: str = Header(..., alias="X-Worker-Token")):
    """Let an ephemeral worker stay online for jobs waiting for it."""
    from ..services.cloud.container import get_job_store

    worker = await validate_worker_token(x_worker_token)
    if worker.worker_id != worker_id:
        raise HTTPException(status_code=403, detail="Worker ID mismatch")
    if worker.worker_type == WorkerType.PEER or worker.drain_requested:
        return {"has_jobs": False}
    jobs = await get_job_store().list_jobs(status="pending", provider="worker", limit=-1)
    return {
        "has_jobs": any(
            (job.metadata or {}).get("target_worker_id") in (None, worker_id)
            or worker_id in (job.metadata or {}).get("target_worker_ids", [])
            for job in jobs
        )
    }


@router.post("/job/{job_id}/datasets")
async def return_job_datasets(
    job_id: str,
    request: WorkerDatasets,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> Dict[str, Any]:
    """Return the dataloader config for an outstanding retrieval request."""
    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.worker_dataset_service import complete_dataset_request

    worker = await validate_worker_token(x_worker_token)
    jobs = get_job_repository()
    job = await _assigned_job(jobs, job_id, worker, reports_progress=False)
    metadata = job.metadata or {}
    if metadata.get("worker_id") != worker.worker_id:
        raise HTTPException(status_code=403, detail="Only the lead worker can return job datasets")
    if (
        job.provider not in WORKER_JOB_PROVIDERS
        or job.status not in WORKER_JOB_ACTIVE_STATUSES
        or metadata.get("group_check")
    ):
        raise HTTPException(status_code=409, detail="Job is not accepting dataset responses")

    if not await complete_dataset_request(job, worker.worker_id, request.request_id, request.dataloader):
        raise HTTPException(status_code=404, detail="No matching dataset request")
    return {"success": True}


class DurableCheckpointReceipt(BaseModel):
    request_id: UUID
    uri: str | None = Field(default=None, max_length=2048)
    step: int | None = Field(default=None, ge=0)
    error: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_receipt(self):
        from urllib.parse import urlsplit

        if self.error and self.uri is None and self.step is None:
            return self
        if self.error is not None or self.uri is None or self.step is None:
            raise ValueError("Report either a durable checkpoint URI and step or an upload error.")
        uri = urlsplit(self.uri)
        if (
            uri.scheme not in {"s3", "r2", "http", "https"}
            or not uri.hostname
            or uri.username is not None
            or uri.query
            or uri.fragment
            or not (self.is_request_upload() or (uri.scheme == "s3" and uri.path.endswith(f"/checkpoint-{self.step}")))
        ):
            raise ValueError("Checkpoint URI must point to the requested step in managed or request-specific storage.")
        return self

    def is_request_upload(self) -> bool:
        return bool(self.uri and self.uri.endswith(f"/worker-checkpoints/{self.request_id.hex}/checkpoint-{self.step}"))


@router.post("/job/{job_id}/durable-checkpoint")
async def return_durable_checkpoint(
    job_id: str,
    request: DurableCheckpointReceipt,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> dict:
    from ..services.cloud.storage.job_repository import get_job_repository

    worker = await validate_worker_token(x_worker_token)
    jobs = get_job_repository()
    job = await _assigned_job(jobs, job_id, worker, reports_progress=False)
    if request.uri and not request.is_request_upload():
        from ..services.worker_checkpoint_service import managed_checkpoint_root

        root = managed_checkpoint_root(job)
        if not root or request.uri != f"{root}/checkpoint-{request.step}":
            raise HTTPException(422, "Checkpoint does not belong to this job's managed storage.")
    receipt = request.model_dump(exclude_none=True, exclude={"request_id"})
    if not await jobs.record_worker_checkpoint(
        job_id, worker.worker_id, job.attempt, request.request_id.hex, worker.session_id, receipt=receipt
    ):
        raise HTTPException(409, "The checkpoint request is no longer active for this assignment.")
    return {"success": True}


@router.post("/job/{job_id}/checkpoints")
async def return_job_checkpoints(
    job_id: str,
    request: WorkerCheckpoints | WorkerModelInventory,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> dict:
    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.worker_checkpoint_service import complete_checkpoint_request, lead_checkpoint_worker

    worker = await validate_worker_token(x_worker_token)
    job = await get_job_repository().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if lead_checkpoint_worker(job) != worker.worker_id:
        raise HTTPException(status_code=403, detail="Only the lead worker can return job checkpoints")

    if isinstance(request, WorkerModelInventory):
        operation = "model_inventory"
        payload = request.model_inventory.model_dump() if request.model_inventory else None
    else:
        operation = "list"
        payload = None if request.checkpoints is None else [c.model_dump(exclude_unset=True) for c in request.checkpoints]
    if not complete_checkpoint_request(job, worker.worker_id, request.request_id, payload, operation=operation):
        raise HTTPException(status_code=404, detail="No matching checkpoint request")
    return {"success": True}


@router.post("/job/{job_id}/checkpoint-gallery")
async def return_job_checkpoint_gallery(
    job_id: str,
    request: WorkerCheckpointGallery,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> dict:
    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.worker_checkpoint_service import complete_checkpoint_request, lead_checkpoint_worker

    worker = await validate_worker_token(x_worker_token)
    job = await get_job_repository().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if lead_checkpoint_worker(job) != worker.worker_id:
        raise HTTPException(status_code=403, detail="Only the lead worker can return checkpoint media")
    operation = "page" if "page" in request.model_fields_set else "chunk"
    result = request.page if operation == "page" else request.chunk
    payload = result.model_dump(exclude_unset=True) if result is not None else None
    if not complete_checkpoint_request(job, worker.worker_id, request.request_id, payload, operation=operation):
        raise HTTPException(status_code=404, detail="No matching checkpoint gallery request")
    return {"success": True}


class WorkerMilestone(BaseModel):
    event: TrainerEvent
    timestamp: AwareDatetime


async def _job_output_worker(job_id: str, token: str, *, output: str):
    from ..services.cloud.storage.job_repository import get_job_repository

    worker = await validate_worker_token(token)
    job = await _assigned_job(get_job_repository(), job_id, worker, reports_progress=False)
    metadata = job.metadata or {}
    if metadata.get("worker_id") != worker.worker_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Only the lead worker can publish {output}")
    accepting_output = job.status in WORKER_JOB_ACTIVE_STATUSES
    if job.is_terminal and job.completed_at:
        completed_at = datetime.fromisoformat(job.completed_at)
        accepting_output = datetime.now(timezone.utc) - completed_at <= timedelta(minutes=2)
    if job.provider not in WORKER_JOB_PROVIDERS or metadata.get("group_check") or not accepting_output:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Job is not accepting {output}")
    return job, worker


class ValidationUpload(BaseModel):
    key: str = Field(max_length=1024)
    content_type: str = Field(pattern=r"^(image|audio|video)/[a-zA-Z0-9.+-]+$")


@router.post("/job/{job_id}/validation-upload")
async def validation_upload(
    job_id: str,
    request: ValidationUpload,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
    x_worker_session: str = Header(..., alias="X-Worker-Session"),
):
    from ..services.cloudflare_media import sign_validation_object

    job, worker = await _job_output_worker(job_id, x_worker_token, output="validation media")
    if (
        worker.session_id != x_worker_session
        or job.metadata.get("worker_session_id", worker.session_id) != worker.session_id
    ):
        raise HTTPException(409, "Worker session changed")
    if not request.key.startswith(f"validations/{job_id}/"):
        raise HTTPException(403, "Object key belongs to another job")
    return {"url": await sign_validation_object(request.key, job.user_id, content_type=request.content_type)}


@router.get("/job/{job_id}/dataset-copy")
async def stream_dataset_copy(job_id: str, x_worker_token: str = Header(..., alias="X-Worker-Token")):
    _, chunks = await _dataset_chunks(job_id, x_worker_token)
    return StreamingResponse(chunks, media_type="application/x-tar", headers={"Cache-Control": "no-store"})


async def _dataset_chunks(job_id, x_worker_token):
    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.output_storage import StorageConflict
    from ..services.worker_dataset_copy import approved_inventory

    worker = await validate_worker_token(x_worker_token)
    job = await _assigned_job(get_job_repository(), job_id, worker, reports_progress=False)
    plan = job.metadata.get("dataset_copy")
    if job.provider != "worker" or worker.user_id != job.user_id or job.status not in WORKER_JOB_ACTIVE_STATUSES or not plan:
        raise HTTPException(409, "No dataset copy is available for this assignment.")
    try:
        inventory = await asyncio.to_thread(approved_inventory, job.metadata["dataloader"], plan["fingerprint"])
    except StorageConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    return job, inventory.archive()


@router.get("/job/{job_id}/resume-checkpoint")
async def stream_resume_checkpoint(job_id: str, x_worker_token: str = Header(..., alias="X-Worker-Token")):
    _, chunks = await _resume_chunks(job_id, x_worker_token)
    return StreamingResponse(chunks, media_type="application/x-tar")


async def _resume_chunks(job_id, x_worker_token):
    from simpletuner.checkpoint_storage import OrchestratorCheckpointStore, is_checkpoint_name

    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.worker_resume import returned_checkpoint

    worker = await validate_worker_token(x_worker_token)
    jobs = get_job_repository()
    job = await _assigned_job(jobs, job_id, worker, reports_progress=False)
    plan = job.metadata.get("checkpoint_source") or {}
    if (
        job.provider != "worker"
        or job.status not in WORKER_JOB_ACTIVE_STATUSES
        or plan.get("kind") != "return"
        or not is_checkpoint_name(plan["name"])
    ):
        raise HTTPException(409, "This assignment has no returned checkpoint to restore.")
    source = await jobs.get(plan["job_id"])
    if (
        not source
        or source.provider != "worker"
        or source.user_id != job.user_id
        or source.config_name != job.config_name
        or source.metadata.get("output_destination", {}).get("kind") != "return"
    ):
        raise HTTPException(404, "Resume source unavailable.")
    try:
        checkpoint = await asyncio.to_thread(returned_checkpoint, source, plan["name"])
        chunks = await asyncio.to_thread(OrchestratorCheckpointStore.write, checkpoint)
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "The selected checkpoint is no longer available.") from exc
    return job, chunks


async def _archive_worker(job_id: str, token: str):
    job, worker = await _job_output_worker(job_id, token, output="an output archive")
    if not wants_worker_outputs(job.metadata.get("config") or {}):
        raise HTTPException(status_code=409, detail="This job did not request an output archive.")
    return job, worker


@router.put("/job/{job_id}/output-archive/{archive_id}", status_code=204)
async def upload_worker_archive_chunk(
    job_id: str,
    archive_id: UUID,
    request: Request,
    offset: int = Query(ge=0),
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> Response:
    job, _ = await _archive_worker(job_id, x_worker_token)
    if job.status not in WORKER_JOB_ACTIVE_STATUSES:
        raise HTTPException(status_code=409, detail="This job is no longer accepting archive chunks.")
    body = bytearray()
    async for block in request.stream():
        if len(body) + len(block) > ARTIFACT_CHUNK_BYTES:
            raise HTTPException(status_code=413, detail="Archive chunk is too large.")
        body.extend(block)
    if not body:
        raise HTTPException(status_code=400, detail="Archive chunk is empty.")
    try:
        await asyncio.to_thread(append_archive_chunk, archive_path(job_id, archive_id), offset, body)
    except ArchiveConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return Response(status_code=204)


class WorkerArchiveReceipt(BaseModel):
    size: int = Field(gt=0)


@router.post("/job/{job_id}/output-archive/{archive_id}", status_code=204)
async def finish_worker_archive(
    job_id: str,
    archive_id: UUID,
    receipt: WorkerArchiveReceipt,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> Response:
    from ..services.cloud.storage.job_repository import get_job_repository

    job, worker = await _archive_worker(job_id, x_worker_token)
    archive = {"id": archive_id.hex, "size": receipt.size}
    if job.metadata.get("worker_output_archive") == archive:
        return Response(status_code=204)
    if job.status not in WORKER_JOB_ACTIVE_STATUSES:
        raise HTTPException(status_code=409, detail="This job is no longer accepting an archive.")
    from pathlib import Path

    from ..services.worker_artifact_store import install_worker_output

    path = archive_path(job_id, archive_id)
    changes = {"worker_output_archive": archive}
    try:
        await asyncio.to_thread(seal_archive, path, receipt.size)
        destination = job.metadata.get("output_destination") or {}
        if destination.get("kind") == "return" and destination.get("return_root"):
            changes["output_directory"] = await asyncio.to_thread(
                install_worker_output, path, Path(destination["return_root"]), job_id
            )
    except ArchiveConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not await get_job_repository().update(
        job_id,
        {"metadata": changes},
        worker_id=worker.worker_id,
        expected_status=job.status,
    ):
        raise HTTPException(status_code=409, detail="Job status or assignment changed.")
    return Response(status_code=204)


@router.delete("/job/{job_id}/output-archive/{archive_id}", status_code=204)
async def discard_worker_archive(
    job_id: str,
    archive_id: UUID,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> Response:
    await _archive_worker(job_id, x_worker_token)
    await asyncio.to_thread(discard_archive, archive_path(job_id, archive_id))
    return Response(status_code=204)


@router.post("/job/{job_id}/milestone")
async def publish_worker_milestone(
    job_id: str,
    request: WorkerMilestone,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> Dict[str, Any]:
    """Record a completed training milestone from the job's lead worker."""
    job, _ = await _job_output_worker(job_id, x_worker_token, output="training milestones")
    await asyncio.to_thread(publish_trainer_event, job.job_id, request.event, request.timestamp.timestamp())
    return {"success": True}


@router.post("/job/{job_id}/validation")
async def publish_validation_output(
    job_id: str,
    request: WorkerValidationOutput,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
) -> Dict[str, Any]:
    """Publish completed validation outputs from the worker leading a job."""
    job, worker = await _job_output_worker(job_id, x_worker_token, output="validation output")
    get_default_callback_service().handle_incoming(
        {
            "type": EventType.VALIDATION.value,
            "job_id": job.job_id,
            "message": request.message or "Validation complete",
            "timestamp": request.timestamp,
            "step": request.step,
            "images": request.images,
            "videos": [output.model_dump() for output in request.videos],
            "audios": [output.model_dump() for output in request.audios],
            "data": {"worker": worker.name, "worker_id": worker.worker_id},
        },
        record_only=True,
        validation_delivery_id=str(request.delivery_id) if request.delivery_id is not None else None,
    )
    return {"success": True}


@router.post("/job/{job_id}/status")
async def update_job_status(
    job_id: str,
    request: JobStatusUpdate,
    x_worker_token: str = Header(..., alias="X-Worker-Token"),
    x_worker_session: Annotated[str | None, Header(alias="X-Worker-Session")] = None,
) -> Dict[str, Any]:
    """Worker reports job progress.

    Args:
        job_id: The job ID
        request: The status update
        x_worker_token: Worker authentication token

    Returns:
        Success response

    Raises:
        HTTPException: 401 if token is invalid, 404 if job not found
    """
    from ..services.cloud.base import CloudJobStatus
    from ..services.cloud.storage.job_repository import get_job_repository

    worker = await validate_worker_token(x_worker_token)
    job_repo = get_job_repository()
    job = await _assigned_job(
        job_repo, job_id, worker, reports_progress=bool(request.progress) and request.status in (None, "running")
    )
    if request.attempt is not None and request.attempt != job.attempt:
        raise HTTPException(409, "Job update belongs to a different attempt.")
    session = job.metadata.get("worker_session_id")
    if (x_worker_session and worker.session_id != x_worker_session) or (session and x_worker_session != session):
        raise HTTPException(409, "Job update belongs to a different worker process session.")
    if job.status in CloudJobStatus.terminal_values():
        if request.status and job.status != request.status and not job.metadata.get("worker_ids"):
            raise HTTPException(409, "Terminal job status cannot change.")
        return {"success": True, "terminal": job.status}
    stage = request.stage or request.validation
    if request.rank_observation is not None:
        await asyncio.to_thread(
            job_repo.record_rank_observation, job_id, worker.worker_id, request.rank_observation.model_dump()
        )
        if not request.status and not request.progress and stage is None:
            return {"success": True}
    if request.status == "starting" and request.launch_input and not job.metadata.get("group_check"):
        await job_repo.record_worker_launch_input(
            job_id, worker.worker_id, request.launch_input.model_dump(exclude_none=True)
        )
    if (
        request.status == "completed"
        and not job.metadata.get("group_check")
        and job.metadata.get("worker_id") == worker.worker_id
        and wants_worker_outputs(job.metadata.get("config") or {})
        and not job.metadata.get("worker_output_archive")
    ):
        raise HTTPException(status_code=409, detail="The requested output archive has not finished uploading.")
    group = (job.metadata or {}).get("worker_ids", [])
    group_finished = False
    if group:
        if request.status in {"completed", "failed", "cancelled"}:
            group_finished = await job_repo.finish_group_member(
                job_id, worker.worker_id, request.status, request.error, request.log_tail
            )
            if not group_finished:
                return {"success": True}
            if request.status != "completed":
                for member in group:
                    if member != worker.worker_id:
                        await push_to_worker(member, {"type": "job_cancel", "job_id": job_id})
        elif job.is_terminal or worker.worker_id != group[0]:
            return {"success": True}
    if (job.metadata or {}).get("group_check"):
        return {"success": True}
    if not request.status:
        if not request.progress and stage is None:
            raise HTTPException(status_code=422, detail="Expected worker status, progress, stage, or validation")
        if not job.is_terminal:
            await _record_worker_stats(
                job, worker, "running", request.progress, stage, dataset_runtime=request.dataset_runtime
            )
        return {"success": True}

    logger.info(
        "Job %s status update from worker %s: %s",
        job_id,
        worker.worker_id,
        request.status,
    )

    completion_metadata = None
    if request.status == "completed" and worker.is_job_bound and job.provider == "kubeflow":
        from ..services.kubeflow_job_service import get_kubeflow_job_service

        service = get_kubeflow_job_service()
        if service is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Kubeflow service is unavailable",
            )
        if not service.artifacts_received(job):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Central LoRA artifact upload has not completed",
            )

        completion_metadata = dict(job.metadata or {})
        upload_state = dict(completion_metadata.get("artifact_upload") or {})
        upload_state["status"] = "complete"
        completion_metadata["artifact_upload"] = upload_state

    # Update job status
    updates: Dict[str, Any] = {"status": request.status}
    if completion_metadata is not None:
        updates["metadata"] = completion_metadata

    if request.error:
        updates["error_message"] = request.error

    if request.status in ["completed", "failed", "cancelled"]:
        updates["completed_at"] = datetime.now(timezone.utc).isoformat()

    updated = group_finished or await job_repo.update(
        job_id,
        updates,
        worker_id=worker.worker_id,
        worker_log_tail=request.log_tail if job.provider in WORKER_JOB_PROVIDERS else None,
        expected_status=job.status,
        expected_attempt=job.attempt,
    )
    if not updated:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Job status or assignment changed")
    if (
        request.status == "starting"
        and request.dataloader is not None
        and job.provider in WORKER_JOB_PROVIDERS
        and (job.metadata or {}).get("worker_id") == worker.worker_id
    ):
        await job_repo.save_worker_run_history(job, "datasets", redact_dataset_config(request.dataloader))
    await _record_worker_stats(job, worker, request.status, request.progress, dataset_runtime=request.dataset_runtime)

    if worker.is_job_bound and job.provider == "kubeflow" and request.status in ["completed", "failed", "cancelled"]:
        from ..services.kubeflow_job_service import get_kubeflow_job_service
        from ..services.worker_repository import get_worker_repository

        await get_worker_repository().update_worker(
            worker.worker_id, {"status": WorkerStatus.DRAINING, "current_job_id": worker.current_job_id}
        )
        service = get_kubeflow_job_service()
        if service is None:
            logger.error("Kubeflow service unavailable while finalizing job %s", job_id)
        else:
            await service.finalize(job_id)

    # Emit SSE event for UI updates
    try:
        from ..services.sse_manager import get_sse_manager

        sse_manager = get_sse_manager()
        await sse_manager.broadcast(
            data={
                "type": "job.status",
                "job_id": job_id,
                "status": request.status,
                "progress": request.progress,
                "error": request.error,
            },
            event_type="job.status",
        )
    except Exception as exc:
        logger.warning("Failed to broadcast SSE event: %s", exc)

    return {"success": True}


# Admin-facing endpoints


@admin_router.get("/costs")
async def current_worker_costs(user: Optional[User] = Depends(get_optional_user)):
    """Read only this admin's provider allocations, separately from the connection inventory."""
    from ..services.cloud.worker_costs import worker_costs
    from ..services.worker_repository import get_worker_repository

    if not user or not user.has_permission("admin.workers"):
        raise HTTPException(403, "Permission denied: admin.workers")
    workers = await get_worker_repository().list_workers(user_id=user.id)
    return await worker_costs(workers, user.id)


@admin_router.get("", response_model=WorkerListResponse)
async def list_workers(
    request: Request,
    user: Optional[User] = Depends(get_optional_user),
    status_filter: Optional[str] = None,
) -> WorkerListResponse:
    """List all workers (admin only).

    Args:
        request: The HTTP request
        user: The authenticated user
        status_filter: Optional status filter

    Returns:
        List of workers

    Raises:
        HTTPException: 403 if user lacks permission
    """
    from ..services.worker_repository import get_worker_repository

    if not user or not user.has_permission("admin.workers"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied: admin.workers",
        )

    worker_repo = get_worker_repository()

    status_enum = None
    if status_filter:
        try:
            status_enum = WorkerStatus(status_filter.lower())
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status: {status_filter}",
            )

    workers = await worker_repo.list_workers(status=status_enum)
    identities = [(worker.revision or worker.code_revision, worker.package_version) for worker in workers]
    comparisons = await asyncio.to_thread(compare_worker_codes, identities) if workers else []

    # Convert to response format
    worker_items = []
    now = datetime.now(timezone.utc)
    sampled_at = time.monotonic()
    default_transport = await _resolve_default_worker_transport()
    for worker, code in zip(workers, comparisons, strict=True):
        stream = worker_streams.get(worker.worker_id)
        connected = stream is not None
        if (
            code.worker_code is None
            and worker.worker_type in (WorkerType.PERSISTENT, WorkerType.EPHEMERAL)
            and stream is not None
            and not stream.checkpoint_gallery
        ):
            code = WorkerCode("outdated", "Checkpoint gallery unsupported", code.orchestrator_code)
        elapsed = sampled_at - stream.opened_at if stream is not None else None
        uptime_seconds = None
        if connected and worker.connected_at:
            uptime_seconds = round((now - worker.connected_at).total_seconds(), 1)
        worker_items.append(
            WorkerListItem(
                worker_id=worker.worker_id,
                name=worker.name,
                worker_type=worker.worker_type.value,
                status=worker.scheduling_status.value,
                gpu_info=worker.gpu_info,
                gpu_ids=worker.gpu_ids,
                provider=worker.provider,
                labels=worker.labels,
                current_job_id=worker.current_job_id,
                last_heartbeat=worker.last_heartbeat.isoformat() if worker.last_heartbeat else None,
                connected_at=worker.connected_at.isoformat() if worker.connected_at else None,
                created_at=worker.created_at.isoformat(),
                connected=connected,
                uptime_seconds=uptime_seconds,
                connection_uptime_seconds=elapsed,
                worker_uptime_seconds=(
                    stream.worker_uptime_at_connect + elapsed
                    if connected and stream.worker_uptime_at_connect is not None
                    else None
                ),
                distributed_address_override=worker.distributed_address_override,
                can_manage_vast_image=bool(worker.managed_vast_instance(user)),
                delete_stopped=(
                    bool((worker.vast_rental or {}).get("delete_stopped"))
                    if worker.managed_vast_instance(user) and user.has_permission("api.access")
                    else None
                ),
                **asdict(code),
                **worker.gpu_breaker_options(),
                transport=worker.transport or "inherit",
                effective_transport=worker.effective_transport(default_transport),
                active_transport=stream.transport if stream is not None else None,
            )
        )

    return WorkerListResponse(
        workers=worker_items,
        total=len(worker_items),
    )


@admin_router.post("", response_model=CreateWorkerResponse)
async def create_worker(
    http_request: Request,
    body: CreateWorkerRequest,
    user: Optional[User] = Depends(get_optional_user),
) -> CreateWorkerResponse:
    """Provision a worker token, optionally bound to a distributed job as a peer.

    Args:
        http_request: The HTTP request
        body: The create request
        user: The authenticated user

    Returns:
        Worker creation response with token

    Raises:
        HTTPException: 403 if user lacks permission
    """
    from ..services.worker_repository import get_worker_repository

    if not user or not user.has_permission("admin.workers"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied: admin.workers",
        )

    client_ip = get_client_ip(http_request)
    worker_repo = get_worker_repository()

    if (body.worker_type == "peer") != (body.job_id is not None):
        raise HTTPException(status_code=422, detail="Supply job_id when creating a peer worker")
    if body.worker_type == "peer":
        from ..services.cloud.storage.job_repository import get_job_repository

        job = await get_job_repository().get(body.job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Peer job does not exist")
        if job.provider != "worker" or job.is_terminal or not (job.metadata or {}).get("worker_id"):
            raise HTTPException(status_code=409, detail="Peer requires a live job assigned to a worker")

    # Generate worker ID and token
    worker_id = f"worker-{secrets.token_urlsafe(8)}"
    token = generate_worker_token()
    token_hash = hash_token(token)

    # Create worker
    from ..models.worker import Worker, WorkerStatus

    worker = Worker(
        worker_id=worker_id,
        name=body.name,
        worker_type=WorkerType(body.worker_type),
        status=WorkerStatus.CONNECTING,
        token_hash=token_hash,
        user_id=user.id if user else 0,
        labels=body.labels,
        current_job_id=body.job_id,
        transport=body.transport,
        created_at=datetime.now(timezone.utc),
    )

    from .output_storage import set_initial_destination

    command = await _enrollment_command(http_request, token, worker)
    await worker_repo.create_worker(worker)
    initial_destination = body.output_destination
    if not initial_destination and user is not None:
        default_transport = await _resolve_default_worker_transport()
        if worker.effective_transport(default_transport) == "cloudflare":
            from ..services.cloud.container import get_job_store
            from ..services.cloudflare_config import get_cloudflare_config
            from ..services.cloudflare_media import relay_target
            from ..services.output_storage import OutputStore

            store = get_job_store()
            if (await get_cloudflare_config(store))["default_r2_artifacts"]:
                relay = await _relay_connection()
                destination = relay_target(OutputStore().read(user.id).destinations, relay, purpose="checkpoints")
                if destination:
                    initial_destination = destination.name
    await set_initial_destination(worker_repo, user.id, worker_id, initial_destination)

    logger.info(
        "Worker %s created by user %s from IP %s",
        worker_id,
        user.username if user else "system",
        client_ip,
    )

    # Emit audit event
    from ..services.cloud.audit import AuditEventType, audit_log

    await audit_log(
        AuditEventType.CONFIG_CHANGED,
        f"Worker '{worker_id}' created",
        actor_id=user.id if user else None,
        actor_username=user.username if user else None,
        actor_ip=client_ip,
        target_type="worker",
        target_id=worker_id,
        details={"name": body.name, "worker_type": body.worker_type},
    )

    return CreateWorkerResponse(
        worker_id=worker_id,
        token=token,
        connection_command=command,
    )


@admin_router.post("/throughput-test")
async def worker_throughput_test(body: ThroughputRequest, user: Optional[User] = Depends(get_optional_user)):
    if not user or not user.has_permission("admin.workers"):
        raise HTTPException(403, "Permission denied: admin.workers")
    return await measure_throughput(body)


@router.post("/model-cache-result")
async def worker_cache_result(body: CacheReply, x_worker_token: str = Header(..., alias="X-Worker-Token")):
    worker = await validate_worker_token(x_worker_token)
    accept_cache_reply(worker.worker_id, body)
    return {"success": True}


@router.post("/dataset-preflight-result")
async def worker_dataset_preflight_result(
    body: DatasetPreflightReply, x_worker_token: str = Header(..., alias="X-Worker-Token")
):
    worker = await validate_worker_token(x_worker_token)
    accept_dataset_preflight_reply(worker.worker_id, body)
    return {"success": True}


@router.post("/throughput-result")
async def worker_throughput_result(body: ThroughputReply, x_worker_token: str = Header(..., alias="X-Worker-Token")):
    worker = await validate_worker_token(x_worker_token)
    accept_reply(worker.worker_id, body)
    return {"success": True}


@admin_router.post("/latency-test")
async def worker_latency_test(body: LatencyRequest, user: Optional[User] = Depends(get_optional_user)):
    if not user or not user.has_permission("admin.workers"):
        raise HTTPException(status_code=403, detail="Permission denied: admin.workers")
    return await measure_worker_latency(body.worker_ids)


@router.post("/latency-result")
async def worker_latency_result(body: LatencyResult, x_worker_token: str = Header(..., alias="X-Worker-Token")):
    worker = await validate_worker_token(x_worker_token)
    accept_latency_result(worker.worker_id, body)
    return {"success": True}


@admin_router.patch("/{worker_id}", response_model=ConfigureWorkerRequest)
async def configure_worker(
    worker_id: str,
    body: ConfigureWorkerRequest,
    http_request: Request,
    user: Optional[User] = Depends(get_optional_user),
):
    """Configure launch settings and the cleanup policy for a standalone Vast rental."""
    from ..services.cloud.audit import AuditEventType, audit_log
    from ..services.cloud.worker_costs import RentalConflict
    from ..services.cloud.worker_power import rental_cleanup_changes

    async with worker_scheduling_lock(worker_id):
        repo, worker = await _get_admin_worker(worker_id, user)
        if worker.worker_type == WorkerType.PEER or worker.is_job_bound:
            raise HTTPException(409, "This worker cannot be selected for multi-node launches.")
        changes = body.model_dump(exclude_unset=True)
        if not changes:
            raise HTTPException(422, "Provide a worker setting to update.")
        if body.gpu_ids:
            try:
                worker.validate_gpu_ids(body.gpu_ids)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

        if "delete_stopped" in changes:
            if not worker.managed_vast_instance(user) or not user.has_permission("api.access"):
                raise HTTPException(403, "Only the owner of a standalone Vast.ai worker can configure instance deletion.")
            try:
                changes.update(await rental_cleanup_changes(worker, changes.pop("delete_stopped")))
            except RentalConflict as exc:
                raise HTTPException(409, str(exc)) from exc
            updated = await repo.update_worker(
                worker_id,
                changes,
                expected_job_id=worker.current_job_id,
                expected_power_session=worker.power_session,
                expected_vast_rental=worker.vast_rental,
            )
            if updated is None:
                raise HTTPException(409, "The rental changed. Reopen Configure Worker and try again.")
        else:
            updated = await repo.update_worker(worker_id, changes)
            if updated is None:
                raise HTTPException(404, "Worker not found")
    await audit_log(
        AuditEventType.CONFIG_CHANGED,
        f"Worker '{worker_id}' launch settings updated",
        actor_id=user.id,
        actor_username=user.username,
        actor_ip=get_client_ip(http_request),
        target_type="worker",
        target_id=worker_id,
        details=body.model_dump(exclude_unset=True),
    )
    return ConfigureWorkerRequest(
        delete_stopped=bool((updated.vast_rental or {}).get("delete_stopped")),
        distributed_address_override=updated.distributed_address_override,
        gpu_ids=updated.gpu_ids,
        transport=updated.transport or "inherit",
        **updated.gpu_breaker_options(),
    )


@admin_router.post("/{worker_id}/migrate-transport")
async def migrate_worker_transport(
    worker_id: str,
    http_request: Request,
    user: Optional[User] = Depends(get_optional_user),
):
    """Ask a worker to adopt its effective transport at the next safe idle boundary.

    Active training jobs are never interrupted: if the worker is busy, the
    command is still queued for the worker agent (which defers switching until
    the job finishes) and ``deferred`` is reported in the response.
    """
    from ..services.cloud.audit import AuditEventType, audit_log

    _, worker = await _get_admin_worker(worker_id, user)
    default_transport = await _resolve_default_worker_transport()
    effective = worker.effective_transport(default_transport)
    stream = worker_streams.get(worker_id)
    active_transport = stream.transport if stream is not None else None

    deferred = worker.current_job_id is not None
    pushed = stream is not None and await _switch_transport(worker, stream, panel_url=_panel_url(http_request))

    await audit_log(
        AuditEventType.CONFIG_CHANGED,
        f"Worker '{worker_id}' transport migration requested ({effective})",
        actor_id=user.id if user else None,
        actor_username=user.username if user else None,
        actor_ip=get_client_ip(http_request),
        target_type="worker",
        target_id=worker_id,
        details={
            "transport": worker.transport,
            "effective_transport": effective,
            "active_transport": active_transport,
            "pushed": pushed,
            "deferred": deferred,
        },
    )
    return {
        "worker_id": worker_id,
        "transport": worker.transport,
        "effective_transport": effective,
        "active_transport": active_transport,
        "pushed": pushed,
        "deferred": deferred,
        "already_matching": active_transport == effective,
    }


class WorkerRemovalJob(BaseModel):
    job_id: str
    environment: str | None


class WorkerRemovalImpact(BaseModel):
    environments: list[str]
    active_jobs: list[WorkerRemovalJob]
    assigned_job_id: str | None
    peer: bool

    @property
    def requires_delete(self) -> bool:
        return bool(self.environments or self.active_jobs or self.assigned_job_id)


class WorkerRemovalConfirmation(BaseModel):
    impact: WorkerRemovalImpact
    confirmation: Literal["acknowledged", "DELETE"]


async def _get_admin_worker(worker_id: str, user: User | None):
    from ..services.worker_repository import get_worker_repository

    if not user or not user.has_permission("admin.workers"):
        raise HTTPException(403, "Permission denied: admin.workers")
    repo = get_worker_repository()
    worker = await repo.get_worker(worker_id)
    if not worker:
        raise HTTPException(404, f"Worker not found: {worker_id}")
    return repo, worker


async def _worker_removal_impact(worker: Worker) -> WorkerRemovalImpact:
    from ..services.cloud.storage.job_repository import get_job_repository
    from ..services.training_service import get_config_store

    configs = await asyncio.to_thread(lambda: get_config_store().list_configs())
    # The directory config takes precedence over a legacy flat file with the same name.
    defaults_by_environment = {}
    for config in configs:
        defaults_by_environment.setdefault(config["name"], config.get("default_worker_ids") or [])
    environments = sorted(name for name, ids in defaults_by_environment.items() if worker.worker_id in ids)

    jobs = []
    for job in await get_job_repository().list_active_training_jobs():
        metadata = job.metadata or {}
        if (
            job.job_id == worker.current_job_id
            or metadata.get("worker_id") == worker.worker_id
            or worker.worker_id in (metadata.get("worker_ids") or [])
        ):
            jobs.append(WorkerRemovalJob(job_id=job.job_id, environment=job.config_name))

    peer = worker.worker_type == WorkerType.PEER
    assigned_job_id = worker.current_job_id if not peer else None
    if any(job.job_id == assigned_job_id for job in jobs):
        assigned_job_id = None
    return WorkerRemovalImpact(
        environments=environments,
        active_jobs=sorted(jobs, key=lambda job: job.job_id),
        assigned_job_id=assigned_job_id,
        peer=peer,
    )


@admin_router.delete("/{worker_id}/instances/{resource_id}")
async def delete_worker_instance(worker_id: str, resource_id: str, user: Optional[User] = Depends(get_optional_user)):
    import httpx

    from ..services.cloud.worker_costs import RentalConflict
    from ..services.cloud.worker_power import delete_stopped_rental
    from ..services.worker_manager import get_worker_manager

    _, worker = await _get_admin_worker(worker_id, user)
    if worker.user_id != user.id or not user.has_permission("api.access"):
        raise HTTPException(403, "Only the owner can delete a rental.")
    manager = get_worker_manager()
    if not manager:
        raise HTTPException(503, "Worker scheduler unavailable.")
    try:
        await delete_stopped_rental(manager, worker, resource_id)
    except RentalConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, "The provider could not confirm deletion. Refresh the worker list.") from exc
    return {"success": True}


@admin_router.get("/{worker_id}/removal-impact")
async def worker_removal_impact(worker_id: str, user: User | None = Depends(get_optional_user)) -> WorkerRemovalImpact:
    """Review saved environment assignments and active jobs before removing a worker."""
    _, worker = await _get_admin_worker(worker_id, user)
    return await _worker_removal_impact(worker)


@admin_router.delete("/{worker_id}")
async def delete_worker(
    worker_id: str,
    http_request: Request,
    user: User | None = Depends(get_optional_user),
    force: bool = False,
    confirmation: WorkerRemovalConfirmation | None = None,
) -> Dict[str, Any]:
    """Remove a worker. A reviewed removal must match the current impact."""
    worker_repo, worker = await _get_admin_worker(worker_id, user)
    client_ip = get_client_ip(http_request)
    if worker.power_session:
        raise HTTPException(409, "Wait for the on-demand GPU to stop before removing this worker.")

    if confirmation is not None:
        impact = await _worker_removal_impact(worker)
        if confirmation.impact != impact:
            raise HTTPException(409, "Worker usage changed. Review it again before removing the worker.")
        if impact.requires_delete and confirmation.confirmation != "DELETE":
            raise HTTPException(422, "Type DELETE to confirm removal.")
        force = not impact.peer and bool(impact.active_jobs or impact.assigned_job_id)
        if not await worker_repo.delete_worker(worker_id, expected_job_id=worker.current_job_id):
            raise HTTPException(409, "Worker assignment changed. Review it again before removing the worker.")
    else:
        if worker.current_job_id and worker.worker_type != WorkerType.PEER and not force:
            raise HTTPException(400, f"Worker has active job {worker.current_job_id}. Use force=true to delete anyway.")
        if not await worker_repo.delete_worker(worker_id):
            raise HTTPException(500, "Failed to delete worker")

    logger.info(
        "Worker %s deleted by user %s from IP %s",
        worker_id,
        user.username if user else "system",
        client_ip,
    )

    # Emit audit event
    from ..services.cloud.audit import AuditEventType, audit_log

    await audit_log(
        AuditEventType.CONFIG_CHANGED,
        f"Worker '{worker_id}' deleted",
        actor_id=user.id if user else None,
        actor_username=user.username if user else None,
        actor_ip=client_ip,
        target_type="worker",
        target_id=worker_id,
        details={"name": worker.name, "force": force},
    )

    # Disconnect SSE stream if connected
    if worker_id in worker_streams:
        await push_to_worker(worker_id, {"type": "shutdown", "data": {"reason": "worker_deleted"}})

    return {"success": True, "worker_id": worker_id}


class WorkerUpdateRequest(BaseModel, extra="forbid"):
    branch: Annotated[str, StringConstraints(pattern=BRANCH_PATTERN)]
    expected_revision: Annotated[str, StringConstraints(pattern=REVISION_PATTERN)]


class WorkerUpdateFailure(BaseModel):
    request_id: str
    session_id: str
    error: Annotated[str, StringConstraints(max_length=512)]


@dataclass
class WorkerUpdate:
    request_id: str
    session_id: str
    expected_revision: str
    branch: str
    deadline: float
    error: str | None = None
    agent_run_id: str | None = None

    def state(self, worker: Worker, connected: bool) -> dict:
        if connected and worker.session_id != self.session_id:
            if worker.revision == self.expected_revision:
                return {"status": "completed", "error": None}
            return {"status": "failed", "error": "The worker registered at a different revision."}
        if self.error:
            return {"status": "failed", "error": self.error}
        if time.time() >= self.deadline:
            return {"status": "failed", "error": "No fresh worker session was confirmed within ten minutes."}
        return {"status": "pending", "error": None}


_scheduling_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


def worker_scheduling_lock(worker_id: str) -> asyncio.Lock:
    return _scheduling_locks.setdefault(worker_id, asyncio.Lock())


def _enqueue_pending_update(worker: Worker, stream: WorkerStream) -> None:
    if not worker.source_update or stream.session_id != worker.session_id or not worker.drain_requested:
        return
    operation = WorkerUpdate(**worker.source_update)
    if operation.session_id != stream.session_id or stream.update_request_id == operation.request_id:
        return
    if worker.status != WorkerStatus.IDLE or worker.current_job_id or operation.state(worker, True)["status"] != "pending":
        return
    stream.update_request_id = operation.request_id
    stream.put_nowait(
        {
            "type": "worker_update",
            "request_id": operation.request_id,
            "session_id": operation.session_id,
            "branch": operation.branch,
            "expected_revision": operation.expected_revision,
            "deadline": operation.deadline,
        }
    )


def _revision_state(worker: Worker) -> dict:
    stream = worker_streams.get(worker.worker_id)
    connected = stream is not None and worker.session_id == getattr(stream, "session_id", None)
    operation = WorkerUpdate(**worker.source_update) if worker.source_update is not None else None
    return {
        "worker_id": worker.worker_id,
        "revision": worker.revision,
        "session_id": worker.session_id,
        "update_enabled": worker.update_enabled,
        "connected": connected,
        "status": worker.scheduling_status.value,
        "drain_requested": worker.drain_requested,
        "current_job_id": worker.current_job_id,
        "last_update": (
            {
                "request_id": operation.request_id,
                "session_id": operation.session_id,
                "expected_revision": operation.expected_revision,
                **operation.state(worker, connected),
            }
            if operation
            else None
        ),
    }


def _source_update_agent(user: User | None) -> str | None:
    if user is None or user.id != -1:
        return None
    run_id = user.metadata.get("agent_run_id")
    if not isinstance(run_id, str) or not run_id:
        raise HTTPException(403, "Worker source update requires an authenticated agent run.")
    return run_id


worker_operator = require_permission("admin.workers")


@admin_router.get("/{worker_id}/logs")
async def view_worker_logs(worker_id: str, response: Response, user: User = Depends(worker_operator)):
    from ..services.worker_logs import get_worker_logs

    _, worker = await _get_admin_worker(worker_id, user)
    response.headers["Cache-Control"] = "private, no-store"
    return await get_worker_logs(worker, user)


@admin_router.get("/{worker_id}/revision")
async def get_worker_revision(worker_id: str, user: User | None = Depends(worker_operator)):
    _, worker = await _get_admin_worker(worker_id, user)
    return _revision_state(worker)


@admin_router.post("/{worker_id}/update", status_code=202)
async def request_worker_update(worker_id: str, body: WorkerUpdateRequest, user: User | None = Depends(worker_operator)):
    async with worker_scheduling_lock(worker_id):
        repo, worker = await _get_admin_worker(worker_id, user)
        state = _revision_state(worker)
        agent_run_id = _source_update_agent(user)
        if not worker.persistent or not worker.update_enabled or worker.session_id is None:
            raise HTTPException(409, "Source updates are not enabled for this persistent worker.")
        if worker.source_update is not None:
            previous = WorkerUpdate(**worker.source_update)
            previous_status = state["last_update"]["status"]
            same_owner = agent_run_id is None or previous.agent_run_id == agent_run_id
            same_request = (previous.branch, previous.expected_revision) == (body.branch, body.expected_revision)
            ready_to_resume = agent_run_id is not None and worker.drain_requested and previous_status == "completed"
            if same_owner and same_request and (previous_status == "pending" or ready_to_resume):
                return {"worker_id": worker_id, "request_id": previous.request_id, "session_id": previous.session_id}
            if previous_status == "pending":
                raise HTTPException(409, "This worker already has an update pending.")
        if agent_run_id is not None and worker.drain_requested:
            raise HTTPException(409, "This worker is already drained. Leave its scheduling state unchanged.")
        if worker.status != WorkerStatus.IDLE or worker.current_job_id or not state["connected"]:
            raise HTTPException(409, "The worker must be idle and connected.")
        operation = WorkerUpdate(
            uuid4().hex,
            worker.session_id,
            body.expected_revision,
            body.branch,
            time.time() + 600,
            agent_run_id=agent_run_id,
        )
        # Reservation and drain both write the same row. Only one can win.
        drained = await repo.update_worker(
            worker_id,
            {"drain_requested": True, "source_update": asdict(operation)},
            expected_idle_session=operation.session_id,
            expected_source_update=worker.source_update,
            expected_drain_requested=False if agent_run_id is not None else None,
        )
        if drained is None:
            raise HTTPException(409, "Worker availability changed before it could be drained.")
        stream = worker_streams.get(worker_id)
        if stream is not None:
            _enqueue_pending_update(drained, stream)
        return {"worker_id": worker_id, "request_id": operation.request_id, "session_id": operation.session_id}


@router.post("/update-failed")
async def report_worker_update_failure(body: WorkerUpdateFailure, x_worker_token: str = Header(..., alias="X-Worker-Token")):
    from ..services.worker_repository import get_worker_repository

    worker = await validate_worker_token(x_worker_token)
    operation = WorkerUpdate(**worker.source_update) if worker.source_update is not None else None
    if operation is None or (operation.request_id, operation.session_id) != (body.request_id, body.session_id):
        raise HTTPException(409, "Worker update request does not match.")
    if worker.session_id != body.session_id:
        raise HTTPException(409, "Worker update session is no longer current.")
    operation.error = body.error
    updated = await get_worker_repository().update_worker(
        worker.worker_id,
        {"source_update": asdict(operation)},
        expected_idle_session=body.session_id,
        expected_source_update=worker.source_update,
    )
    if updated is None:
        raise HTTPException(409, "Worker update request changed.")
    return {"success": True}


@admin_router.post("/{worker_id}/drain")
async def drain_worker(worker_id: str, http_request: Request, user: Optional[User] = Depends(worker_operator)):
    return await _set_drain(worker_id, True, http_request, user)


@admin_router.post("/{worker_id}/resume")
async def resume_worker(worker_id: str, http_request: Request, user: Optional[User] = Depends(worker_operator)):
    return await _set_drain(worker_id, False, http_request, user)


async def _set_drain(worker_id: str, requested: bool, request: Request, user: User | None):
    from ..services.cloud.audit import AuditEventType, audit_log
    from ..services.worker_manager import get_worker_manager
    from ..services.worker_repository import get_worker_repository

    if not user or not user.has_permission("admin.workers"):
        raise HTTPException(403, "Permission denied: admin.workers")
    repo = get_worker_repository()
    async with worker_scheduling_lock(worker_id):
        worker = await repo.get_worker(worker_id)
        if worker is None:
            raise HTTPException(404, "Worker not found")
        if worker.worker_type == WorkerType.PEER or worker.is_job_bound:
            raise HTTPException(409, "This worker is bound to an existing job.")
        last_update = _revision_state(worker)["last_update"]
        agent_run_id = _source_update_agent(user)
        if agent_run_id is not None and (
            requested
            or not worker.source_update
            or worker.source_update.get("agent_run_id") != agent_run_id
            or last_update["status"] != "completed"
        ):
            raise HTTPException(403, "An agent can only resume a worker after its own successful source update.")
        if not requested and last_update and last_update["status"] == "pending":
            raise HTTPException(409, "Wait for the worker source update to finish before resuming scheduling.")
        changes = {"drain_requested": requested}
        if worker.source_update and worker.source_update.get("agent_run_id"):
            # Explicit scheduling changes consume the update's authority to release this drain.
            changes["source_update"] = {**worker.source_update, "agent_run_id": None}
        updated = await repo.update_worker(
            worker_id,
            changes,
            expected_source_update=worker.source_update,
            expected_drain_requested=worker.drain_requested,
        )
    if updated is None:
        raise HTTPException(409, "The worker or its source update changed. Check worker status and retry.")
    await audit_log(
        AuditEventType.CONFIG_CHANGED,
        f"Worker '{worker_id}' scheduling updated",
        actor_id=user.id,
        actor_username=user.username,
        actor_ip=get_client_ip(request),
        target_type="worker",
        target_id=worker_id,
        details={"drain_requested": requested},
    )
    if not requested and (manager := get_worker_manager()):
        await manager.dispatch_pending_jobs()
    return {"success": True, "worker_id": worker_id, "status": updated.scheduling_status.value}


@admin_router.post("/{worker_id}/token", response_model=TokenRotationResponse)
async def rotate_worker_token(
    worker_id: str,
    http_request: Request,
    user: Optional[User] = Depends(get_optional_user),
) -> TokenRotationResponse:
    """Generate new token for worker.

    Args:
        worker_id: The worker ID
        http_request: The HTTP request
        user: The authenticated user

    Returns:
        New token and connection command

    Raises:
        HTTPException: 403 if user lacks permission, 404 if worker not found
    """
    from ..services.worker_repository import get_worker_repository

    if not user or not user.has_permission("admin.workers"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied: admin.workers",
        )

    client_ip = get_client_ip(http_request)
    worker_repo = get_worker_repository()

    # Get worker
    worker = await worker_repo.get_worker(worker_id)
    if not worker:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Worker not found: {worker_id}",
        )

    # Generate new token
    token = generate_worker_token()
    token_hash = hash_token(token)

    command = await _enrollment_command(http_request, token, worker)
    # Update token
    await worker_repo.update_worker(worker_id, {"token_hash": token_hash})
    stream = worker_streams.pop(worker_id, None)
    if stream is not None:
        latency_test_workers.discard(worker_id)
        runtime_config_workers.discard(worker_id)
        manual_control_workers.discard(worker_id)
        dataset_config_workers.discard(worker_id)
        checkpoint_browsing_workers.discard(worker_id)
        stream.put_nowait(None)

    logger.info(
        "Worker %s token rotated by user %s from IP %s",
        worker_id,
        user.username if user else "system",
        client_ip,
    )

    # Emit audit event
    from ..services.cloud.audit import AuditEventType, audit_log

    await audit_log(
        AuditEventType.CONFIG_CHANGED,
        f"Worker '{worker_id}' token rotated",
        actor_id=user.id if user else None,
        actor_username=user.username if user else None,
        actor_ip=client_ip,
        target_type="worker",
        target_id=worker_id,
        details={"name": worker.name},
    )

    return TokenRotationResponse(
        worker_id=worker_id,
        token=token,
        connection_command=command,
    )
