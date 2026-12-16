"""Worker data models for GPU worker management."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Dict, Literal, Optional

from pydantic import BaseModel, Field


class WorkerLaunchInput(BaseModel):
    config_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    dataset_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None
    checkpoint_kind: Literal["none", "local", "unverifiable"]
    checkpoint_path_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None


class WorkerType(str, Enum):
    """Type of GPU worker."""

    EPHEMERAL = "ephemeral"  # Cloud-launched, shuts down after job
    PEER = "peer"  # Reports system metrics for one externally launched training node
    PERSISTENT = "persistent"  # Always-on, user-managed


class WorkerStatus(str, Enum):
    """Status of a GPU worker."""

    STARTING = "starting"  # A paid instance is starting, before agent registration
    STOPPING = "stopping"  # Waiting for the provider to confirm a stop
    CONNECTING = "connecting"  # Created but not yet registered
    IDLE = "idle"  # Ready to accept jobs
    BUSY = "busy"  # Currently running a job
    OFFLINE = "offline"  # Disconnected, may reconnect
    DRAINING = "draining"  # Ineligible for new assignments


@dataclass
class Worker:
    """A GPU worker that can execute training jobs.

    Workers are registered with the server and can execute training jobs.
    They can be ephemeral (cloud-launched, shut down after job) or persistent
    (always-on, user-managed).
    """

    worker_id: str
    name: str
    worker_type: WorkerType
    status: WorkerStatus
    token_hash: str  # SHA256 hash of worker token
    user_id: int  # Owner
    gpu_info: Dict[str, Any] = field(default_factory=dict)  # {"name": "A100", "vram_gb": 80, "count": 1}
    provider: Optional[str] = None  # "runpod", "vast", None for manual
    labels: Dict[str, str] = field(default_factory=dict)
    current_job_id: Optional[str] = None
    last_heartbeat: Optional[datetime] = None
    connected_at: Optional[datetime] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    system_sample: Optional[Dict[str, Any]] = None
    distributed_address_override: str | None = None
    gpu_ids: list[int] | None = None
    gpu_circuit_breaker_enabled: bool = True
    gpu_slowdown_polls: int = 1

    def gpu_breaker_options(self) -> dict[str, bool | int]:
        return {
            "gpu_circuit_breaker_enabled": self.gpu_circuit_breaker_enabled,
            "gpu_slowdown_polls": self.gpu_slowdown_polls,
        }

    drain_requested: bool = False
    revision: str | None = None
    session_id: str | None = None
    update_enabled: bool = False
    source_update: dict[str, Any] | None = None
    package_version: str | None = None
    code_revision: str | None = None
    power_session: dict | None = None
    vast_rental: dict | None = None
    bound_job_id: str | None = None
    transport: str = "inherit"

    def effective_transport(self, default_transport: str = "direct") -> str:
        """Resolve per-worker transport override against the platform default."""
        mode = (self.transport or "inherit").strip().lower()
        if mode in ("direct", "cloudflare"):
            return mode
        return "cloudflare" if (default_transport or "").strip().lower() == "cloudflare" else "direct"

    @property
    def stopping(self) -> bool:
        return bool(self.power_session and self.power_session["stopping"])

    def managed_vast_instance(self, user) -> str | None:
        if (
            self.provider == "vast"
            and self.persistent
            and user.id == self.user_id
            and user.has_permission("admin.workers")
            and "worker_pool" not in self.labels
        ):
            return self.labels.get("vast_instance")
        return None

    def on_demand_instance(self, user) -> str | None:
        if self.drain_requested or self.stopping or self.current_job_id:
            return None
        return self.managed_vast_instance(user)

    @property
    def lifetime_deadline(self) -> datetime | None:
        deadline = self.gpu_info.get("lifetime_deadline")
        return datetime.fromisoformat(deadline) if deadline else None

    def lifetime_elapsed(self, now: datetime) -> bool:
        deadline = self.lifetime_deadline
        return deadline is not None and now >= deadline

    @property
    def scheduling_status(self) -> WorkerStatus:
        if self.stopping:
            return WorkerStatus.STOPPING
        if self.drain_requested or (
            self.status in {WorkerStatus.IDLE, WorkerStatus.BUSY} and self.lifetime_elapsed(datetime.now(timezone.utc))
        ):
            return WorkerStatus.DRAINING
        return self.status

    def validate_gpu_ids(self, ids: list[int]) -> None:
        available = {device["index"] for device in self.gpu_info.get("devices", [])}
        if not set(ids) <= available:
            raise ValueError(f"Review the GPU assignment for {self.name} in GPU Workers. Some IDs are unavailable.")

    @property
    def distributed_address(self) -> str | None:
        """Rendezvous host used when this worker is selected as rank zero."""
        return self.distributed_address_override or self.gpu_info.get("distributed_address")

    @property
    def persistent(self) -> bool:
        """Check if this is a persistent worker."""
        return self.worker_type == WorkerType.PERSISTENT

    @property
    def is_job_bound(self) -> bool:
        """Whether this worker is reserved by the orchestrator for one job."""
        return self.bound_job_id is not None

    @property
    def multinode_gpus(self) -> int:
        info = self.gpu_info
        count = info.get("count")
        if (
            info.get("accelerator") == "cuda"
            and info.get("name")
            and self.distributed_address
            and isinstance(count, int)
            and count > 0
        ):
            return len(self.gpu_ids) if self.gpu_ids else count
        return 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "worker_id": self.worker_id,
            "name": self.name,
            "worker_type": self.worker_type.value,
            "status": self.status.value,
            "drain_requested": self.drain_requested,
            "revision": self.revision,
            "package_version": self.package_version,
            "code_revision": self.code_revision,
            "session_id": self.session_id,
            "update_enabled": self.update_enabled,
            "user_id": self.user_id,
            "gpu_info": self.gpu_info,
            "gpu_ids": self.gpu_ids,
            **self.gpu_breaker_options(),
            "distributed_address_override": self.distributed_address_override,
            "provider": self.provider,
            "labels": self.labels,
            "current_job_id": self.current_job_id,
            "bound_job_id": self.bound_job_id,
            "transport": self.transport,
            "last_heartbeat": self.last_heartbeat.isoformat() if self.last_heartbeat else None,
            "connected_at": self.connected_at.isoformat() if self.connected_at else None,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Worker":
        """Create from dictionary."""
        last_heartbeat = None
        if data.get("last_heartbeat"):
            try:
                last_heartbeat = datetime.fromisoformat(data["last_heartbeat"].replace("Z", "+00:00"))
            except (ValueError, TypeError):
                # Invalid timestamp format; leave as None
                pass

        connected_at = None
        if data.get("connected_at"):
            try:
                connected_at = datetime.fromisoformat(data["connected_at"].replace("Z", "+00:00"))
            except (ValueError, TypeError):
                # Invalid timestamp format; leave as None
                pass

        created_at = datetime.now(timezone.utc)
        if data.get("created_at"):
            try:
                created_at = datetime.fromisoformat(data["created_at"].replace("Z", "+00:00"))
            except (ValueError, TypeError):
                # Invalid timestamp format; use current time
                pass

        return cls(
            worker_id=data["worker_id"],
            name=data["name"],
            worker_type=WorkerType(data["worker_type"]),
            status=WorkerStatus(data["status"]),
            drain_requested=data.get("drain_requested", False),
            revision=data.get("revision"),
            package_version=data.get("package_version"),
            code_revision=data.get("code_revision"),
            session_id=data.get("session_id"),
            update_enabled=data.get("update_enabled", False),
            token_hash=data["token_hash"],
            user_id=data["user_id"],
            gpu_info=data.get("gpu_info", {}),
            gpu_ids=data.get("gpu_ids"),
            gpu_circuit_breaker_enabled=data.get("gpu_circuit_breaker_enabled", True),
            gpu_slowdown_polls=data.get("gpu_slowdown_polls", 1),
            distributed_address_override=data.get("distributed_address_override"),
            provider=data.get("provider"),
            labels=data.get("labels", {}),
            bound_job_id=data.get("bound_job_id"),
            current_job_id=data.get("current_job_id"),
            transport=data.get("transport") or "inherit",
            last_heartbeat=last_heartbeat,
            connected_at=connected_at,
            created_at=created_at,
        )
