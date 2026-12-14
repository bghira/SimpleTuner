"""Job submission service for cloud training.

Handles the business logic of submitting jobs to cloud providers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from simpletuner.helpers.publishing.hub_destination import HubModelDestination

from .base import CloudJobStatus, JobType, UnifiedJob
from .credential_resolver import get_credential_resolver
from .factory import ProviderFactory
from .spending import BudgetDenied

if TYPE_CHECKING:
    from .async_job_store import AsyncJobStore
    from .base import CloudJobInfo
    from .cloud_upload_service import CloudUploadService

logger = logging.getLogger(__name__)


@dataclass
class SubmissionContext:
    """Context for a job submission request."""

    config: Dict[str, Any]
    dataloader_config: List[Dict[str, Any]]
    config_name: Optional[str] = None
    provider: str = "replicate"

    # User context
    user_id: Optional[int] = None
    client_ip: Optional[str] = None

    # Options
    webhook_url: Optional[str] = None
    tracker_run_name: Optional[str] = None
    snapshot_name: Optional[str] = None
    snapshot_message: Optional[str] = None
    upload_id: Optional[str] = None
    idempotency_key: Optional[str] = None
    hardware_profile: Optional[str] = None

    approved: bool = False
    provider_attempted: bool = False
    rate: Optional[float] = None
    estimate: Optional[float] = None

    # Quota tracking
    reservation_id: Optional[str] = None
    quota_warnings: List[str] = field(default_factory=list)

    @property
    def tracker_metadata(self) -> Dict[str, str]:
        metadata = {}
        project = self.config.get("--tracker_project_name") or self.config.get("tracker_project_name")
        if project:
            metadata["tracker_project_name"] = project
        if self.tracker_run_name:
            metadata["tracker_run_name"] = self.tracker_run_name
        return metadata


@dataclass
class SubmissionResult:
    """Result of a job submission."""

    success: bool
    job_id: Optional[str] = None
    status: Optional[str] = None
    error: Optional[str] = None
    data_uploaded: bool = False
    cost_limit_warning: Optional[str] = None
    quota_warnings: List[str] = field(default_factory=list)
    idempotent_hit: bool = False


@dataclass
class _UploadResult:
    """Internal result of data upload handling."""

    uploaded: bool = False
    data_url: Optional[str] = None
    error: Optional[str] = None


class JobSubmissionService:
    """Service for submitting training jobs to cloud providers."""

    def __init__(self, store: "AsyncJobStore"):
        self.store = store

    async def quote(self, ctx: SubmissionContext):
        """Pin the same profile and estimate for approval, reservation and launch."""
        from .replicate_client import profile_rate
        from .replicate_profiles import normalize_replicate_hardware_profile

        if ctx.provider != "replicate":
            ctx.estimate = 0
            return
        config = await self.store.get_provider_config(ctx.provider)
        ctx.hardware_profile = normalize_replicate_hardware_profile(ctx.hardware_profile or config.get("hardware_profile"))
        ctx.rate = profile_rate(ctx.hardware_profile, config.get("hardware_info", {}))
        duration = await self.store.average_prediction_duration(ctx.provider, ctx.hardware_profile)
        ctx.estimate = ctx.rate * (duration or 60)
        return duration

    async def submit(
        self,
        ctx: SubmissionContext,
        progress_callback: Optional[Callable[[str, int, int, str], None]] = None,
    ) -> SubmissionResult:
        """Submit a training job to a cloud provider.

        Args:
            ctx: Submission context with all required parameters
            progress_callback: Optional callback for upload progress

        Returns:
            SubmissionResult with success status and job details
        """
        from .circuit_breaker import get_circuit_breaker

        # Get provider client
        try:
            client = ProviderFactory.get_provider(ctx.provider)
        except ValueError:
            return SubmissionResult(success=False, error=f"Unknown provider: {ctx.provider}")

        # Check circuit breaker
        circuit = None
        try:
            circuit = await get_circuit_breaker(ctx.provider)
            if not await circuit.can_execute():
                return SubmissionResult(
                    success=False,
                    error=f"Provider '{ctx.provider}' is temporarily unavailable. Please try again later.",
                )
        except Exception as exc:
            logger.debug("Circuit breaker check failed (continuing): %s", exc)

        # Build snapshot metadata
        snapshot_metadata = await self._build_snapshot_metadata(ctx)

        # Prepare upload job entry if local data is present
        upload_id = ctx.upload_id or str(uuid.uuid4())
        ctx.upload_id = upload_id
        upload_job_id: Optional[str] = None
        from .cloud_upload_service import CloudUploadService, ReplicateUploadBackend

        credential = None
        if ctx.provider == "replicate" and ctx.user_id is not None:
            credential = await get_credential_resolver().resolve_replicate_credential(ctx.user_id)
            if not credential:
                return SubmissionResult(success=False, error="No effective Replicate credential. Check My API Credentials.")

        from ..output_storage import apply_output_default, output_credentials

        config = dict(ctx.config)
        try:
            destination = apply_output_default(config, ctx.user_id, ctx.provider, uuid.uuid4().hex)
            delivery = output_credentials(ctx.user_id, destination)
            if destination:
                if destination["kind"] == "return" and not ctx.webhook_url:
                    raise ValueError("Returning Replicate outputs requires a public webhook URL.")
                ctx.tracker_metadata["output_destination"] = destination
            hub_destination, hf_token = await self._prepare_hub_publishing(config)
            if hf_token is None and ctx.provider == "replicate" and ctx.user_id is not None:
                hf_token = await get_credential_resolver().get_worker_hf_token(ctx.user_id)
        except ValueError as exc:
            return SubmissionResult(success=False, error=str(exc))
        local_output_url, upload_token = self._setup_publishing_config(config, ctx.webhook_url)

        backend = ReplicateUploadBackend(api_token=credential.token) if credential else None
        upload_service = CloudUploadService(backend=backend)
        if upload_service.has_local_data(ctx.dataloader_config):
            upload_job_id = upload_id
            await self._create_upload_job(ctx, upload_job_id, snapshot_metadata)

        # Handle data upload if needed
        upload_result = await self._handle_data_upload(ctx, upload_service, upload_id, progress_callback, upload_job_id)
        if upload_result.error:
            return SubmissionResult(success=False, error=upload_result.error)
        data_url = upload_result.data_url
        data_uploaded = upload_result.uploaded
        if upload_job_id:
            cancelled_job = await self.store.get_job(upload_job_id)
            if cancelled_job and cancelled_job.status == CloudJobStatus.CANCELLED.value:
                return SubmissionResult(success=False, error="Job cancelled during upload")

        # Load lycoris config if specified
        lycoris_config_data = self._load_lycoris_config(config)

        # Apply provider-specific settings
        provider_config = await self.store.get_provider_config(ctx.provider)
        if ctx.provider == "replicate" and hasattr(client, "_version"):
            version_override = provider_config.get("version_override")
            client._version = version_override or None
        if ctx.estimate is None:
            await self.quote(ctx)

        try:
            async with self.store.spending.authorize(ctx.provider, ctx.user_id, ctx.estimate, approved=ctx.approved) as hold:
                ctx.provider_attempted = True
                try:
                    cloud_job = await client.run_job(
                        config=config,
                        dataloader=ctx.dataloader_config,
                        data_archive_url=data_url,
                        webhook_url=ctx.webhook_url,
                        hf_token=hf_token,
                        **({"output_credentials": delivery} if delivery else {}),
                        hub_model_id=hub_destination.repo_id if hub_destination else None,
                        lycoris_config=lycoris_config_data,
                        hardware_profile=ctx.hardware_profile,
                        **({"credential": credential} if credential else {}),
                    )
                    if circuit:
                        await circuit.record_success()
                except Exception as provider_exc:
                    if circuit:
                        await circuit.record_failure(provider_exc)
                    logger.error("Failed to submit job to %s: %s", ctx.provider, provider_exc, exc_info=True)
                    if upload_job_id:
                        await self._mark_upload_job_failed(upload_job_id, str(provider_exc))
                    return SubmissionResult(success=False, error=str(provider_exc))

                if ctx.provider == "replicate":
                    cloud_job.metadata.update(usd_per_second=ctx.rate, budget_usd=hold.amount)
                cloud_job.output_url = (
                    local_output_url or cloud_job.output_url or (hub_destination.url if hub_destination else None)
                )
                job_id_for_tracking = cloud_job.job_id
                if upload_job_id:
                    job_id_for_tracking = upload_job_id
                    await self._update_upload_job_from_provider(
                        upload_job_id,
                        cloud_job,
                        ctx,
                        snapshot_metadata,
                        upload_token,
                    )
                else:
                    # Build unified job and store it
                    unified_job = UnifiedJob.from_cloud_job(cloud_job)
                    unified_job.config_name = ctx.config_name

                    if ctx.user_id:
                        unified_job.user_id = ctx.user_id
                    if upload_token:
                        unified_job.upload_token = upload_token
                    if snapshot_metadata:
                        unified_job.metadata["snapshot"] = snapshot_metadata
                    unified_job.metadata.update(ctx.tracker_metadata)
                    if ctx.hardware_profile:
                        unified_job.metadata["hardware_profile"] = ctx.hardware_profile

                    await self.store.add_job(unified_job)

        except BudgetDenied as exc:
            if upload_job_id:
                await self._mark_upload_job_failed(upload_job_id, str(exc))
            return SubmissionResult(success=False, error=str(exc))

        # Enqueue the job for processing
        await self._enqueue_job(
            job_id=job_id_for_tracking,
            user_id=ctx.user_id,
            provider=ctx.provider,
            config_name=ctx.config_name,
        )

        logger.info("Submitted job to %s: %s", ctx.provider, cloud_job.job_id)

        return SubmissionResult(
            success=True,
            job_id=job_id_for_tracking,
            status=cloud_job.status.value,
            data_uploaded=data_uploaded,
            quota_warnings=ctx.quota_warnings,
            cost_limit_warning=hold.warning,
        )

    async def _handle_data_upload(
        self,
        ctx: SubmissionContext,
        upload_service: CloudUploadService,
        upload_id: str,
        progress_callback: Optional[Callable[[str, int, int, str], None]] = None,
        upload_job_id: Optional[str] = None,
    ) -> _UploadResult:
        """Handle local data packaging and upload if needed.

        Args:
            ctx: Submission context
            upload_id: Unique ID for this upload
            progress_callback: Optional callback for progress updates

        Returns:
            _UploadResult with upload status, URL, or error
        """

        if not upload_service.has_local_data(ctx.dataloader_config):
            return _UploadResult(uploaded=False, data_url=None)

        logger.info("Packaging and uploading local data...")

        def detailed_progress_callback(stage: str, current: int, total: int, message: str) -> None:
            self.store.update_upload_progress(
                upload_id=upload_id, stage=stage, current=current, total=total, message=message
            )
            if progress_callback:
                progress_callback(stage, current, total, message)

        try:
            self.store.update_upload_progress(
                upload_id=upload_id, stage="scanning", current=0, total=1, message="Scanning files..."
            )
            data_url = await upload_service.package_and_upload(
                ctx.dataloader_config, detailed_progress_callback=detailed_progress_callback
            )
            logger.info("Data uploaded successfully: %s", data_url)
            self.store.update_upload_progress(
                upload_id=upload_id, stage="complete", current=100, total=100, message="Upload complete", done=True
            )
            return _UploadResult(uploaded=True, data_url=data_url)

        except Exception as upload_exc:
            logger.error("Failed to upload data: %s", upload_exc)
            self.store.update_upload_progress(
                upload_id=upload_id, stage="error", current=0, total=100, error=str(upload_exc)
            )
            if upload_job_id:
                await self._mark_upload_job_failed(upload_job_id, str(upload_exc))
            return _UploadResult(uploaded=False, error=f"Failed to upload data: {upload_exc}")

    async def _create_upload_job(
        self,
        ctx: SubmissionContext,
        job_id: str,
        snapshot_metadata: Dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        metadata: Dict[str, Any] = {"upload_id": job_id}
        if snapshot_metadata:
            metadata["snapshot"] = snapshot_metadata
        metadata.update(ctx.tracker_metadata)
        if ctx.hardware_profile:
            metadata["hardware_profile"] = ctx.hardware_profile

        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.CLOUD,
            provider=ctx.provider,
            status=CloudJobStatus.UPLOADING.value,
            config_name=ctx.config_name,
            created_at=now,
            user_id=ctx.user_id,
            metadata=metadata,
        )
        await self.store.add_job(job)

    async def _update_upload_job_from_provider(
        self,
        job_id: str,
        cloud_job: CloudJobInfo,
        ctx: SubmissionContext,
        snapshot_metadata: Dict[str, Any],
        upload_token: Optional[str],
    ) -> None:
        metadata = dict(cloud_job.metadata or {})
        metadata.setdefault("prediction_id", cloud_job.job_id)
        if snapshot_metadata:
            metadata["snapshot"] = snapshot_metadata
        metadata.update(ctx.tracker_metadata)
        if ctx.upload_id:
            metadata["upload_id"] = ctx.upload_id
        if ctx.hardware_profile:
            metadata["hardware_profile"] = ctx.hardware_profile

        updates: Dict[str, Any] = {
            "status": cloud_job.status.value,
            "provider": cloud_job.provider,
            "config_name": ctx.config_name,
            "started_at": cloud_job.started_at,
            "completed_at": cloud_job.completed_at,
            "cost_usd": cloud_job.cost_usd,
            "hardware_type": cloud_job.hardware_type,
            "error_message": cloud_job.error_message,
            "metadata": metadata,
        }
        if upload_token:
            updates["upload_token"] = upload_token
        if cloud_job.output_url:
            updates["output_url"] = cloud_job.output_url

        await self.store.update_job(job_id, updates)

    async def _mark_upload_job_failed(self, job_id: str, error: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        await self.store.update_job(
            job_id,
            {
                "status": CloudJobStatus.FAILED.value,
                "error_message": error,
                "completed_at": now,
            },
        )

    async def _enqueue_job(
        self,
        job_id: str,
        user_id: Optional[int],
        provider: str,
        config_name: Optional[str],
    ) -> None:
        """Add a submitted job to the queue for tracking and scheduling.

        The queue tracks job status, handles concurrency limits, and enables
        scheduling features even in single-user mode (e.g., overnight runs).
        """
        try:
            from .background_tasks import get_queue_scheduler

            scheduler = get_queue_scheduler()
            if scheduler is None:
                # Queue not started yet (e.g., during early startup)
                logger.debug("Queue scheduler not available, skipping enqueue for %s", job_id)
                return

            # Get user levels for priority determination
            user_levels = None
            if user_id:
                try:
                    from .auth.user_store import UserStore

                    user_store = UserStore()
                    user = await user_store.get_user(user_id)
                    if user:
                        user_levels = [level.name for level in user.levels]
                except Exception:
                    pass

            await scheduler.enqueue_job(
                job_id=job_id,
                user_id=user_id,
                provider=provider,
                config_name=config_name,
                user_levels=user_levels,
            )
            logger.debug("Enqueued job %s", job_id)

        except Exception as exc:
            # Don't fail the submission if enqueue fails
            logger.warning("Failed to enqueue job %s: %s", job_id, exc)

    async def _build_snapshot_metadata(self, ctx: SubmissionContext) -> Dict[str, Any]:
        """Build git snapshot metadata for the job."""
        from ..git_config_service import GIT_CONFIG_SERVICE, GitConfigError

        snapshot_metadata: Dict[str, Any] = {}
        try:
            head_info = GIT_CONFIG_SERVICE.get_head_info(config_type="model")
            if head_info.repo_present:
                if head_info.is_dirty:
                    snapshot_name = ctx.snapshot_name or ctx.tracker_run_name
                    auto_generated = not snapshot_name
                    if auto_generated:
                        snapshot_name = f"env-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
                    commit_message = ctx.snapshot_message or f"pre-submit: {snapshot_name}"

                    try:
                        commit_result = GIT_CONFIG_SERVICE.snapshot_directory(
                            message=commit_message,
                            config_type="model",
                            include_untracked=True,
                        )
                        snapshot_metadata = {
                            "commit": commit_result.get("commit"),
                            "abbrev": commit_result.get("abbrev"),
                            "name": snapshot_name,
                            "auto_generated": auto_generated,
                            "message": commit_message,
                            "branch": head_info.branch,
                            "was_dirty": commit_result.get("was_dirty", True),
                        }
                        logger.info("Created pre-submit snapshot: %s", commit_result.get("abbrev"))
                    except GitConfigError as exc:
                        logger.warning("Failed to create snapshot: %s", exc.message)
                        snapshot_metadata = {"error": exc.message, "branch": head_info.branch}
                else:
                    snapshot_metadata = {
                        "commit": head_info.commit,
                        "abbrev": head_info.abbrev,
                        "name": ctx.snapshot_name or ctx.tracker_run_name,
                        "branch": head_info.branch,
                        "was_dirty": False,
                    }
        except Exception as exc:
            logger.warning("Git snapshot check failed: %s", exc)

        return snapshot_metadata

    async def _prepare_hub_publishing(self, config: Dict[str, Any]) -> tuple[HubModelDestination | None, str | None]:
        """Pin the Hub repository in the submitted config using its publishing token."""
        push_to_hub = config.get("push_to_hub", config.get("--push_to_hub", False))
        if isinstance(push_to_hub, str):
            push_to_hub = push_to_hub.strip().lower() in ("true", "1", "yes", "on")
        if "push_to_hub" in config or "--push_to_hub" in config:
            config.pop("push_to_hub", None)
            config["--push_to_hub"] = bool(push_to_hub)
        if not push_to_hub:
            return None, None

        hf_token = self._get_hf_token()
        if not hf_token:
            raise ValueError("Hugging Face publishing requires an access token.")
        repo_id = (
            config.get("hub_model_id")
            or config.get("--hub_model_id")
            or config.get("tracker_project_name")
            or config.get("--tracker_project_name")
        )
        if not repo_id:
            raise ValueError("Set a Hugging Face model repository for publishing.")

        destination = await asyncio.to_thread(HubModelDestination.resolve, repo_id, token=hf_token)
        config.pop("hub_model_id", None)
        config["--hub_model_id"] = destination.repo_id
        return destination, hf_token

    def _setup_publishing_config(
        self, config: Dict[str, Any], webhook_url: Optional[str]
    ) -> tuple[Optional[str], Optional[str]]:
        """Setup publishing config based on webhook URL.

        Returns:
            Tuple of (local_output_url, upload_token)
        """
        import secrets

        from ...routes.cloud.helpers import get_local_upload_dir
        from .local_delivery import orchestrator_destination

        if (
            not webhook_url
            or config.get("--push_to_hub")
            or config.get("publishing_config")
            or config.get("--publishing_config")
        ):
            return None, None

        token = secrets.token_urlsafe(32)
        prefix = uuid.uuid4().hex
        destination = orchestrator_destination(webhook_url, prefix, token)
        config["publishing_config"] = [destination]
        config.pop("output_dir", None)
        config.pop("--output_dir", None)
        return str(get_local_upload_dir() / destination["bucket"] / prefix), token

    def _get_hf_token(self) -> Optional[str]:
        """Get the token sent to the provider for Hub publishing."""
        import os

        for env_key in (
            "HF_TOKEN",
            "HUGGINGFACE_HUB_TOKEN",
            "HUGGINGFACEHUB_API_TOKEN",
            "HF_API_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
        ):
            token = os.environ.get(env_key)
            if token:
                return token

        from huggingface_hub import get_token as hf_get_token

        token = hf_get_token()
        if token:
            return token

        token_path = Path.home() / ".cache" / "huggingface" / "token"
        if token_path.exists():
            return token_path.read_text().strip()

        return None

    def _load_lycoris_config(self, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Load lycoris config if specified."""
        from ..webui_state import WebUIStateStore

        lycoris_config_path = config.get("lycoris_config") or config.get("--lycoris_config")
        if not lycoris_config_path:
            return None

        try:
            lycoris_defaults = WebUIStateStore().load_defaults()
            lycoris_path = Path(lycoris_config_path).expanduser()
            if not lycoris_path.is_absolute() and lycoris_defaults.configs_dir:
                lycoris_path = Path(lycoris_defaults.configs_dir).expanduser() / lycoris_config_path
            if lycoris_path.exists():
                with open(lycoris_path, "r") as f:
                    data = json.load(f)
                logger.info("Loaded lycoris config from: %s", lycoris_path)
                return data
            else:
                logger.warning("Lycoris config file not found: %s", lycoris_config_path)
        except Exception as exc:
            logger.warning("Failed to load lycoris config: %s", exc)

        return None
