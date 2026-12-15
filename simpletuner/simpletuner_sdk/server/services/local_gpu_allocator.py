"""GPU allocation tracking for local training jobs."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from .hardware_service import detect_gpu_inventory

if TYPE_CHECKING:
    from .cloud.base import UnifiedJob

logger = logging.getLogger(__name__)

# Singleton instance
_allocator_instance: Optional["LocalGPUAllocator"] = None


def dedupe_gpu_ids(gpu_ids: Optional[List[int]]) -> Optional[List[int]]:
    """Return GPU IDs with duplicates removed in their original order."""
    if not gpu_ids:
        return gpu_ids
    deduped = []
    seen = set()
    for gpu_id in gpu_ids:
        if gpu_id in seen:
            continue
        seen.add(gpu_id)
        deduped.append(gpu_id)
    return deduped


def get_gpu_allocator() -> "LocalGPUAllocator":
    """Get the singleton LocalGPUAllocator instance."""
    global _allocator_instance
    if _allocator_instance is None:
        _allocator_instance = LocalGPUAllocator()
    return _allocator_instance


def detached_training_state_file() -> Path:
    from .cloud.storage.base import get_default_config_dir

    return get_default_config_dir() / "detached-training.json"


async def terminate_local_jobs_for_shutdown() -> None:
    """Stop attached trainers and persist cancellations before the server exits."""
    from simpletuner.simpletuner_sdk import process_keeper

    from .cloud.storage.job_repository import get_job_repository

    for job_id, process in process_keeper.list_processes(include_detached=False).items():
        if not process["alive"]:
            continue
        try:
            if not await asyncio.to_thread(process_keeper.terminate_process, job_id):
                logger.warning("Could not stop local job %s during shutdown", job_id)
                continue
            await get_job_repository().update(
                job_id,
                {"status": "cancelled", "completed_at": datetime.now(timezone.utc).isoformat(), "allocated_gpus": None},
                expected_status="running",
            )
        except Exception:
            logger.exception("Failed to finalize local job %s during shutdown", job_id)


class LocalGPUAllocator:
    """Manages GPU allocation state for local training jobs.

    Thread-safe via JobRepository's SQLite WAL mode.
    GPU state is derived from running jobs with non-null allocated_gpus.
    """

    def __init__(self):
        self._job_repo = None
        self._reconciled = False

    async def reconcile_on_startup(self, max_entries: Optional[int] = None) -> Dict[str, int]:
        """Reconcile LOCAL jobs with actual process status.

        Called on startup to check running LOCAL jobs and handle orphaned ones:
        - Intentionally detached jobs are reattached using their saved IPC paths and process identity
        - Older jobs with only a live PID remain stoppable through Job Queue
        - Jobs with dead PIDs are marked as failed
        - Jobs without PIDs (legacy) are marked as failed

        Args:
            max_entries: Optional maximum number of running entries to check.
                When omitted, all running local jobs are reconciled.

        Returns:
            Counts of reattached, adopted, failed and untracked jobs.
        """
        stats = {"orphaned": 0, "adopted": 0, "no_pid": 0, "reattached": 0}

        if self._reconciled:
            return stats

        job_repo = self._get_job_repo()
        running_jobs = await job_repo.get_running_local_jobs()

        if not running_jobs:
            self._reconciled = True
            return stats

        jobs_to_check = running_jobs if max_entries is None else running_jobs[:max_entries]
        if max_entries is not None and len(running_jobs) > max_entries:
            logger.warning(
                "Found %d running local jobs, only checking first %d",
                len(running_jobs),
                max_entries,
            )

        boot_time = self._get_boot_time_utc()
        try:
            detached = json.loads(detached_training_state_file().read_text(encoding="utf-8"))
        except FileNotFoundError:
            detached = {}
        except (OSError, ValueError):
            logger.exception("Could not read local trainer recovery state")
            detached = {}
        if not isinstance(detached, dict):
            logger.error("Invalid local trainer recovery state")
            detached = {}

        for job in jobs_to_check:
            pid = (job.metadata or {}).get("pid")
            record = detached.get(job.job_id)
            if pid and isinstance(record, dict) and record.get("pid") == pid:
                if await self._recover_detached_job(job, record, stats):
                    continue

            started_at = self._parse_job_time(getattr(job, "started_at", None)) or self._parse_job_time(
                getattr(job, "created_at", None)
            )
            if boot_time and started_at and started_at < boot_time:
                await job_repo.mark_failed(
                    job.job_id,
                    "Process ended after system reboot",
                )
                await self.release(job.job_id)
                stats["orphaned"] += 1
                logger.info(
                    "Job %s marked as failed (started before system boot)",
                    job.job_id,
                )
                continue

            if pid:
                if self._is_process_alive(pid):
                    # Process still alive - mark as "adopted" (IPC broken but killable)
                    metadata = job.metadata.copy() if job.metadata else {}
                    metadata["orphaned"] = True  # IPC is broken
                    await job_repo.update(job.job_id, {"metadata": metadata})
                    stats["adopted"] += 1
                    logger.warning(
                        "Job %s adopted (PID %d alive, IPC broken)",
                        job.job_id,
                        pid,
                    )
                else:
                    # Process died - mark as failed
                    await job_repo.mark_failed(
                        job.job_id,
                        "Process crashed or killed (orphaned after restart)",
                    )
                    await self.release(job.job_id)
                    stats["orphaned"] += 1
                    logger.info(
                        "Job %s marked as failed (PID %d dead)",
                        job.job_id,
                        pid,
                    )
            else:
                # No PID stored - legacy entry, mark as failed
                await job_repo.mark_failed(
                    job.job_id,
                    "Job orphaned (no PID tracked)",
                )
                await self.release(job.job_id)
                stats["no_pid"] += 1
                logger.info(
                    "Job %s marked as failed (no PID tracked)",
                    job.job_id,
                )

        self._reconciled = True
        return stats

    async def _recover_detached_job(self, job: UnifiedJob, record: dict, stats: dict[str, int]) -> bool:
        from simpletuner.simpletuner_sdk import process_keeper
        from simpletuner.simpletuner_sdk.api_state import APIState

        from .training_service import run_trainer_job

        target = run_trainer_job
        if job.provider == "captionflow" or job.metadata.get("handler") == "captionflow":
            from .captionflow_job_service import run_captionflow_job

            target = run_captionflow_job

        job_repo = self._get_job_repo()
        try:
            result = process_keeper.reattach_training_process(job.job_id, record, target)
        except Exception:
            logger.exception("Could not reattach local job %s", job.job_id)
            return False

        if isinstance(result, process_keeper.TrainerProcess):
            await job_repo.update(job.job_id, {"metadata": {"orphaned": None, "pid": result.process.pid}})
            if target is run_trainer_job and APIState.get_state("current_job_id") is None:
                APIState.set_state("training_config", job.metadata.get("runtime_config") or {})
                APIState.set_state("current_job_id", job.job_id)
                APIState.set_state("training_status", "running")
            result.start_monitoring()
            stats["reattached"] += 1
        else:
            if result == "completed":
                await job_repo.mark_completed(job.job_id)
            elif result == "cancelled":
                await job_repo.mark_cancelled(job.job_id)
            else:
                await job_repo.mark_failed(job.job_id, "Detached training process exited without completing")
                stats["orphaned"] += 1
            await self.release(job.job_id)
        return True

    def _get_boot_time_utc(self) -> Optional[datetime]:
        """Best-effort system boot time in UTC."""
        try:
            import psutil  # type: ignore

            return datetime.fromtimestamp(psutil.boot_time(), timezone.utc)
        except Exception:
            pass

        if sys.platform.startswith("linux"):
            try:
                with open("/proc/uptime", "r", encoding="utf-8") as handle:
                    uptime_seconds = float(handle.readline().split()[0])
                return datetime.fromtimestamp(time.time() - uptime_seconds, timezone.utc)
            except Exception:
                return None

        return None

    @staticmethod
    def _parse_job_time(value: Optional[str]) -> Optional[datetime]:
        """Parse ISO timestamps from stored job fields."""
        if not value:
            return None
        try:
            cleaned = value[:-1] + "+00:00" if value.endswith("Z") else value
            parsed = datetime.fromisoformat(cleaned)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except Exception:
            return None

    def _is_process_alive(self, pid: int) -> bool:
        """Check if a process with given PID is still running.

        Args:
            pid: The process ID to check.

        Returns:
            True if the process exists and is running, False otherwise.
        """
        try:
            os.kill(pid, 0)  # Signal 0 = check if process exists
            return True
        except OSError:
            return False

    async def _reconcile_stale_entries(self, job_repo) -> int:
        """No-op: With unified JobRepository, there are no stale entries to reconcile.

        This method previously reconciled between separate QueueStore and JobStore.
        Now that they're merged, it's kept for API compatibility but does nothing.

        Returns:
            Always returns 0.
        """
        return 0

    def _get_job_repo(self):
        """Lazy-load job repository to avoid circular imports."""
        if self._job_repo is None:
            from .cloud.storage.job_repository import get_job_repository

            self._job_repo = get_job_repository()
        return self._job_repo

    async def get_allocated_gpus(self) -> Set[int]:
        """Get set of currently allocated GPU indices.

        Returns device indices from all running local jobs.
        """
        job_repo = self._get_job_repo()
        return await job_repo.get_allocated_gpus()

    async def get_available_gpus(self) -> List[int]:
        """Get list of available GPU indices.

        Returns GPUs that exist but are not currently allocated.
        """
        inventory = detect_gpu_inventory()
        all_gpus = [d["index"] for d in inventory.get("devices", [])]
        allocated = await self.get_allocated_gpus()
        return [gpu for gpu in all_gpus if gpu not in allocated]

    async def get_gpu_status(self) -> Dict[str, Any]:
        """Get comprehensive GPU allocation status.

        Returns:
            Dictionary with total_gpus, allocated_gpus, available_gpus,
            running_local_jobs, and GPU details.
        """
        inventory = detect_gpu_inventory()
        all_devices = inventory.get("devices", [])
        all_gpu_indices = [d["index"] for d in all_devices]

        job_repo = self._get_job_repo()

        # No-op: with unified store, no stale entries to reconcile
        await self._reconcile_stale_entries(job_repo)

        allocated = await job_repo.get_allocated_gpus()
        running_jobs = await job_repo.get_running_local_jobs()
        available = [gpu for gpu in all_gpu_indices if gpu not in allocated]

        # Build per-GPU status
        gpu_details = []
        for device in all_devices:
            idx = device["index"]
            job_id = None
            for job in running_jobs:
                if job.allocated_gpus and idx in job.allocated_gpus:
                    job_id = job.job_id
                    break
            gpu_details.append(
                {
                    "index": idx,
                    "name": device.get("name", f"GPU {idx}"),
                    "memory_gb": device.get("memory_gb"),
                    "allocated": idx in allocated,
                    "job_id": job_id,
                }
            )

        return {
            "total_gpus": len(all_devices),
            "allocated_gpus": sorted(allocated),
            "available_gpus": available,
            "running_local_jobs": len(running_jobs),
            "backend": inventory.get("backend", "cpu"),
            "devices": gpu_details,
        }

    async def can_allocate(
        self,
        required_count: int,
        preferred_gpus: Optional[List[int]] = None,
        any_gpu: bool = False,
        org_id: Optional[int] = None,
        for_approval: bool = False,
    ) -> Tuple[bool, List[int], str]:
        """Check if required GPUs can be allocated.

        Args:
            required_count: Number of GPUs needed (num_processes)
            preferred_gpus: Preferred device IDs (from config/Hardware page)
            any_gpu: If True, use any available GPUs if preferred are unavailable
            org_id: Organization ID for org-level quota checks
            for_approval: If True, job will be submitted for approval if over quota

        Returns:
            Tuple of (can_allocate, gpu_list, reason)
            - If for_approval is True and org quota exceeded, reason starts with "APPROVAL_REQUIRED:"
        """
        inventory = detect_gpu_inventory()
        all_gpus = set(d["index"] for d in inventory.get("devices", []))
        allocated = await self.get_allocated_gpus()
        available = sorted(gpu for gpu in all_gpus if gpu not in allocated)

        # Check concurrency limits
        from .webui_state import WebUIStateStore

        try:
            defaults = WebUIStateStore().load_defaults()
            max_gpus = getattr(defaults, "local_gpu_max_concurrent", None)
            max_jobs = getattr(defaults, "local_job_max_concurrent", 1) or 1
        except Exception:
            max_gpus = None
            max_jobs = 1

        job_repo = self._get_job_repo()
        running_count = await job_repo.count_running_local_jobs()

        if running_count >= max_jobs:
            return (
                False,
                [],
                f"Maximum concurrent local jobs ({max_jobs}) reached",
            )

        if max_gpus is not None:
            gpus_in_use = len(allocated)
            if gpus_in_use + required_count > max_gpus:
                return (
                    False,
                    [],
                    f"Would exceed GPU limit ({gpus_in_use + required_count} > {max_gpus})",
                )

        # Check org-level GPU quota
        if org_id is not None:
            org_quota_result = await self._check_org_gpu_quota(org_id, required_count, for_approval)
            if org_quota_result is not None:
                return org_quota_result

        # Check if we have enough GPUs
        if len(available) < required_count:
            return (
                False,
                [],
                f"Insufficient GPUs available ({len(available)} available, {required_count} required)",
            )

        # If preferred GPUs are specified, try to use them
        if preferred_gpus and not any_gpu:
            preferred_available = [gpu for gpu in preferred_gpus if gpu in available]
            if len(preferred_available) >= required_count:
                return (True, preferred_available[:required_count], "")
            elif len(preferred_available) < required_count:
                return (
                    False,
                    [],
                    f"Preferred GPUs {preferred_gpus} not fully available "
                    f"(only {preferred_available} available, need {required_count})",
                )

        # Use any available GPUs
        return (True, available[:required_count], "")

    async def _check_org_gpu_quota(
        self,
        org_id: int,
        required_count: int,
        for_approval: bool = False,
    ) -> Optional[Tuple[bool, List[int], str]]:
        """Check if org GPU quota allows allocation.

        Args:
            org_id: Organization ID
            required_count: Number of GPUs requested
            for_approval: If True, return approval-required message instead of blocking

        Returns:
            None if quota allows allocation, otherwise a (False, [], reason) tuple.
            If for_approval is True and overflow is allowed, reason starts with
            "APPROVAL_REQUIRED:" to signal the job should be queued for approval.
        """
        try:
            from .cloud.container import get_user_store

            user_store = get_user_store()

            # Get org's LOCAL_GPUS quota
            org_quotas = await user_store.get_org_quotas(org_id)
            local_gpu_quota = None
            for quota in org_quotas:
                if quota.quota_type.value == "local_gpus":
                    local_gpu_quota = quota
                    break

            if local_gpu_quota is None:
                # No org GPU quota set, allow
                return None

            # Get current org GPU usage
            job_repo = self._get_job_repo()
            org_gpu_usage = await job_repo.get_org_gpu_usage(org_id)

            if org_gpu_usage + required_count > local_gpu_quota.limit_value:
                # Would exceed org quota
                if for_approval:
                    # Check if org allows overflow approval
                    org = await user_store.get_organization(org_id)
                    if org and org.settings.get("allow_overflow_approval", False):
                        return (
                            False,
                            [],
                            f"APPROVAL_REQUIRED:Would exceed org GPU limit "
                            f"({org_gpu_usage + required_count} > {int(local_gpu_quota.limit_value)})",
                        )

                return (
                    False,
                    [],
                    f"Would exceed organization GPU limit "
                    f"({org_gpu_usage + required_count} > {int(local_gpu_quota.limit_value)})",
                )

            return None  # Quota allows allocation

        except Exception as exc:
            logger.warning("Failed to check org GPU quota: %s", exc)
            return False, [], "Unable to verify organization GPU limit"

    async def allocate(self, job_id: str, gpu_indices: List[int]) -> bool:
        """Record GPU allocation for a job.

        Updates the job's allocated_gpus field.
        """
        job_repo = self._get_job_repo()
        success = await job_repo.update_allocated_gpus(job_id, gpu_indices)
        if success:
            logger.info("Allocated GPUs %s to job %s", gpu_indices, job_id)
        return success

    async def release(self, job_id: str) -> bool:
        """Release GPUs when job completes/fails/cancels.

        Clears the allocated_gpus field in job.
        """
        job_repo = self._get_job_repo()
        success = await job_repo.update_allocated_gpus(job_id, None)
        if success:
            logger.info("Released GPUs for job %s", job_id)
        return success

    async def process_pending_jobs(self) -> List[str]:
        """Process pending local jobs and start those that can run.

        Returns list of job IDs that were started.
        """
        logger.info("process_pending_jobs called - checking for pending jobs")
        job_repo = self._get_job_repo()
        pending_jobs = await job_repo.get_pending_local_jobs()
        logger.info("Found %d pending local jobs", len(pending_jobs))
        started_jobs = []

        for job in pending_jobs:
            # Get any_gpu setting from metadata
            metadata = job.metadata or {}
            any_gpu = metadata.get("any_gpu", False)
            preferred_gpus = dedupe_gpu_ids(job.allocated_gpus) if not any_gpu else None
            if preferred_gpus and len(preferred_gpus) < job.num_processes:
                logger.warning(
                    "Queued job %s needs %d GPU(s), but only has preferred GPUs %s; " "falling back to any available GPUs",
                    job.job_id,
                    job.num_processes,
                    preferred_gpus,
                )
                preferred_gpus = None

            can_start, gpus, reason = await self.can_allocate(
                required_count=job.num_processes,
                preferred_gpus=preferred_gpus,
                any_gpu=any_gpu,
                org_id=job.org_id,
            )

            if can_start:
                # Allocate GPUs first - must succeed before marking running
                if not await self.allocate(job.job_id, gpus):
                    logger.error(
                        "Failed to allocate GPUs %s to job %s",
                        gpus,
                        job.job_id,
                    )
                    await job_repo.mark_failed(job.job_id, f"Failed to allocate GPUs {gpus}")
                    continue

                # Mark as running only after successful allocation
                await job_repo.mark_running(job.job_id)

                # Actually start the training job
                try:
                    await self._start_queued_job(job, gpus)
                    started_jobs.append(job.job_id)
                    logger.info(
                        "Started queued job %s with GPUs %s",
                        job.job_id,
                        gpus,
                    )
                except Exception as exc:
                    logger.error("Failed to start queued job %s: %s", job.job_id, exc)
                    # Release GPUs and mark as failed - ensure both happen
                    try:
                        await self.release(job.job_id)
                    except Exception as release_exc:
                        logger.error(
                            "Failed to release GPUs for job %s: %s",
                            job.job_id,
                            release_exc,
                        )
                    try:
                        await job_repo.mark_failed(job.job_id, f"Failed to start: {exc}")
                    except Exception as mark_exc:
                        logger.error(
                            "Failed to mark job %s as failed: %s",
                            job.job_id,
                            mark_exc,
                        )
            else:
                # Stop processing - jobs are ordered by priority
                logger.debug(
                    "Job %s cannot start: %s",
                    job.job_id,
                    reason,
                )
                break

        return started_jobs

    async def _start_queued_job(self, job: "UnifiedJob", gpus: List[int]) -> None:
        """Actually start a queued training job.

        Args:
            job: The UnifiedJob with job metadata.
            gpus: The GPUs allocated to this job.
        """
        from . import training_service

        metadata = job.metadata or {}
        runtime_config = metadata.get("runtime_config", {})

        if not runtime_config:
            raise ValueError("No runtime_config in job metadata")

        handler = metadata.get("handler")
        if handler == "captionflow":
            await self._start_captionflow_job(job, gpus, metadata)
            return

        # Update config with allocated GPUs and job ID
        runtime_config["accelerate_visible_devices"] = gpus
        runtime_config["--num_processes"] = len(gpus)
        runtime_config["__job_id__"] = job.job_id
        # Ensure the trainer surfaces configuration parsing errors instead of silently
        # falling back to config/config.json when launched from the WebUI.
        runtime_config["__skip_config_fallback__"] = True

        # Submit to process_keeper
        from simpletuner.simpletuner_sdk import process_keeper

        from .dataset_credentials import dataset_token_environment
        from .output_storage import output_credentials

        credentials = await dataset_token_environment(runtime_config, job.user_id)
        credentials.update(output_credentials(job.user_id, metadata.get("output_destination")))
        process_keeper.submit_job(
            job.job_id,
            training_service.run_trainer_job,
            runtime_config,
            credential_env={**credentials, "SIMPLETUNER_LOCAL_RUN_ID": job.job_id},
        )

        training_service.APIState.set_state("training_config", runtime_config)
        training_service.get_default_callback_service().register_local_start(job.job_id, job.config_name, job.user_id)

        # Store PID in job metadata for orphan detection on restart
        pid = process_keeper.get_process_pid(job.job_id)
        if pid:
            job_repo = self._get_job_repo()
            updated_metadata = metadata.copy()
            updated_metadata["pid"] = pid
            await job_repo.update(job.job_id, {"metadata": updated_metadata})
            logger.debug("Stored PID %d for job %s", pid, job.job_id)

        # Broadcast SSE event so UI updates in real-time
        try:
            from .sse_manager import get_sse_manager

            sse_manager = get_sse_manager()
            num_connections = len(sse_manager.connections) if hasattr(sse_manager, "connections") else "unknown"
            logger.info(
                "Broadcasting SSE event for queued job %s (connections: %s)",
                job.job_id,
                num_connections,
            )
            await sse_manager.broadcast(
                data={
                    "type": "training.status",
                    "status": "starting",
                    "job_id": job.job_id,
                    "config_name": job.config_name,
                    "allocated_gpus": gpus,
                    "message": f"Queued training job {job.job_id} starting",
                },
                event_type="training.status",
            )
            logger.info("SSE broadcast completed for job %s", job.job_id)
        except Exception as exc:
            logger.warning("Failed to broadcast SSE event for queued job: %s", exc, exc_info=True)

    async def _start_captionflow_job(self, job: "UnifiedJob", gpus: List[int], metadata: Dict[str, Any]) -> None:
        """Start a queued CaptionFlow job."""
        from simpletuner.simpletuner_sdk import process_keeper

        from .captionflow_job_service import run_captionflow_job

        runtime_config = metadata.get("runtime_config", {})
        if not runtime_config:
            raise ValueError("No runtime_config in captioning job metadata")

        runtime_config["allocated_gpus"] = gpus
        runtime_config["worker_count"] = len(gpus)
        runtime_config["__job_id__"] = job.job_id

        process_keeper.submit_job(job.job_id, run_captionflow_job, runtime_config)

        pid = process_keeper.get_process_pid(job.job_id)
        if pid:
            job_repo = self._get_job_repo()
            updated_metadata = metadata.copy()
            updated_metadata["runtime_config"] = runtime_config
            updated_metadata["pid"] = pid
            await job_repo.update(job.job_id, {"metadata": updated_metadata})

        try:
            from .sse_manager import get_sse_manager

            await get_sse_manager().broadcast(
                data={
                    "type": "captioning.status",
                    "status": "starting",
                    "job_id": job.job_id,
                    "config_name": job.config_name,
                    "allocated_gpus": gpus,
                    "message": f"Queued CaptionFlow job {job.job_id} starting",
                },
                event_type="captioning.status",
            )
        except Exception as exc:
            logger.warning("Failed to broadcast SSE event for queued CaptionFlow job: %s", exc, exc_info=True)
