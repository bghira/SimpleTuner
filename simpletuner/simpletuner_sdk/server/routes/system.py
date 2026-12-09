"""System status API endpoints."""

import asyncio
import logging
import os
import signal
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from pydantic import BaseModel, SecretStr

from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import AuthContext, get_auth_context, get_current_user
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.maintenance_service import MAINTENANCE_SERVICE, MaintenanceServiceError
from simpletuner.simpletuner_sdk.server.services.system_status_service import SystemStatusService

router = APIRouter(prefix="/api/system", tags=["system"])
_service = SystemStatusService()
logger = logging.getLogger("SimpleTunerSystemRoutes")

_SHUTDOWN_IN_PROGRESS = False
_SHUTDOWN_DELAY_SECONDS = 0.75


class RemoteAccessOptions(BaseModel):
    enabled: bool
    hostname: str = ""
    zone: Optional[str] = None
    token: Optional[SecretStr] = None
    remember: bool = False


@router.get("/remote-access/probe")
async def probe_remote_access(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return {"instance": request.app.state.remote_access.nonce}


@router.get("/remote-access")
async def remote_access_status(request: Request, auth: AuthContext = Depends(get_auth_context)):
    auth.require_permission("admin.config")
    return request.app.state.remote_access.status()


class CloudflareInspection(BaseModel):
    token: SecretStr
    zone: Optional[str] = None


async def _remote_access_admin(request: Request):
    request.scope["remote_access_auth_required"] = True
    auth = await get_auth_context(request)
    auth.require_permission("admin.config")
    if not auth.user.is_active or not (auth.session_id or auth.api_key) or auth.user.username == "local":
        raise HTTPException(403, "Complete first-admin setup and sign in to manage remote access.")
    return auth


@router.post("/remote-access/install")
async def install_connector(request: Request, auth: AuthContext = Depends(_remote_access_admin)):
    from ..services.external_dependency import InstallError

    service = request.app.state.remote_access
    try:
        await service.cloudflared.install()
    except (InstallError, OSError) as exc:
        message = str(exc) if isinstance(exc, InstallError) else "Could not run the package manager."
        raise HTTPException(409, message) from None
    return service.status()


class CloudflareReadOptions(BaseModel):
    token: Optional[SecretStr] = None


async def cloudflare_account(
    request: Request, options: CloudflareReadOptions, auth: AuthContext = Depends(_remote_access_admin)
):
    from ..services.cloudflare_tunnel import CloudflareDenied, TunnelError

    try:
        async with request.app.state.remote_access.account_api(
            options.token.get_secret_value() if options.token else None
        ) as account:
            yield account
    except CloudflareDenied as error:
        raise HTTPException(403, str(error)) from None
    except TunnelError as error:
        raise HTTPException(409, str(error)) from None


@router.post("/remote-access/r2-buckets")
async def r2_buckets(
    account=Depends(cloudflare_account), jurisdiction: Literal["default", "eu", "us", "fedramp"] = "default"
):
    from ..services.cloudflare_r2 import list_buckets

    return await list_buckets(*account, jurisdiction)


@router.post("/remote-access/inspect")
async def inspect_cloudflare_token(options: CloudflareInspection, auth: AuthContext = Depends(_remote_access_admin)):
    from ..services.cloudflare_tunnel import TunnelError, api_client, inspect_token

    try:
        async with api_client(options.token.get_secret_value()) as client:
            return await inspect_token(client, options.zone)
    except TunnelError as error:
        raise HTTPException(409, str(error)) from None


@router.post("/remote-access/access-check")
async def remote_access_check(
    request: Request, options: CloudflareReadOptions, auth: AuthContext = Depends(_remote_access_admin)
):
    from ..services.cloudflare_access import check_access
    from ..services.cloudflare_tunnel import TunnelError

    try:
        return await check_access(
            request.app.state.remote_access, options.token.get_secret_value() if options.token else None
        )
    except TunnelError as error:
        raise HTTPException(409, str(error)) from None


@router.post("/remote-access/diagnostics")
async def remote_access_diagnostics(
    request: Request, options: CloudflareReadOptions, auth: AuthContext = Depends(_remote_access_admin)
):
    from ..services.cloudflare_diagnostics import diagnose
    from ..services.cloudflare_tunnel import TunnelError

    try:
        return await diagnose(request.app.state.remote_access, options.token.get_secret_value() if options.token else None)
    except TunnelError as error:
        raise HTTPException(409, str(error)) from None


@router.put("/remote-access")
async def configure_remote_access(
    options: RemoteAccessOptions, request: Request, auth: AuthContext = Depends(_remote_access_admin)
):
    from ..services.cloudflare_tunnel import TunnelError

    service = request.app.state.remote_access
    try:
        await service.configure(
            enabled=options.enabled,
            hostname=options.hostname,
            zone=options.zone,
            token=options.token.get_secret_value() if options.token else None,
            remember=options.remember,
            user_id=auth.user.id,
        )
    except TunnelError as error:
        raise HTTPException(409, str(error)) from None
    return service.status()


class ShutdownOptions(BaseModel):
    stop_worker_jobs: bool = False
    stop_local_jobs: bool = True


def _coerce_pid(value: Optional[str]) -> Optional[int]:
    if not value:
        return None
    try:
        pid = int(str(value))
    except (TypeError, ValueError):
        return None
    if pid <= 1:
        return None
    return pid


async def _terminate_training_processes() -> int:
    """Attempt to terminate all tracked training processes."""
    try:
        from simpletuner.simpletuner_sdk import process_keeper  # Imported lazily to avoid circular deps
    except Exception as exc:  # pragma: no cover - defensive in case module import fails
        logger.debug("process_keeper import failed during shutdown: %s", exc)
        return 0

    try:
        processes = process_keeper.list_processes() or {}
    except Exception as exc:  # pragma: no cover - best effort logging
        logger.warning("Unable to list training processes while shutting down: %s", exc)
        return 0

    terminated = 0
    for job_id, process in processes.items():
        if not process["alive"]:
            continue
        try:
            if await asyncio.to_thread(process_keeper.terminate_process, job_id):
                terminated += 1
        except Exception as exc:  # pragma: no cover - terminating should not crash shutdown
            logger.warning("Failed to terminate training job %s: %s", job_id, exc)
    return terminated


def _signal_process_exit() -> None:
    """Signal running processes (including reload supervisors) to exit, then hard-exit."""
    pid = os.getpid()
    target_pids = set()

    root_pid = _coerce_pid(os.environ.get("SIMPLETUNER_SERVER_ROOT_PID"))
    if root_pid:
        target_pids.add(root_pid)

    managed_parent_pid = _coerce_pid(os.environ.get("SIMPLETUNER_SERVER_PARENT_PID"))
    if managed_parent_pid:
        target_pids.add(managed_parent_pid)

    if root_pid and root_pid == os.getppid():
        target_pids.add(root_pid)

    try:
        import multiprocessing

        parent_proc = multiprocessing.parent_process()
    except Exception:  # pragma: no cover - best effort reflection
        parent_proc = None

    if parent_proc and parent_proc.pid and parent_proc.pid > 1:
        target_pids.add(parent_proc.pid)
    if parent_proc and parent_proc.pid and parent_proc.pid > 1:
        target_pids.add(parent_proc.pid)

    # Never send a signal to the current worker via os.kill; we'll exit via os._exit below.
    if pid in target_pids:
        target_pids.remove(pid)

    sent_signal = False
    for target_pid in list(target_pids):
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                os.kill(target_pid, sig)
                sent_signal = True
                break
            except Exception as exc:  # pragma: no cover - best effort logging
                logger.debug("Sending %s to pid %s failed: %s", sig_name, target_pid, exc)
                continue

    if target_pids and not sent_signal:
        logger.warning("Unable to deliver shutdown signals to parent processes; forcing exit")

    if parent_proc:
        try:
            parent_proc.terminate()
        except Exception:  # pragma: no cover - best effort logging
            logger.debug("Unable to terminate parent process via multiprocessing API", exc_info=True)

    # Finally exit the current worker immediately regardless of outstanding ASGI tasks.
    os._exit(0)


async def _initiate_shutdown_sequence(options: ShutdownOptions, delay_seconds: float = _SHUTDOWN_DELAY_SECONDS) -> None:
    """Background task that handles graceful shutdown."""
    logger.info("Shutdown requested via API; beginning graceful termination.")
    if options.stop_local_jobs:
        terminated = await _terminate_training_processes()
        if terminated:
            logger.info("Requested termination for %s training process(es) before shutdown.", terminated)

    await asyncio.sleep(max(delay_seconds, 0.1))
    _signal_process_exit()


@router.get("/status")
async def get_system_status(include_allocation: bool = False, _user: User = Depends(get_current_user)) -> dict:
    """Return current system load, memory usage, and GPU utilisation.

    Args:
        include_allocation: If True, include GPU allocation info for local training jobs.
    """
    status = _service.get_status()

    if include_allocation:
        try:
            from simpletuner.simpletuner_sdk.server.services.local_gpu_allocator import get_gpu_allocator

            allocator = get_gpu_allocator()
            gpu_status = await allocator.get_gpu_status()
            status["gpu_allocation"] = {
                "allocated_gpus": gpu_status.get("allocated_gpus", []),
                "available_gpus": gpu_status.get("available_gpus", []),
                "running_local_jobs": gpu_status.get("running_local_jobs", 0),
                "devices": gpu_status.get("devices", []),
            }
        except Exception as exc:
            logger.debug("Failed to get GPU allocation status: %s", exc)
            status["gpu_allocation"] = None

    return status


@router.post("/maintenance/clear-fsdp-block-cache")
async def clear_fsdp_block_cache(_user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Clear cached FSDP detection metadata."""
    try:
        return MAINTENANCE_SERVICE.clear_fsdp_block_cache()
    except MaintenanceServiceError as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=exc.message) from exc


@router.post("/maintenance/clear-deepspeed-offload")
async def clear_deepspeed_offload(
    payload: Optional[Dict[str, Any]] = None, _user: User = Depends(get_current_user)
) -> Dict[str, Any]:
    """Delete DeepSpeed NVMe offload cache directories."""
    config_name = None
    if isinstance(payload, dict):
        config_name = payload.get("config") or payload.get("config_name")
    try:
        return MAINTENANCE_SERVICE.clear_deepspeed_offload_cache(config_name=config_name)
    except MaintenanceServiceError as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc


@router.post("/shutdown")
async def shutdown_simpletuner(
    request: Request,
    background_tasks: BackgroundTasks,
    options: ShutdownOptions | None = None,
    user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Schedule a graceful shutdown of the SimpleTuner process."""
    global _SHUTDOWN_IN_PROGRESS
    if _SHUTDOWN_IN_PROGRESS:
        return {"status": "shutting_down", "message": "Shutdown already in progress."}

    if "simpletuner_agent_run" in request.scope:
        if options and (options.stop_worker_jobs or options.stop_local_jobs):
            raise HTTPException(403, "Agent shutdown must preserve active training jobs")
        options = ShutdownOptions(stop_local_jobs=False, stop_worker_jobs=False)
    options = options or ShutdownOptions()
    if options.stop_worker_jobs and not user.has_permission("job.cancel.all"):
        raise HTTPException(
            status_code=403, detail="Stopping worker jobs at shutdown requires permission to cancel all jobs."
        )

    from simpletuner.simpletuner_sdk import process_keeper
    from simpletuner.simpletuner_sdk.server.services.local_gpu_allocator import detached_training_state_file
    from simpletuner.simpletuner_sdk.server.services.worker_manager import (
        WorkerShutdownError,
        cancel_worker_jobs_for_shutdown,
    )

    _SHUTDOWN_IN_PROGRESS = True
    try:
        if options.stop_worker_jobs:
            await cancel_worker_jobs_for_shutdown()
        if not options.stop_local_jobs:
            await asyncio.to_thread(process_keeper.detach_training_processes, detached_training_state_file())
    except WorkerShutdownError as exc:
        _SHUTDOWN_IN_PROGRESS = False
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        _SHUTDOWN_IN_PROGRESS = False
        logger.exception("Unable to prepare jobs for shutdown")
        raise HTTPException(status_code=503, detail="Could not prepare the selected jobs for shutdown.") from exc
    background_tasks.add_task(_initiate_shutdown_sequence, options)

    return {
        "status": "shutting_down",
        "message": "SimpleTuner is shutting down.",
    }
