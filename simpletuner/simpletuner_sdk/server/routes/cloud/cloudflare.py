"""Cloudflare platform configuration routes for the Cloud dashboard."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ...services.cloud.auth import User, require_permission
from ...services.cloud.auth.middleware import AuthContext, get_auth_context
from ...services.cloudflare_config import (
    WorkerTransport,
    delete_account_credential,
    get_cloudflare_config,
    get_saved_account_credential,
    probe_account_capabilities,
    resolve_cloudflare_api,
    save_account_credential,
    save_cloudflare_config,
    verify_cloudflare_account,
)
from ...services.cloudflare_relay import (
    check_relay_health,
    clear_relay_config,
    deploy_relay_worker,
    get_relay_state,
    get_relay_tokens,
    save_relay_config,
)
from ...services.cloudflare_tunnel import CloudflareDenied, TunnelError
from ...services.output_storage import OutputStore
from ...services.worker_repository import get_worker_repository
from ._shared import get_job_store

check_cloud_access = require_permission("api.access")
manage_cloudflare = require_permission("admin.config")
router = APIRouter(prefix="/providers/cloudflare", dependencies=[Depends(check_cloud_access)])


class CloudflareAccountPayload(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    account_id: str = Field(pattern=r"^[0-9a-fA-F]{32}$")
    token: SecretStr = Field(min_length=1)


class CloudflareTransportPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    default_worker_transport: WorkerTransport


class CloudflareRelayDeployPayload(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    script_name: str = Field(default="simpletuner-relay", pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    bucket: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$")


class CloudflareRelayManualPayload(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    url: str = Field(min_length=1)
    orchestrator_token: SecretStr = Field(min_length=1)
    worker_secret: SecretStr = Field(min_length=1)
    bucket: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$")


def _r2_targets_for_user(user_id: int) -> list[dict[str, Any]]:
    settings = OutputStore().read(user_id)
    return [
        {
            "name": dest.name,
            "bucket": dest.bucket,
            "path": dest.path,
            "jurisdiction": dest.r2_jurisdiction,
            "checkpoints": dest.checkpoints,
            "validations": dest.validations,
        }
        for dest in settings.destinations
        if dest.r2_jurisdiction
    ]


async def _worker_summary() -> dict[str, int]:
    workers = await get_worker_repository().list_workers()
    counts = {"total": len(workers), "direct": 0, "cloudflare": 0, "inherit": 0}
    for worker in workers:
        transport = getattr(worker, "transport", "direct") or "direct"
        if transport in counts:
            counts[transport] += 1
        else:
            counts["direct"] += 1
    return counts


@router.get("/settings")
async def get_cloudflare_settings(request: Request, auth: AuthContext = Depends(get_auth_context)) -> dict[str, Any]:
    store = get_job_store()
    config = await get_cloudflare_config(store)
    saved = await get_saved_account_credential(auth.user.id)
    remote = getattr(request.app.state, "remote_access", None)
    remote_status = remote.status() if remote is not None else None
    remote_account = (
        remote.config.get("account")
        if remote is not None and remote.config.get("owner") == auth.user.id and remote.config.get("remembered")
        else None
    )

    if saved is not None:
        account_id = saved[0]
        credential_source: str | None = "saved"
    elif remote_account:
        account_id = remote_account
        credential_source = "remote_access"
    else:
        account_id = config["account_id"]
        credential_source = None

    relay_state = await get_relay_state(store, user_id=auth.user.id)
    from ...services.cloudflare_relay_bridge import get_cloudflare_relay_bridge

    relay_state["bridge"] = get_cloudflare_relay_bridge().status_snapshot()

    return {
        "configured": credential_source is not None,
        "account_id": account_id,
        "credential_source": credential_source,
        "default_worker_transport": config["default_worker_transport"],
        "relay": relay_state,
        "remote_access": remote_status,
        "r2_targets": _r2_targets_for_user(auth.user.id),
        "worker_summary": await _worker_summary(),
        "can_manage_transport": auth.has_permission("admin.config"),
    }


@router.put("/account")
async def connect_cloudflare_account(
    payload: CloudflareAccountPayload,
    user: User = Depends(check_cloud_access),
) -> dict[str, Any]:
    account_id = payload.account_id.lower()
    token = payload.token.get_secret_value().strip()
    try:
        verified = await verify_cloudflare_account(account_id, token)
    except CloudflareDenied as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    except TunnelError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    await save_account_credential(user.id, account_id, token)
    store = get_job_store()
    await save_cloudflare_config(store, {"account_id": account_id})
    return {
        "success": True,
        "account_id": verified["account_id"],
        "capabilities": verified["capabilities"],
        "credential_source": "saved",
    }


@router.delete("/account")
async def disconnect_cloudflare_account(user: User = Depends(check_cloud_access)) -> dict[str, Any]:
    deleted = await delete_account_credential(user.id)
    store = get_job_store()
    await save_cloudflare_config(store, {"account_id": None})
    return {"success": True, "deleted": deleted}


@router.post("/test-access")
async def test_cloudflare_access(request: Request, user: User = Depends(check_cloud_access)) -> dict[str, Any]:
    remote = getattr(request.app.state, "remote_access", None)
    try:
        async with resolve_cloudflare_api(user.id, remote_access=remote) as (client, account_id, source):
            capabilities = await probe_account_capabilities(client, account_id)
    except CloudflareDenied as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    except TunnelError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None

    reachable = any(state == "available" for state in capabilities.values())
    return {
        "success": reachable,
        "account_id": account_id,
        "credential_source": source,
        "capabilities": capabilities,
    }


@router.put("/transport")
async def update_default_worker_transport(
    payload: CloudflareTransportPayload,
    user: User = Depends(manage_cloudflare),
) -> dict[str, Any]:
    store = get_job_store()
    updated = await save_cloudflare_config(store, {"default_worker_transport": payload.default_worker_transport})
    await store.log_audit_event(
        action="cloudflare.transport_default.updated",
        provider="cloudflare",
        details={"default_worker_transport": updated["default_worker_transport"]},
        user_id=str(user.id),
    )
    return {
        "success": True,
        "default_worker_transport": updated["default_worker_transport"],
        "message": (
            "New workers and workers set to inherit will use this transport on their next idle connection. "
            "Active workers are not interrupted."
        ),
    }


@router.post("/relay/deploy")
async def deploy_cloudflare_relay(
    payload: CloudflareRelayDeployPayload,
    request: Request,
    user: User = Depends(manage_cloudflare),
) -> dict[str, Any]:
    store = get_job_store()
    existing_state = await get_relay_state(store, user_id=user.id)
    existing_orch, existing_worker = await get_relay_tokens(user.id)
    remote = getattr(request.app.state, "remote_access", None)
    try:
        async with resolve_cloudflare_api(user.id, remote_access=remote) as (client, account_id, _source):
            deployed = await deploy_relay_worker(
                client,
                account_id,
                script_name=payload.script_name,
                bucket_name=payload.bucket,
                orchestrator_token=existing_orch,
                worker_secret=existing_worker,
                first_deploy=not bool(existing_state.get("deployed_at")),
            )
    except CloudflareDenied as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    except TunnelError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    relay_state = await save_relay_config(
        store,
        user.id,
        url=deployed["url"],
        script_name=deployed["script_name"],
        bucket=deployed["bucket"],
        orchestrator_token=deployed["orchestrator_token"],
        worker_secret=deployed["worker_secret"],
        status="active",
        deployed_at=deployed["deployed_at"],
    )
    await store.log_audit_event(
        action="cloudflare.relay.deployed",
        provider="cloudflare",
        details={"script_name": relay_state["script_name"], "url": relay_state["url"], "bucket": relay_state["bucket"]},
        user_id=str(user.id),
    )
    from ...services.cloudflare_relay_bridge import refresh_cloudflare_relay_bridge

    await refresh_cloudflare_relay_bridge()
    return {"success": True, "relay": relay_state}


@router.put("/relay")
async def configure_cloudflare_relay(
    payload: CloudflareRelayManualPayload,
    user: User = Depends(manage_cloudflare),
) -> dict[str, Any]:
    store = get_job_store()
    try:
        relay_state = await save_relay_config(
            store,
            user.id,
            url=payload.url,
            bucket=payload.bucket,
            orchestrator_token=payload.orchestrator_token.get_secret_value().strip(),
            worker_secret=payload.worker_secret.get_secret_value().strip(),
            status="configured",
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    await store.log_audit_event(
        action="cloudflare.relay.configured",
        provider="cloudflare",
        details={"url": relay_state["url"], "bucket": relay_state["bucket"]},
        user_id=str(user.id),
    )
    from ...services.cloudflare_relay_bridge import refresh_cloudflare_relay_bridge

    await refresh_cloudflare_relay_bridge()
    return {"success": True, "relay": relay_state}


@router.post("/relay/health")
async def test_cloudflare_relay_health(user: User = Depends(check_cloud_access)) -> dict[str, Any]:
    store = get_job_store()
    state = await get_relay_state(store, user_id=user.id)
    orch_token, _ = await get_relay_tokens(user.id)
    if not state.get("url") or not orch_token:
        raise HTTPException(status_code=409, detail="Deploy or configure a Cloudflare relay first.")
    health = await check_relay_health(state["url"], orch_token)
    return {"url": state["url"], **health}


@router.post("/relay/rotate-tokens")
async def rotate_cloudflare_relay_tokens(
    request: Request,
    user: User = Depends(manage_cloudflare),
) -> dict[str, Any]:
    store = get_job_store()
    state = await get_relay_state(store, user_id=user.id)
    if not state.get("deployed_at"):
        raise HTTPException(
            status_code=409,
            detail="Token rotation via API requires a Cloudflare-deployed relay. For wrangler-deployed relays, update secrets via wrangler and save them here.",
        )
    remote = getattr(request.app.state, "remote_access", None)
    try:
        async with resolve_cloudflare_api(user.id, remote_access=remote) as (client, account_id, _source):
            deployed = await deploy_relay_worker(
                client,
                account_id,
                script_name=state["script_name"],
                bucket_name=state.get("bucket"),
                orchestrator_token=None,
                worker_secret=None,
                first_deploy=False,
            )
    except CloudflareDenied as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    except TunnelError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    relay_state = await save_relay_config(
        store,
        user.id,
        url=deployed["url"],
        script_name=deployed["script_name"],
        bucket=deployed["bucket"],
        orchestrator_token=deployed["orchestrator_token"],
        worker_secret=deployed["worker_secret"],
        status="active",
        deployed_at=deployed["deployed_at"],
    )
    await store.log_audit_event(
        action="cloudflare.relay.tokens_rotated",
        provider="cloudflare",
        details={"script_name": relay_state["script_name"], "url": relay_state["url"]},
        user_id=str(user.id),
    )
    from ...services.cloudflare_relay_bridge import refresh_cloudflare_relay_bridge

    await refresh_cloudflare_relay_bridge()
    return {"success": True, "relay": relay_state}


@router.delete("/relay")
async def disconnect_cloudflare_relay(user: User = Depends(manage_cloudflare)) -> dict[str, Any]:
    store = get_job_store()
    relay_state = await clear_relay_config(store, user.id)
    await store.log_audit_event(
        action="cloudflare.relay.disconnected",
        provider="cloudflare",
        user_id=str(user.id),
    )
    from ...services.cloudflare_relay_bridge import stop_cloudflare_relay_bridge

    await stop_cloudflare_relay_bridge()
    return {"success": True, "relay": relay_state}
