"""Manage deployment, configuration, and health of the Cloudflare Durable Objects relay."""

from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx

from simpletuner.cloudflare_relay import RELAY_WORKER_SCRIPT

from .cloud.async_job_store import AsyncJobStore
from .cloud.auth import UserStore
from .cloud.auth.credential_encryption import decrypt_credential, encrypt_credential
from .cloudflare_config import PROVIDER_ID
from .cloudflare_tunnel import CloudflareDenied, TunnelError, api_request

RELAY_CREDENTIAL_PROVIDER = "cloudflare_relay"
ORCHESTRATOR_TOKEN_KEY = "orchestrator_token"
WORKER_SECRET_KEY = "worker_secret"
DEFAULT_SCRIPT_NAME = "simpletuner-relay"
SCRIPT_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
BUCKET_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$")
COMPATIBILITY_DATE = "2026-10-01"


def normalize_relay_url(value: str) -> str:
    candidate = value.strip().rstrip("/")
    parsed = urlparse(candidate)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Relay URL must be an HTTPS URL without credentials, query parameters, or fragments.")
    return candidate


def normalize_script_name(value: str | None) -> str:
    candidate = (value or DEFAULT_SCRIPT_NAME).strip().lower()
    if not SCRIPT_NAME_PATTERN.fullmatch(candidate):
        raise ValueError("Worker script name must use lowercase letters, digits, and hyphens (1-63 characters).")
    return candidate


def normalize_bucket_name(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    candidate = value.strip().lower()
    if not BUCKET_NAME_PATTERN.fullmatch(candidate):
        raise ValueError("R2 bucket name must be 3-63 lowercase letters, digits, or hyphens.")
    return candidate


async def get_relay_tokens(user_id: int, user_store: UserStore | None = None) -> tuple[str | None, str | None]:
    vault = user_store or UserStore()
    orch_enc = await vault.get_provider_credential(user_id, RELAY_CREDENTIAL_PROVIDER, ORCHESTRATOR_TOKEN_KEY)
    worker_enc = await vault.get_provider_credential(user_id, RELAY_CREDENTIAL_PROVIDER, WORKER_SECRET_KEY)
    orch = decrypt_credential(orch_enc) if orch_enc else None
    worker = decrypt_credential(worker_enc) if worker_enc else None
    return orch, worker


async def save_relay_tokens(
    user_id: int,
    orchestrator_token: str,
    worker_secret: str,
    user_store: UserStore | None = None,
) -> None:
    vault = user_store or UserStore()
    await vault.set_provider_credential(
        user_id, RELAY_CREDENTIAL_PROVIDER, ORCHESTRATOR_TOKEN_KEY, encrypt_credential(orchestrator_token)
    )
    await vault.set_provider_credential(
        user_id, RELAY_CREDENTIAL_PROVIDER, WORKER_SECRET_KEY, encrypt_credential(worker_secret)
    )


async def delete_relay_tokens(user_id: int, user_store: UserStore | None = None) -> None:
    vault = user_store or UserStore()
    await vault.delete_provider_credential(user_id, RELAY_CREDENTIAL_PROVIDER, ORCHESTRATOR_TOKEN_KEY)
    await vault.delete_provider_credential(user_id, RELAY_CREDENTIAL_PROVIDER, WORKER_SECRET_KEY)


async def get_relay_state(
    store: AsyncJobStore, user_id: int | None = None, user_store: UserStore | None = None
) -> dict[str, Any]:
    raw = await store.get_provider_config(PROVIDER_ID)
    url = raw.get("relay_url")
    owner_user_id = raw.get("relay_owner_user_id")
    token_user_id = user_id if user_id is not None else owner_user_id
    has_tokens = False
    if token_user_id is not None:
        orch, worker = await get_relay_tokens(token_user_id, user_store=user_store)
        has_tokens = bool(orch and worker)
    return {
        "configured": bool(url and has_tokens),
        "url": url,
        "script_name": raw.get("relay_script_name") or DEFAULT_SCRIPT_NAME,
        "bucket": raw.get("relay_bucket"),
        "status": raw.get("relay_status") or ("configured" if url else "not_deployed"),
        "deployed_at": raw.get("relay_deployed_at"),
        "has_tokens": has_tokens,
        "owner_user_id": owner_user_id,
    }


async def get_relay_connection_config(
    store: AsyncJobStore,
    *,
    user_id: int | None = None,
    user_store: UserStore | None = None,
) -> dict[str, Any] | None:
    """Return relay URL and tokens for orchestrator bridge / worker onboarding, or None."""
    raw = await store.get_provider_config(PROVIDER_ID)
    url = raw.get("relay_url")
    if not url:
        return None
    owner_user_id = user_id if user_id is not None else raw.get("relay_owner_user_id")
    if owner_user_id is None:
        return None
    orch, worker = await get_relay_tokens(owner_user_id, user_store=user_store)
    if not orch or not worker:
        return None
    return {
        "url": url.rstrip("/"),
        "orchestrator_token": orch,
        "worker_secret": worker,
        "bucket": raw.get("relay_bucket"),
        "script_name": raw.get("relay_script_name") or DEFAULT_SCRIPT_NAME,
        "owner_user_id": owner_user_id,
    }


def _build_worker_metadata(
    *,
    script_name: str,
    bucket_name: str | None,
    orchestrator_token: str,
    worker_secret: str,
    first_deploy: bool,
) -> dict[str, Any]:
    bindings: list[dict[str, Any]] = [
        {"type": "durable_object_namespace", "name": "WORKER_POOL", "class_name": "WorkerPoolDO"},
        {"type": "durable_object_namespace", "name": "JOB_STATE", "class_name": "JobDO"},
        {"type": "secret_text", "name": "ORCHESTRATOR_TOKEN", "text": orchestrator_token},
        {"type": "secret_text", "name": "WORKER_SECRET", "text": worker_secret},
    ]
    if bucket_name:
        bindings.append({"type": "r2_bucket", "name": "ARTIFACTS", "bucket_name": bucket_name})

    metadata: dict[str, Any] = {
        "main_module": "index.js",
        "compatibility_date": COMPATIBILITY_DATE,
        "bindings": bindings,
    }
    if first_deploy:
        metadata["migrations"] = {
            "new_tag": "v1",
            "new_sqlite_classes": ["WorkerPoolDO", "JobDO"],
        }
    return metadata


async def deploy_relay_worker(
    client: httpx.AsyncClient,
    account_id: str,
    *,
    script_name: str | None = None,
    bucket_name: str | None = None,
    orchestrator_token: str | None = None,
    worker_secret: str | None = None,
    first_deploy: bool = True,
) -> dict[str, Any]:
    """Upload the packaged Relay Worker + SQLite Durable Objects via Cloudflare Workers API."""
    name = normalize_script_name(script_name)
    bucket = normalize_bucket_name(bucket_name)
    orch_token = orchestrator_token or secrets.token_urlsafe(32)
    wrk_secret = worker_secret or secrets.token_urlsafe(32)
    source = RELAY_WORKER_SCRIPT.read_bytes()

    metadata = _build_worker_metadata(
        script_name=name,
        bucket_name=bucket,
        orchestrator_token=orch_token,
        worker_secret=wrk_secret,
        first_deploy=first_deploy,
    )

    files = {
        "metadata": (None, json.dumps(metadata), "application/json"),
        "index.js": ("index.js", source, "application/javascript+module"),
    }
    await api_request(client, "PUT", f"accounts/{account_id}/workers/scripts/{name}", files=files)
    await api_request(client, "POST", f"accounts/{account_id}/workers/scripts/{name}/subdomain", json={"enabled": True})
    subdomain_resp = await api_request(client, "GET", f"accounts/{account_id}/workers/subdomain")
    subdomain = (subdomain_resp.get("result") or {}).get("subdomain")
    if not subdomain:
        raise TunnelError("Cloudflare account does not have an active workers.dev subdomain configured.")
    relay_url = f"https://{name}.{subdomain}.workers.dev"
    return {
        "url": relay_url,
        "script_name": name,
        "bucket": bucket,
        "orchestrator_token": orch_token,
        "worker_secret": wrk_secret,
        "deployed_at": datetime.now(timezone.utc).isoformat(),
    }


async def save_relay_config(
    store: AsyncJobStore,
    user_id: int,
    *,
    url: str,
    script_name: str | None = None,
    bucket: str | None = None,
    orchestrator_token: str,
    worker_secret: str,
    status: str = "active",
    deployed_at: str | None = None,
    user_store: UserStore | None = None,
) -> dict[str, Any]:
    clean_url = normalize_relay_url(url)
    clean_script = normalize_script_name(script_name)
    clean_bucket = normalize_bucket_name(bucket)
    await save_relay_tokens(user_id, orchestrator_token, worker_secret, user_store=user_store)
    current = await store.get_provider_config(PROVIDER_ID)
    merged = {
        **current,
        "relay_url": clean_url,
        "relay_script_name": clean_script,
        "relay_bucket": clean_bucket,
        "relay_status": status,
        "relay_deployed_at": deployed_at or current.get("relay_deployed_at"),
        "relay_owner_user_id": user_id,
    }
    await store.save_provider_config(PROVIDER_ID, merged)
    return await get_relay_state(store, user_id=user_id, user_store=user_store)


async def clear_relay_config(store: AsyncJobStore, user_id: int, user_store: UserStore | None = None) -> dict[str, Any]:
    await delete_relay_tokens(user_id, user_store=user_store)
    current = await store.get_provider_config(PROVIDER_ID)
    for key in (
        "relay_url",
        "relay_script_name",
        "relay_bucket",
        "relay_status",
        "relay_deployed_at",
        "relay_owner_user_id",
    ):
        current.pop(key, None)
    await store.save_provider_config(PROVIDER_ID, current)
    return await get_relay_state(store, user_id=user_id, user_store=user_store)


async def check_relay_health(
    relay_url: str,
    orchestrator_token: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    base_url = normalize_relay_url(relay_url)
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=10.0)
    try:
        health_resp = await http.get(f"{base_url}/health")
        health_resp.raise_for_status()
        health = health_resp.json()
        if not health.get("ok"):
            return {"healthy": False, "detail": "Relay health endpoint did not report ok."}

        workers_resp = await http.get(
            f"{base_url}/api/workers",
            headers={"X-Orchestrator-Token": orchestrator_token},
        )
        if workers_resp.status_code in (401, 403):
            return {"healthy": False, "detail": "Relay rejected the orchestrator token."}
        workers_resp.raise_for_status()
        workers_data = workers_resp.json()
        workers = workers_data.get("workers") or []
        connected = sum(1 for item in workers if item.get("connected"))
        orchestrators = workers_data.get("orchestrators_connected", 0)
        missing = []
        if health.get("version") != "2":
            missing.append("relay protocol v2 (redeploy the relay)")
        if not orchestrators:
            missing.append("orchestrator connection")
        if not connected:
            missing.append("connected worker")
        if not health.get("r2_bound"):
            missing.append("R2 binding")
        return {
            "healthy": not missing,
            "reachable": True,
            "detail": "Missing " + ", ".join(missing) if missing else None,
            "version": health.get("version"),
            "r2_bound": bool(health.get("r2_bound")),
            "workers_total": len(workers),
            "workers_connected": connected,
            "orchestrators_connected": workers_data.get("orchestrators_connected", 0),
        }
    except (httpx.HTTPError, ValueError, CloudflareDenied) as exc:
        return {"healthy": False, "detail": f"Could not reach relay ({type(exc).__name__})."}
    finally:
        if owns_client:
            await http.aclose()
