"""Manage deployment, configuration, and health of the Cloudflare Durable Objects relay."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import aiohttp
import httpx
from botocore.exceptions import BotoCoreError
from fastapi import HTTPException
from yarl import URL

from simpletuner.cloudflare_relay import RELAY_WORKER_SCRIPT

from .cloud.async_job_store import AsyncJobStore
from .cloud.auth import UserStore
from .cloud.auth.credential_encryption import decrypt_credential, encrypt_credential
from .cloudflare_config import PROVIDER_ID
from .cloudflare_r2 import Jurisdiction
from .cloudflare_tunnel import CloudflareDenied, TunnelError, api_request

RELAY_CREDENTIAL_PROVIDER = "cloudflare_relay"
ORCHESTRATOR_TOKEN_KEY = "orchestrator_token"
WORKER_SECRET_KEY = "worker_secret"
DEFAULT_SCRIPT_NAME = "simpletuner-relay"
SCRIPT_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
BUCKET_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$")
COMPATIBILITY_DATE = "2026-10-01"
RELAY_OBJECTS = {"WORKER_POOL": "WorkerPoolDO", "JOB_STATE": "JobDO"}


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
    has_tokens = False
    if owner_user_id is not None and user_id in (None, owner_user_id):
        orch, worker = await get_relay_tokens(owner_user_id, user_store=user_store)
        has_tokens = bool(orch and worker)
    return {
        "configured": bool(url and has_tokens),
        "url": url,
        "script_name": raw.get("relay_script_name") or DEFAULT_SCRIPT_NAME,
        "bucket": raw.get("relay_bucket"),
        "jurisdiction": raw.get("relay_jurisdiction"),
        "status": raw.get("relay_status") or ("configured" if url else "not_deployed"),
        "deployed_at": raw.get("relay_deployed_at") if raw.get("relay_status") == "active" else None,
        "account_id": raw.get("relay_account_id"),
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
        "account_id": raw.get("relay_account_id"),
        "bucket": raw.get("relay_bucket"),
        "jurisdiction": raw.get("relay_jurisdiction"),
        "script_name": raw.get("relay_script_name") or DEFAULT_SCRIPT_NAME,
        "owner_user_id": owner_user_id,
    }


def _build_worker_metadata(
    *,
    bucket_name: str | None,
    orchestrator_token: str,
    worker_secret: str,
    first_deploy: bool,
    jurisdiction: Jurisdiction,
) -> dict[str, Any]:
    bindings = [{"type": "durable_object_namespace", "name": key, "class_name": name} for key, name in RELAY_OBJECTS.items()]
    bindings.extend(
        [
            {"type": "secret_text", "name": "ORCHESTRATOR_TOKEN", "text": orchestrator_token},
            {"type": "secret_text", "name": "WORKER_SECRET", "text": worker_secret},
        ]
    )
    if bucket_name:
        r2 = {"type": "r2_bucket", "name": "ARTIFACTS", "bucket_name": bucket_name}
        if jurisdiction != "default":
            r2["jurisdiction"] = jurisdiction
        bindings.append(r2)

    metadata: dict[str, Any] = {
        "main_module": "index.js",
        "compatibility_date": COMPATIBILITY_DATE,
        "bindings": bindings,
    }
    if first_deploy:
        metadata["migrations"] = {
            "new_tag": "v1",
            "new_sqlite_classes": list(RELAY_OBJECTS.values()),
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
    jurisdiction: Jurisdiction = "default",
    previous_url: str | None = None,
    rotate: bool = False,
) -> dict[str, Any]:
    """Upload the packaged Relay Worker + SQLite Durable Objects via Cloudflare Workers API."""
    name = normalize_script_name(script_name)
    bucket = normalize_bucket_name(bucket_name)
    workers = f"accounts/{account_id}/workers"
    response = await api_request(client, "GET", f"{workers}/subdomain")
    subdomain = (response.get("result") or {}).get("subdomain")
    if not subdomain:
        raise TunnelError("Cloudflare account does not have an active workers.dev subdomain configured.")
    relay_url = f"https://{name}.{subdomain}.workers.dev"
    if rotate and previous_url != relay_url:
        raise TunnelError("Reconnect the Cloudflare account that owns this relay before rotating tokens.")

    scripts = (await api_request(client, "GET", f"{workers}/scripts"))["result"]
    exists = any(script["id"] == name for script in scripts)
    if exists:
        settings = (await api_request(client, "GET", f"{workers}/scripts/{name}/settings"))["result"]
        objects = {b["name"]: b.get("class_name") for b in settings["bindings"] if b["type"] == "durable_object_namespace"}
        if objects != RELAY_OBJECTS:
            raise TunnelError("Another Worker uses this script name. Choose a different name for the relay.")
    elif rotate:
        raise TunnelError("The relay Worker is missing. Deploy it again before rotating tokens.")

    if rotate or not exists or previous_url != relay_url:
        orchestrator_token = worker_secret = None
    orch_token = orchestrator_token or secrets.token_urlsafe(32)
    wrk_secret = worker_secret or secrets.token_urlsafe(32)
    source = RELAY_WORKER_SCRIPT.read_bytes()

    metadata = _build_worker_metadata(
        bucket_name=bucket,
        orchestrator_token=orch_token,
        worker_secret=wrk_secret,
        first_deploy=not exists,
        jurisdiction=jurisdiction,
    )

    files = {
        "metadata": (None, json.dumps(metadata), "application/json"),
        "index.js": ("index.js", source, "application/javascript+module"),
    }
    await api_request(client, "PUT", f"{workers}/scripts/{name}", files=files)
    if not rotate:
        await api_request(client, "POST", f"{workers}/scripts/{name}/subdomain", json={"enabled": True})
    return {
        "account_id": account_id,
        "jurisdiction": jurisdiction if bucket else None,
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
    account_id: str | None = None,
    jurisdiction: Jurisdiction | None = None,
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
        "relay_deployed_at": deployed_at,
        "relay_account_id": account_id,
        "relay_jurisdiction": jurisdiction,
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
        "relay_account_id",
        "relay_jurisdiction",
        "relay_owner_user_id",
    ):
        current.pop(key, None)
    await store.save_provider_config(PROVIDER_ID, current)
    return await get_relay_state(store, user_id=user_id, user_store=user_store)


async def _probe_relay(base_url: str, token: str, user_id: int, workers: list[dict]) -> str | None:
    from .cloudflare_media import relay_bucket
    from .cloudflare_relay_bridge import get_cloudflare_relay_bridge

    bridge = get_cloudflare_relay_bridge()
    worker_id, session_id = await bridge.health_target(base_url, token, user_id, workers)
    client, bucket = await relay_bucket(user_id, purpose="validations")
    probe_id = secrets.token_hex(16)
    params = {"Bucket": bucket, "Key": f"health/{probe_id}"}
    payload = secrets.token_bytes(32)
    put, get, delete = (
        client.generate_presigned_url(operation, Params=params, ExpiresIn=60)
        for operation in ("put_object", "get_object", "delete_object")
    )
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
        try:
            async with session.put(URL(put, encoded=True), data=payload, allow_redirects=False) as response:
                if response.status != 200:
                    return "R2 write failed. Check the storage target and its write permissions."
            result = await bridge.probe_worker(worker_id, session_id, probe_id, get)
        except TimeoutError:
            return "Relay or R2 probe timed out. Check connectivity and reconnect the worker."
        except (aiohttp.ClientError, ConnectionError):
            return "Connection lost. Check the relay and R2 storage endpoint."
        finally:
            try:
                async with session.delete(URL(delete, encoded=True), allow_redirects=False) as response:
                    deleted = response.status == 204
            except (aiohttp.ClientError, TimeoutError):
                deleted = False
            if not deleted:
                raise HTTPException(409, f"R2 cleanup failed. Check delete permissions and remove {params['Key']}.")

    if result.get("reason") == "bucket":
        return "R2 bucket mismatch. Bind the relay to the bucket configured for validation storage."
    if result.get("reason") == "binding":
        return "Could not read the relay's R2 binding. Check ARTIFACTS and redeploy the relay."
    if result.get("reason") == "session":
        return "Worker session changed. Reconnect the worker and test again."
    if not result.get("digest"):
        return "Worker could not read the R2 probe. Check worker connectivity and R2 read permissions."
    if result["digest"] != hashlib.sha256(payload).hexdigest():
        return "Worker returned different data. Check the R2 storage target and relay binding."
    return None


async def check_relay_health(
    relay_url: str,
    orchestrator_token: str,
    *,
    user_id: int,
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
        if health.get("version") != "2" or not health.get("health_probe"):
            missing.append("v2 relay health probe support (redeploy the relay)")
        if not orchestrators:
            missing.append("orchestrator connection")
        if not connected:
            missing.append("connected worker")
        if not health.get("r2_bound"):
            missing.append("R2 binding")
        if missing:
            detail = "Missing " + ", ".join(missing)
        else:
            try:
                detail = await _probe_relay(base_url, orchestrator_token, user_id, workers)
            except HTTPException as exc:
                detail = exc.detail
            except (BotoCoreError, ValueError):
                detail = "Check the R2 validation storage target and its credentials."
        return {
            "healthy": detail is None,
            "reachable": True,
            "detail": detail,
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
