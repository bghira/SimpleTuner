"""Cloudflare platform configuration and shared account credential resolution."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx

from .cloud.async_job_store import AsyncJobStore
from .cloud.auth import UserStore
from .cloud.auth.credential_encryption import decrypt_credential, encrypt_credential
from .cloudflare_tunnel import CloudflareDenied, TunnelError, api_client, api_request

PROVIDER_ID = "cloudflare"
R2_CREDENTIAL_PROVIDER = "cloudflare_r2"
R2_CREDENTIAL_KEY = "account"
WorkerTransport = Literal["direct", "cloudflare"]
VALID_WORKER_TRANSPORTS: tuple[WorkerTransport, ...] = ("direct", "cloudflare")
ACCOUNT_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")

_CAPABILITY_PATHS: dict[str, str] = {
    "r2": "r2/buckets?per_page=1",
    "workers": "workers/scripts",
    "durable_objects": "workers/durable_objects/namespaces",
}


def normalize_worker_transport(value: str | None) -> WorkerTransport:
    candidate = (value or "direct").strip().lower()
    if candidate not in VALID_WORKER_TRANSPORTS:
        raise ValueError(f"Unsupported worker transport '{value}'. Expected one of: {', '.join(VALID_WORKER_TRANSPORTS)}.")
    return candidate  # type: ignore[return-value]


def normalize_account_id(value: str) -> str:
    candidate = value.strip().lower()
    if not ACCOUNT_ID_PATTERN.fullmatch(candidate):
        raise ValueError("Cloudflare account ID must be a 32-character hexadecimal string.")
    return candidate


DEFAULT_VALIDATION_RETENTION_DAYS = 30
MAX_VALIDATION_RETENTION_DAYS = 3650


def normalize_validation_retention_days(value: Any) -> int:
    if value is None:
        return DEFAULT_VALIDATION_RETENTION_DAYS
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Validation retention days must be an integer between 0 and 3650.")
    if not 0 <= value <= MAX_VALIDATION_RETENTION_DAYS:
        raise ValueError("Validation retention days must be between 0 (disabled) and 3650.")
    return value


async def get_cloudflare_config(store: AsyncJobStore) -> dict[str, Any]:
    raw = await store.get_provider_config(PROVIDER_ID)
    transport = raw.get("default_worker_transport")
    if transport not in VALID_WORKER_TRANSPORTS:
        transport = "direct"
    account_id = raw.get("account_id")
    if not isinstance(account_id, str) or not ACCOUNT_ID_PATTERN.fullmatch(account_id):
        account_id = None
    raw_retention = raw.get("validation_retention_days")
    if isinstance(raw_retention, int) and not isinstance(raw_retention, bool) and 0 <= raw_retention <= MAX_VALIDATION_RETENTION_DAYS:
        retention_days = raw_retention
    else:
        retention_days = DEFAULT_VALIDATION_RETENTION_DAYS
    default_r2_artifacts = raw.get("default_r2_artifacts")
    if not isinstance(default_r2_artifacts, bool):
        default_r2_artifacts = True
    return {
        "account_id": account_id,
        "default_worker_transport": transport,
        "validation_retention_days": retention_days,
        "default_r2_artifacts": default_r2_artifacts,
    }


async def save_cloudflare_config(store: AsyncJobStore, updates: dict[str, Any]) -> dict[str, Any]:
    current = await store.get_provider_config(PROVIDER_ID)
    merged = {**current, **updates}
    if "default_worker_transport" in merged:
        merged["default_worker_transport"] = normalize_worker_transport(merged["default_worker_transport"])
    if merged.get("account_id") is not None:
        merged["account_id"] = normalize_account_id(str(merged["account_id"]))
    if "validation_retention_days" in merged:
        merged["validation_retention_days"] = normalize_validation_retention_days(merged["validation_retention_days"])
    if "default_r2_artifacts" in merged:
        merged["default_r2_artifacts"] = bool(merged["default_r2_artifacts"])
    await store.save_provider_config(PROVIDER_ID, merged)
    return await get_cloudflare_config(store)


async def get_saved_account_credential(user_id: int | None, user_store: UserStore | None = None) -> tuple[str, str] | None:
    if user_id is None:
        return None
    vault = user_store or UserStore()
    encrypted = await vault.get_provider_credential(user_id, R2_CREDENTIAL_PROVIDER, R2_CREDENTIAL_KEY)
    if not encrypted:
        return None
    account_id, token = json.loads(decrypt_credential(encrypted))
    return account_id, token


async def save_account_credential(user_id: int, account_id: str, token: str, user_store: UserStore | None = None) -> None:
    account = normalize_account_id(account_id)
    cleaned_token = token.strip()
    if not cleaned_token:
        raise ValueError("Cloudflare API token is required.")
    vault = user_store or UserStore()
    encrypted = encrypt_credential(json.dumps([account, cleaned_token]))
    await vault.set_provider_credential(user_id, R2_CREDENTIAL_PROVIDER, R2_CREDENTIAL_KEY, encrypted)


async def delete_account_credential(user_id: int, user_store: UserStore | None = None) -> bool:
    vault = user_store or UserStore()
    return await vault.delete_provider_credential(user_id, R2_CREDENTIAL_PROVIDER, R2_CREDENTIAL_KEY)


async def probe_account_capabilities(client: httpx.AsyncClient, account_id: str) -> dict[str, str]:
    async def check(path: str) -> str:
        try:
            async with client.stream("GET", f"accounts/{account_id}/{path}") as response:
                if response.is_success:
                    return "available"
                return "denied" if response.status_code in (401, 403) else "unavailable"
        except httpx.RequestError:
            return "unavailable"

    results = await asyncio.gather(*(check(path) for path in _CAPABILITY_PATHS.values()))
    return dict(zip(_CAPABILITY_PATHS, results))


async def verify_cloudflare_account(account_id: str, token: str) -> dict[str, Any]:
    account = normalize_account_id(account_id)
    cleaned_token = token.strip()
    if not cleaned_token:
        raise TunnelError("Enter a Cloudflare API token.")
    async with api_client(cleaned_token) as client:
        # Verify the token can access the target account via a lightweight R2 listing or account probe.
        try:
            await api_request(client, "GET", f"accounts/{account}/r2/buckets", params={"per_page": 1})
        except CloudflareDenied:
            # Allow tokens scoped to Workers/Durable Objects without R2 read permission.
            await api_request(client, "GET", f"accounts/{account}/workers/scripts")
        capabilities = await probe_account_capabilities(client, account)
    return {"account_id": account, "capabilities": capabilities}


@asynccontextmanager
async def resolve_cloudflare_api(user_id: int | None, remote_access: Any = None, user_store: UserStore | None = None):
    saved = await get_saved_account_credential(user_id, user_store=user_store)
    if saved is not None:
        account_id, token = saved
        async with api_client(token) as client:
            yield client, account_id, "saved"
        return
    if remote_access is not None and remote_access.config.get("owner") == user_id and remote_access.config.get("remembered"):
        async with remote_access.account_api() as (client, account_id):
            yield client, account_id, "remote_access"
        return
    raise TunnelError("Connect a Cloudflare account first.")
