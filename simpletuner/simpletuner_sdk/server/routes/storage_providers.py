"""Provider setup for account-owned publishing destinations."""

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from huggingface_hub import HfApi
from huggingface_hub.utils import HFValidationError, validate_repo_id
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ..services.cloud.auth import User, UserStore
from ..services.cloud.auth.credential_encryption import decrypt_credential, encrypt_credential
from ..services.cloud.credential_resolver import get_credential_resolver
from ..services.cloudflare_r2 import Jurisdiction, bucket_endpoint, list_buckets, provision_bucket_key
from ..services.cloudflare_tunnel import CloudflareDenied, TunnelError, api_client, api_request
from ..services.output_storage import Destination, OutputStore, StorageConflict
from .output_storage import output_user
from .system import _remote_access_admin

router = APIRouter(prefix="/api/storage", tags=["storage"])


class R2Login(BaseModel):
    account: str = Field(pattern=r"^[0-9a-f]{32}$")
    token: SecretStr = Field(min_length=1)


@asynccontextmanager
async def cloudflare_errors():
    try:
        yield
    except CloudflareDenied as exc:
        raise HTTPException(403, str(exc)) from exc
    except TunnelError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.put("/r2/account")
async def connect_r2(login: R2Login, user: User = Depends(output_user)):
    token = login.token.get_secret_value().strip()
    async with cloudflare_errors(), api_client(token) as client:
        await api_request(client, "GET", f"accounts/{login.account}/r2/buckets", params={"per_page": 1})
    credential = encrypt_credential(json.dumps([login.account, token]))
    await UserStore().set_provider_credential(user.id, "cloudflare_r2", "account", credential)
    return {"account": login.account}


async def r2_account(request: Request, user: User = Depends(output_user)):
    saved = await UserStore().get_provider_credential(user.id, "cloudflare_r2", "account")
    async with cloudflare_errors():
        if saved:
            account, token = json.loads(decrypt_credential(saved))
            async with api_client(token) as client:
                yield client, account
        else:
            service = request.app.state.remote_access
            if service.config.get("owner") != user.id or not service.config.get("remembered"):
                raise HTTPException(409, "Connect a Cloudflare account to manage R2 buckets.")
            await _remote_access_admin(request)
            async with service.account_api() as connection:
                yield connection


class R2Bucket(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    bucket: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$")
    jurisdiction: Jurisdiction = "default"
    account: str = Field(pattern=r"^[0-9a-f]{32}$")

    def check_account(self, account):
        if self.account != account:
            raise HTTPException(409, "The connected Cloudflare account changed. List its buckets again.")


@router.get("/r2/buckets")
async def discover_buckets(jurisdiction: Jurisdiction = "default", connection=Depends(r2_account)):
    client, account = connection
    return {"account": account, **await list_buckets(client, account, jurisdiction)}


@router.post("/r2/buckets")
async def create_bucket(body: R2Bucket, connection=Depends(r2_account)):
    client, account = connection
    body.check_account(account)
    await api_request(
        client,
        "POST",
        f"accounts/{account}/r2/buckets",
        json={"name": body.bucket},
        headers={"cf-r2-jurisdiction": body.jurisdiction},
    )
    return {"bucket": body.bucket}


class R2Target(R2Bucket):
    name: str = Field(min_length=1, max_length=80, pattern=r"^[\w -]+$")
    path: str = ""
    checkpoints: bool = False
    validations: bool = False
    datasets: bool = False
    revision: int


@router.post("/r2/targets")
async def save_r2_target(body: R2Target, connection=Depends(r2_account), user: User = Depends(output_user)):
    client, account = connection
    body.check_account(account)
    store = OutputStore()
    settings = store.read(user.id)
    if settings.revision != body.revision or settings.destination(body.name):
        raise HTTPException(409, "Check the target name and reload the current storage settings.")
    try:
        dest = Destination(
            name=body.name,
            kind="s3",
            path=body.path,
            bucket=body.bucket,
            region="auto",
            endpoint=bucket_endpoint(account, body.jurisdiction),
            r2_jurisdiction=body.jurisdiction,
            checkpoints=body.checkpoints,
            validations=body.validations,
            datasets=body.datasets,
        )
    except ValueError as exc:
        raise HTTPException(400, "Enter a valid target name and key prefix.") from exc
    key, secret = await provision_bucket_key(client, account, body.jurisdiction, body.bucket, f"SimpleTuner {dest.name}")
    dest.access_key, dest.secret_key = SecretStr(key), SecretStr(secret)
    settings.destinations.append(dest)
    try:
        return store.save(user.id, settings).model_dump()
    except Exception as exc:
        await api_request(client, "DELETE", f"accounts/{account}/tokens/{key}")
        if isinstance(exc, StorageConflict):
            raise HTTPException(409, str(exc)) from exc
        raise


class HubSelection(BaseModel):
    token: SecretStr | None = None
    namespace: str = ""
    repo: str = ""
    search: str = Field("", max_length=96)


@router.post("/hub/{action}")
async def hub_catalog(
    action: Literal["namespaces", "models", "create"], body: HubSelection, user: User = Depends(output_user)
):
    token = body.token.get_secret_value() if body.token else await get_credential_resolver().get_worker_hf_token(user.id)
    if not token:
        raise HTTPException(409, "Enter a Hub token to browse model repositories.")
    api = HfApi(token=token)

    def query():
        identity = api.whoami()
        namespaces = [identity["name"], *(org["name"] for org in identity.get("orgs", []))]
        if action == "namespaces":
            return {"namespaces": namespaces}
        if body.namespace not in namespaces:
            raise HTTPException(400, "Select a namespace belonging to this Hub account.")
        if action == "models":
            repos = [model.id for model in api.list_models(author=body.namespace, search=body.search or None, limit=101)]
            return {"repos": repos[:100], "more": len(repos) > 100}
        repo_id = f"{body.namespace}/{body.repo}"
        validate_repo_id(repo_id)
        api.create_repo(repo_id, repo_type="model", private=True)
        return {"repo": repo_id}

    try:
        return await asyncio.to_thread(query)
    except HFValidationError as exc:
        raise HTTPException(400, "Enter a valid model repository name.") from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            exc.response.status_code, "Hub request failed. Check the repository and token permissions."
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, "Could not reach Hugging Face Hub.") from exc
