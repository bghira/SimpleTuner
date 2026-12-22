"""Vast.ai GPU marketplace endpoints."""

import os
import sqlite3
from contextlib import asynccontextmanager, contextmanager, nullcontext
from typing import Annotated, Literal
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, FiniteFloat, PositiveInt, StringConstraints, ValidationError

from ...models.worker import Worker, WorkerStatus, WorkerType
from ...services.cloud.async_job_store import AsyncJobStore
from ...services.cloud.auth import require_permission
from ...services.cloud.auth.models import User
from ...services.cloud.credential_resolver import get_credential_resolver
from ...services.cloud.spending import BudgetDenied
from ...services.cloud.storage.worker_pools import PoolSettings, WorkerPoolStore
from ...services.cloud.vast_client import (
    VAST_COUNTRY_CODES,
    VAST_DEVEL_IMAGE,
    VAST_VOLUME_IMAGE,
    VAST_WORKER_DISK_GB,
    VAST_WORKER_IMAGE,
    VAST_WORKER_TAG,
    VastClient,
    VastImageVariant,
    VastInstance,
    VastInstanceMissing,
    VastMutationResult,
    VastOfferConflict,
    VastOffers,
    VastVolumeCreated,
    VastVolumeOffers,
    VastVolumes,
    published_vast_tags,
    search_vast_offers,
    split_vast_image,
    supports_volume_data,
    vast_api_token,
    vast_image,
    worker_connection_error,
    worker_environment,
)
from ...services.cloud.vast_volume import VAST_DATA, VAST_MOUNT
from ...services.cloud.worker_pools import Member, PoolName
from ...services.worker_credentials import create_worker_credentials, generate_worker_token, hash_token
from ...services.worker_repository import get_worker_repository
from .pools import get_pool_store

check_vast_access = require_permission("api.access")
manage_workers = require_permission("admin.workers")
router = APIRouter(prefix="/providers/vast", dependencies=[Depends(check_vast_access)])


@contextmanager
def vast_api_errors():
    try:
        yield
    except (BudgetDenied, VastOfferConflict) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="Could not reach the Vast.ai marketplace. Try again shortly.") from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {401, 403}:
            raise HTTPException(status_code=403, detail="Vast.ai rejected the API key or its permissions.") from exc
        raise HTTPException(status_code=502, detail="Vast.ai could not complete the request. Try again shortly.") from exc
    except ValidationError as exc:
        raise HTTPException(status_code=502, detail="Vast.ai returned an invalid response.") from exc


async def get_vast_client(user: User = Depends(check_vast_access)) -> VastClient:
    token = await vast_api_token(user.id, get_credential_resolver())
    if not token:
        raise HTTPException(
            status_code=412, detail="Set VAST_API_KEY on the server or save your Vast.ai API key to use the Vast.ai API."
        )
    return VastClient(token)


@router.get("/settings")
async def vast_settings(
    request: Request, user: User = Depends(check_vast_access), store: WorkerPoolStore = Depends(get_pool_store)
):
    remote = getattr(request.app.state, "remote_access", None)
    return {
        "country_codes": VAST_COUNTRY_CODES,
        "server_key": bool(os.environ.get("VAST_API_KEY", "").strip()),
        "saved_key": await get_credential_resolver().has_user_credential(user.id, "vast", "api_token"),
        "preferences": (await store.settings(user.id)).vast(),
        "worker_image": VAST_WORKER_IMAGE,
        "devel_image": VAST_DEVEL_IMAGE,
        "volume_image": VAST_VOLUME_IMAGE,
        "volume_mount": str(VAST_MOUNT),
        "volume_data_root": str(VAST_DATA),
        "orchestrator_url": remote.advertised_url if remote else None,
        "can_register": user.has_permission("admin.workers"),
    }


@router.post("/test-access")
async def test_vast_access(client: VastClient = Depends(get_vast_client)):
    with vast_api_errors():
        await client.test_access()
        return {"success": True}


@router.get("/instances", dependencies=[Depends(manage_workers)])
async def list_vast_instances(client: VastClient = Depends(get_vast_client)) -> list[VastInstance]:
    with vast_api_errors():
        try:
            return await client.list_instances()
        except ValueError as exc:
            raise HTTPException(502, detail="Could not read the Vast.ai instance list.") from exc


class PoolChange(BaseModel):
    pool: PoolName


class HostBan(BaseModel):
    note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


@router.post("/dismiss-hero")
async def dismiss_vast_hero(user: User = Depends(check_vast_access), store: WorkerPoolStore = Depends(get_pool_store)):
    return (await store.update(user.id, lambda prefs: setattr(prefs, "hero_dismissed", True))).vast()


def _add_pool_host(prefs: PoolSettings, pool: str, host_id: int):
    if host_id in prefs.bans:
        raise HTTPException(409, "Unban this host before adding it to a pool.")
    prefs.add(pool, Member(provider="vast", target=str(host_id)))


@router.put("/hosts/{host_id}/pool")
async def add_pool_host(
    host_id: PositiveInt,
    change: PoolChange,
    user: User = Depends(check_vast_access),
    store: WorkerPoolStore = Depends(get_pool_store),
):
    return (await store.update(user.id, lambda prefs: _add_pool_host(prefs, change.pool, host_id))).vast()


@router.delete("/hosts/{host_id}/pool")
async def remove_pool_host(
    host_id: PositiveInt,
    pool: PoolName,
    user: User = Depends(check_vast_access),
    store: WorkerPoolStore = Depends(get_pool_store),
):
    return (
        await store.update(user.id, lambda prefs: prefs.remove(pool, Member(provider="vast", target=str(host_id))))
    ).vast()


@router.put("/hosts/{host_id}/ban")
async def ban_host(
    host_id: PositiveInt,
    ban: HostBan,
    user: User = Depends(check_vast_access),
    store: WorkerPoolStore = Depends(get_pool_store),
):
    def ban_and_remove(prefs: PoolSettings):
        prefs.bans[host_id] = ban.note
        for pool in list(prefs.pools):
            prefs.remove(pool, Member(provider="vast", target=str(host_id)))

    return (await store.update(user.id, ban_and_remove)).vast()


@router.delete("/hosts/{host_id}/ban")
async def unban_host(
    host_id: PositiveInt, user: User = Depends(check_vast_access), store: WorkerPoolStore = Depends(get_pool_store)
):
    return (await store.update(user.id, lambda prefs: prefs.bans.pop(host_id, None))).vast()


@router.put("/excluded-countries/{code}")
@router.delete("/excluded-countries/{code}")
async def update_country_exclusion(
    code: str, request: Request, user: User = Depends(check_vast_access), store: WorkerPoolStore = Depends(get_pool_store)
):
    if code not in VAST_COUNTRY_CODES:
        raise HTTPException(422, "Choose a valid two-letter country code.")

    def change(prefs: PoolSettings):
        if request.method == "PUT":
            prefs.excluded_countries.add(code)
        else:
            prefs.excluded_countries.discard(code)

    return (await store.update(user.id, change)).vast()


async def volume_machine(user: User, volume_id: int, *, deploying: bool = False) -> int:
    client = await get_vast_client(user)
    owned = await client.list()
    volume = next((volume for volume in owned.volumes if volume.id == volume_id), None)
    if volume is None:
        raise HTTPException(status_code=404, detail="Vast.ai volume not found.")
    if deploying and volume.attached:
        raise HTTPException(409, "The selected volume is already attached to an instance.")
    return volume.machine_id


@router.get("/offers", response_model=VastOffers)
async def list_vast_offers(
    num_gpus: int = Query(1, ge=1, le=8),
    min_vram_gb: int = Query(24, ge=1),
    min_hours: int = Query(6, ge=1),
    disk_gb: int = Query(VAST_WORKER_DISK_GB, ge=1),
    min_download_mbps: float = Query(0, ge=0, allow_inf_nan=False),
    min_upload_mbps: float = Query(0, ge=0, allow_inf_nan=False),
    volume_id: int | None = Query(None, gt=0),
    pool: PoolName | None = None,
    user: User = Depends(check_vast_access),
    store: WorkerPoolStore = Depends(get_pool_store),
) -> VastOffers:
    prefs = await store.settings(user.id)
    with vast_api_errors():
        machine_id = await volume_machine(user, volume_id) if volume_id else None
        return await search_vast_offers(
            num_gpus=num_gpus,
            min_vram_gb=min_vram_gb,
            min_hours=min_hours,
            disk_gb=disk_gb,
            min_download_mbps=min_download_mbps,
            min_upload_mbps=min_upload_mbps,
            machine_id=machine_id,
            host_ids=prefs.vast()["pools"].get(pool, []) if pool else None,
            banned_hosts=set(prefs.bans),
            excluded_countries=prefs.excluded_countries,
        )


class VastWorkerRequest(BaseModel):
    image_variant: VastImageVariant = "standard"
    output_destination: str = ""
    request_id: UUID
    offer_id: PositiveInt
    host_id: PositiveInt
    machine_id: PositiveInt
    num_gpus: int = Field(ge=1, le=8)
    min_hours: PositiveInt
    disk_gb: PositiveInt = VAST_WORKER_DISK_GB
    min_download_mbps: FiniteFloat = Field(default=0, ge=0)
    min_upload_mbps: FiniteFloat = Field(default=0, ge=0)
    min_vram_gb: PositiveInt
    volume_id: PositiveInt | None = None
    volume_data: bool = False
    pool: PoolName | None = None
    add_to_pool: PoolName | None = None
    max_usd_per_hour: FiniteFloat = Field(ge=0)
    max_storage_usd_per_gb_month: FiniteFloat | None = Field(default=None, ge=0)
    deployment: Literal["manual", "stopped", "running"] = "manual"
    delete_stopped: bool = False


@router.post("/workers", status_code=201)
async def register_vast_worker(
    body: VastWorkerRequest,
    request: Request,
    response: Response,
    user: User = Depends(manage_workers),
    store: WorkerPoolStore = Depends(get_pool_store),
):
    response.headers["Cache-Control"] = "no-store"
    if body.image_variant == "devel" and VAST_WORKER_TAG not in await _worker_tags("devel"):
        raise HTTPException(422, "The development image for this release is unavailable.")
    if body.volume_data and (not body.volume_id or body.deployment == "manual"):
        raise HTTPException(422, "Choose a volume and deploy a Vast worker to store datasets and caches.")
    if body.add_to_pool and (body.deployment != "manual" or body.output_destination):
        raise HTTPException(422, "Adding an offer to a pool only supports manual registration with default storage.")
    prefs = await store.settings(user.id)
    if body.host_id in prefs.bans or (body.pool and body.host_id not in prefs.vast()["pools"].get(body.pool, [])):
        raise HTTPException(409, "This host no longer matches your host preferences.")
    remote = getattr(request.app.state, "remote_access", None)
    url = remote.advertised_url if remote else None
    client = None
    with vast_api_errors():
        if body.deployment != "manual":
            if not url:
                raise HTTPException(409, "Connect Remote Access before deploying a Vast worker.")
            client = await get_vast_client(user)
        if body.volume_id and await volume_machine(user, body.volume_id, deploying=client is not None) != body.machine_id:
            raise HTTPException(409, "The selected volume belongs to another machine.")
        offers = await search_vast_offers(
            excluded_countries=prefs.excluded_countries,
            num_gpus=body.num_gpus,
            min_vram_gb=body.min_vram_gb,
            min_hours=body.min_hours,
            disk_gb=body.disk_gb,
            min_download_mbps=body.min_download_mbps,
            min_upload_mbps=body.min_upload_mbps,
            machine_id=body.machine_id,
            host_ids=[body.host_id],
            offer_id=body.offer_id,
        )
        offer = next(
            (
                o
                for o in offers.offers
                if o.id == body.offer_id and o.machine_id == body.machine_id and o.num_gpus == body.num_gpus
            ),
            None,
        )
        if offer is None or offer.usd_per_hour > body.max_usd_per_hour:
            raise HTTPException(409, "The offer no longer matches your filters or price. Search again.")
        if client and (
            offer.storage_usd_per_gb_month is None
            or body.max_storage_usd_per_gb_month is None
            or offer.storage_usd_per_gb_month > body.max_storage_usd_per_gb_month
        ):
            raise HTTPException(409, "The storage price changed or is unavailable. Search again.")
        if client:
            rental = {
                "account": await client.account_id(),
                "delete_stopped": body.delete_stopped,
                "image": vast_image(VAST_WORKER_TAG, body.image_variant),
                "volume_data": body.volume_data,
                "gpu_name": offer.gpu_name,
                "volume_id": body.volume_id,
                "filters": body.model_dump(
                    include={"num_gpus", "min_hours", "disk_gb", "min_vram_gb", "min_download_mbps", "min_upload_mbps"}
                ),
                "hourly": body.max_usd_per_hour,
                "storage": body.max_storage_usd_per_gb_month,
            }
        worker_id = f"vast-{user.id}-{body.request_id.hex}"
        repo = get_worker_repository()
        labels = {"vast_host": str(body.host_id), "vast_machine": str(body.machine_id), "vast_offer": str(body.offer_id)}
        if body.add_to_pool or body.pool:
            labels["vast_pool"] = body.add_to_pool or body.pool

        async def register():
            try:
                return await create_worker_credentials(
                    repo,
                    worker_id=worker_id,
                    user_id=user.id,
                    name=f"Vast #{body.host_id} · {offer.gpu_name}",
                    worker_type=WorkerType.PERSISTENT,
                    provider="vast",
                    labels=labels,
                )
            except sqlite3.IntegrityError as exc:
                raise HTTPException(409, "This registration already exists. Check GPU Workers and Vast instances.") from exc

        if body.add_to_pool:
            credentials = None
            try:
                async with store.edit(user.id) as settings:
                    _add_pool_host(settings, body.add_to_pool, body.host_id)
                    existing = await repo.vast_worker_for_machine(user.id, body.host_id, body.machine_id)
                    if not existing:
                        credentials = await register()
            except Exception:
                # Worker credentials live in a separate database from pool membership.
                if credentials:
                    await repo.delete_worker(worker_id, expected_job_id=None)
                raise
            result = {"preferences": settings.vast(), "worker_id": existing or worker_id}
            if credentials:
                result["token"] = credentials.token
            else:
                response.status_code = 200
            return result

        guard = nullcontext()
        if client:
            spending = (await AsyncJobStore.get_instance()).spending
            hourly = (
                offer.storage_usd_per_gb_month * body.disk_gb / 730 if body.deployment == "stopped" else offer.usd_per_hour
            )
            guard = spending.authorize("vast", user.id, hourly / 60)
        async with guard as hold:
            credentials = await register()
            from ..output_storage import set_initial_destination

            await set_initial_destination(repo, user.id, worker_id, body.output_destination)
            if not client:
                return {"worker_id": worker_id, "token": credentials.token}
            try:
                instance_id = await client.deploy(
                    offer_id=offer.id,
                    worker_id=worker_id,
                    token=credentials.token,
                    url=url,
                    storage_only=body.deployment == "stopped",
                    volume_id=body.volume_id,
                    volume_data=body.volume_data,
                    image=rental["image"],
                    disk_gb=body.disk_gb,
                )
                await spending.track(
                    "vast",
                    f"instance-{instance_id}",
                    user.id,
                    hourly,
                    worker=worker_id,
                    account=rental["account"],
                    committed=hold.amount,
                )
            except (httpx.HTTPStatusError, VastOfferConflict):
                await repo.delete_worker(worker_id, expected_job_id=None)
                raise
            except (httpx.RequestError, ValidationError) as exc:
                raise HTTPException(
                    502, f"Rental result unknown. Check Vast instances for {worker_id} before retrying."
                ) from exc
            labels["vast_instance"] = str(instance_id)
        updates = {"labels": labels, "vast_rental": rental}
        if body.deployment == "stopped":
            updates["status"] = "offline"
        await repo.update_worker(worker_id, updates)
        return {
            "worker_id": worker_id,
            "instance_id": instance_id,
            "deployment": body.deployment,
            "cost_limit_warning": hold.warning,
        }


async def _worker_tags(variant: VastImageVariant) -> list[str]:
    try:
        return await published_vast_tags(variant)
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise HTTPException(502, "Could not load Docker image versions from GHCR.") from exc


@router.get("/images/{variant}")
async def get_worker_tags(variant: VastImageVariant, user: User = Depends(manage_workers)):
    return {"tags": await _worker_tags(variant)}


async def _owned_worker(worker_id: str, user: User) -> Worker:
    worker = await get_worker_repository().get_worker(worker_id)
    if not worker or worker.user_id != user.id:
        raise HTTPException(404, "Worker not found.")
    return worker


async def _vast_worker(worker_id: str, user: User) -> tuple[Worker, int]:
    worker = await _owned_worker(worker_id, user)
    instance = worker.managed_vast_instance(user)
    if not instance or not instance.isdecimal():
        raise HTTPException(409, "This worker has no standalone Vast.ai instance.")
    return worker, int(instance)


def _image_blocker(worker: Worker) -> str | None:
    if worker.current_job_id or worker.status == WorkerStatus.BUSY:
        return "Wait for the current job to finish."
    if worker.power_session or worker.status not in (WorkerStatus.IDLE, WorkerStatus.OFFLINE):
        return "Wait for the worker to finish starting or stopping."
    return None


@asynccontextmanager
async def _pause_for_image_change(worker: Worker):
    if worker.drain_requested:
        yield
        return
    repo = get_worker_repository()
    reserved = await repo.update_worker(
        worker.worker_id,
        {"drain_requested": True},
        expected_job_id=None,
        expected_power_session=None,
        expected_drain_requested=False,
    )
    if not reserved:
        raise HTTPException(409, "Worker activity changed. Reopen Configure Worker.")
    try:
        yield
    finally:
        await repo.update_worker(worker.worker_id, {"drain_requested": False}, expected_drain_requested=True)


def _image_settings(request: Request, worker: Worker, instance: dict):
    remote = getattr(request.app.state, "remote_access", None)
    url = remote.advertised_url if remote else None
    env = dict(instance.get("extra_env") or [])
    issue = worker_connection_error(env, worker.worker_id, worker.token_hash, url) if url else None
    blocked = _image_blocker(worker)
    if not blocked and not url:
        blocked = "Connect Remote Access and reload versions."
    if not blocked and issue and (instance["cur_state"] != "stopped" or instance["intended_status"] != "stopped"):
        blocked = "Stop the instance in Vast.ai before repairing its worker connection."
    return url, env, issue, blocked


def _replacement_image(worker: Worker) -> str:
    return (worker.vast_rental or {}).get("image", VAST_WORKER_IMAGE)


@router.get("/workers/{worker_id}/image")
async def get_worker_image(worker_id: str, request: Request, user: User = Depends(manage_workers)):
    worker, instance_id = await _vast_worker(worker_id, user)
    client = await get_vast_client(user)
    with vast_api_errors():
        try:
            instance = await client.worker_instance(instance_id, worker_id)
        except VastInstanceMissing:
            image = _replacement_image(worker)
            settings = {"missing": True, "blocked": _image_blocker(worker)}
        else:
            image = instance.get("image_uuid")
            _, _, issue, blocked = _image_settings(request, worker, instance)
            settings = {"connection_error": issue, "blocked": blocked}
        variant, tag = split_vast_image(image)
    return {
        "instance_id": instance_id,
        "current": tag,
        "current_variant": variant,
        "tags": await _worker_tags(variant),
        **settings,
    }


class VastImageSelection(BaseModel):
    current: str
    tag: str
    current_variant: VastImageVariant = "standard"
    variant: VastImageVariant = "standard"

    @property
    def current_image(self) -> str:
        return vast_image(self.current, self.current_variant)

    @property
    def image(self) -> str:
        return vast_image(self.tag, self.variant)

    def check_volume_support(self, worker: Worker):
        if (worker.vast_rental or {}).get("volume_data") and not supports_volume_data(self.tag):
            raise HTTPException(422, "Volume-backed dataset copies require a 5.2.0 or newer worker image.")


class VastReplacementImage(VastImageSelection):
    previous_instance_id: PositiveInt


@router.patch("/workers/{worker_id}/image")
async def save_replacement_image(worker_id: str, body: VastReplacementImage, user: User = Depends(manage_workers)):
    """Save the image for the next rental without modifying any existing instance."""
    from ..workers import worker_scheduling_lock

    worker, instance_id = await _vast_worker(worker_id, user)
    body.check_volume_support(worker)
    if blocked := _image_blocker(worker):
        raise HTTPException(409, blocked)
    if body.previous_instance_id != instance_id:
        raise HTTPException(409, "The worker instance changed. Reopen Configure Worker.")
    if body.current_image == body.image or body.tag not in await _worker_tags(body.variant):
        raise HTTPException(422, "Select a published SimpleTuner Vast image.")
    client = await get_vast_client(user)
    with vast_api_errors():
        async with worker_scheduling_lock(worker_id):
            worker, latest_id = await _vast_worker(worker_id, user)
            if latest_id != instance_id or _replacement_image(worker) != body.current_image:
                raise HTTPException(409, "The rental changed. Reload versions.")
            if blocked := _image_blocker(worker):
                raise HTTPException(409, blocked)
            try:
                await client.worker_instance(instance_id, worker_id)
            except VastInstanceMissing:
                rental = {**(worker.vast_rental or {}), "image": body.image}
                if await get_worker_repository().update_worker(
                    worker_id,
                    {"vast_rental": rental},
                    expected_job_id=None,
                    expected_power_session=None,
                    expected_vast_rental=worker.vast_rental,
                    expected_token_hash=worker.token_hash,
                ):
                    return {"success": True}
            raise HTTPException(409, "The rental changed. Reload versions.")


class VastImageUpdate(VastImageSelection):
    repair: bool = False
    recycle_instance_id: PositiveInt | None = None


async def _save_worker_template(
    client: VastClient, worker: Worker, instance_id: int, body: VastImageUpdate, env: dict, url: str
):
    worker_id = worker.worker_id
    token = generate_worker_token() if body.repair else env["SIMPLETUNER_WORKER_TOKEN"]
    settings = worker_environment(worker_id, token, url)
    if body.image == body.current_image and settings.items() <= env.items():
        return
    await client.update_worker_image(instance_id, body.image, {**env, **settings})
    updated = await client.worker_instance(instance_id, worker_id)
    updated_env = dict(updated.get("extra_env") or [])
    if updated.get("image_uuid") != body.image or not settings.items() <= updated_env.items():
        raise HTTPException(409, "Could not verify the image and worker connection settings. Reload versions.")
    changes = {"vast_rental": {**(worker.vast_rental or {}), "image": body.image}}
    if body.repair:
        changes["token_hash"] = hash_token(token)
    if not await get_worker_repository().update_worker(
        worker_id, changes, expected_token_hash=worker.token_hash, expected_job_id=None
    ):
        raise HTTPException(409, "Worker credentials changed during repair. Reopen Configure Worker.")


@router.put("/workers/{worker_id}/image")
async def update_worker_image(worker_id: str, body: VastImageUpdate, request: Request, user: User = Depends(manage_workers)):
    """Changing the image recycles the container and discards files outside attached volumes.

    Supply recycle_instance_id to pin the rental or explicitly rebuild the configured image.
    """
    from ..workers import worker_scheduling_lock

    worker, instance_id = await _vast_worker(worker_id, user)
    body.check_volume_support(worker)
    if blocked := _image_blocker(worker):
        raise HTTPException(409, blocked)
    if body.recycle_instance_id is not None and body.recycle_instance_id != instance_id:
        raise HTTPException(409, "The worker instance changed. Reopen Configure Worker.")
    image_changed = body.image != body.current_image
    rebuild = image_changed or body.recycle_instance_id is not None
    if not (body.repair or rebuild) or body.tag not in await _worker_tags(body.variant):
        raise HTTPException(422, "Select a published SimpleTuner Vast image.")
    client = await get_vast_client(user)
    with vast_api_errors():
        async with worker_scheduling_lock(worker_id):
            worker, latest_id = await _vast_worker(worker_id, user)
            if instance_id != latest_id:
                raise HTTPException(409, "The worker instance changed. Reopen Configure Worker.")
            instance = await client.worker_instance(instance_id, worker_id)
            if instance.get("image_uuid") != body.current_image:
                raise HTTPException(409, "The image has changed. Reopen Configure Worker.")
            url, env, issue, blocked = _image_settings(request, worker, instance)
            if blocked:
                raise HTTPException(409, blocked)
            if bool(issue) != body.repair:
                raise HTTPException(409, "Worker connection settings changed. Reopen Configure Worker.")
            async with _pause_for_image_change(worker):
                await _save_worker_template(client, worker, instance_id, body, env, url)
                if rebuild:
                    try:
                        await client.recycle_instance(instance_id)
                    except (httpx.HTTPError, ValidationError, VastOfferConflict) as exc:
                        raise HTTPException(
                            502,
                            f"Image settings are saved, but the rebuild of Vast.ai instance #{instance_id} "
                            "was not confirmed. Check the instance in Vast.ai before retrying.",
                        ) from exc
    return {"success": True}


class CreateVastVolume(BaseModel):
    volume_data: bool = False
    offer_id: int = Field(gt=0)
    size_gb: int = Field(gt=0)
    name: str = Field(pattern=r"^[a-zA-Z0-9_]{1,64}$")
    max_usd_per_hour: FiniteFloat = Field(ge=0)


@router.get("/volumes", response_model=VastVolumes)
async def list_vast_volumes(client: VastClient = Depends(get_vast_client)) -> VastVolumes:
    with vast_api_errors():
        return await client.list()


async def _volume_worker(worker_id: str, user: User = Depends(manage_workers)) -> Worker:
    worker = await _owned_worker(worker_id, user)
    machine = worker.labels.get("vast_machine", "")
    if (
        worker.provider != "vast"
        or not worker.persistent
        or "worker_pool" in worker.labels
        or not machine.isdecimal()
        or int(machine) <= 0
    ):
        raise HTTPException(409, "Choose a standalone Vast.ai worker with a known machine.")
    return worker


@asynccontextmanager
async def _changing_volume(worker_id: str, user: User):
    from ..workers import worker_scheduling_lock

    async with worker_scheduling_lock(worker_id):
        worker = await _volume_worker(worker_id, user)
        if "creating" in (worker.power_session or {}):
            raise HTTPException(409, "Wait for the replacement rental to finish starting.")
        yield worker


async def _volume_account(client: VastClient, worker: Worker) -> int:
    account = await client.account_id()
    if (worker.vast_rental or {}).get("account", account) != account:
        raise VastOfferConflict("Restore this worker’s Vast.ai account before managing volumes.")
    return account


@router.get("/workers/{worker_id}/volumes")
async def worker_volumes(worker: Worker = Depends(_volume_worker), client: VastClient = Depends(get_vast_client)):
    with vast_api_errors():
        await _volume_account(client, worker)
        machine = int(worker.labels["vast_machine"])
        rental = worker.vast_rental or {}
        return {
            "volumes": [v for v in (await client.list()).volumes if v.machine_id == machine],
            "volume_id": rental.get("volume_id"),
            "next_volume": rental.get("next_volume"),
        }


class NextVolume(BaseModel):
    volume_id: PositiveInt | None
    volume_data: bool = False


async def _save_next_volume(worker: Worker, selection: NextVolume, account: int | None = None) -> bool:
    rental = dict(worker.vast_rental or {})
    if selection.volume_id is None:
        rental.pop("next_volume", None)
    else:
        rental.update(account=account, next_volume=selection.model_dump())
    return bool(
        await get_worker_repository().update_worker(
            worker.worker_id,
            {"vast_rental": rental},
            expected_vast_rental=worker.vast_rental,
            expected_power_session=worker.power_session,
        )
    )


@router.put("/workers/{worker_id}/volumes")
async def select_worker_volume(
    worker_id: str,
    selection: NextVolume,
    user: User = Depends(manage_workers),
    client: VastClient = Depends(get_vast_client),
):
    async with _changing_volume(worker_id, user) as worker:
        if not worker.managed_vast_instance(user):
            raise HTTPException(409, "Attach the volume when you rent this manually registered worker.")
        account = None
        if selection.volume_id is not None:
            with vast_api_errors():
                account = await _volume_account(client, worker)
                volumes = (await client.list()).volumes
            if not any(
                v.id == selection.volume_id and v.machine_id == int(worker.labels["vast_machine"]) and not v.attached
                for v in volumes
            ):
                raise HTTPException(409, "Choose an unattached volume on this machine.")
        if not await _save_next_volume(worker, selection, account):
            raise HTTPException(409, "Worker settings changed. Refresh volumes and try again.")
        return {"next_volume": selection if selection.volume_id else None}


@router.get("/workers/{worker_id}/volume-offers", response_model=VastVolumeOffers)
async def list_vast_volume_offers(
    size_gb: int = Query(ge=1), worker: Worker = Depends(_volume_worker), client: VastClient = Depends(get_vast_client)
):
    with vast_api_errors():
        await _volume_account(client, worker)
        return await client.search(machine_id=int(worker.labels["vast_machine"]), size_gb=size_gb)


@router.post("/workers/{worker_id}/volumes", response_model=VastVolumeCreated, status_code=201)
async def create_vast_volume(
    worker_id: str,
    volume: CreateVastVolume,
    client: VastClient = Depends(get_vast_client),
    user: User = Depends(manage_workers),
) -> VastVolumeCreated:
    async with _changing_volume(worker_id, user) as worker:
        managed = worker.managed_vast_instance(user)
        if volume.volume_data and not managed:
            raise HTTPException(422, "Managed volume storage requires a standalone Vast.ai instance.")
        with vast_api_errors():
            spending = (await AsyncJobStore.get_instance()).spending
            account = await _volume_account(client, worker)
            async with spending.authorize("vast", user.id, volume.max_usd_per_hour / 60) as hold:
                result = await client.create(
                    machine_id=int(worker.labels["vast_machine"]), **volume.model_dump(exclude={"volume_data"})
                )
                if not result.success:
                    raise HTTPException(status_code=502, detail="Vast.ai did not create the volume.")
                await spending.track(
                    "vast", f"volume-{result.volume_id}", user.id, result.hourly, account=account, committed=hold.amount
                )
                result.cost_limit_warning = hold.warning
            if managed:
                selection = NextVolume(volume_id=result.volume_id, volume_data=volume.volume_data)
                result.scheduled = await _save_next_volume(worker, selection, account)
            return result


@router.delete("/volumes/{volume_id}", response_model=VastMutationResult)
async def delete_vast_volume(volume_id: int, client: VastClient = Depends(get_vast_client)) -> VastMutationResult:
    with vast_api_errors():
        result = await client.delete(volume_id)
        if not result.success:
            raise HTTPException(status_code=502, detail="Vast.ai did not delete the volume.")
        await (await AsyncJobStore.get_instance()).spending.observe("vast", f"volume-{volume_id}", None)
        return result
