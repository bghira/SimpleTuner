"""GPU worker pools shared by Cloud providers."""

import asyncio
import logging
import sqlite3
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from ...services.cloud.auth import UserStore, require_permission
from ...services.cloud.auth.models import User
from ...services.cloud.pool_providers import ReplicatePoolProvider, pool_providers
from ...services.cloud.replicate_profiles import REPLICATE_HARDWARE_PROFILES, list_replicate_hardware_profiles
from ...services.cloud.storage.worker_pools import WorkerPoolStore
from ...services.cloud.vast_client import relay_worker_image
from ...services.cloud.worker_pools import (
    Member,
    Placement,
    PoolName,
    PoolScheduler,
    PoolSetupError,
    PricingPolicy,
    Requirements,
    Start,
    pool_connection,
    rank_offers,
    resolve_pool_transport,
)
from ...services.cloudflare_config import WorkerTransport
from ...services.worker_repository import get_worker_repository

logger = logging.getLogger(__name__)
manage_workers = require_permission("admin.workers")
check_access = require_permission("api.access")
router = APIRouter(prefix="/worker-pools", dependencies=[Depends(check_access)])


async def get_pool_store() -> WorkerPoolStore:
    return await WorkerPoolStore.get_instance()


class Membership(BaseModel):
    pool: PoolName
    member: Member
    transport: WorkerTransport = "direct"


class PoolPricing(BaseModel, extra="forbid"):
    pool: PoolName
    pricing_policy: PricingPolicy


@router.get("")
async def pools(user: User = Depends(manage_workers), store: WorkerPoolStore = Depends(get_pool_store)):
    settings = await store.settings(user.id)

    return {
        "default_transport": await resolve_pool_transport(),
        "pools": settings.pools,
        "pricing_policies": settings.pricing_policies,
        "profiles": list_replicate_hardware_profiles(),
    }


@router.put("/pricing-policy")
async def set_pricing_policy(
    body: PoolPricing, user: User = Depends(manage_workers), store: WorkerPoolStore = Depends(get_pool_store)
):
    def change(settings):
        if body.pool not in settings.pools:
            raise HTTPException(404, "Worker pool not found.")
        settings.pricing_policies[body.pool] = body.pricing_policy

    return (await store.update(user.id, change)).pricing_policies


@router.get("/replicate/versions")
async def versions(profile: str, user: User = Depends(manage_workers), transport: WorkerTransport = "direct"):
    if profile not in REPLICATE_HARDWARE_PROFILES:
        raise HTTPException(422, "Unknown Replicate hardware profile.")
    try:
        return await ReplicatePoolProvider(user.id).versions(profile, transport)
    except (ValueError, httpx.HTTPError) as exc:
        raise HTTPException(502, "Check your Replicate credential and profile access.") from exc


@router.put("/members")
async def add_member(
    body: Membership, user: User = Depends(manage_workers), store: WorkerPoolStore = Depends(get_pool_store)
):
    member = body.member
    if member.provider == "replicate":
        profile, _, version = member.target.partition(":")
        if version not in await versions(profile, user, body.transport):
            raise HTTPException(409, "Choose a worker-compatible Advanced Trainer version.")
    elif member.provider == "vast":
        if not member.target.isascii() or not member.target.isdigit() or member.target.startswith("0"):
            raise HTTPException(422, "Enter a positive Vast host ID.")
    else:
        raise HTTPException(422, "Unknown worker provider.")

    def add(settings):
        if member.provider == "vast" and int(member.target) in settings.bans:
            raise HTTPException(409, "Unban this host in Vast.ai first.")
        settings.add(body.pool, member)

    return (await store.update(user.id, add)).pools


@router.delete("/members")
async def remove_member(
    body: Membership, user: User = Depends(manage_workers), store: WorkerPoolStore = Depends(get_pool_store)
):
    return (await store.update(user.id, lambda settings: settings.remove(body.pool, body.member))).pools


@router.post("/quotes")
async def quotes(body: Requirements, user: User = Depends(manage_workers), store: WorkerPoolStore = Depends(get_pool_store)):
    settings = await store.settings(user.id)
    policy = settings.pricing_policy(body.pool)
    transport = await resolve_pool_transport(body.transport)
    members = settings.pools.get(body.pool, [])
    requirements = body.model_copy(update={"transport": transport})
    offers, unavailable = await rank_offers(pool_providers(user.id), members, requirements, policy)
    notes = []
    if transport == "cloudflare":
        if any(m.provider == "vast" for m in members) and "vast" not in unavailable and not relay_worker_image():
            notes.append("Vast.ai needs a relay-capable image. Ask the server operator to set SIMPLETUNER_CF_VAST_IMAGE.")
        if any(m.provider == "replicate" for m in members) and not any(q.member.provider == "replicate" for q in offers):
            notes.append("Check that your Replicate trainer version supports Cloudflare workers.")
    return {"offers": offers, "unavailable": unavailable, "pricing_policy": policy, "transport": transport, "notes": notes}


def _remote_url(app):
    remote = getattr(app.state, "remote_access", None)
    return remote.advertised_url if remote else None


@router.post("/deployments", status_code=202)
async def deploy(
    body: Start, request: Request, user: User = Depends(manage_workers), store: WorkerPoolStore = Depends(get_pool_store)
):
    try:
        connection = await pool_connection(body, user.id, lambda: _remote_url(request.app))
    except PoolSetupError as exc:
        raise HTTPException(409, str(exc)) from exc
    body.quoted_transport = connection.transport
    dispatcher = getattr(request.app.state, "pool_dispatch", None)
    if dispatcher is None or dispatcher.done():
        raise HTTPException(503, "Worker pool scheduler is unavailable.")
    settings = await store.settings(user.id)
    registered = set(settings.pools.get(body.pool, []))
    if not all(q.member in registered for q in body.offers):
        raise HTTPException(409, "Pool membership changed. Refresh the offers.")
    if body.pricing_policy != settings.pricing_policy(body.pool):
        raise HTTPException(409, "Pool pricing policy changed. Refresh the offers.")
    try:
        await store.submit(Placement(user_id=user.id, request=body))
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "Already submitted. Check pool deployments.") from exc
    return {"request_id": body.request_id}


@router.get("/deployments")
async def deployments(user: User = Depends(manage_workers), store: WorkerPoolStore = Depends(get_pool_store)):
    return [
        {
            "request_id": state.request.request_id,
            "pool": state.request.pool,
            "pricing_policy": state.request.pricing_policy,
            "transport": state.request.quoted_transport or "direct",
            "phase": state.phase,
            "worker_id": state.worker_id if state.attempted else None,
            "attempts": len(state.attempted),
            "selected": state.selected,
            "resource": state.resource.id if state.resource else None,
            "message": state.message,
            "cancel": cancel,
            "timed_out": state.timed_out,
        }
        for state, cancel in await store.placements(user.id)
    ]


@router.post("/deployments/{request_id}/cancel")
async def cancel_deployment(
    request_id: UUID, user: User = Depends(manage_workers), store: WorkerPoolStore = Depends(get_pool_store)
):
    if not await store.cancel(user.id, request_id):
        raise HTTPException(409, "Startup has ended. Manage connected workers with their provider.")
    return {"cancel": True}


async def dispatch_pool_workers(app):
    from ..workers import is_worker_connected

    store = await get_pool_store()

    async def advance(state, cancel):
        scheduler = PoolScheduler(
            store,
            get_worker_repository(),
            pool_providers(state.user_id),
            is_worker_connected,
            lambda: _remote_url(app),
        )
        try:
            if state.phase == "queued" and not cancel:
                user = await UserStore().get_user(state.user_id)
                if not user or not user.has_permission("admin.workers") or not user.has_permission("api.access"):
                    state.phase = "failed"
                    state.message = "Worker deployment permission no longer available."
                    return await store.save(state)
            await scheduler.advance(state, cancel)
        except Exception as exc:
            logger.error("Worker startup %s paused (%s)", state.worker_id, type(exc).__name__)
            if state.phase == "releasing":
                state.message = "Could not verify termination. Check provider access. Replacement paused."
                await store.save(state)

    while True:
        try:
            await asyncio.gather(*(advance(state, cancel) for state, cancel in await store.placements()))
        except sqlite3.Error:
            logger.exception("Cannot read worker pool deployments")
        await asyncio.sleep(5)
