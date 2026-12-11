"""Vast.ai GPU marketplace endpoints."""

import os
from contextlib import contextmanager

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, FiniteFloat, ValidationError

from ...services.cloud.auth import require_permission
from ...services.cloud.auth.models import User
from ...services.cloud.credential_resolver import get_credential_resolver
from ...services.cloud.vast_client import (
    VastMutationResult,
    VastOffers,
    VastVolumeClient,
    VastVolumeConflict,
    VastVolumeCreated,
    VastVolumeOffers,
    VastVolumes,
    search_vast_offers,
)

check_vast_access = require_permission("api.access")
router = APIRouter(prefix="/providers/vast", dependencies=[Depends(check_vast_access)])


@contextmanager
def vast_api_errors():
    try:
        yield
    except VastVolumeConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="Could not reach the Vast.ai marketplace. Try again shortly.") from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {401, 403}:
            raise HTTPException(status_code=403, detail="Vast.ai rejected the API key or its permissions.") from exc
        raise HTTPException(status_code=502, detail="Vast.ai could not complete the request. Try again shortly.") from exc
    except ValidationError as exc:
        raise HTTPException(status_code=502, detail="Vast.ai returned an invalid response.") from exc


async def get_vast_volume_client(user: User = Depends(check_vast_access)) -> VastVolumeClient:
    token = os.environ.get("VAST_API_KEY", "").strip()
    if not token:
        token = await get_credential_resolver().get_credential("vast", "api_token", user_id=user.id)
    if not token:
        raise HTTPException(
            status_code=412, detail="Set VAST_API_KEY on the server or save your Vast.ai API key to manage volumes."
        )
    return VastVolumeClient(token)


@router.get("/offers", response_model=VastOffers)
async def list_vast_offers(
    num_gpus: int = Query(1, ge=1, le=8),
    min_vram_gb: int = Query(24, ge=1),
    min_hours: int = Query(6, ge=1),
    volume_id: int | None = Query(None, gt=0),
    user: User = Depends(check_vast_access),
) -> VastOffers:
    with vast_api_errors():
        machine_id = None
        if volume_id is not None:
            client = await get_vast_volume_client(user)
            owned = await client.list()
            volume = next((volume for volume in owned.volumes if volume.id == volume_id), None)
            if volume is None:
                raise HTTPException(status_code=404, detail="Vast.ai volume not found.")
            machine_id = volume.machine_id
        return await search_vast_offers(
            num_gpus=num_gpus, min_vram_gb=min_vram_gb, min_hours=min_hours, machine_id=machine_id
        )


class CreateVastVolume(BaseModel):
    offer_id: int = Field(gt=0)
    size_gb: int = Field(gt=0)
    name: str = Field(pattern=r"^[a-zA-Z0-9_]{1,64}$")
    max_usd_per_hour: FiniteFloat = Field(ge=0)


@router.get("/volumes", response_model=VastVolumes)
async def list_vast_volumes(client: VastVolumeClient = Depends(get_vast_volume_client)) -> VastVolumes:
    with vast_api_errors():
        return await client.list()


@router.get("/volume-offers", response_model=VastVolumeOffers)
async def list_vast_volume_offers(size_gb: int = Query(ge=1), client: VastVolumeClient = Depends(get_vast_volume_client)):
    with vast_api_errors():
        return await client.search(size_gb=size_gb)


@router.post("/volumes", response_model=VastVolumeCreated, status_code=201)
async def create_vast_volume(
    volume: CreateVastVolume, client: VastVolumeClient = Depends(get_vast_volume_client)
) -> VastVolumeCreated:
    with vast_api_errors():
        result = await client.create(**volume.model_dump())
        if not result.success:
            raise HTTPException(status_code=502, detail="Vast.ai did not create the volume.")
        return result


@router.delete("/volumes/{volume_id}", response_model=VastMutationResult)
async def delete_vast_volume(
    volume_id: int, client: VastVolumeClient = Depends(get_vast_volume_client)
) -> VastMutationResult:
    with vast_api_errors():
        result = await client.delete(volume_id)
        if not result.success:
            raise HTTPException(status_code=502, detail="Vast.ai did not delete the volume.")
        return result
