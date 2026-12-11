"""Vast.ai GPU and local-volume operations."""

import httpx
from pydantic import BaseModel, Field, computed_field

VAST_API_URL = "https://console.vast.ai/api/v0"
VAST_OFFERS_URL = f"{VAST_API_URL}/bundles/"
VAST_WORKER_DISK_GB = 60


class VastVolumeConflict(ValueError):
    """A volume offer or attachment changed since it was displayed."""


class VastOffer(BaseModel):
    id: int
    gpu_name: str
    num_gpus: int
    vram_mib: int = Field(validation_alias="gpu_ram")
    usd_per_hour: float = Field(validation_alias="dph_total")
    duration_seconds: float = Field(validation_alias="duration")
    geolocation: str | None = None
    download_mbps: float | None = Field(default=None, validation_alias="inet_down")
    upload_mbps: float | None = Field(default=None, validation_alias="inet_up")
    download_usd_per_tib: float | None = Field(default=None, validation_alias="internet_down_cost_per_tb")
    upload_usd_per_tib: float | None = Field(default=None, validation_alias="internet_up_cost_per_tb")


class VastOffers(BaseModel):
    offers: list[VastOffer]


async def search_vast_offers(
    *, num_gpus: int, min_vram_gb: int, min_hours: int, machine_id: int | None = None
) -> VastOffers:
    """Find verified, rentable hosts compatible with the CUDA 13.2 worker image."""
    query = {
        "type": "on-demand",
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "gpu_arch": {"eq": "nvidia"},
        "cpu_arch": {"eq": "amd64"},
        "compute_cap": {"gte": 800},
        "cuda_max_good": {"gte": 13.2},
        "num_gpus": {"eq": num_gpus},
        "gpu_ram": {"gte": min_vram_gb * 1000},
        "disk_space": {"gte": VAST_WORKER_DISK_GB},
        "allocated_storage": VAST_WORKER_DISK_GB,
        "duration": {"gte": min_hours * 3600},
        "order": [["dph_total", "asc"]],
        "limit": 20,
    }
    if machine_id is not None:
        query["machine_id"] = {"eq": machine_id}
    # Public catalog search does not require a user or server API key.
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.post(VAST_OFFERS_URL, json=query)
        response.raise_for_status()
    return VastOffers.model_validate_json(response.content)


class VastVolume(BaseModel):
    id: int
    machine_id: int
    label: str | None = None
    status: str
    size_gb: float = Field(validation_alias="disk_space")
    usd_per_hour: float = Field(validation_alias="storage_total_cost")
    instances: list[dict] = Field(exclude=True)

    @computed_field
    @property
    def attached(self) -> bool:
        return bool(self.instances)


class VastVolumes(BaseModel):
    volumes: list[VastVolume]


class VastVolumeOffer(BaseModel):
    id: int
    machine_id: int
    available_gb: float = Field(validation_alias="disk_space")
    usd_per_hour: float = Field(validation_alias="storage_total_cost")


class VastVolumeOffers(BaseModel):
    offers: list[VastVolumeOffer]


class VastVolumeCreated(BaseModel):
    success: bool
    volume_id: int


class VastMutationResult(BaseModel):
    success: bool


class VastVolumeClient:
    def __init__(self, token: str):
        self._token = token

    async def _request(self, method: str, path: str, **kwargs) -> bytes:
        async with httpx.AsyncClient(
            base_url=VAST_API_URL, headers={"Authorization": f"Bearer {self._token}"}, timeout=12
        ) as client:
            response = await client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.content

    async def list(self) -> VastVolumes:
        response = await self._request("GET", "/volumes/", params={"owner": "me", "type": "local_volume"})
        return VastVolumes.model_validate_json(response)

    async def search(self, *, size_gb: int, offer_id: int | None = None) -> VastVolumeOffers:
        query = {
            "verified": {"eq": True},
            "external": {"eq": False},
            "disk_space": {"gte": size_gb},
            "allocated_storage": size_gb,
            "order": [["storage_total_cost", "asc"]],
            "limit": 20 if offer_id is None else 1,
        }
        if offer_id is not None:
            query["ask_contract_id"] = {"eq": offer_id}
        response = await self._request("POST", "/volumes/search/", json=query)
        return VastVolumeOffers.model_validate_json(response)

    async def create(self, *, offer_id: int, size_gb: int, name: str, max_usd_per_hour: float) -> VastVolumeCreated:
        refreshed = await self.search(size_gb=size_gb, offer_id=offer_id)
        matching = next((offer for offer in refreshed.offers if offer.id == offer_id), None)
        if matching is None or matching.usd_per_hour > max_usd_per_hour:
            raise VastVolumeConflict("The volume offer is no longer available at that price. Search again.")
        response = await self._request("PUT", "/volumes/", json={"id": offer_id, "size": size_gb, "name": name})
        return VastVolumeCreated.model_validate_json(response)

    async def delete(self, volume_id: int) -> VastMutationResult:
        volumes = await self.list()
        volume = next((volume for volume in volumes.volumes if volume.id == volume_id), None)
        if volume is None:
            return VastMutationResult(success=True)
        if volume.attached:
            raise VastVolumeConflict("This volume is still attached. Delete the instance in Vast.ai before removing it.")
        response = await self._request("DELETE", "/volumes/", params={"id": volume_id})
        return VastMutationResult.model_validate_json(response)
