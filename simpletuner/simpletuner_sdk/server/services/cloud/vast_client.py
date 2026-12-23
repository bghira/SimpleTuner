"""Vast.ai GPU and local-volume operations."""

import asyncio
import json
import math
import os
import re
from collections.abc import AsyncIterator
from typing import Literal

import httpx
from pydantic import BaseModel, Field, PositiveInt, computed_field

from simpletuner.worker_protocol import WORKER_LOG_TAIL_SIZE

from ..worker_credentials import hash_token
from .vast_volume import VAST_MOUNT, volume_worker_args
from .worker_costs import Rate, RentalConflict, WorkerCost

VAST_API_URL = "https://console.vast.ai/api"
VAST_OFFERS_URL = f"{VAST_API_URL}/v0/bundles/"
VAST_INSTANCE_LIST_URL = f"{VAST_API_URL}/v1/instances/"
# ISO 3166-1 alpha-2 codes. Vast reports a country code at the end of geolocation.
VAST_COUNTRY_CODES = (
    "AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ "
    "BR BS BT BV BW BY BZ CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM "
    "DO DZ EC EE EG EH ER ES ET FI FJ FK FM FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS "
    "GT GU GW GY HK HM HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP KE KG KH KI KM KN "
    "KP KR KW KY KZ LA LB LC LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ "
    "MR MS MT MU MV MW MX MY MZ NA NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM "
    "PN PR PS PT PW PY QA RE RO RS RU RW SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV "
    "SX SY SZ TC TD TF TG TH TJ TK TL TM TN TO TR TT TV TW TZ UA UG UM US UY UZ VA VC VE VG VI "
    "VN VU WF WS YE YT ZA ZM ZW"
).split()
VAST_WORKER_DISK_GB = 60
VastImageVariant = Literal["standard", "devel"]
VAST_IMAGE_REPOSITORIES: dict[VastImageVariant, str] = {
    "standard": "bghira/simpletuner",
    "devel": "bghira/simpletuner-devel",
}
VAST_IMAGE_PREFIX = f"ghcr.io/{VAST_IMAGE_REPOSITORIES['standard']}:"
VAST_WORKER_TAG = "5.2.0-cu132-vast.1"


def vast_image(tag: str, variant: VastImageVariant = "standard") -> str:
    return f"ghcr.io/{VAST_IMAGE_REPOSITORIES[variant]}:{tag}"


def split_vast_image(image: str) -> tuple[VastImageVariant, str]:
    for variant in VAST_IMAGE_REPOSITORIES:
        prefix = vast_image("", variant)
        if image and image.startswith(prefix):
            return variant, image.removeprefix(prefix)
    raise VastOfferConflict("This instance does not use the SimpleTuner Docker image.")


VAST_WORKER_IMAGE = vast_image(VAST_WORKER_TAG)
VAST_VOLUME_IMAGE = VAST_WORKER_IMAGE
VAST_DEVEL_IMAGE = vast_image(VAST_WORKER_TAG, "devel")
VAST_LEGACY_IMAGE = vast_image("5.1.0-cu132-vast.1")
# Rounded unpacked linux/amd64 layer estimates. GHCR advertises compressed transfer sizes.
VAST_IMAGE_DISK_GB = {
    VAST_LEGACY_IMAGE: 16,
    vast_image("5.1.1-cu132-vast.1"): 16,
    VAST_WORKER_IMAGE: 16,
    VAST_DEVEL_IMAGE: 16,
}
VAST_IMAGE_UPDATE_MESSAGE = (
    "The 5.1.0 Vast worker cannot load embedded LyCORIS or prompt library files. "
    "In GPU Workers → Configure Worker → Storage, change the image to 5.1.1 or newer. "
    "If already selected, use Rebuild container. Back up container files first."
)
VAST_IMAGE_TAG = re.compile(r"([0-9]+)\.([0-9]+)\.([0-9]+)-cu132-vast\.([0-9]+)")


def needs_embedded_files(config: dict) -> bool:
    """The 5.1.0 Vast worker drops these objects when building trainer arguments."""
    return any(isinstance(config.get(key), dict) for key in ("lycoris_config", "user_prompt_library"))


def supports_volume_data(tag: str) -> bool:
    version = VAST_IMAGE_TAG.fullmatch(tag)
    return bool(version and tuple(map(int, version.groups()[:3])) >= (5, 2, 0))


def check_vast_worker_version(worker) -> None:
    if worker.package_version == "5.1.0" and not worker.code_revision and not worker.revision:
        raise VastOfferConflict(VAST_IMAGE_UPDATE_MESSAGE)


def relay_worker_image() -> str | None:
    """Operators can pin a trusted build before the next release image ships."""
    image = os.environ.get("SIMPLETUNER_CF_VAST_IMAGE")
    if image:
        if not re.fullmatch(r"[a-zA-Z0-9._:/-]+@sha256:[a-f0-9]{64}", image):
            raise ValueError("Pin SIMPLETUNER_CF_VAST_IMAGE by its SHA-256 digest.")
        return image
    version = VAST_IMAGE_TAG.fullmatch(VAST_WORKER_TAG)
    if version and tuple(map(int, version.groups()[:3])) > (5, 2, 0):
        return VAST_WORKER_IMAGE
    return None


def worker_environment(worker_id: str, token: str, url: str, *, relay_token: str | None = None) -> dict[str, str]:
    env = {
        "SIMPLETUNER_DISABLE_SSH": "1",
        "SIMPLETUNER_WORKER_TOKEN": token,
        "SIMPLETUNER_WORKER_NAME": worker_id,
        "SIMPLETUNER_WORKER_PERSISTENT": "true",
    }
    if relay_token:
        env.update(
            SIMPLETUNER_WORKER_TRANSPORT="cloudflare",
            SIMPLETUNER_WORKER_ID=worker_id,
            SIMPLETUNER_CF_RELAY_URL=url,
            SIMPLETUNER_CF_RELAY_TOKEN=relay_token,
        )
    else:
        env["SIMPLETUNER_ORCHESTRATOR_URL"] = url
    return env


def worker_connection_error(env: dict, worker_id: str, token_hash: str, url: str) -> str | None:
    if not env.get("SIMPLETUNER_ORCHESTRATOR_URL") or not env.get("SIMPLETUNER_WORKER_TOKEN"):
        return "The Vast instance is missing its worker connection settings."
    if env["SIMPLETUNER_ORCHESTRATOR_URL"] != url:
        return "This Vast instance was configured for a different Remote Access URL."
    if (
        hash_token(env["SIMPLETUNER_WORKER_TOKEN"]) != token_hash
        or env.get("SIMPLETUNER_WORKER_NAME") != worker_id
        or env.get("SIMPLETUNER_WORKER_PERSISTENT") != "true"
    ):
        return "The Vast instance has outdated worker credentials or settings."
    return None


async def published_vast_tags(variant: VastImageVariant = "standard") -> list[str]:
    """Only offer published SimpleTuner builds compatible with the Vast host filters."""
    repository = VAST_IMAGE_REPOSITORIES[variant]
    async with httpx.AsyncClient(base_url="https://ghcr.io", timeout=8) as client:
        token = await client.get("/token", params={"service": "ghcr.io", "scope": f"repository:{repository}:pull"})
        token.raise_for_status()
        headers = {"Authorization": f"Bearer {token.json()['token']}"}
        tags = {}
        params = {"n": "1000"}
        while True:
            response = await client.get(f"/v2/{repository}/tags/list", params=params, headers=headers)
            response.raise_for_status()
            page = response.json()["tags"]
            for tag in page:
                if match := VAST_IMAGE_TAG.fullmatch(tag):
                    tags[tag] = tuple(map(int, match.groups()))
            if "next" not in response.links:
                return sorted(tags, key=tags.get, reverse=True)
            params["last"] = page[-1]


class VastContainerMissing(Exception):
    """Docker could not find the requested worker container."""


class VastOfferConflict(RentalConflict):
    """An offer or attachment changed since it was displayed."""


class VastCapacityUnavailable(VastOfferConflict):
    """The requested machine cannot supply the GPU right now."""


class VastInstanceMissing(VastOfferConflict):
    """Vast confirmed that the referenced instance is absent."""


def _power_error(instance_id: int, state: str, status: int, payload: dict) -> VastOfferConflict:
    action = "start" if state == "running" else "stop"
    prefix = f"Vast.ai couldn't {action} instance #{instance_id}. "
    # Provider text can include credentials. Only return known explanations to the job log.
    detail = " ".join(str(payload.get(key, "")) for key in ("error", "msg", "message")).lower()
    detail = " ".join(detail.replace("_", " ").replace("-", " ").split())
    if status == 402 or any(term in detail for term in ("credit", "funds", "balance", "payment", "billing")):
        reason = "Check your Vast.ai billing and available credit before trying again."
    elif status in (401, 403) or any(term in detail for term in ("api key", "permission", "unauthorized")):
        reason = "Check the API key and its instance management permissions in Vast.ai."
    elif status == 404 or "instance not found" in detail:
        reason = "The rental could not be found. Check the account or choose another worker."
    elif status == 429 or "rate limit" in detail:
        reason = "Vast.ai is rate limiting requests. Wait a moment and try again."
    elif state == "running" and "required resources are currently unavailable" in detail:
        return VastCapacityUnavailable(prefix + "This host lacks the resources to restart the instance.")
    elif (
        state == "running"
        and "gpu" in detail
        and any(
            term in detail
            for term in (
                "unavailable",
                "not available",
                "not enough",
                "no free",
                "no available",
                "no gpu",
                "insufficient",
                "in use",
                "already rented",
                "busy",
                "not free",
            )
        )
    ):
        return VastCapacityUnavailable(prefix + "This machine has no free GPU for the rental.")
    elif "offline" in detail:
        reason = "The host is offline. Wait for it to reconnect or choose another worker."
    else:
        reason = "Open Instances in Vast.ai to check the rental."
        if state == "running":
            reason += " A stopped instance keeps the disk but doesn't reserve a GPU. Retry later or select another worker."
    return VastOfferConflict(prefix + reason)


class VastOffer(BaseModel):
    id: int
    host_id: int
    machine_id: int
    gpu_name: str
    num_gpus: int
    vram_mib: int = Field(validation_alias="gpu_ram")
    usd_per_hour: Rate = Field(validation_alias="dph_total")
    duration_seconds: float = Field(validation_alias="duration")
    geolocation: str | None = None
    storage_usd_per_gb_month: Rate | None = Field(default=None, validation_alias="storage_cost")
    disk_space_gb: float | None = Field(default=None, validation_alias="disk_space")
    download_mbps: float | None = Field(default=None, validation_alias="inet_down")
    upload_mbps: float | None = Field(default=None, validation_alias="inet_up")
    download_usd_per_tib: float | None = Field(default=None, validation_alias="internet_down_cost_per_tb")
    upload_usd_per_tib: float | None = Field(default=None, validation_alias="internet_up_cost_per_tb")


class VastOffers(BaseModel):
    offers: list[VastOffer]


async def search_vast_offers(
    *,
    num_gpus: int,
    min_vram_gb: int,
    min_hours: int,
    disk_gb: int = VAST_WORKER_DISK_GB,
    min_download_mbps: float = 0,
    min_upload_mbps: float = 0,
    machine_id: int | None = None,
    host_ids: list[int] | None = None,
    banned_hosts: set[int] | None = None,
    excluded_countries: set[str] | None = None,
    offer_id: int | None = None,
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
        # Allow for driver-reserved memory on nominal-capacity cards.
        "gpu_ram": {"gte": min_vram_gb * 1000 - 128},
        "disk_space": {"gte": disk_gb},
        "allocated_storage": disk_gb,
        "duration": {"gte": min_hours * 3600},
        "order": [["dph_total", "asc"]],
        "limit": 20,
    }
    if min_download_mbps:
        query["inet_down"] = {"gte": min_download_mbps}
    if min_upload_mbps:
        query["inet_up"] = {"gte": min_upload_mbps}
    if offer_id is not None:
        query["ask_contract_id"] = {"eq": offer_id}
    if machine_id is not None:
        query["machine_id"] = {"eq": machine_id}
    if host_ids is not None:
        if not host_ids:
            return VastOffers(offers=[])
        query["host_id"] = {"in": host_ids}
    elif banned_hosts:
        query["host_id"] = {"notin": sorted(banned_hosts)}
    if excluded_countries:
        query["geolocation"] = {"notin": sorted(excluded_countries)}
    # Public catalog search does not require a user or server API key.
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.post(VAST_OFFERS_URL, json=query)
        response.raise_for_status()
    results = VastOffers.model_validate_json(response.content)
    results.offers = [
        offer
        for offer in results.offers
        if (host_ids is None or offer.host_id in host_ids)
        and (not banned_hosts or offer.host_id not in banned_hosts)
        and (
            not excluded_countries or (offer.geolocation or "").rsplit(",", 1)[-1].strip().upper() not in excluded_countries
        )
        and (offer.disk_space_gb is None or offer.disk_space_gb >= disk_gb)
        and (not min_download_mbps or (offer.download_mbps is not None and offer.download_mbps >= min_download_mbps))
        and (not min_upload_mbps or (offer.upload_mbps is not None and offer.upload_mbps >= min_upload_mbps))
    ]
    return results


class VastVolume(BaseModel):
    id: int
    machine_id: int
    label: str | None = None
    status: str
    size_gb: float = Field(validation_alias="disk_space")
    usd_per_hour: Rate = Field(validation_alias="storage_total_cost")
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
    usd_per_hour: Rate = Field(validation_alias="storage_total_cost")


class VastVolumeOffers(BaseModel):
    offers: list[VastVolumeOffer]


class VastVolumeCreated(BaseModel):
    scheduled: bool = False
    hourly: Rate = Field(default=0, exclude=True)
    cost_limit_warning: str | None = None
    success: bool
    volume_id: int


class VastMutationResult(BaseModel):
    success: bool


class VastInstance(BaseModel):
    id: PositiveInt
    geolocation: str | None = None
    host_id: PositiveInt | None = None
    gpu_name: str | None = None
    num_gpus: int | None = None
    actual_status: str | None = None
    cur_state: str | None = None
    label: str | None = Field(default=None, exclude=True)
    intended_status: str | None = Field(default=None, exclude=True)
    next_state: str | None = Field(default=None, exclude=True)
    dph_total: Rate | None = Field(default=None, exclude=True)
    dph_base: Rate | None = Field(default=None, exclude=True)
    storage_total_cost: Rate | None = Field(default=None, exclude=True)
    disk_space: float | None = Field(default=None, exclude=True)
    internet_down_cost_per_tb: Rate | None = Field(default=None, exclude=True)
    internet_up_cost_per_tb: Rate | None = Field(default=None, exclude=True)

    @property
    def stopped(self) -> bool:
        if self.cur_state != "stopped" or self.intended_status != "stopped" or self.next_state not in (None, "stopped"):
            return False
        # Stopped containers can report created before first start or loading after recycling.
        if self.actual_status in ("created", "loading"):
            return self.next_state == "stopped"
        return self.actual_status in ("exited", "stopped")

    @property
    def provider_state(self) -> str:
        if self.intended_status == "stopped":
            if self.cur_state == "stopped" and self.actual_status not in ("running", "scheduling"):
                return "stopped"
            return "stopping"
        return self.actual_status or self.cur_state or "unknown"

    @computed_field
    @property
    def cost(self) -> WorkerCost:
        billing_state = self.cur_state or self.actual_status
        stopped = billing_state == "stopped"
        return WorkerCost(
            resource_id=str(self.id),
            state=self.provider_state,
            current=self.storage_total_cost if stopped else self.dph_total if billing_state == "running" else None,
            running=self.dph_total,
            compute=0 if stopped else self.dph_base if billing_state == "running" else None,
            storage=self.storage_total_cost,
            disk_gb=self.disk_space,
            download_per_tib=self.internet_down_cost_per_tb,
            upload_per_tib=self.internet_up_cost_per_tb,
            hardware=f"{self.num_gpus} × {self.gpu_name}" if self.num_gpus and self.gpu_name else self.gpu_name,
        )


class VastInstanceCreated(BaseModel):
    success: bool
    new_contract: PositiveInt | None = None


async def vast_api_token(user_id, resolver):
    return os.environ.get("VAST_API_KEY", "").strip() or await resolver.get_credential("vast", "api_token", user_id=user_id)


class VastClient:
    def __init__(self, token: str):
        self._token = token

    async def _request(self, method: str, path: str, **kwargs) -> bytes:
        async with httpx.AsyncClient(
            base_url=f"{VAST_API_URL}/v0", headers={"Authorization": f"Bearer {self._token}"}, timeout=12
        ) as client:
            response = await client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.content

    async def test_access(self):
        await self._request("GET", "users/current/")

    async def account_id(self) -> int:
        return int(json.loads(await self._request("GET", "users/current/"))["id"])

    async def _pages(self, path: str, **params) -> AsyncIterator[dict]:
        seen = set()
        while True:
            page = json.loads(await self._request("GET", path, params=params))
            if not isinstance(page, dict) or page.get("success") is not True or "next_token" not in page:
                raise ValueError("Unable to verify Vast page")
            yield page
            token = page["next_token"]
            if token is None:
                return
            if not isinstance(token, str) or not token or token in seen:
                raise ValueError("Invalid Vast pagination cursor")
            seen.add(token)
            params["after_token"] = token

    async def charges(self, now: int):
        """Fetch whole contract totals including transfers, without counting child items twice."""
        filters = {"day": {"gte": now - 31 * 86400, "lte": now}, "type": {"in": ["instance", "volume"]}}
        result = {}
        async for page in self._pages("charges", select_filters=json.dumps(filters), format="table", limit=500):
            for item in page["results"]:
                start, end, amount = int(item["start"]), int(item["end"]), float(item["amount"])
                if start >= end or not math.isfinite(amount) or amount < 0:
                    raise ValueError("Invalid charge interval")
                result.setdefault(item["source"], []).append((start, end, amount))
        return result

    async def _instances(self) -> list[dict]:
        instances = []
        async for page in self._pages(VAST_INSTANCE_LIST_URL):
            items = page.get("instances")
            if not isinstance(items, list) or any(not isinstance(item, dict) or not item.get("id") for item in items):
                raise ValueError("Unable to verify Vast inventory")
            instances.extend(items)
        return instances

    async def list_instances(self) -> list[VastInstance]:
        return [VastInstance.model_validate(item) for item in await self._instances()]

    async def _find_worker_instance(self, instance_id: int, worker_id: str) -> dict | None:
        instance = next((item for item in await self._instances() if int(item["id"]) == instance_id), None)
        if instance is not None and instance.get("label") != worker_id:
            raise ValueError("Instance no longer matches this worker")
        return instance

    async def worker_instance(self, instance_id: int, worker_id: str) -> dict:
        try:
            data = json.loads(await self._request("GET", f"instances/{instance_id}/"))
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            raise VastInstanceMissing("Vast instance no longer exists.") from exc
        if not isinstance(data, dict) or data.get("success") is False or "instances" not in data:
            raise VastOfferConflict("Could not verify the Vast instance.")
        instance = data["instances"]
        if instance is None:
            raise VastInstanceMissing("Vast instance no longer exists.")
        if not isinstance(instance, dict) or not instance.get("id"):
            raise VastOfferConflict("Could not verify the Vast instance.")
        if int(instance["id"]) != instance_id or instance.get("label") != worker_id:
            raise VastOfferConflict("Vast instance no longer matches this worker.")
        return instance

    async def replacement_candidate(self, previous_id: int, worker_id: str) -> int | None:
        instances = await self._instances()
        matches = [int(i["id"]) for i in instances if i.get("label") == worker_id]
        if any(int(i["id"]) == previous_id for i in instances) or len(matches) > 1:
            raise VastOfferConflict("Vast inventory changed. Check the existing rentals before retrying.")
        return matches[0] if matches else None

    async def update_worker_image(self, instance_id: int, image: str, env: dict[str, str]) -> None:
        # Vast replaces the instance environment even when only the image changes.
        result = await self._request(
            "PUT",
            f"instances/update_template/{instance_id}/",
            json={"id": instance_id, "image": image, "env": env},
        )
        if not VastMutationResult.model_validate_json(result).success:
            raise VastOfferConflict("Vast.ai declined the Docker image update. Check the instance in Vast.ai.")

    async def recycle_instance(self, instance_id: int) -> None:
        # Updating the template alone can leave the host restarting the original container.
        result = await self._request("PUT", f"instances/recycle/{instance_id}/")
        if not VastMutationResult.model_validate_json(result).success:
            raise VastOfferConflict("Vast.ai declined the container rebuild. Check the instance in Vast.ai.")

    async def set_instance_state(self, instance_id: int, state: Literal["running", "stopped"]):
        try:
            raw = await self._request("PUT", f"instances/{instance_id}/", json={"state": state})
        except httpx.HTTPStatusError as exc:
            response = exc.response
            if not response.is_client_error or response.status_code == 408:
                raise
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            raise _power_error(
                instance_id, state, response.status_code, payload if isinstance(payload, dict) else {}
            ) from exc
        payload = json.loads(raw)
        if not VastMutationResult.model_validate(payload).success:
            raise _power_error(instance_id, state, 200, payload)

    async def worker_logs(self, instance_id: int, worker_id: str) -> str:
        instance = await self._find_worker_instance(instance_id, worker_id)
        if instance is None:
            return ""
        result = json.loads(await self._request("PUT", f"instances/request_logs/{instance_id}/", json={"tail": "1000"}))
        if result.get("success") is False or not result.get("result_url"):
            return ""
        url = httpx.URL(result["result_url"])
        if url.scheme != "https":
            raise ValueError("Expected HTTPS for Vast log download")
        # Vast publishes the file asynchronously. Its download URL needs no API token.
        async with httpx.AsyncClient(timeout=5) as client:
            for attempt in range(10):
                if attempt:
                    await asyncio.sleep(1)
                response = await client.get(url, headers={"Range": f"bytes=-{WORKER_LOG_TAIL_SIZE}"})
                if response.status_code not in (403, 404):
                    response.raise_for_status()
                    text = response.text
                    if text.strip() == f"Error response from daemon: No such container: C.{instance_id}":
                        name = f"Vast.ai instance #{instance_id}"
                        if instance.get("cur_state") == instance.get("intended_status") == "stopped":
                            raise VastContainerMissing(f"{name} is stopped. No container logs are available.")
                        if instance.get("actual_status") in ("loading", "scheduling"):
                            raise VastContainerMissing(
                                f"{name} is starting. Check the logs again once the container starts."
                            )
                        raise VastContainerMissing(
                            f"Docker could not find the container for {name}. Check the instance in Vast.ai."
                        )
                    return text
        return ""

    async def delete_stopped_instance(self, instance_id: int, worker_id: str, account: int | None, check_idle):
        if account is not None and await self.account_id() != account:
            raise VastOfferConflict("The Vast account changed. Restore the original API key.")
        try:
            instance = await self.worker_instance(instance_id, worker_id)
        except VastInstanceMissing:
            if await self.replacement_candidate(instance_id, worker_id):
                raise VastOfferConflict("The worker rental changed. Refresh the worker list.")
            return
        if not VastInstance.model_validate(instance).stopped:
            raise VastOfferConflict("Vast has not confirmed that this instance is stopped.")
        await check_idle()
        result = await self._request("DELETE", f"instances/{instance_id}/", json={})
        if not VastMutationResult.model_validate_json(result).success:
            raise VastOfferConflict("Vast declined the deletion. Refresh the instance status before retrying.")

    async def release_worker(self, instance_id: int, worker_id: str, account: int) -> bool:
        if await self.account_id() != account:
            raise ValueError("Vast account changed")
        if await self._find_worker_instance(instance_id, worker_id) is None:
            return True
        await self._request("DELETE", f"instances/{instance_id}/")
        return False

    async def deploy(
        self,
        *,
        offer_id: int,
        worker_id: str,
        token: str,
        url: str,
        storage_only: bool,
        volume_id: int | None,
        volume_data: bool = False,
        image: str = VAST_WORKER_IMAGE,
        relay_token: str | None = None,
        disk_gb: int = VAST_WORKER_DISK_GB,
    ) -> int:
        payload = {
            "client_id": "me",
            "label": worker_id,
            "image": image,
            "disk": disk_gb,
            "runtype": "args",
            "args": volume_worker_args() if volume_data else ["simpletuner", "worker"],
            "env": worker_environment(worker_id, token, url, relay_token=relay_token),
            "target_state": "stopped" if storage_only else "running",
            "cancel_unavail": not storage_only,
        }
        if volume_id is not None:
            payload["volume_info"] = {"mount_path": str(VAST_MOUNT), "create_new": False, "volume_id": volume_id}
        response = await self._request("PUT", f"/asks/{offer_id}/", json=payload)
        result = VastInstanceCreated.model_validate_json(response)
        # Vast returns success=false with a billable contract when created stopped.
        if result.new_contract is not None:
            return result.new_contract
        if not result.success:
            raise VastOfferConflict("Vast.ai declined the rental. Refresh the offers and try again.")
        raise httpx.RequestError("Vast.ai did not return an instance ID.")

    async def list(self) -> VastVolumes:
        response = await self._request("GET", "/volumes/", params={"owner": "me", "type": "local_volume"})
        return VastVolumes.model_validate_json(response)

    async def search(self, *, machine_id: int, size_gb: int, offer_id: int | None = None) -> VastVolumeOffers:
        query = {
            "verified": {"eq": True},
            "external": {"eq": False},
            "machine_id": {"eq": machine_id},
            "disk_space": {"gte": size_gb},
            "allocated_storage": size_gb,
            "order": [["storage_total_cost", "asc"]],
            "limit": 20 if offer_id is None else 1,
        }
        if offer_id is not None:
            query["ask_contract_id"] = {"eq": offer_id}
        response = await self._request("POST", "/volumes/search/", json=query)
        results = VastVolumeOffers.model_validate_json(response)
        results.offers = [
            offer for offer in results.offers if offer.machine_id == machine_id and offer.available_gb >= size_gb
        ]
        return results

    async def create(
        self, *, machine_id: int, offer_id: int, size_gb: int, name: str, max_usd_per_hour: float
    ) -> VastVolumeCreated:
        refreshed = await self.search(machine_id=machine_id, size_gb=size_gb, offer_id=offer_id)
        matching = next((offer for offer in refreshed.offers if offer.id == offer_id), None)
        if matching is None or matching.usd_per_hour > max_usd_per_hour:
            raise VastOfferConflict("The volume offer is no longer available at that price. Search again.")
        response = await self._request("PUT", "/volumes/", json={"id": offer_id, "size": size_gb, "name": name})
        result = VastVolumeCreated.model_validate_json(response)
        result.hourly = matching.usd_per_hour
        return result

    async def delete(self, volume_id: int) -> VastMutationResult:
        volumes = await self.list()
        volume = next((volume for volume in volumes.volumes if volume.id == volume_id), None)
        if volume is None:
            return VastMutationResult(success=True)
        if volume.attached:
            raise VastOfferConflict("This volume is still attached. Delete the instance in Vast.ai before removing it.")
        response = await self._request("DELETE", "/volumes/", params={"id": volume_id})
        return VastMutationResult.model_validate_json(response)
