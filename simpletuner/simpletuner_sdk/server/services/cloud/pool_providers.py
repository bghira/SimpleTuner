"""Translate provider inventory and allocation handles into worker pool offers."""

import asyncio
import json
from decimal import Decimal

import httpx

from ...models.worker import WorkerStatus, WorkerType
from .container import get_job_store
from .credential_resolver import get_credential_resolver
from .replicate_client import REPLICATE_API_BASE, ReplicateCogClient, get_hardware_info_async, profile_rate
from .replicate_profiles import REPLICATE_HARDWARE_PROFILES
from .storage.worker_pools import WorkerPoolStore
from .vast_client import (
    VAST_WORKER_DISK_GB,
    VAST_WORKER_IMAGE,
    VastClient,
    VastOfferConflict,
    relay_worker_image,
    search_vast_offers,
    vast_api_token,
)
from .worker_costs import WorkerCost
from .worker_pools import Member, Offer, PoolConnection, Rejected, Rental, Requirements


class VastPoolProvider:
    worker_type = WorkerType.PERSISTENT

    def __init__(self, user_id):
        self.user_id = user_id

    async def client(self):
        token = await vast_api_token(self.user_id, get_credential_resolver())
        if not token:
            raise ValueError("Missing Vast credential")
        return VastClient(token)

    async def worker_costs(self, workers):
        rentals = [(w, w.labels.get("pool_resource" if "worker_pool" in w.labels else "vast_instance")) for w in workers]
        if not any(rental for _, rental in rentals):
            return {}
        client = await self.client()
        inventory = {str(i.id): i for i in await client.list_instances()}
        costs = {}
        for worker, rental in rentals:
            key = worker.worker_id
            if not rental:
                continue
            instance = inventory.get(rental)
            if not instance:
                costs[key] = WorkerCost(resource_id=rental, state="not found")
            elif instance.label == key:
                costs[key] = instance.cost
                costs[key].can_delete = (
                    instance.stopped
                    and "worker_pool" not in worker.labels
                    and worker.status == WorkerStatus.OFFLINE
                    and not worker.power_session
                    and not worker.current_job_id
                )
                if costs[key].can_delete:
                    costs[key].delete_at = (worker.vast_rental or {}).get("delete_at")
        return costs

    async def delete_stopped(self, worker, resource_id, check_idle):
        if not worker.persistent or "worker_pool" in worker.labels or worker.labels.get("vast_instance") != resource_id:
            raise VastOfferConflict("This is not the current standalone Vast rental.")
        client = await self.client()
        await client.delete_stopped_instance(
            int(resource_id), worker.worker_id, (worker.vast_rental or {}).get("account"), check_idle
        )

    async def quotes(self, targets: list[str], requirements: Requirements):
        if requirements.transport == "cloudflare" and not relay_worker_image():
            return []
        await self.client()
        store = await WorkerPoolStore.get_instance()
        prefs = await store.settings(self.user_id)
        inventory = await search_vast_offers(
            excluded_countries=prefs.excluded_countries,
            num_gpus=requirements.num_gpus,
            min_vram_gb=requirements.min_vram_gb,
            min_hours=requirements.min_hours,
            disk_gb=requirements.disk_gb or VAST_WORKER_DISK_GB,
            min_download_mbps=requirements.min_download_mbps,
            min_upload_mbps=requirements.min_upload_mbps,
            host_ids=list(map(int, targets)),
        )
        quotes = []
        for item in inventory.offers:
            if (
                item.num_gpus != requirements.num_gpus
                or item.vram_mib < requirements.min_vram_gb * 1000 - 128
                or item.duration_seconds < requirements.min_hours * 3600
            ):
                continue
            transfer = Decimal(0)
            for traffic, rate in (
                (requirements.download_tib, item.download_usd_per_tib),
                (requirements.upload_tib, item.upload_usd_per_tib),
            ):
                if traffic and (rate is None or rate < 0):
                    break
                if traffic:
                    transfer += Decimal(str(traffic)) * Decimal(str(rate))
            else:
                quotes.append(
                    Offer(
                        member=Member(provider="vast", target=str(item.host_id)),
                        offer_id=str(item.id),
                        hardware=f"{item.num_gpus} × {item.gpu_name}",
                        total_vram_mib=item.vram_mib * item.num_gpus,
                        usd_per_hour=float(Decimal(str(item.usd_per_hour)) + transfer),
                        base_usd_per_hour=item.usd_per_hour,
                        transfer_usd_per_hour=float(transfer),
                        labels={
                            "vast_host": str(item.host_id),
                            "vast_machine": str(item.machine_id),
                            "vast_offer": str(item.id),
                            "vast_disk_gb": str(requirements.disk_gb or VAST_WORKER_DISK_GB),
                        },
                    )
                )
        return quotes

    async def launch(self, offer, worker_id, token, connection: PoolConnection):
        image = relay_worker_image() if connection.relay_token else VAST_WORKER_IMAGE
        if not image:
            raise Rejected
        client = await self.client()
        account = await client.account_id()
        try:
            instance = await client.deploy(
                offer_id=int(offer.offer_id),
                worker_id=worker_id,
                token=token,
                url=connection.url,
                relay_token=connection.relay_token,
                image=image,
                storage_only=False,
                volume_id=None,
                disk_gb=int(offer.labels["vast_disk_gb"]),
            )
        except VastOfferConflict as exc:
            raise Rejected from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (404, 409):
                result = json.loads(exc.response.content)
                if result.get("success") is False and not result.get("new_contract"):
                    raise Rejected from exc
            raise
        return Rental(id=str(instance), account=account)

    async def release(self, resource, worker_id):
        return await (await self.client()).release_worker(int(resource.id), worker_id, resource.account)


class ReplicatePoolProvider:
    worker_type = WorkerType.EPHEMERAL

    def __init__(self, user_id):
        self.user_id = user_id

    async def token(self):
        token = await get_credential_resolver().get_replicate_token(self.user_id)
        if not token:
            raise ValueError("Missing Replicate credential")
        return token

    async def versions(self, profile, transport="direct"):
        model = REPLICATE_HARDWARE_PROFILES[profile].model
        client = ReplicateCogClient(hardware_profile=profile)
        try:
            versions = await client.model_versions(model, await self.token())
        finally:
            await client.close()
        required = {"worker_token", "worker_name"}
        if transport == "cloudflare":
            required.update(("worker_relay_url", "worker_relay_token"))
        else:
            required.add("worker_orchestrator_url")
        result = []
        for v in versions:
            schema = v["openapi_schema"]["components"]["schemas"]["Input"]
            if required <= schema["properties"].keys():
                result.append(v["id"])
        return result

    async def quotes(self, targets: list[str], requirements: Requirements):
        # Replicate profiles do not advertise network speeds.
        if requirements.min_hours > 6 or requirements.min_download_mbps or requirements.min_upload_mbps:
            return []
        rates = await get_hardware_info_async(get_job_store())
        quotes = []
        available = {}
        for target in targets:
            profile, version = target.split(":")
            hardware = REPLICATE_HARDWARE_PROFILES[profile]
            gpu = profile.partition("-x")[0]
            count = hardware.num_gpus
            vram_gb = {"l40s": 48, "h100": 80}[gpu]
            if count != requirements.num_gpus or requirements.min_vram_gb > vram_gb:
                continue
            if profile not in available:
                available[profile] = await self.versions(profile, requirements.transport)
            if version not in available[profile]:
                continue
            quotes.append(
                Offer(
                    member=Member(provider="replicate", target=target),
                    offer_id=version,
                    hardware=hardware.label,
                    total_vram_mib=vram_gb * 1024 * count,
                    usd_per_hour=profile_rate(profile, rates) * 3600,
                    labels={"replicate_profile": profile, "replicate_version": version},
                )
            )
        return quotes

    async def launch(self, offer, worker_id, token, connection: PoolConnection):
        credential = await get_credential_resolver().resolve_replicate_credential(self.user_id)
        if not credential:
            raise ValueError("Missing Replicate credential")
        inputs = {"worker_name": worker_id, "worker_token": token}
        if connection.relay_token:
            inputs.update(worker_relay_url=connection.url, worker_relay_token=connection.relay_token)
        else:
            inputs["worker_orchestrator_url"] = connection.url
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{REPLICATE_API_BASE}/predictions",
                headers={"Authorization": f"Bearer {credential.token}"},
                json={
                    "version": offer.offer_id,
                    "input": inputs,
                },
            )
            if response.status_code in (404, 409, 422) and not response.json().get("id"):
                raise Rejected
            response.raise_for_status()
            return Rental(id=response.json()["id"], credential=credential.name)

    async def _prediction(self, client, url, resource):
        prediction = (await client.get(url)).raise_for_status().json()
        if prediction["id"] != resource.id:
            raise ValueError("Prediction mismatch")
        return prediction

    async def worker_costs(self, workers):
        store = await WorkerPoolStore.get_instance()
        rates = await get_hardware_info_async(get_job_store())
        costs = {}
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {await self.token()}"}, timeout=8) as client:

            async def read(worker):
                profile = worker.labels.get("replicate_profile")
                if profile not in REPLICATE_HARDWARE_PROFILES:
                    return
                rental = await store.worker_rental(worker)
                if not rental:
                    return
                try:
                    prediction = await self._prediction(client, f"{REPLICATE_API_BASE}/predictions/{rental.id}", rental)
                    state = prediction["status"]
                    rate = profile_rate(profile, rates) * 3600
                    ended = state in ("succeeded", "failed", "canceled")
                    costs[worker.worker_id] = WorkerCost(
                        resource_id=rental.id,
                        state=state,
                        current=0 if ended else rate if state == "processing" else None,
                        running=rate,
                        estimated=True,
                        hardware=REPLICATE_HARDWARE_PROFILES[profile].label,
                    )
                except (httpx.HTTPError, ValueError, KeyError):
                    return

            await asyncio.gather(*(read(worker) for worker in workers))
        return costs

    async def worker_logs(self, resource):
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {await self.token()}"}) as client:
            prediction = await self._prediction(client, f"{REPLICATE_API_BASE}/predictions/{resource.id}", resource)
            return prediction.get("logs")

    async def release(self, resource, worker_id):
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {await self.token()}"}) as client:
            url = f"{REPLICATE_API_BASE}/predictions/{resource.id}"
            prediction = await self._prediction(client, url, resource)
            if prediction["status"] in ("succeeded", "failed", "canceled"):
                return True
            if prediction["input"]["worker_name"] != worker_id:
                raise ValueError("Prediction no longer matches this worker")
            (await client.post(url + "/cancel")).raise_for_status()
            return False


def pool_providers(user_id: int):
    return {"vast": VastPoolProvider(user_id), "replicate": ReplicatePoolProvider(user_id)}
