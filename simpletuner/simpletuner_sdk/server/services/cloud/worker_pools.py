"""Provider-neutral placement and startup recovery for a single GPU worker."""

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Annotated, Literal, Protocol
from uuid import UUID

import httpx
from pydantic import BaseModel, Field, FiniteFloat, StringConstraints

from ...models.worker import WorkerType
from ..cloudflare_config import WorkerTransport, get_cloudflare_config
from ..cloudflare_media import select_default_r2_output_destination
from ..cloudflare_relay import get_relay_connection_config
from ..cloudflare_relay_bridge import get_cloudflare_relay_bridge
from ..output_storage import OutputStore
from ..worker_credentials import create_worker_credentials
from .async_job_store import AsyncJobStore
from .spending import BudgetDenied

logger = logging.getLogger(__name__)
PoolName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
Rate = Annotated[FiniteFloat, Field(ge=0)]
PricingPolicy = Literal["lowest_total", "best_vram_value", "lowest_base", "lowest_transfer"]


class Member(BaseModel, frozen=True, extra="forbid"):
    provider: str = Field(min_length=1, max_length=40)
    target: str = Field(min_length=1, max_length=160)


class Requirements(BaseModel, extra="forbid"):
    pool: PoolName
    transport: Literal["inherit", "direct", "cloudflare"] = "inherit"
    num_gpus: int = Field(ge=1, le=8)
    min_vram_gb: int = Field(ge=1)
    min_hours: int = Field(ge=1)
    disk_gb: int | None = Field(default=None, ge=1)
    min_download_mbps: Rate = 0
    min_upload_mbps: Rate = 0
    download_tib: Rate = 0
    upload_tib: Rate = 0


class Choice(BaseModel, extra="forbid"):
    member: Member
    offer_id: str = Field(min_length=1, max_length=128)


class Offer(Choice):
    hardware: str
    total_vram_mib: int | None = Field(default=None, gt=0)
    usd_per_hour: Rate
    base_usd_per_hour: Rate = Field(default_factory=lambda data: data["usd_per_hour"])
    transfer_usd_per_hour: Rate = 0
    labels: dict[str, str] = Field(default_factory=dict)


class Start(Requirements):
    request_id: UUID
    quoted_transport: WorkerTransport | None = None
    pricing_policy: PricingPolicy = "lowest_total"
    max_usd_per_hour: Rate
    timeout_minutes: int = Field(ge=1, le=60)
    offers: list[Choice] = Field(min_length=1, max_length=100)


class Rental(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    account: int | None = None
    credential: str | None = None


class Rejected(Exception):
    """The provider declined the offer and created no resource."""


@dataclass(frozen=True, slots=True)
class PoolConnection:
    url: str
    relay_token: str | None = field(default=None, repr=False)
    destination: str = ""

    @property
    def transport(self) -> WorkerTransport:
        return "cloudflare" if self.relay_token else "direct"


class PoolSetupError(ValueError):
    """An unmet prerequisite to show before renting a worker."""


async def resolve_pool_transport(preference: Literal["inherit", "direct", "cloudflare"] = "inherit") -> WorkerTransport:
    if preference != "inherit":
        return preference
    return (await get_cloudflare_config(await AsyncJobStore.get_instance()))["default_worker_transport"]


async def pool_connection(req: Start, user_id: int, remote_url: Callable) -> PoolConnection:
    transport = await resolve_pool_transport(req.transport)
    if req.quoted_transport and req.quoted_transport != transport:
        raise PoolSetupError("The platform transport changed. Compare offers again.")
    if transport == "direct":
        url = remote_url()
        if not url:
            raise PoolSetupError("Connect Remote Access or choose Cloudflare before deploying a worker.")
        return PoolConnection(url)

    store = await AsyncJobStore.get_instance()
    relay = await get_relay_connection_config(store)
    bridge = get_cloudflare_relay_bridge()
    if not relay or not relay["bucket"] or not bridge.is_connected or bridge.relay_url != relay["url"]:
        raise PoolSetupError("Connect the Cloudflare relay and bind an R2 bucket in Cloud → Cloudflare → Relay.")
    outputs = OutputStore()
    if not any(
        d.r2_jurisdiction and d.bucket == relay["bucket"] and d.validations for d in outputs.read(user_id).destinations
    ):
        raise PoolSetupError("Enable validation media for the relay bucket in Cloud → Cloudflare → Storage.")
    destination = ""
    if (await get_cloudflare_config(store))["default_r2_artifacts"]:
        target = select_default_r2_output_destination(user_id, relay_bucket=relay["bucket"], output_store=outputs)
        if not target:
            raise PoolSetupError("Enable checkpoint publishing for the relay bucket in Cloud → Cloudflare → Storage.")
        destination = target.name
    return PoolConnection(relay["url"], relay["worker_secret"], destination)


class PoolProvider(Protocol):
    worker_type: WorkerType

    async def quotes(self, targets: list[str], requirements: Requirements) -> list[Offer]: ...

    async def launch(self, offer: Offer, worker_id: str, token: str, connection: PoolConnection) -> Rental: ...

    async def release(self, resource: Rental, worker_id: str) -> bool:
        """Return true only after observing termination of the exact allocation."""
        ...


async def rank_offers(
    providers: dict[str, PoolProvider], members: list[Member], requirements: Requirements, pricing_policy: PricingPolicy
):
    grouped = {}
    for member in members:
        grouped.setdefault(member.provider, []).append(member.target)

    async def lookup(name, targets):
        try:
            quotes = await providers[name].quotes(targets, requirements)
            return [q for q in quotes if q.member.provider == name and q.member.target in targets], None
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            logger.warning("Worker pool quote unavailable for %s (%s)", name, type(exc).__name__)
            return [], name

    results = await asyncio.gather(*(lookup(name, targets) for name, targets in grouped.items()))
    offers = [offer for batch, _ in results for offer in batch]
    offers.sort(key=lambda q: (q.usd_per_hour, q.member.provider, q.member.target, q.offer_id))
    if pricing_policy == "best_vram_value":
        offers = [q for q in offers if q.total_vram_mib is not None]
        offers.sort(key=lambda q: Decimal(str(q.usd_per_hour)) / q.total_vram_mib)
    elif pricing_policy == "lowest_base":
        offers.sort(key=lambda q: q.base_usd_per_hour)
    elif pricing_policy == "lowest_transfer":
        offers.sort(key=lambda q: q.transfer_usd_per_hour)
    return offers, [name for _, name in results if name]


class Placement(BaseModel):
    user_id: int
    request: Start
    phase: Literal["queued", "launching", "connecting", "releasing", "ready", "failed", "cancelled", "unknown"] = "queued"
    attempted: list[Choice] = Field(default_factory=list)
    timed_out: list[Member] = Field(default_factory=list)
    selected: Offer | None = None
    resource: Rental | None = None
    deadline: float = 0
    message: str = ""
    revision: int = 0

    @property
    def worker_id(self):
        return f"pool-{self.user_id}-{self.request.request_id.hex}-{len(self.attempted)}"


class PoolScheduler:
    def __init__(self, store, repository, providers, connected: Callable[[str], bool], remote_url: Callable):
        self.store = store
        self.repo = repository
        self.providers = providers
        self.connected = connected
        self.remote_url = remote_url

    async def _discard_worker(self, state):
        if not await self.repo.delete_worker(state.worker_id, expected_job_id=None):
            return False
        if state.request.quoted_transport == "cloudflare":
            OutputStore().set_worker_destination(state.user_id, state.worker_id, "")
        return True

    async def advance(self, state: Placement, cancel: bool = False):
        if state.phase == "queued":
            if cancel:
                state.phase = "cancelled"
            else:
                return await self._launch(state)
        elif state.phase == "launching":
            # Never repeat a request whose billable outcome was lost during shutdown.
            if time.time() < state.deadline:
                return
            state.phase = "unknown"
            state.message = "Launch interrupted. Check the provider for this worker ID before retrying."
        elif state.phase in {"connecting", "releasing"}:
            worker = await self.repo.get_worker(state.worker_id)
            if worker and (worker.current_job_id or self.connected(state.worker_id)):
                state.phase = "ready"
                state.message = "Worker connected. Manage the rental with its provider."
            elif state.phase == "connecting":
                if not cancel and time.time() < state.deadline:
                    return
                state.phase = "releasing"
                state.message = "Waiting for the provider to confirm termination."
            else:
                if worker and not await self._discard_worker(state):
                    return
                provider = self.providers[state.selected.member.provider]
                if not await provider.release(state.resource, state.worker_id):
                    return
                name = state.selected.member.provider
                resource = ("instance-" if name == "vast" else "") + state.resource.id
                await (await AsyncJobStore.get_instance()).spending.observe(name, resource, None)
                if not cancel:
                    state.timed_out.append(state.selected.member)
                state.phase = "cancelled" if cancel else "queued"
                state.message = "Previous rental ended."
                state.resource = None
        else:
            return
        await self.store.save(state)

    async def _launch(self, state):
        req = state.request
        members = (await self.store.settings(state.user_id)).pools.get(req.pool, [])
        approved = {(q.member, q.offer_id) for q in req.offers if q not in state.attempted}
        eligible = [m for m in members if m not in state.timed_out and any(m == member for member, _ in approved)]
        if not req.quoted_transport:
            req.quoted_transport = await resolve_pool_transport(req.transport)
        requirements = req.model_copy(update={"transport": req.quoted_transport})
        quotes, unavailable = await rank_offers(self.providers, eligible, requirements, req.pricing_policy)
        offer = next(
            (q for q in quotes if (q.member, q.offer_id) in approved and q.usd_per_hour <= req.max_usd_per_hour), None
        )
        if not offer:
            state.phase = "failed"
            state.message = "No remaining approved offers match the pool and price limit."
            if unavailable:
                state.message += " Could not refresh " + ", ".join(unavailable) + "."
            return await self.store.save(state)

        try:
            connection = await pool_connection(req, state.user_id, self.remote_url)
        except PoolSetupError as exc:
            state.phase = "failed"
            state.message = str(exc)
            return await self.store.save(state)

        state.attempted.append(Choice(member=offer.member, offer_id=offer.offer_id))
        state.selected = offer
        state.phase = "launching"
        state.message = "Requesting worker."
        state.deadline = time.time() + 180
        if not await self.store.save(state):
            return
        provider = self.providers[offer.member.provider]
        labels = {**offer.labels, "worker_pool": req.pool}
        credentials = await create_worker_credentials(
            self.repo,
            worker_id=state.worker_id,
            name=f"{req.pool} · {offer.hardware}",
            user_id=state.user_id,
            worker_type=provider.worker_type,
            provider=offer.member.provider,
            labels=labels,
            transport=req.transport,
        )
        if connection.destination:
            try:
                OutputStore().set_worker_destination(state.user_id, state.worker_id, connection.destination)
            except ValueError:
                await self.repo.delete_worker(state.worker_id, expected_job_id=None)
                state.phase = "failed"
                state.message = "Storage settings changed. Review your R2 destination and compare offers again."
                return await self.store.save(state)
        try:
            name = offer.member.provider
            spending = (await AsyncJobStore.get_instance()).spending
            async with spending.authorize(name, state.user_id, offer.usd_per_hour / 60) as hold:
                state.resource = await provider.launch(offer, state.worker_id, credentials.token, connection)
                resource = ("instance-" if name == "vast" else "") + state.resource.id
                await spending.track(
                    name,
                    resource,
                    state.user_id,
                    offer.usd_per_hour,
                    worker=state.worker_id,
                    account=state.resource.account or state.resource.credential,
                    committed=hold.amount,
                )
        except BudgetDenied as exc:
            await self._discard_worker(state)
            state.phase = (
                "queued"
                if any(q.member.provider != name and (q.member, q.offer_id) in approved for q in quotes)
                else "failed"
            )
            state.message = str(exc)
        except Rejected:
            await self._discard_worker(state)
            state.phase = "queued"
            state.message = "Offer declined. Checking remaining pool members."
        except Exception:
            state.phase = "unknown"
            state.message = "Rental outcome unknown. Check the provider before retrying."
        else:
            state.phase = "connecting"
            state.deadline = time.time() + req.timeout_minutes * 60
            state.message = hold.warning or "Waiting for the worker to connect."
            await self.store.save(state)
            await self.repo.update_worker(state.worker_id, {"labels": {**labels, "pool_resource": state.resource.id}})
            return
        await self.store.save(state)
