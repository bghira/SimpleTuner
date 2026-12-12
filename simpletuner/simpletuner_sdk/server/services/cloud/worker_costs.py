"""Current USD rates for provider-managed GPU workers."""

import asyncio
import logging
from collections import defaultdict
from typing import Annotated

import httpx
from pydantic import BaseModel, Field, FiniteFloat

Rate = Annotated[FiniteFloat, Field(ge=0)]
logger = logging.getLogger(__name__)


class RentalConflict(ValueError):
    """The requested provider action is unsafe for the current rental."""


class WorkerCost(BaseModel):
    resource_id: str
    state: str
    current: Rate | None = None
    running: Rate | None = None
    compute: Rate | None = None
    storage: Rate | None = None
    disk_gb: float | None = None
    download_per_tib: Rate | None = None
    upload_per_tib: Rate | None = None
    can_delete: bool = False
    delete_at: float | None = None
    estimated: bool = False
    hardware: str | None = None


async def worker_costs(workers, user_id):
    """Providers opt in with a batch worker_costs method. Keep failures out of worker discovery."""
    from .pool_providers import pool_providers

    providers = pool_providers(user_id)
    groups = defaultdict(list)
    for worker in workers:
        if worker.user_id == user_id and worker.provider in providers:
            groups[worker.provider].append(worker)

    async def fetch(provider, group):
        lookup = getattr(providers[provider], "worker_costs", None)
        if not lookup:
            return {}
        try:
            return await lookup(group)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Could not load %s worker rates (%s)", provider, type(exc).__name__)
            return {}

    batches = await asyncio.gather(*(fetch(name, group) for name, group in groups.items()))
    return {key: cost for batch in batches for key, cost in batch.items()}
