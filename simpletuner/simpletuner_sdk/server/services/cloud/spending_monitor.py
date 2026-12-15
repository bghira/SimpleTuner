"""Reconcile managed resources even when job status is delivered by webhook."""

import asyncio
import logging
import time
from collections import defaultdict
from datetime import datetime

import httpx

from .base import CloudJobStatus
from .credential_resolver import get_credential_resolver
from .pool_providers import VastPoolProvider
from .replicate_client import ReplicateCogClient
from .spending import provider_status

logger = logging.getLogger(__name__)


async def register_existing_workers(store):
    """Recover allocations recorded before the spending ledger was available."""
    from ..worker_repository import get_worker_repository
    from .replicate_client import profile_rate
    from .replicate_profiles import REPLICATE_HARDWARE_PROFILES
    from .storage.worker_pools import WorkerPoolStore

    pools = await WorkerPoolStore.get_instance()
    for worker in await get_worker_repository().list_workers(limit=-1):
        if worker.provider not in ("vast", "replicate"):
            continue
        terms = worker.vast_rental or {}
        account = terms.get("account")
        resource = worker.labels.get("vast_instance")
        if "worker_pool" in worker.labels:
            rental = await pools.worker_rental(worker)
            if not rental:
                continue
            resource = rental.id
            account = rental.account or rental.credential
        if not resource:
            continue
        if worker.provider == "vast":
            if not account:
                continue
            resource = f"instance-{resource}"
            # The first inventory observation establishes the current rate.
            rate = 0
        else:
            profile = worker.labels.get("replicate_profile")
            if profile not in REPLICATE_HARDWARE_PROFILES or "worker_pool" not in worker.labels:
                continue
            config = await store.get_provider_config("replicate")
            rate = profile_rate(profile, config.get("hardware_info", {})) * 3600
        await store.spending.track(
            worker.provider, resource, worker.user_id, rate, worker=worker.worker_id, account=account, if_new=True
        )


async def should_stop(store, provider):
    status = await provider_status(store, provider)
    return status["stop_running"] and status["action"] == "block" and status["is_exceeded"]


async def _replicate(store, row):
    resource = row["resource"]
    client = ReplicateCogClient()
    auth = {}
    if row["account"]:
        token = await get_credential_resolver().get_credential("replicate", row["account"], row["user_id"])
        if not token:
            raise ValueError("Missing submitting credential")
        auth["api_token"] = token
    try:
        info = await client.get_job_status(resource, **auth)
        if info.job_id != resource or (row["worker"] and info.metadata.get("worker_name") != row["worker"]):
            raise ValueError("Prediction no longer matches allocation")
        if row["worker"]:
            started = datetime.fromisoformat(info.started_at).timestamp() if info.started_at else None
            if CloudJobStatus.is_terminal(info.status):
                seconds = info.metadata.get("predict_time")
                amount = seconds * row["hourly"] / 3600 if seconds is not None else None
                await store.spending.observe("replicate", resource, None, amount=amount, started=started)
                return
            if started:
                await store.spending.observe("replicate", resource, row["hourly"], started=started)
        else:
            job = await store.find_job_by_external_id(resource, provider="replicate")
            if not job or job.is_terminal or job.metadata.get("imported") or job.user_id != row["user_id"]:
                return
            if CloudJobStatus.is_terminal(info.status):
                from .job_sync import apply_cloud_status

                await apply_cloud_status(store, job, info, await store.get_provider_config("replicate"))
                return
            if info.started_at and not job.started_at:
                await store.update_job(job.job_id, {"started_at": info.started_at}, expected_status=job.status)
        if await should_stop(store, "replicate"):
            if not await client.cancel_job(resource, **auth):
                logger.warning("Could not cancel managed prediction at spending limit")
    finally:
        await client.close()


async def _vast(store, user_id, account, rows, bills):
    client = await VastPoolProvider(user_id).client()
    if not account or str(await client.account_id()) != account:
        raise ValueError("Vast account changed")
    resources = {row["resource"]: row for row in rows if row["end"] is None}
    if any(key.startswith("instance-") for key in resources):
        instances = {f"instance-{item.id}": item for item in await client.list_instances()}
        for key, row in resources.items():
            if not key.startswith("instance-"):
                continue
            item = instances.get(key)
            if item is None:
                await store.spending.observe("vast", key, None)
                continue
            if item.label != row["worker"]:
                logger.warning("Vast worker label changed, skipping power management")
                continue
            if item.cost.current is not None:
                await store.spending.observe("vast", key, item.cost.current)
            if item.cur_state == "running" and item.intended_status != "stopped" and await should_stop(store, "vast"):
                await client.worker_instance(item.id, row["worker"])
                await client.set_instance_state(item.id, "stopped")
    if any(key.startswith("volume-") for key in resources):
        volumes = {f"volume-{v.id}": v.usd_per_hour for v in (await client.list()).volumes}
        for key in resources:
            if key.startswith("volume-"):
                await store.spending.observe("vast", key, volumes.get(key))
    if bills:
        await store.spending.reconcile_charges(account, await client.charges(int(time.time())))


async def reconcile_spending(store, *, bills, polling=False):
    groups = defaultdict(list)
    predictions = []
    config = await store.get_provider_config("replicate")
    for row in await store.spending.rentals():
        if row["provider"] == "vast":
            if bills or row["end"] is None:
                groups[row["user_id"], row["account"]].append(row)
        elif row["provider"] == "replicate" and (
            row["worker"] or config.get("cost_limit_stop_running") or (config.get("cost_limit_enabled") and not polling)
        ):
            predictions.append(row)

    async def run(operation, *args):
        try:
            await operation(store, *args)
        except (ValueError, KeyError, httpx.HTTPError) as exc:
            logger.warning("Could not reconcile %s spending (%s)", operation.__name__, type(exc).__name__)

    await asyncio.gather(
        *(run(_vast, owner, account, rows, bills) for (owner, account), rows in groups.items()),
        *(run(_replicate, row) for row in predictions),
    )


async def send_spending_alerts(store):
    from .auth.quotas import QuotaChecker, QuotaType
    from .auth.user_store import UserStore
    from .notification import get_notifier
    from .notification.protocols import NotificationEventType as Event

    events = {}
    for provider in ("replicate", "vast"):
        state = await provider_status(store, provider)
        if not state["message"]:
            continue
        key = f"{provider}:{state['period']}:{state['limit_amount']}"
        level = 2 if state["is_exceeded"] else 1
        event = Event.COST_LIMIT_EXCEEDED if level == 2 else Event.COST_LIMIT_WARNING
        events[key] = (
            level,
            event,
            dict(title=f"{provider} spending", message=state["message"], data=dict(provider=provider, **state)),
        )

    users = UserStore()
    if await users.list_all_quotas():
        checker = QuotaChecker(store, users)
        for user_id in await store.spending.alert_users():
            for status in await checker.check_all_quotas(user_id):
                if status.quota_type == QuotaType.LOCAL_GPUS or not status.message:
                    continue
                key = f"user:{user_id}:{status.quota_type.value}:{status.limit_value}"
                level = 2 if status.is_exceeded else 1
                event = Event.QUOTA_EXCEEDED if level == 2 else Event.QUOTA_WARNING
                events[key] = (
                    level,
                    event,
                    dict(title="Training quota", user_id=user_id, message=status.message, data=status.to_dict()),
                )

    for key in await store.spending.claim_alerts({k: v[0] for k, v in events.items()}):
        level, event, context = events[key]
        try:
            results = await get_notifier().notify(event, dict(context, severity="error" if level == 2 else "warning"))
            if any(result.success for result in results):
                await store.spending.confirm_alert(key, level)
            if not results or not all(result.success for result in results):
                logger.warning("Spending alert missing a route or delivery failed for %s", key)
        except Exception:
            logger.exception("Failed to dispatch spending alert for %s", key)


async def monitor_spending(stop, tasks):
    from .async_job_store import AsyncJobStore

    next_bill = 0
    while not stop.is_set():
        try:
            store = await AsyncJobStore.get_instance()
            if not next_bill:
                await register_existing_workers(store)
            bills = time.monotonic() >= next_bill
            await reconcile_spending(store, bills=bills, polling=tasks.is_polling_active)
            if bills:
                next_bill = time.monotonic() + 300
            await send_spending_alerts(store)
        except Exception:
            logger.exception("Spending reconciliation failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=30)
        except asyncio.TimeoutError:
            pass
