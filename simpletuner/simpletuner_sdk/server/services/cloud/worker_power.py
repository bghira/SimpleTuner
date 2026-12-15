"""Power cycles and replacement of standalone Vast.ai workers."""

import logging
import math
import sqlite3
import time
from uuid import uuid4

import httpx

from ..worker_credentials import generate_worker_token, hash_token
from .pool_providers import VastPoolProvider, pool_providers
from .spending import BudgetDenied
from .storage.worker_pools import WorkerPoolStore
from .vast_client import (
    VAST_IMAGE_PREFIX,
    VAST_IMAGE_UPDATE_MESSAGE,
    VAST_LEGACY_IMAGE,
    VAST_VOLUME_IMAGE,
    VAST_WORKER_DISK_GB,
    VAST_WORKER_IMAGE,
    VastCapacityUnavailable,
    VastInstance,
    VastInstanceMissing,
    VastOfferConflict,
    needs_embedded_files,
    search_vast_offers,
    supports_volume_data,
    worker_connection_error,
)
from .worker_costs import RentalConflict

logger = logging.getLogger(__name__)


VAST_LOADING_SECONDS = 15 * 60
CONNECTION_TIMEOUT_MESSAGE = "The Vast worker did not connect in time. Check the worker logs and Remote Access connection."
STOPPED_RETENTION_SECONDS = 15 * 60


async def _stopped_instance(worker) -> VastInstance | None:
    try:
        client = await VastPoolProvider(worker.user_id).client()
        data = await client.worker_instance(int(worker.labels["vast_instance"]), worker.worker_id)
        instance = VastInstance.model_validate(data)
        return instance if instance.stopped else None
    except VastInstanceMissing:
        # The setting still applies to the next rental for this worker.
        return None
    except (httpx.HTTPError, ValueError) as exc:
        raise RentalConflict("Could not verify the Vast.ai rental. Check the instance and API key.") from exc


async def rental_cleanup_changes(worker, enabled: bool) -> dict:
    """Start the grace period now only for a confirmed, already stopped rental."""
    rental = {**(worker.vast_rental or {}), "delete_stopped": enabled}
    changes = {"vast_rental": rental}
    if not enabled:
        rental.pop("delete_at", None)
    elif not worker.power_session and worker.current_job_id:
        from ..worker_manager import get_worker_manager

        manager = get_worker_manager()
        if not manager:
            raise RentalConflict("Worker scheduler unavailable.")
        changes["power_session"] = manager.new_power_session(worker.labels["vast_instance"])
    elif not worker.power_session and worker.status.value == "offline" and not rental.get("delete_at"):
        if await _stopped_instance(worker):
            rental["delete_at"] = time.time() + STOPPED_RETENTION_SECONDS
    return changes


async def _recover_created_rental(manager, worker):
    """Repair explicit cleanup requests missed before Vast's created state was recognized."""
    from ...routes.workers import is_worker_connected, worker_scheduling_lock
    from .audit import AuditEventType, get_audit_store

    # The registration default only takes effect after the first job.
    events = await get_audit_store().query(
        event_types=[AuditEventType.CONFIG_CHANGED.value],
        actor_id=worker.user_id,
        target_type="worker",
        target_id=worker.worker_id,
        since=worker.created_at.isoformat(),
        limit=-1,
    )
    requested = next((e.details["delete_stopped"] for e in events if "delete_stopped" in e.details), None)
    if requested is not True:
        return

    async with worker_scheduling_lock(worker.worker_id):
        instance = await _stopped_instance(worker)
        if not instance or instance.actual_status != "created" or is_worker_connected(worker.worker_id):
            return
        latest = await manager.worker_repository.get_worker(worker.worker_id)
        if latest != worker:
            return
        await manager.worker_repository.update_worker(
            worker.worker_id,
            {"vast_rental": {**worker.vast_rental, "delete_at": time.time() + STOPPED_RETENTION_SECONDS}},
            expected_job_id=None,
            expected_power_session=None,
            expected_vast_rental=worker.vast_rental,
        )


async def reconcile_stopped_rentals(manager, workers, now: float, retries: set[str] | None) -> set[str]:
    """Check expired timers every pass. Look for missed timers only at startup or after a failed check."""
    from .auth.user_store import UserStore

    next_retries = set()
    for worker in workers:
        rental = worker.vast_rental or {}
        if (
            worker.provider != "vast"
            or not rental.get("delete_stopped")
            or worker.status.value != "offline"
            or worker.power_session
            or worker.current_job_id
            or worker.is_job_bound
        ):
            continue
        deadline = rental.get("delete_at")
        if deadline and deadline > now:
            continue
        if not deadline and retries is not None and worker.worker_id not in retries:
            continue
        try:
            owner = await UserStore().get_user(worker.user_id)
            if not owner or not owner.is_active or not owner.has_permission("api.access"):
                continue
            instance_id = worker.managed_vast_instance(owner)
            if not instance_id:
                continue
            if deadline:
                await delete_stopped_rental(manager, worker, instance_id, scheduled=True)
            else:
                await _recover_created_rental(manager, worker)
        except (httpx.HTTPError, RentalConflict, sqlite3.Error) as exc:
            logger.warning("Could not check stopped worker %s (%s). Retrying.", worker.worker_id, type(exc).__name__)
            if not deadline:
                next_retries.add(worker.worker_id)
    return next_retries


async def delete_stopped_rental(manager, worker, resource_id, *, scheduled=False):
    """Serialize with starts and image changes. Never remove the worker or its attached volume."""
    from ...routes.workers import is_worker_connected, worker_scheduling_lock

    async with worker_scheduling_lock(worker.worker_id):
        latest = await manager.worker_repository.get_worker(worker.worker_id)
        if (
            not latest
            or latest.user_id != worker.user_id
            or latest.provider != worker.provider
            or latest.status.value != "offline"
            or latest.current_job_id
            or latest.power_session
            or is_worker_connected(worker.worker_id)
        ):
            raise RentalConflict("The worker is no longer offline and idle. Refresh and try again.")
        rental = latest.vast_rental or {}
        if scheduled and (
            not rental.get("delete_stopped")
            or not rental.get("delete_at")
            or rental["delete_at"] > time.time()
            or rental != worker.vast_rental
        ):
            return
        provider = pool_providers(worker.user_id).get(worker.provider)
        delete = getattr(provider, "delete_stopped", None)
        if not delete:
            raise RentalConflict("This provider does not support deleting stopped instances.")

        async def check_idle():
            # A submission can enter the queue while the provider checks the rental.
            current = await manager.worker_repository.get_worker(worker.worker_id)
            if (
                not current
                or current.current_job_id
                or current.power_session
                or current.status.value != "offline"
                or current.token_hash != latest.token_hash
                or current.labels != latest.labels
                or current.vast_rental != latest.vast_rental
                or is_worker_connected(worker.worker_id)
            ):
                raise RentalConflict("Worker activity changed during the provider check.")
            pending = await manager.job_store.list_jobs(provider="worker", status="pending", limit=-1)
            for job in pending:
                meta = job.metadata or {}
                if meta.get("target_worker_id") == worker.worker_id or worker.worker_id in meta.get("target_worker_ids", []):
                    raise RentalConflict("A queued job needs this worker.")

        try:
            await delete(latest, resource_id, check_idle)
            await manager.job_store.spending.observe("vast", f"instance-{resource_id}", None)
            if "delete_at" in rental:
                del rental["delete_at"]
                await manager.worker_repository.update_worker(
                    worker.worker_id, {"vast_rental": rental}, expected_power_session=None, expected_job_id=None
                )
        except RentalConflict:
            raise
        except (ValueError, KeyError, TypeError) as exc:
            raise RentalConflict("Could not verify the rental. Check the account and instance status.") from exc


def _display_rate(rate: float) -> str:
    return f"${rate:.2f}" if math.isclose(rate, round(rate, 2)) else f"${rate:.6g}"


async def _replacement_terms(client, worker, job):
    """Requote only this machine, with the original hardware and storage requirements."""
    labels = worker.labels
    host, machine = int(labels["vast_host"]), int(labels["vast_machine"])
    saved = worker.vast_rental or {}
    approved = job.metadata.get("approved_vast_rental")
    terms = approved or saved
    volume = saved.get("next_volume") or saved
    volume_id = volume.get("volume_id")
    volume_data = volume.get("volume_data", False)
    account = await client.account_id()
    if saved.get("account", account) != account or terms.get("account", account) != account:
        raise VastOfferConflict("The Vast.ai account changed. Restore the original API key before retrying.")
    if await client.replacement_candidate(int(labels["vast_instance"]), worker.worker_id):
        raise VastOfferConflict("An existing Vast rental has this worker’s name. Check it before renting another GPU.")
    store = await WorkerPoolStore.get_instance()
    prefs = await store.settings(worker.user_id)
    if host in prefs.bans or ("vast_pool" in labels and host not in prefs.vast()["pools"].get(labels["vast_pool"], [])):
        raise VastOfferConflict("This host no longer matches your host preferences.")
    if volume_id:
        volumes = (await client.list()).volumes
        if not any(v.id == volume_id and v.machine_id == machine and not v.attached for v in volumes):
            raise VastOfferConflict("The selected Vast volume is unavailable. Check its attachment before retrying.")
    filters = terms.get("filters") or {"num_gpus": worker.gpu_info.get("count") or 1, "min_hours": 1, "min_vram_gb": 1}
    offers = await search_vast_offers(
        machine_id=machine, host_ids=[host], excluded_countries=prefs.excluded_countries, **filters
    )
    offer = next(
        (
            o
            for o in offers.offers
            if o.host_id == host
            and o.machine_id == machine
            and o.num_gpus == filters["num_gpus"]
            and o.vram_mib >= filters["min_vram_gb"] * 1000 - 128
            and o.duration_seconds >= filters["min_hours"] * 3600
            and o.gpu_name == terms.get("gpu_name", o.gpu_name)
            and o.storage_usd_per_gb_month is not None
            and o.storage_usd_per_gb_month >= 0
            and o.usd_per_hour >= 0
        ),
        None,
    )
    if offer is None:
        raise VastCapacityUnavailable(f"The old rental was deleted. Machine #{machine} has no matching offer right now.")
    image = saved.get("image", VAST_WORKER_IMAGE)
    if volume_data and not supports_volume_data(image.removeprefix(VAST_IMAGE_PREFIX)):
        image = VAST_VOLUME_IMAGE
    elif image == VAST_LEGACY_IMAGE and needs_embedded_files(job.metadata["config"]):
        image = VAST_WORKER_IMAGE
    if (
        "hourly" in terms
        and offer.usd_per_hour <= terms["hourly"]
        and offer.storage_usd_per_gb_month <= terms["storage"]
        and terms["image"] == image
        and (not approved or (approved.get("volume_id") == volume_id and approved.get("volume_data", False) == volume_data))
    ):
        replacement = {
            **terms,
            "volume_id": volume_id,
            "volume_data": volume_data,
            "delete_stopped": saved.get("delete_stopped", False),
        }
        replacement.pop("next_volume", None)
        return offer, replacement, None
    quote = {
        "account": account,
        "image": image,
        "gpu_name": offer.gpu_name,
        "volume_id": volume_id,
        "volume_data": volume_data,
        "filters": filters,
        "hourly": offer.usd_per_hour,
        "storage": offer.storage_usd_per_gb_month,
        "delete_stopped": saved.get("delete_stopped", False),
    }
    details = {
        "GPU": f"{offer.num_gpus} × {offer.gpu_name}",
        "Running rate": f"{_display_rate(offer.usd_per_hour)}/hr plus transfers",
        "New disk": f"{filters.get('disk_gb', VAST_WORKER_DISK_GB)} GB at {_display_rate(offer.storage_usd_per_gb_month)}/GB/month",
        "Hardware IDs": f"Host #{host} · Machine #{machine}",
        "Volume": f"Volume #{volume_id}" if volume_id else "No attached volume",
        "Docker image": image,
    }
    if quote["volume_data"]:
        details["Volume"] += " · Dataset copies and training caches"
    return offer, quote, details


async def _bind_replacement(manager, worker, instance_id):
    session = worker.power_session
    active = {**session, "previous": session["instance"], "instance": str(instance_id)}
    labels = {**worker.labels, "vast_instance": str(instance_id), "vast_offer": str(active.pop("creating"))}
    changes = {"labels": labels, "power_session": active}
    if "replacement_rental" in active:
        changes["vast_rental"] = active.pop("replacement_rental")
    return await manager.worker_repository.update_worker(worker.worker_id, changes, expected_power_session=session)


async def _release_session(manager, worker, *, stopped=False):
    changes = {"power_session": None, "status": "offline"}
    if stopped and (worker.vast_rental or {}).get("delete_stopped"):
        changes["vast_rental"] = {**worker.vast_rental, "delete_at": time.time() + STOPPED_RETENTION_SECONDS}
    await manager.worker_repository.update_worker(
        worker.worker_id,
        changes,
        expected_job_id=None,
        expected_power_session=worker.power_session,
        expected_vast_rental=worker.vast_rental,
    )


async def _capacity_unavailable(manager, job, error):
    retry = job.metadata.get("vast_retry")
    if retry:
        interval = retry["interval_minutes"] * 60
        # Keep the cadence independent of provider latency, skipping missed checks after a pause.
        next_at = retry["next_at"] + interval
        now = time.time()
        if next_at <= now:
            next_at = now + interval
        attempts = retry["attempts"] + 1
        if "max_attempts" in retry:
            can_retry = attempts < retry["max_attempts"]
        else:
            can_retry = next_at <= retry["deadline"]
        if can_retry:
            updated = {**retry, "attempts": attempts, "next_at": next_at}
            if await manager.job_store.update_job(
                job.job_id, {"metadata": {"vast_retry": updated}}, expected_status="pending"
            ):
                manager.schedule_vast_retry(next_at)
            return
        error += " Retry limit reached."
    await manager.job_store.update_job(
        job.job_id,
        {"status": "failed", "error_message": error, "metadata": {"vast_retryable": True, "vast_retry": None}},
        expected_status="pending",
    )


async def start_for_job(manager, worker, job, instance_id):
    """Claim a stopped rental or its replacement before making a billable request."""
    claimed = None
    offer = None
    try:
        remote = manager.remote_access
        if not remote or not remote.advertised_url:
            raise VastOfferConflict("Connect Remote Access before starting this worker.")
        client = await VastPoolProvider(worker.user_id).client()
        changes = {"status": "starting"}
        try:
            instance = await client.worker_instance(int(instance_id), worker.worker_id)
        except VastInstanceMissing:
            offer, terms, details = await _replacement_terms(client, worker, job)
            if details:
                message = "\n".join(
                    [
                        "The previous rental was deleted. Its files cannot be recovered.",
                        *(f"{label}: {value}" for label, value in details.items()),
                        "Future launches can replace a deleted rental on this machine within these rates.",
                    ]
                )
                await manager.job_store.update_job(
                    job.job_id,
                    {
                        "status": "failed",
                        "error_message": message,
                        "metadata": {
                            "vast_quote": terms,
                            "vast_quote_id": uuid4().hex,
                            "vast_quote_details": details,
                            "approved_vast_rental": None,
                        },
                    },
                    expected_status="pending",
                )
                return
            token = generate_worker_token()
            changes["token_hash"] = hash_token(token)
        else:
            if instance.get("image_uuid") == VAST_LEGACY_IMAGE and needs_embedded_files(job.metadata["config"]):
                raise VastOfferConflict(VAST_IMAGE_UPDATE_MESSAGE)
            error = worker_connection_error(
                dict(instance.get("extra_env") or []), worker.worker_id, worker.token_hash, remote.advertised_url
            )
            if error:
                await manager.job_store.update_job(
                    job.job_id,
                    {"status": "failed", "error_message": error, "metadata": {"vast_repair_required": True}},
                    expected_status="pending",
                )
                return
            if instance["intended_status"] != "stopped" or instance["cur_state"] != "stopped":
                raise VastOfferConflict("Vast instance is not stopped. Check its status and wait for the worker to connect.")
        if (await manager.job_store.get_job(job.job_id)).status != "pending":
            return
        rental_terms = terms if offer else worker.vast_rental or {}
        hourly = offer.usd_per_hour if offer else VastInstance.model_validate(instance).dph_total
        if hourly is None:
            raise VastOfferConflict("Cannot verify the running price of this Vast worker.")
        account = rental_terms.get("account") or await client.account_id()
        spending = manager.job_store.spending
        async with spending.authorize("vast", worker.user_id, hourly / 60) as hold:
            if (worker.vast_rental or {}).get("delete_at"):
                rental = dict(changes.get("vast_rental", worker.vast_rental))
                rental.pop("delete_at", None)
                changes["vast_rental"] = rental
            changes["power_session"] = manager.new_power_session(instance_id)
            changes["power_session"]["loading_deadline"] = time.time() + VAST_LOADING_SECONDS
            if offer:
                changes["power_session"]["creating"] = offer.id
                changes["power_session"]["replacement_rental"] = terms
            claimed = await manager.worker_repository.update_worker(
                worker.worker_id,
                changes,
                expected_job_id=None,
                expected_power_session=None,
                expected_drain_requested=False,
                expected_token_hash=worker.token_hash,
                expected_vast_rental=worker.vast_rental,
            )
            if not claimed:
                return
            if offer:
                replacement = await client.deploy(
                    offer_id=offer.id,
                    worker_id=worker.worker_id,
                    token=token,
                    url=remote.advertised_url,
                    storage_only=False,
                    volume_id=terms.get("volume_id"),
                    volume_data=terms.get("volume_data", False),
                    disk_gb=terms["filters"].get("disk_gb", VAST_WORKER_DISK_GB),
                    image=terms["image"],
                )
                await _bind_replacement(manager, claimed, replacement)
            else:
                await client.set_instance_state(int(instance_id), "running")
            if offer:
                await spending.observe("vast", f"instance-{instance_id}", None)
            active_id = replacement if offer else instance_id
            await spending.track(
                "vast",
                f"instance-{active_id}",
                worker.user_id,
                hourly,
                worker=worker.worker_id,
                account=account,
                committed=hold.amount,
            )
        return
    except BudgetDenied as exc:
        error = str(exc)
    except VastCapacityUnavailable as exc:
        if claimed:
            await reconcile_power(manager, claimed, [])
        await _capacity_unavailable(manager, job, str(exc))
        return
    except VastOfferConflict as exc:
        error = str(exc)
        if claimed and offer:
            await _release_session(manager, claimed)
            claimed = None
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        if claimed:
            error = (
                "Vast.ai did not confirm whether the replacement started. SimpleTuner will check for a new rental and stop it."
                if offer
                else f"Vast.ai did not confirm whether instance #{instance_id} started. "
                "Training was not dispatched. Check the instance before retrying. "
                "SimpleTuner will check for a running GPU and stop it when the queue is empty."
            )
            # The provider may still apply the request after a timeout. Recheck on the next health tick.
            claimed = None
        else:
            error = f"Could not verify Vast.ai instance #{instance_id}. Check the rental and API key before retrying."
    await manager.job_store.update_job(job.job_id, {"status": "failed", "error_message": error}, expected_status="pending")
    if claimed:
        await reconcile_power(manager, claimed, [])


async def _startup_timeout(manager, worker) -> str | None:
    """Start the connection clock once, when Vast reports the container running."""
    session = worker.power_session
    if "loading_deadline" not in session or "creating" in session:
        if time.time() < session["deadline"]:
            return None
        return CONNECTION_TIMEOUT_MESSAGE

    try:
        client = await VastPoolProvider(worker.user_id).client()
        instance = await client.worker_instance(int(session["instance"]), worker.worker_id)
        state = VastInstance.model_validate(instance).provider_state
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Could not check Vast startup for %s (%s).", worker.worker_id, type(exc).__name__)
        if time.time() < session["loading_deadline"]:
            return None
        return "Could not verify Vast startup within 15 minutes. Check the instance and Vast API access."

    now = time.time()
    if state == "running":
        connecting = dict(session)
        limit = connecting.pop("loading_deadline")
        connecting["deadline"] = min(now, limit) + manager.connecting_timeout.total_seconds()
        if now < connecting["deadline"]:
            await manager.worker_repository.update_worker(
                worker.worker_id, {"power_session": connecting}, expected_job_id=None, expected_power_session=session
            )
            return None
        return CONNECTION_TIMEOUT_MESSAGE
    if state in ("loading", "scheduling"):
        if now < session["loading_deadline"]:
            return None
        return f"Vast still reported {state} after 15 minutes. The container did not finish starting."
    if now >= session["deadline"]:
        return "Vast did not report a running container. Check the instance status and host logs."
    return None


async def reconcile_power(manager, worker, pending):
    """Retain ownership until Vast confirms the GPU stopped, even after a restart."""
    from ...routes.workers import is_worker_connected

    session = worker.power_session
    if not session or worker.current_job_id:
        return
    if not session["stopping"]:
        if pending:
            if is_worker_connected(worker.worker_id):
                return
            error = await _startup_timeout(manager, worker)
            if not error or is_worker_connected(worker.worker_id):
                return
            for job in pending:
                await manager.job_store.update_job(
                    job.job_id, {"status": "failed", "error_message": error}, expected_status="pending"
                )
        stopping = {**session, "stopping": True}
        worker = await manager.worker_repository.update_worker(
            worker.worker_id, {"power_session": stopping}, expected_job_id=None, expected_power_session=session
        )
        if not worker:
            return
        session = stopping

    try:
        client = await VastPoolProvider(worker.user_id).client()
        instance_id = int(session["instance"])
        if "creating" in session:
            if await client.account_id() != session.get("replacement_rental", worker.vast_rental)["account"]:
                raise VastOfferConflict("The Vast account changed.")
            candidate = await client.replacement_candidate(instance_id, worker.worker_id)
            if not candidate:
                if time.time() >= session["deadline"]:
                    await _release_session(manager, worker)
                return
            instance = await client.worker_instance(candidate, worker.worker_id)
            env = dict(instance.get("extra_env") or [])
            if hash_token(env.get("SIMPLETUNER_WORKER_TOKEN", "")) != worker.token_hash:
                raise VastOfferConflict("Could not identify the replacement.")
            worker = await _bind_replacement(manager, worker, candidate)
            if not worker:
                return
            instance_id = candidate
        else:
            try:
                instance = await client.worker_instance(instance_id, worker.worker_id)
            except VastInstanceMissing:
                account = (worker.vast_rental or {}).get("account")
                if account is not None and await client.account_id() != account:
                    raise VastOfferConflict("The Vast account changed.")
                if not await client.replacement_candidate(instance_id, worker.worker_id):
                    await _release_session(manager, worker)
                return
        if (
            instance["intended_status"] != "stopped"
            or instance.get("next_state") == "running"
            or instance["cur_state"] == "scheduling"
            or instance.get("actual_status") in ("scheduling", "running")
        ):
            await client.set_instance_state(instance_id, "stopped")
        elif instance["cur_state"] == "stopped" and not is_worker_connected(worker.worker_id):
            await _release_session(manager, worker, stopped=True)
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        logger.error("Could not confirm stop for Vast worker %s (%s). Retrying.", worker.worker_id, type(exc).__name__)
