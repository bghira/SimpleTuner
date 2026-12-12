"""Power cycles for existing, individually rented GPU workers."""

import logging
import time

import httpx

from .pool_providers import VastPoolProvider
from .vast_client import VastOfferConflict

logger = logging.getLogger(__name__)


async def start_for_job(manager, worker, job, instance_id):
    """Claim a stopped rental before sending the one billable start request."""
    try:
        remote = manager.remote_access
        if not remote or not remote.advertised_url:
            raise VastOfferConflict("Connect Remote Access before starting this worker.")
        client = await VastPoolProvider(worker.user_id).client()
        instance = await client.worker_instance(int(instance_id), worker.worker_id)
        if dict(instance["extra_env"]).get("SIMPLETUNER_ORCHESTRATOR_URL") != remote.advertised_url:
            raise VastOfferConflict("This Vast instance was configured for a different Remote Access URL.")
        if instance["intended_status"] != "stopped" or instance["cur_state"] != "stopped":
            raise VastOfferConflict("Vast instance is not stopped. Check its status and wait for the worker to connect.")
        if (await manager.job_store.get_job(job.job_id)).status != "pending":
            return
        session = {
            "instance": instance_id,
            "deadline": time.time() + manager.connecting_timeout.total_seconds(),
            "stopping": False,
        }
        claimed = await manager.worker_repository.update_worker(
            worker.worker_id,
            {"power_session": session},
            expected_job_id=None,
            expected_power_session=None,
            expected_drain_requested=False,
        )
        if not claimed:
            return
        try:
            await client.set_instance_state(int(instance_id), "running")
        except VastOfferConflict:
            await manager.worker_repository.update_worker(
                worker.worker_id, {"power_session": None}, expected_power_session=session
            )
            raise
        return
    except VastOfferConflict as exc:
        error = str(exc)
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        error = "Could not start the Vast worker. Check the instance and API key."
    await manager.job_store.update_job(job.job_id, {"status": "failed", "error_message": error}, expected_status="pending")


async def reconcile_power(manager, worker, pending):
    """Retain ownership until Vast confirms the GPU stopped, even after a restart."""
    from ...routes.workers import is_worker_connected

    session = worker.power_session
    if not session or worker.current_job_id:
        return
    if not session["stopping"]:
        if pending:
            if is_worker_connected(worker.worker_id) or time.time() < session["deadline"]:
                return
            for job in pending:
                await manager.job_store.update_job(
                    job.job_id,
                    {"status": "failed", "error_message": "Vast worker did not connect in time. Check instance logs."},
                    expected_status="pending",
                )
        stopping = {**session, "stopping": True}
        if not await manager.worker_repository.update_worker(
            worker.worker_id, {"power_session": stopping}, expected_job_id=None, expected_power_session=session
        ):
            return
        session = stopping

    try:
        client = await VastPoolProvider(worker.user_id).client()
        instance_id = int(session["instance"])
        instance = await client.worker_instance(instance_id, worker.worker_id)
        if instance["intended_status"] != "stopped":
            await client.set_instance_state(instance_id, "stopped")
        elif instance["cur_state"] == "stopped" and not is_worker_connected(worker.worker_id):
            await manager.worker_repository.update_worker(
                worker.worker_id,
                {"power_session": None, "status": "offline"},
                expected_job_id=None,
                expected_power_session=session,
            )
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        logger.error("Could not confirm stop for Vast worker %s (%s). Retrying.", worker.worker_id, type(exc).__name__)
