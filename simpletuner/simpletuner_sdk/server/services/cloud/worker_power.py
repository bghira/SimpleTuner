"""Power cycles for existing, individually rented GPU workers."""

import logging
import time

import httpx

from .pool_providers import VastPoolProvider
from .vast_client import VastOfferConflict, worker_connection_error

logger = logging.getLogger(__name__)


async def start_for_job(manager, worker, job, instance_id):
    """Claim a stopped rental before sending the one billable start request."""
    claimed = None
    try:
        remote = manager.remote_access
        if not remote or not remote.advertised_url:
            raise VastOfferConflict("Connect Remote Access before starting this worker.")
        client = await VastPoolProvider(worker.user_id).client()
        instance = await client.worker_instance(int(instance_id), worker.worker_id)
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
        session = {
            "instance": instance_id,
            "deadline": time.time() + manager.connecting_timeout.total_seconds(),
            "stopping": False,
        }
        claimed = await manager.worker_repository.update_worker(
            worker.worker_id,
            {"power_session": session, "status": "starting"},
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
                worker.worker_id, {"power_session": None, "status": "offline"}, expected_power_session=session
            )
            raise
        return
    except VastOfferConflict as exc:
        error = str(exc)
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        if claimed:
            error = (
                f"Vast.ai did not confirm whether instance #{instance_id} started. "
                "Training was not dispatched. Check the instance before retrying. "
                "SimpleTuner will check for a running GPU and stop it when the queue is empty."
            )
        else:
            error = f"Could not verify Vast.ai instance #{instance_id}. Check the rental and API key before retrying."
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
