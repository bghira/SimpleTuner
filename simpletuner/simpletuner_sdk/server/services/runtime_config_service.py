"""Job-scoped runtime controls. Only the trainer may confirm application."""

from contextlib import closing
from hashlib import sha256
from typing import Literal
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt

from simpletuner.helpers.training.runtime_config.journal import RuntimeJournal
from simpletuner.helpers.training.runtime_config.registry import normalize

from .cloud.storage.base import get_default_db_path
from .cloud.storage.job_repository import get_job_repository


class RuntimePatch(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    request_id: UUID = Field(default_factory=uuid4)
    execution_id: str
    expected_revision: StrictInt = Field(ge=0)
    changes: dict[str, StrictInt | StrictFloat] = Field(min_length=1)
    dry_run: bool = False


def journal_path(job_id):
    return get_default_db_path("runtime") / (sha256(job_id.encode()).hexdigest() + ".sqlite")


def launch_environment(job_id):
    path = journal_path(job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(RuntimeJournal(path)) as journal:
        return {"SIMPLETUNER_RUNTIME_CONFIG_DB": str(path), "SIMPLETUNER_RUNTIME_EXECUTION": journal.begin()}


async def open_journal(job_id, user, *, active=False):
    job = await get_job_repository().get(job_id)
    if not job or not (
        user.has_permission("job.cancel.all") or (job.user_id == user.id and user.has_permission("job.submit"))
    ):
        raise HTTPException(404, "Training job not found")
    worker_id = None
    if active and job.is_terminal:
        raise HTTPException(409, "Training job finished")
    if active and getattr(job, "provider", None) in ("worker", "kubeflow"):
        worker_id = await active_worker(job)
    elif active:
        from simpletuner.simpletuner_sdk import process_keeper

        from .training_service import run_trainer_job

        process = process_keeper.list_processes(target=run_trainer_job).get(job_id)
        if not process or not process["alive"] or process["status"] != "running":
            raise HTTPException(409, "This training execution is not active")
    path = journal_path(job_id)
    if not path.is_file():
        raise HTTPException(409, "Runtime configuration unavailable for this job")
    journal = RuntimeJournal(path, terminal=job.is_terminal)
    journal.worker_id = worker_id
    return closing(journal)


async def submit(job_id, patch, user):
    with await open_journal(job_id, user, active=True) as journal:
        try:
            changes = normalize(patch.changes)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        request = dict(patch.model_dump(mode="json"), changes=changes)
        try:
            result = journal.enqueue(request, user.id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if journal.worker_id and result["status"] == "queued":
            from ..routes.workers import push_to_worker

            await push_to_worker(journal.worker_id, {"type": "runtime_config", "execution_id": request["execution_id"]})
        return result


def prepare_worker_runtime(event, worker_ids):
    from ..routes.workers import runtime_config_workers

    if event.get("group_check") or not all(worker in runtime_config_workers for worker in worker_ids):
        return
    job_id = event["job_id"]
    event["runtime_execution"] = launch_environment(job_id)["SIMPLETUNER_RUNTIME_EXECUTION"]
    with closing(RuntimeJournal(journal_path(job_id))) as journal:
        event["runtime_recovery"] = [
            {key: row[key] for key in ("request", "revision", "global_step")}
            for row in reversed(journal.history())
            if row["status"] == "applied"
        ]


class RuntimeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    request_id: UUID
    status: Literal["validated", "applied", "rejected", "failed"]
    revision: StrictInt = Field(ge=0)
    global_step: StrictInt = Field(ge=0)
    changes: dict[str, dict[str, StrictInt | StrictFloat | None]] | None = None
    error: str | None = None


class RuntimeSnapshot(BaseModel):
    revision: StrictInt = Field(ge=0)
    applied_step: StrictInt | None
    settings: dict[str, dict]


class RuntimeReport(BaseModel):
    execution_id: str
    snapshot: RuntimeSnapshot
    result: RuntimeResult | None = None


async def worker_report(job_id, worker, report):
    job = await get_job_repository().get(job_id)
    if (
        not job
        or job.is_terminal
        or worker.current_job_id != job_id
        or (job.metadata or {}).get("worker_id") != worker.worker_id
    ):
        raise HTTPException(409, "No active assignment for this worker")
    path = journal_path(job_id)
    if not path.is_file():
        raise HTTPException(409, "No runtime control for this job")
    with closing(RuntimeJournal(path, report.execution_id)) as journal:
        if not journal.is_current():
            raise HTTPException(409, "Stale runtime execution")
        snapshot = report.snapshot.model_dump()
        if report.result is not None:
            result = report.result.model_dump(mode="json", exclude_none=True)
            previous = journal.lookup(result["request_id"])
            if not previous or previous["request"]["execution_id"] != report.execution_id:
                raise HTTPException(409, "Unexpected runtime acknowledgement")
            if previous["status"] == "queued":
                expected = previous["request"]["expected_revision"] + int(result["status"] == "applied")
                if expected != result["revision"] or expected != snapshot["revision"]:
                    raise HTTPException(409, "Unexpected runtime revision")
                if result["status"] == "applied":
                    requested = previous["request"]["changes"]
                    effective = {key: snapshot["settings"].get(key, {}).get("value") for key in requested}
                    if previous["request"]["dry_run"] or effective != requested:
                        raise HTTPException(409, "Unexpected effective settings")
                journal.complete(result, snapshot)
        elif not journal.ready():
            journal.publish(snapshot)
        return {"request": journal.receive()}


async def active_worker(job):
    from ..routes.workers import is_worker_connected, runtime_config_workers
    from .worker_repository import get_worker_repository

    worker_id = (job.metadata or {}).get("worker_id")
    if worker_id not in runtime_config_workers or not is_worker_connected(worker_id):
        raise HTTPException(409, "An online worker supporting runtime configuration is required")
    worker = await get_worker_repository().get_worker(worker_id)
    if not worker or worker.current_job_id != job.job_id:
        raise HTTPException(409, "The worker assignment changed")
    return worker_id
