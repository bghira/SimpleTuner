"""Job-scoped runtime controls. Only the trainer may confirm application."""

from contextlib import closing
from hashlib import sha256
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
    if active:
        from simpletuner.simpletuner_sdk import process_keeper

        from .training_service import run_trainer_job

        process = process_keeper.list_processes(target=run_trainer_job).get(job_id)
        if job.is_terminal or not process or not process["alive"] or process["status"] != "running":
            raise HTTPException(409, "This training execution is not active")
    path = journal_path(job_id)
    if not path.is_file():
        raise HTTPException(409, "Runtime configuration unavailable for this job")
    return closing(RuntimeJournal(path, terminal=job.is_terminal))


async def submit(job_id, patch, user):
    with await open_journal(job_id, user, active=True) as journal:
        try:
            changes = normalize(patch.changes)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        request = dict(patch.model_dump(mode="json"), changes=changes)
        try:
            return journal.enqueue(request, user.id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
