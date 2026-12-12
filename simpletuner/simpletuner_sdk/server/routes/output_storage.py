from fastapi import APIRouter, Depends, HTTPException

from ..services.cloud.auth import User, require_permission
from ..services.output_storage import OutputStore, StorageConflict, StorageSettings
from ..services.worker_repository import get_worker_repository

router = APIRouter(prefix="/api/storage", tags=["storage"])
operator = require_permission("admin.workers")


@router.get("")
async def read_settings(user: User = Depends(operator)):
    workers = await get_worker_repository().list_workers(user_id=user.id, limit=-1)
    settings = OutputStore().read(user.id)
    rows = [{"id": w.worker_id, "name": w.name, "provider": w.provider or "worker"} for w in workers]
    removed = settings.workers.keys() - {w.worker_id for w in workers}
    rows.extend({"id": key, "name": f"Removed worker · {key}", "provider": "worker"} for key in sorted(removed))
    return {"settings": settings.model_dump(), "workers": rows}


@router.put("")
def save_settings(settings: StorageSettings, user: User = Depends(operator)):
    try:
        return OutputStore().save(user.id, settings).model_dump()
    except StorageConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


async def set_initial_destination(repo, owner, worker_id, choice):
    """Save the override before releasing a token or renting an instance."""
    if not choice:
        return
    try:
        store = OutputStore()
        settings = store.read(owner)
        settings.workers[worker_id] = choice
        store.save(owner, StorageSettings.model_validate(settings.model_dump()))
    except ValueError as exc:
        await repo.delete_worker(worker_id, expected_job_id=None)
        raise HTTPException(409, "Storage settings changed. Review your destination and register again.") from exc
