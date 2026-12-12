from fastapi import APIRouter, Depends, HTTPException

from ..services.cloud.auth import User, require_permission
from ..services.output_storage import OutputStore, StorageConflict, StorageSettings
from ..services.worker_repository import get_worker_repository

router = APIRouter(prefix="/api/storage", tags=["storage"])
operator = require_permission("admin.workers")


@router.get("")
async def read_settings(user: User = Depends(operator)):
    workers = await get_worker_repository().list_workers(user_id=user.id, limit=-1)
    return {
        "settings": OutputStore().read(user.id).model_dump(),
        "workers": [{"id": w.worker_id, "name": w.name, "provider": w.provider or "worker"} for w in workers],
    }


@router.put("")
def save_settings(settings: StorageSettings, user: User = Depends(operator)):
    try:
        return OutputStore().save(user.id, settings).model_dump()
    except StorageConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
