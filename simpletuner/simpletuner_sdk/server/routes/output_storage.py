import asyncio
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from simpletuner.model_cache import CacheAction, model_cache

from ..services.cloud.auth import User, require_any_permission, require_permission
from ..services.output_storage import OutputStore, StorageConflict, StorageSettings
from ..services.worker_repository import get_worker_repository

router = APIRouter(prefix="/api/storage", tags=["storage"])
operator = require_permission("admin.workers")
output_user = require_any_permission(["admin.workers", "job.submit"])


@router.get("")
async def read_settings(user: User = Depends(output_user)):
    workers = await get_worker_repository().list_workers(user_id=user.id, limit=-1)
    settings = OutputStore().read(user.id)
    rows = [{"id": w.worker_id, "name": w.name, "provider": w.provider or "worker"} for w in workers]
    removed = settings.workers.keys() - {w.worker_id for w in workers}
    rows.extend(
        {"id": key, "name": f"Removed worker · {key}", "provider": "worker", "removed": True} for key in sorted(removed)
    )
    return {"settings": settings.model_dump(), "workers": rows, "local_cache": user.is_admin}


@router.put("")
def save_settings(settings: StorageSettings, user: User = Depends(output_user)):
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


class CacheReply(BaseModel):
    request_id: UUID
    result: dict | None = None


_pending: dict[UUID, tuple[str, asyncio.Future]] = {}


def accept_cache_reply(worker_id, body):
    pending = _pending.get(body.request_id)
    if not pending or pending[0] != worker_id or pending[1].done():
        raise HTTPException(404, "Unknown cache request.")
    pending[1].set_result(body.result)


@router.post("/model-cache")
async def manage_cache(action: CacheAction, worker_id: str | None = None, user: User = Depends(operator)):
    if not worker_id:
        from simpletuner.simpletuner_sdk import process_keeper

        if not user.is_admin:
            raise HTTPException(403, "Server cache management requires administrator access.")
        if action.action != "list" and any(p["alive"] for p in process_keeper.list_processes().values()):
            raise HTTPException(409, "Wait for active jobs to finish.")
        try:
            return await asyncio.to_thread(model_cache, action)
        except (ValueError, OSError) as exc:
            raise HTTPException(409, "Unable to update the cache. Refresh the list and review your selection.") from exc
    from .workers import push_to_worker, worker_streams

    worker = await get_worker_repository().get_worker(worker_id)
    if worker is None or worker.user_id != user.id:
        raise HTTPException(404, "Worker unavailable.")
    stream = worker_streams.get(worker_id)
    if not stream or not stream.model_cache:
        raise HTTPException(409, "Connect a worker with model cache support.")
    if action.action != "list" and worker.current_job_id:
        raise HTTPException(409, "Wait for the worker to finish its job.")
    request_id = uuid4()
    reply = asyncio.get_running_loop().create_future()
    _pending[request_id] = (worker_id, reply)
    try:
        if not await push_to_worker(
            worker_id,
            {"type": "model_cache", "request_id": str(request_id), "command": action.model_dump(exclude_none=True)},
        ):
            raise HTTPException(409, "Worker disconnected.")
        result = await asyncio.wait_for(reply, timeout=60)
        if result is None:
            raise HTTPException(409, "Worker busy or cache changed. Refresh the list and retry.")
        return result
    except TimeoutError as exc:
        raise HTTPException(504, "Worker did not respond. Refresh to check the cache.") from exc
    finally:
        del _pending[request_id]
