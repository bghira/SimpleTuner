"""
Event and callback routes for SimpleTuner server.
Handles webhook callbacks and event broadcasting.
"""

import asyncio
import json
import logging
import os
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..services.cloud.auth.middleware import SESSION_COOKIE_NAME, get_auth_middleware, get_current_user
from ..services.cloud.auth.models import User

try:  # pragma: no cover - optional dependency
    from sse_starlette.sse import EventSourceResponse  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - fallback to basic streaming

    class EventSourceResponse(StreamingResponse):
        """Minimal fallback when sse-starlette is unavailable."""

        def __init__(self, content, *args, **kwargs):
            async def _adapt():
                async for message in content:
                    event = message.get("event")
                    data = message.get("data")
                    payload_parts = []
                    if event:
                        payload_parts.append(f"event: {event}\n")
                    if data is not None:
                        payload_parts.append(f"data: {data}\n")
                    payload_parts.append("\n")
                    yield "".join(payload_parts).encode("utf-8")

            super().__init__(_adapt(), media_type="text/event-stream", *args, **kwargs)


from ..services.callback_events import CallbackEvent, EventType
from ..services.callback_presenter import CallbackPresenter
from ..services.callback_service import CallbackService, get_default_callback_service
from ..services.cloud.base import UnifiedJob
from ..services.cloud.storage.job_repository import get_job_repository
from ..services.sse_manager import get_sse_manager
from ..services.validation_media import VALIDATION_SOURCES, decode_validation_output, validation_url
from ..services.worker_event_feed import WorkerEventFeed

logger = logging.getLogger("EventRoutes")
logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO").upper())

router = APIRouter(prefix="")

BROADCAST_TIMEOUT_ENV_VAR = "SIMPLETUNER_BROADCAST_TIMEOUT_SECONDS"
DEFAULT_BROADCAST_TIMEOUT = 30.0


def _truncate_long_strings(
    obj: Any,
    *,
    max_length: int = 256,
    preview_length: int = 64,
    suffix: str = "...[truncated]...",
    _seen: set[int] | None = None,
) -> Any:
    """Return a copy of *obj* with overly long strings shortened for logging."""
    if _seen is None:
        _seen = set()

    if isinstance(obj, str):
        return obj if len(obj) <= max_length else f"{obj[:preview_length]}{suffix}"

    if obj is None or isinstance(obj, (int, float, bool)):
        return obj

    obj_id = id(obj)
    if obj_id in _seen:
        return "<recursion>"
    _seen.add(obj_id)

    if isinstance(obj, Mapping):
        return {
            (
                _truncate_long_strings(key, max_length=max_length, preview_length=preview_length, suffix=suffix, _seen=_seen)
                if isinstance(key, str)
                else key
            ): _truncate_long_strings(
                value, max_length=max_length, preview_length=preview_length, suffix=suffix, _seen=_seen
            )
            for key, value in obj.items()
        }

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        items = [
            _truncate_long_strings(item, max_length=max_length, preview_length=preview_length, suffix=suffix, _seen=_seen)
            for item in obj
        ]
        return tuple(items) if isinstance(obj, tuple) else items

    if isinstance(obj, set):
        return [
            _truncate_long_strings(item, max_length=max_length, preview_length=preview_length, suffix=suffix, _seen=_seen)
            for item in obj
        ]

    if hasattr(obj, "__dict__") and isinstance(getattr(obj, "__dict__", None), dict):
        return _truncate_long_strings(
            vars(obj), max_length=max_length, preview_length=preview_length, suffix=suffix, _seen=_seen
        )

    return str(obj)


def _get_callback_service(request: Request) -> CallbackService:
    service = getattr(request.app.state, "callback_service", None)
    if isinstance(service, CallbackService):
        return service
    return get_default_callback_service()


def _resolve_broadcast_timeout(timeout_param: float | None) -> float:
    """Return timeout value using query parameter or environment override."""
    if timeout_param is not None:
        return timeout_param

    env_value = os.environ.get(BROADCAST_TIMEOUT_ENV_VAR)
    if env_value is not None:
        try:
            parsed = float(env_value)
        except ValueError:
            logger.warning(
                "Invalid %s value '%s'; falling back to default %.1f",
                BROADCAST_TIMEOUT_ENV_VAR,
                env_value,
                DEFAULT_BROADCAST_TIMEOUT,
            )
        else:
            if parsed > 0:
                return parsed
            logger.warning(
                "%s must be positive; received '%s'. Using default %.1f",
                BROADCAST_TIMEOUT_ENV_VAR,
                env_value,
                DEFAULT_BROADCAST_TIMEOUT,
            )

    return DEFAULT_BROADCAST_TIMEOUT


@router.post("/callback")
async def handle_callback(request: Request, _user: User = Depends(get_current_user)):
    """
    Endpoint to receive incoming callbacks and store them as events.
    """
    from starlette.requests import ClientDisconnect

    try:
        data = await request.json()
    except ClientDisconnect:
        # Client disconnected before we could read the body.
        # This typically happens during job cancellation when the process
        # is killed mid-callback. Safe to ignore.
        logger.debug("Client disconnected before callback body could be read")
        return {"message": "Client disconnected"}

    callback_service = _get_callback_service(request)

    event = callback_service.handle_incoming(data)

    safe_raw = _truncate_long_strings(data)
    logger.debug("Received callback: %s", safe_raw)

    if event:
        logger.debug("Normalised callback: %s", _truncate_long_strings(event.to_payload()))

    return {"message": "Callback received successfully"}


@router.get("/broadcast")
async def broadcast(
    request: Request,
    last_event_index: int = 0,
    timeout: Annotated[
        float | None,
        Query(gt=0.0, description="Maximum time in seconds to wait for new events."),
    ] = None,
    _user: User = Depends(get_current_user),
):
    """
    Endpoint for long polling, where the client requests events newer than the last received index.
    """
    callback_service = _get_callback_service(request)

    try:
        # Long polling with timeout
        timeout_limit = _resolve_broadcast_timeout(timeout)
        start_time = asyncio.get_event_loop().time()

        while True:
            # Check for new events
            events = callback_service.stream_since(last_event_index)
            if events:
                jobs = await _event_jobs(events)
                payloads = [event.to_payload() for event in events if _can_view_event(event, jobs.get(event.job_id), _user)]
                return JSONResponse(content={"events": payloads, "next_index": events[-1].index})

            # Check timeout
            elapsed = asyncio.get_event_loop().time() - start_time
            if elapsed > timeout_limit:
                # Return empty response on timeout
                return JSONResponse(content={"events": [], "next_index": last_event_index})

            # Wait before checking again
            remaining = max(timeout_limit - elapsed, 0.0)
            await asyncio.sleep(min(1.0, remaining))

    except asyncio.CancelledError:
        # Handle client disconnect
        raise HTTPException(status_code=499, detail="Client disconnected")


async def _event_jobs(events: Iterable[CallbackEvent], *, include_workers: bool = False) -> dict[str, UnifiedJob]:
    """Resolve owners once per batch, including for retained media served by polling clients."""
    job_ids = {
        event.job_id
        for event in events
        if event.job_id and (include_workers or event.type == EventType.VALIDATION or event.type.is_validation_preview)
    }
    if not job_ids:
        return {}
    jobs = await get_job_repository().list(job_ids=list(job_ids), limit=len(job_ids))
    return {job.job_id: job for job in jobs}


def _can_view_event(event: CallbackEvent, job: UnifiedJob | None, user: User) -> bool:
    remote = job and job.provider in {"worker", "kubeflow"}
    validation = event.type == EventType.VALIDATION or event.type.is_validation_preview
    if validation and event.data.get("worker_id") and not remote:
        # A worker's job may have been deleted since the result was recorded.
        return False
    if remote or (job and validation and job.user_id is not None):
        return job.user_id == user.id or user.has_permission("job.view.all")
    return True


def _validation_id(event: CallbackEvent) -> str:
    # A reconnecting tab can outlive the process that assigned the numeric URL index.
    return f"{event.index}@{event.timestamp.isoformat()}"


def _defer_validation_media(event: CallbackEvent, payload: dict) -> None:
    """Keep the dock replay small even when the original callback contains inline media."""
    if event.validation:
        # The typed validation assets duplicate the top-level images.
        payload["validation"].pop("assets", None)
    for kind, (attribute, _) in VALIDATION_SOURCES.items():
        payload[attribute] = [
            validation_url(item) or f"/api/events/{event.index}/validation-media/{kind}/{index}"
            for index, item in enumerate(getattr(event, attribute), 1)
        ]


@router.get("/api/events/{event_id}/validation-media/{kind}/{output_index}")
async def validation_media(
    request: Request,
    event_id: int,
    kind: str,
    output_index: int,
    thumbnail: bool = False,
    _user: User = Depends(get_current_user),
) -> Response:
    """Serve a single retained validation from this callback server, subject to SSE visibility."""
    event = _get_callback_service(request).get_by_index(event_id)
    missing = HTTPException(status_code=404, detail="Validation output is unavailable")
    if not event or event.type != EventType.VALIDATION or event.stage is not None:
        raise missing
    job = await get_job_repository().get(event.job_id) if event.job_id else None
    if not _can_view_event(event, job, _user):
        raise missing
    output = await asyncio.to_thread(decode_validation_output, event, kind, output_index, thumbnail=thumbnail)
    if output is None:
        raise missing
    content, media_type = output
    return Response(
        content=content,
        media_type=media_type,
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.get("/api/events")
async def events_stream(
    request: Request, worker_logs: bool = False, compact_replay: bool = False, _user: User = Depends(get_current_user)
):
    """
    Server-Sent Events endpoint for real-time updates with connection management.
    """
    # Get SSE manager
    sse_manager = get_sse_manager()

    # Extract user info from auth context for session tracking
    user_id = None
    session_id = None
    try:
        auth_middleware = get_auth_middleware()
        auth_context = await auth_middleware(request)
        if auth_context.is_authenticated and auth_context.user:
            user_id = auth_context.user.id
            session_id = request.cookies.get(SESSION_COOKIE_NAME)
    except Exception:
        pass  # Auth extraction is optional for SSE

    # Try to add connection with limits
    connection = await sse_manager.add_connection(request, user_id=user_id, session_id=session_id)
    if not connection:
        # Connection limit reached
        return JSONResponse(
            status_code=503,
            content={
                "error": "Connection limit reached",
                "message": "Too many concurrent connections. Please try again later.",
            },
        )

    async def event_generator():
        """Generate SSE events with proper connection management."""
        callback_service = _get_callback_service(request)
        replay_cutoff_index = callback_service.latest_index()

        # Support SSE reconnection by reading Last-Event-ID header
        # This prevents replaying all events when the connection drops
        last_event_id = request.headers.get("Last-Event-ID")
        if last_event_id:
            try:
                last_index = int(last_event_id)
                logger.debug(f"SSE reconnection detected, resuming from event {last_index}")
            except ValueError:
                logger.warning(f"Invalid Last-Event-ID header: {last_event_id}, starting from beginning")
                last_index = -1
        else:
            last_index = -1  # Start at -1 so stream_since(-1) includes index 0

        try:
            # Send initial connection event
            await sse_manager.send_to_connection(
                connection.connection_id,
                {"type": "connected", "message": "Connected to SimpleTuner"},
                event_type="connection",
            )

            # Set up event monitoring task
            async def monitor_events():
                nonlocal last_index
                runs_revision = -1
                validation_revision = -1
                worker_feed = WorkerEventFeed(_user) if worker_logs else None
                next_worker_poll = 0.0
                while connection.active:
                    try:
                        runs_revision, runs = await callback_service.training_progress_since(runs_revision, _user)
                        if runs is not None:
                            await sse_manager.send_to_connection(
                                connection.connection_id, {"type": "training.runs", "runs": runs}, event_type="message"
                            )

                        if worker_feed is not None and asyncio.get_running_loop().time() >= next_worker_poll:
                            next_worker_poll = asyncio.get_running_loop().time() + 5
                            if (update := await worker_feed.poll()) is not None:
                                await sse_manager.send_to_connection(connection.connection_id, update, event_type="message")

                        # Check for new events
                        events = callback_service.stream_since(last_index)
                        history = None
                        if compact_replay:
                            revision, history = callback_service.validation_history_since(validation_revision)
                        jobs_by_id = await _event_jobs(chain(events, history or ()), include_workers=worker_feed is not None)

                        for event in events:
                            # Skip events that are already directly broadcast via SSE
                            # to prevent duplicate delivery to clients

                            should_skip = False

                            # Skip training progress events (broadcast via _broadcast_training_progress)
                            if event.type == EventType.TRAINING_PROGRESS:
                                should_skip = True

                            # Skip training status events - they cause job ID conflicts when
                            # old events from a completed job are polled after a new job starts.
                            # Status updates are handled via direct SSE broadcasts.
                            if event.type == EventType.TRAINING_STATUS:
                                should_skip = True

                            # Do NOT skip training summary events so that successful completion
                            # can be delivered to clients via SSE polling.

                            # Skip lifecycle stage events (broadcast via _broadcast_startup_stage)
                            if event.stage is not None:
                                should_skip = True

                            is_replay_event = (
                                replay_cutoff_index is not None
                                and event.index is not None
                                and event.index <= replay_cutoff_index
                            )

                            job = jobs_by_id.get(event.job_id)
                            if not _can_view_event(event, job, _user):
                                should_skip = True

                            if should_skip:
                                # Update last_index but don't send to client
                                if event.index is not None:
                                    last_index = event.index
                                continue

                            # Sampling previews are only useful during validation.
                            if is_replay_event and event.type.is_validation_preview:
                                if event.index is not None:
                                    last_index = event.index
                                continue

                            # Send non-broadcast events via polling
                            event_type, payload = CallbackPresenter.to_sse(event)
                            payload["local"] = callback_service.is_local_job(event.job_id)
                            if job and job.provider in {"worker", "kubeflow"}:
                                metadata = job.metadata or {}
                                payload["worker_id"] = event.data.get("worker_id") or metadata.get("worker_id")
                                payload["worker_name"] = (
                                    event.data.get("worker") or (metadata.get("worker_names") or [None])[0]
                                )
                            if compact_replay and event.has_validation_media:
                                payload["validation_id"] = _validation_id(event)
                            if is_replay_event and event.type == EventType.VALIDATION:
                                payload["is_replay"] = True
                                if compact_replay:
                                    _defer_validation_media(event, payload)

                            await sse_manager.send_to_connection(
                                connection.connection_id,
                                payload,
                                event_type=event_type,
                                event_id=str(event.index) if event.index is not None else None,
                            )
                            if event.index is not None:
                                last_index = event.index

                        # Reconcile open docks after a reconnect, reset, or retention change.
                        if history is not None:
                            ids = [
                                _validation_id(event)
                                for event in history
                                if _can_view_event(event, jobs_by_id.get(event.job_id), _user)
                            ]
                            await sse_manager.send_to_connection(
                                connection.connection_id, {"type": "validation.history", "ids": ids}, event_type="message"
                            )
                            validation_revision = revision

                        # Wait before checking for more events
                        await asyncio.sleep(1)

                    except asyncio.CancelledError:
                        break
                    except Exception as e:
                        logger.error(f"Error in event monitor: {e}")
                        await asyncio.sleep(5)  # Wait longer on error

            # Start monitoring task inside try block to ensure cleanup
            monitor_task = None
            try:
                monitor_task = asyncio.create_task(monitor_events())

                # Use SSE manager's event generator
                async for message in sse_manager.create_event_generator(connection):
                    sse_msg = {"data": json.dumps(message["data"])}

                    # Add event type if present
                    if message.get("event"):
                        sse_msg["event"] = message["event"]

                    # Add event ID if present (for Last-Event-ID tracking on reconnect)
                    if message.get("id"):
                        sse_msg["id"] = str(message["id"])

                    yield sse_msg

            finally:
                # Clean up monitoring task - ensure it's cancelled even if creation failed
                if monitor_task is not None:
                    monitor_task.cancel()
                    try:
                        await monitor_task
                    except asyncio.CancelledError:
                        pass

        except Exception as e:
            logger.error(f"Error in SSE stream: {e}")
        finally:
            # Ensure connection is removed
            await sse_manager.remove_connection(connection.connection_id)

    return EventSourceResponse(event_generator())


@router.get("/api/events/recent")
async def get_recent_events(request: Request, _user: User = Depends(get_current_user)):
    """Get recent training events for HTMX display."""
    from fastapi.responses import HTMLResponse

    callback_service = _get_callback_service(request)

    events = callback_service.get_recent(limit=10)

    # Live previews are only for the streaming lightbox.
    jobs = await _event_jobs(events)
    events = [
        event
        for event in events
        if not event.type.is_validation_preview and _can_view_event(event, jobs.get(event.job_id), _user)
    ]

    if not events:
        return HTMLResponse(
            """
        <div class="text-muted text-center py-3">
            <i class="fas fa-info-circle"></i> No recent events
        </div>
        """
        )

    html = ""
    for event in events:
        html += CallbackPresenter.to_htmx_tile(event)

    return HTMLResponse(html)
