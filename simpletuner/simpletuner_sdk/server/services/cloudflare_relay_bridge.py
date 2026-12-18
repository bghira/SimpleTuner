"""Outbound orchestrator bridge to a user-deployed Cloudflare Relay Worker.

When a Cloudflare relay is configured, the SimpleTuner orchestrator opens an
outbound WebSocket to ``/ws/orchestrator`` on the relay's ``WorkerPoolDO``.
Relay-connected GPU workers are exposed through the same ``worker_streams``
registry as direct SSE workers so both transports run concurrently without
exposing any inbound ports on the orchestrator.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any
from urllib.parse import quote

import aiohttp
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from simpletuner.worker_transport import http_to_ws_url

logger = logging.getLogger(__name__)
HEALTH_PROBE_TIMEOUT = 10.0


class CloudflareRelayBridge:
    """Maintains an outbound orchestrator connection to a Cloudflare Relay Worker."""

    def __init__(self) -> None:
        self._task: asyncio.Task | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._stop_event = asyncio.Event()
        self._relay_url: str | None = None
        self._orchestrator_token: str | None = None
        self._relay_workers: dict[str, Any] = {}
        self._connected: bool = False
        self._last_error: str | None = None
        self._dispatch_tasks: set[asyncio.Task] = set()
        self._worker_api: FastAPI | None = None
        self._staging: dict[tuple, asyncio.Task] = {}
        self._health_probes: dict[str, tuple[str, str, asyncio.Future]] = {}

    @property
    def is_connected(self) -> bool:
        return self._connected and self._ws is not None and not self._ws.closed

    @property
    def relay_url(self) -> str | None:
        return self._relay_url

    @property
    def connected_worker_ids(self) -> set[str]:
        return set(self._relay_workers.keys())

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "configured": bool(self._relay_url and self._orchestrator_token),
            "connected": self.is_connected,
            "relay_url": self._relay_url,
            "connected_workers": sorted(self._relay_workers.keys()),
            "last_error": self._last_error,
        }

    def is_worker_connected(self, worker_id: str) -> bool:
        return worker_id in self._relay_workers

    async def load_config_from_store(self) -> tuple[str | None, str | None]:
        """Load the configured relay URL and orchestrator token from persistent storage."""
        try:
            from .cloud.async_job_store import AsyncJobStore
            from .cloudflare_relay import get_relay_connection_config

            cfg = await get_relay_connection_config(await AsyncJobStore.get_instance())
            if not cfg:
                return None, None
            return cfg["url"], cfg["orchestrator_token"]
        except Exception as exc:
            logger.debug("Could not load Cloudflare relay bridge config: %s", exc)
            return None, None

    async def start(self, relay_url: str | None = None, orchestrator_token: str | None = None) -> bool:
        """Start the outbound relay bridge if configured (no-op when unconfigured)."""
        if relay_url is None or orchestrator_token is None:
            relay_url, orchestrator_token = await self.load_config_from_store()
        if not relay_url or not orchestrator_token:
            await self.stop()
            return False

        relay_url = relay_url.rstrip("/")
        if (
            self._task is not None
            and not self._task.done()
            and self._relay_url == relay_url
            and self._orchestrator_token == orchestrator_token
        ):
            return True

        await self.stop()
        self._relay_url = relay_url
        self._orchestrator_token = orchestrator_token
        self._stop_event = asyncio.Event()
        self._last_error = None
        self._task = asyncio.create_task(self._run_loop(), name="CloudflareRelayBridge")
        logger.info("Started Cloudflare relay bridge for %s", relay_url)
        return True

    async def stop(self) -> None:
        """Stop the outbound relay bridge and detach relay-backed worker streams."""
        self._stop_event.set()
        if self._ws is not None and not self._ws.closed:
            try:
                await self._ws.close()
            except Exception:
                pass
        self._ws = None
        self._connected = False
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._dispatch_tasks:
            for task in list(self._dispatch_tasks):
                task.cancel()
            await asyncio.gather(*list(self._dispatch_tasks), return_exceptions=True)
            self._dispatch_tasks.clear()
        self._detach_all_relay_workers()

    async def _run_loop(self) -> None:
        backoff = 2.0
        while not self._stop_event.is_set():
            if not self._relay_url or not self._orchestrator_token:
                return
            ws_url = http_to_ws_url(self._relay_url, "/ws/orchestrator")
            headers = {"X-Orchestrator-Token": self._orchestrator_token}
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(ws_url, headers=headers, heartbeat=30.0) as ws:
                        self._ws = ws
                        self._connected = True
                        self._last_error = None
                        backoff = 2.0
                        logger.info("Connected outbound orchestrator bridge to %s", self._relay_url)
                        await self._sync_connected_workers(session)
                        async for msg in ws:
                            if self._stop_event.is_set():
                                break
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                try:
                                    envelope = json.loads(msg.data)
                                except json.JSONDecodeError:
                                    logger.warning("Ignoring invalid JSON from Cloudflare relay")
                                    continue
                                if isinstance(envelope, dict):
                                    try:
                                        await self.handle_relay_event(envelope)
                                    except (HTTPException, ValidationError) as exc:
                                        logger.warning(
                                            "Rejected relay event %s (%s)", envelope.get("type"), type(exc).__name__
                                        )
                            elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = str(exc)
                logger.warning("Cloudflare relay bridge disconnected (%s); retrying in %.1fs", exc, backoff)
            finally:
                self._connected = False
                self._ws = None
                self._detach_all_relay_workers()

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                backoff = min(backoff * 2.0, 30.0)

    async def _sync_connected_workers(self, session: aiohttp.ClientSession) -> None:
        if not self._relay_url or not self._orchestrator_token:
            return
        try:
            async with session.get(
                f"{self._relay_url}/api/workers",
                headers={"X-Orchestrator-Token": self._orchestrator_token},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    return
                data = await resp.json()
        except Exception as exc:
            logger.debug("Could not fetch initial relay worker roster: %s", exc)
            return

        for entry in data.get("workers") or []:
            worker_id = entry.get("worker_id")
            if worker_id and entry.get("connected"):
                await self.send_command(worker_id, {"type": "reconnect"})

    def _attach_relay_worker(
        self,
        worker_id: str,
        *,
        session_id: str | None = None,
        worker_uptime_seconds: float | None = None,
        capabilities: dict[str, Any] | None = None,
    ) -> Any:
        from ..routes import workers as workers_route

        caps = capabilities or {}

        def _as_bool(key: str, default: bool = True) -> bool:
            val = caps.get(key, default)
            if isinstance(val, str):
                return val.lower() == "true"
            return bool(val)

        stream = workers_route.WorkerStream(
            worker_uptime_seconds=worker_uptime_seconds,
            throughput_test=_as_bool("throughput_test", False),
            dataset_preflight=_as_bool("dataset_preflight", False),
            session_id=session_id,
            checkpoint_gallery=_as_bool("checkpoint_gallery", True),
            model_cache=_as_bool("model_cache", False),
            checkpoint_inference=_as_bool("checkpoint_inference", False),
            model_inventory=_as_bool("model_inventory", False),
            transport="cloudflare",
            command_dispatcher=lambda cmd, wid=worker_id: self.dispatch_command_nowait(wid, cmd or {"type": "shutdown"}),
        )
        self._relay_workers[worker_id] = stream
        workers_route.worker_streams[worker_id] = stream
        if _as_bool("manual_controls", True):
            workers_route.manual_control_workers.add(worker_id)
        if _as_bool("runtime_config", True):
            workers_route.runtime_config_workers.add(worker_id)
        if _as_bool("checkpoint_browsing", False):
            workers_route.checkpoint_browsing_workers.add(worker_id)
        if _as_bool("dataset_config", True):
            workers_route.dataset_config_workers.add(worker_id)
        return stream

    def _detach_relay_worker(self, worker_id: str) -> None:
        from ..routes import workers as workers_route

        for target, _, reply in self._health_probes.values():
            if target == worker_id and not reply.done():
                reply.set_result({"reason": "session"})
        stream = self._relay_workers.pop(worker_id, None)
        if stream is not None and workers_route.worker_streams.get(worker_id) is stream:
            workers_route.worker_streams.pop(worker_id, None)
            workers_route.manual_control_workers.discard(worker_id)
            workers_route.runtime_config_workers.discard(worker_id)
            workers_route.dataset_config_workers.discard(worker_id)
            workers_route.checkpoint_browsing_workers.discard(worker_id)

    def _detach_all_relay_workers(self) -> None:
        for worker_id in list(self._relay_workers.keys()):
            self._detach_relay_worker(worker_id)

    async def health_target(self, relay_url: str, token: str, user_id: int, roster: list[dict]) -> tuple[str, str]:
        from ..models.worker import WorkerStatus
        from .worker_repository import get_worker_repository

        if not self.is_connected or self._relay_url != relay_url or self._orchestrator_token != token:
            raise HTTPException(409, "Reconnect this orchestrator to the configured relay.")
        for row in roster:
            worker_id = row.get("worker_id")
            stream = self._relay_workers.get(worker_id)
            if not row.get("connected") or not row.get("health_probe") or not stream or not stream.session_id:
                continue
            worker = await get_worker_repository().get_worker(worker_id)
            if (
                worker
                and worker.user_id == user_id
                and worker.session_id == stream.session_id
                and worker.status in (WorkerStatus.IDLE, WorkerStatus.BUSY)
            ):
                return worker_id, stream.session_id
        raise HTTPException(409, "Update and reconnect a relay worker registered to your account.")

    async def probe_worker(self, worker_id: str, session_id: str, probe_id: str, url: str) -> dict:
        """Probe the live socket only. The normal dispatcher can queue commands for later delivery."""
        stream = self._relay_workers.get(worker_id)
        ws = self._ws
        if ws is None or ws.closed or stream is None or stream.session_id != session_id:
            raise HTTPException(409, "Worker disconnected. Reconnect it and test again.")
        reply = asyncio.get_running_loop().create_future()
        self._health_probes[probe_id] = (worker_id, session_id, reply)
        try:
            async with asyncio.timeout(HEALTH_PROBE_TIMEOUT):
                await ws.send_json(
                    {
                        "type": "health.probe",
                        "id": probe_id,
                        "worker_id": worker_id,
                        "session_id": session_id,
                        "url": url,
                    }
                )
                return await reply
        finally:
            del self._health_probes[probe_id]

    def dispatch_command_nowait(self, worker_id: str, command: dict[str, Any]) -> bool:
        """Schedule asynchronous command delivery to a relay-connected worker."""
        if not self._relay_url or not self._orchestrator_token:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        task = loop.create_task(self.send_command(worker_id, command))
        self._dispatch_tasks.add(task)
        task.add_done_callback(self._dispatch_tasks.discard)
        return True

    async def send_command(self, worker_id: str, command: dict[str, Any]) -> bool:
        """Send a command envelope to a relay worker via WebSocket (with HTTP fallback)."""
        ws = self._ws
        if ws is not None and not ws.closed:
            try:
                await ws.send_json({"type": "dispatch", "worker_id": worker_id, "event": command})
                return True
            except Exception as exc:
                logger.warning("Relay WS send failed for worker %s (%s); falling back to HTTP", worker_id, exc)
        return await self.push_command_http(worker_id, command)

    async def push_command_http(self, worker_id: str, command: dict[str, Any]) -> bool:
        if not self._relay_url or not self._orchestrator_token:
            return False
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self._relay_url}/api/workers/dispatch",
                    headers={"X-Orchestrator-Token": self._orchestrator_token},
                    json={"worker_id": worker_id, "event": command},
                    timeout=15,
                )
                return resp.status_code in (200, 202)
        except Exception as exc:
            logger.warning("Relay HTTP command push failed for worker %s: %s", worker_id, exc)
            return False

    async def push_job_directive(self, job_id: str, action: str, payload: dict[str, Any] | None = None) -> bool:
        """Store a one-shot control directive in the job's Durable Object."""
        if not self._relay_url or not self._orchestrator_token:
            return False
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self._relay_url}/api/jobs/{quote(job_id, safe='')}/directive",
                    headers={"X-Orchestrator-Token": self._orchestrator_token},
                    json={"action": action, "payload": payload or {}},
                    timeout=15,
                )
                return resp.status_code in (200, 202)
        except Exception as exc:
            logger.warning("Relay job directive push failed for %s: %s", job_id, exc)
            return False

    async def fetch_job_state(self, job_id: str) -> dict[str, Any] | None:
        """Fetch durable job state, validations, and milestones from JobDO."""
        if not self._relay_url or not self._orchestrator_token:
            return None
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"{self._relay_url}/api/jobs/{quote(job_id, safe='')}",
                    headers={"X-Orchestrator-Token": self._orchestrator_token},
                    timeout=15,
                )
                if resp.status_code != 200:
                    return None
                return resp.json()
        except Exception as exc:
            logger.warning("Relay job state fetch failed for %s: %s", job_id, exc)
            return None

    async def _broadcast_sse(self, event_type: str, data: dict[str, Any]) -> None:
        try:
            from .sse_manager import get_sse_manager

            manager = get_sse_manager()
            if manager is not None and hasattr(manager, "broadcast"):
                await manager.broadcast(data=data, event_type=event_type)
        except Exception:
            logger.debug("Could not broadcast %s over SSE", event_type, exc_info=True)

    async def handle_relay_event(self, envelope: dict[str, Any]) -> None:
        """Process an inbound event emitted by ``WorkerPoolDO`` or forwarded from ``JobDO``."""
        event_type = envelope.get("type")
        if event_type == "health.error":
            probe = self._health_probes.get(envelope.get("id"))
            if probe and not probe[2].done():
                probe[2].set_result({"reason": envelope.get("reason")})
            return

        if event_type == "worker.request":
            task = asyncio.create_task(self._reply_to_worker(envelope))
            self._dispatch_tasks.add(task)
            task.add_done_callback(self._dispatch_tasks.discard)
            return

        if event_type in ("worker.disconnected", "worker_disconnected"):
            worker_id = envelope.get("worker_id")
            if worker_id:
                self._detach_relay_worker(worker_id)
            return

        if event_type == "worker.heartbeat":
            payload = envelope.get("payload")
            if isinstance(payload, dict):
                await self._handle_worker_message(envelope.get("worker_id"), {**payload, "type": "heartbeat"})
            return

        if event_type in ("worker.event", "worker_event"):
            payload = envelope.get("payload")
            if isinstance(payload, dict):
                await self._handle_worker_message(envelope.get("worker_id"), payload)
            return

        if event_type == "job.validation":
            job_id = envelope.get("job_id")
            if job_id:
                await self._broadcast_sse(
                    "job_validation",
                    {
                        "job_id": job_id,
                        "delivery_id": envelope.get("delivery_id"),
                        "step": envelope.get("step"),
                        "payload": envelope.get("payload") or {},
                    },
                )
            return

        if event_type == "job.milestone":
            job_id = envelope.get("job_id")
            if job_id:
                await self._broadcast_sse(
                    "job_milestone",
                    {"job_id": job_id, "payload": envelope.get("payload") or {}},
                )
            return

        if event_type in ("worker_register", "heartbeat"):
            await self._handle_worker_message(envelope.get("worker_id"), envelope)

    def _expire_transfer(self, key, task):
        if self._staging.get(key) is task:
            del self._staging[key]
            if not task.cancelled() and task.exception() is None:
                client, params = task.result()
                cleanup = asyncio.create_task(asyncio.to_thread(client.delete_object, **params))
                self._dispatch_tasks.add(cleanup)
                cleanup.add_done_callback(self._dispatch_tasks.discard)

    async def _worker_request(self, msg: dict) -> tuple[int, dict]:
        """Only authenticated worker JSON operations may cross the outbound socket."""
        from ..routes import workers

        path = msg.get("path", "")
        token = msg.get("worker_token") or ""
        if path == "socket":
            worker = await workers.validate_worker_token(token)
            if worker.worker_id != msg.get("worker_id") or worker.session_id != msg.get("session_id"):
                raise HTTPException(403, "Worker connection does not match registration")
            return 200, {"ok": True}

        transfer = re.fullmatch(r"job/([A-Za-z0-9_-]+)/(dataset-copy|resume-checkpoint)", path)
        if transfer:
            from .cloud.storage.job_repository import get_job_repository
            from .cloudflare_media import stage_worker_input

            job_id, operation = transfer.groups()
            worker = await workers.validate_worker_token(token)
            job = await workers._assigned_job(get_job_repository(), job_id, worker, reports_progress=False)
            if job.status not in workers.WORKER_JOB_ACTIVE_STATUSES or job.user_id != worker.user_id:
                raise HTTPException(409, "Input is not available to this worker")
            key = (job_id, job.attempt, worker.worker_id, worker.session_id, operation)
            task = self._staging.get(key)
            if not task:
                task = asyncio.create_task(stage_worker_input(job_id, token, operation))
                self._staging[key] = task
                task.add_done_callback(
                    lambda done: asyncio.get_running_loop().call_later(300, self._expire_transfer, key, done)
                )
            if not task.done():
                return 202, {"pending": True}
            del self._staging[key]
            client, params = task.result()
            return 200, {
                "url": client.generate_presigned_url("get_object", Params=params, ExpiresIn=300),
                "cleanup": client.generate_presigned_url("delete_object", Params=params, ExpiresIn=3600),
            }

        archive = re.fullmatch(r"job/([A-Za-z0-9_-]+)/output-archive/([a-f0-9]{32})", path)
        if archive:
            from uuid import UUID

            from .cloudflare_media import return_archive_part

            job_id, archive_id = archive.groups()
            body = msg["body"]
            if body.get("discard"):
                await workers.discard_worker_archive(job_id, UUID(archive_id), token)
            elif "size" in body:
                await workers.finish_worker_archive(
                    job_id, UUID(archive_id), workers.WorkerArchiveReceipt.model_validate(body), token
                )
            else:
                return 200, await return_archive_part(job_id, archive_id, token, body)
            return 200, {"ok": True}

        job_access = re.fullmatch(r"job/([A-Za-z0-9_-]+)/authorize", path)
        if job_access:
            job, worker = await workers._job_output_worker(job_access[1], token, output="relay data")
            if (
                worker.session_id != msg.get("session_id")
                or job.metadata.get("worker_session_id", worker.session_id) != worker.session_id
            ):
                raise HTTPException(409, "Worker session changed")
            return 200, {"ok": True}

        if not re.fullmatch(
            r"register|enroll|queue|update-failed|(?:latency|throughput|dataset-preflight|model-cache)-result|"
            r"job/[A-Za-z0-9_-]+/(?:status|milestone|runtime-config|durable-checkpoint|datasets|checkpoints|validation-upload)",
            path,
        ):
            raise HTTPException(404, "Unknown worker operation")
        if self._worker_api is None:
            self._worker_api = FastAPI()
            self._worker_api.include_router(workers.router)
        headers = {"X-Worker-Token": token}
        if msg.get("session_id"):
            headers["X-Worker-Session"] = msg["session_id"]
        if path == "enroll":
            headers["X-Worker-Claim"] = msg.get("claim") or ""
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self._worker_api), base_url="http://relay.internal"
        ) as client:
            if path == "queue":
                response = await client.get("/api/workers/queue", headers=headers, params={"worker_id": msg["worker_id"]})
            else:
                response = await client.post(f"/api/workers/{path}", headers=headers, json=msg["body"])
        return response.status_code, response.json() if response.content else {}

    async def _reply_to_worker(self, msg: dict) -> None:
        ws = self._ws
        try:
            status, body = await self._worker_request(msg)
        except HTTPException as exc:
            status, body = exc.status_code, {"detail": exc.detail}
        except Exception:
            logger.exception("Cloudflare worker request failed")
            status, body = 500, {"detail": "Worker request failed"}
        if ws is not None and not ws.closed:
            await ws.send_json({"type": "worker.response", "id": msg["id"], "status": status, "body": body})

    async def _handle_worker_message(self, worker_id: str | None, msg: dict[str, Any]) -> None:
        from ..routes import workers
        from .worker_manager import get_worker_manager

        if msg.get("type") not in {"worker_register", "heartbeat", "health.result"}:
            return
        token = msg.get("worker_token") or ""
        worker = await workers.validate_worker_token(token)
        if worker.worker_id != worker_id or (worker.session_id and worker.session_id != msg.get("session_id")):
            raise HTTPException(403, "Worker connection does not match registration")
        if msg["type"] == "health.result":
            probe_id = msg.get("id")
            if not isinstance(probe_id, str):
                return
            probe = self._health_probes.get(probe_id)
            if probe and probe[:2] == (worker_id, worker.session_id) and not probe[2].done():
                probe[2].set_result({"digest": msg.get("digest")})
            return
        if msg["type"] == "heartbeat":
            request = workers.HeartbeatRequest.model_validate({**msg["payload"], "worker_id": worker_id})
            await workers.worker_heartbeat(request, token)
            return

        stream = self._attach_relay_worker(
            worker_id,
            session_id=msg.get("session_id"),
            worker_uptime_seconds=msg.get("worker_uptime_seconds"),
            capabilities=msg.get("capabilities"),
        )
        if worker.status == workers.WorkerStatus.IDLE and not await workers._switch_transport(worker, stream):
            manager = get_worker_manager()
            if manager:
                await manager.dispatch_pending_jobs()


_bridge: CloudflareRelayBridge | None = None


def get_cloudflare_relay_bridge() -> CloudflareRelayBridge:
    global _bridge
    if _bridge is None:
        _bridge = CloudflareRelayBridge()
    return _bridge


async def start_cloudflare_relay_bridge() -> bool:
    return await get_cloudflare_relay_bridge().start()


async def stop_cloudflare_relay_bridge() -> None:
    if _bridge is not None:
        await _bridge.stop()


async def refresh_cloudflare_relay_bridge() -> bool:
    return await get_cloudflare_relay_bridge().start()
