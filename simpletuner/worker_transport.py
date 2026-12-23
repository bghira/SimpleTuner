"""Worker transport abstraction for SimpleTuner GPU workers.

Provides two opt-in transports behind a uniform interface:

- ``DirectTransport``: existing HTTP + SSE connection directly to the
  SimpleTuner orchestrator (default).
- ``CloudflareTransport``: outbound WebSocket + HTTP connection through a
  user-deployed Cloudflare Worker + SQLite Durable Objects relay so neither
  the orchestrator nor GPU workers need inbound ports or tunnels.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import quote, urlencode, urlparse

import aiohttp
import httpx
from yarl import URL

logger = logging.getLogger(__name__)

WORKER_TRANSPORTS = ("direct", "cloudflare")
WORKER_TRANSPORT_OVERRIDES = ("inherit", "direct", "cloudflare")


def normalize_worker_transport_mode(value: str | None) -> str:
    mode = (value or "direct").strip().lower()
    if mode not in WORKER_TRANSPORTS:
        raise ValueError(f"Unsupported worker transport: {value!r}. Expected 'direct' or 'cloudflare'.")
    return mode


def normalize_worker_transport_override(value: str | None) -> str:
    mode = (value or "inherit").strip().lower()
    if mode not in WORKER_TRANSPORT_OVERRIDES:
        raise ValueError(f"Unsupported worker transport override: {value!r}. Expected 'inherit', 'direct', or 'cloudflare'.")
    return mode


def http_to_ws_url(base_url: str, path: str, query: dict[str, Any] | None = None) -> str:
    """Convert an HTTP(S) base URL + path into its WS(S) equivalent."""
    parsed = urlparse(base_url.rstrip("/"))
    scheme = "wss" if parsed.scheme == "https" else "ws"
    netloc = parsed.netloc
    base_path = parsed.path.rstrip("/")
    full_path = f"{base_path}/{path.lstrip('/')}"
    url = f"{scheme}://{netloc}{full_path}"
    if query:
        encoded = urlencode({k: v for k, v in query.items() if v is not None})
        if encoded:
            url = f"{url}?{encoded}"
    return url


@contextmanager
def worker_input(config, job_id, operation, cancelled=lambda: False):
    """Stream an approved input with credentials restricted to the control endpoint."""
    path = f"/api/workers/job/{quote(job_id, safe='')}/{operation}"
    if getattr(config, "transport", "direct") == "direct":
        url = config.orchestrator_url + path
        with httpx.stream("GET", url, headers={"X-Worker-Token": config.worker_token}, timeout=60) as response:
            yield response
        return
    with httpx.Client(timeout=60) as client:
        while not cancelled():
            response = client.post(config.control_url + path, headers=config.control_headers(), json={})
            response.raise_for_status()
            if response.status_code != 202:
                break
            time.sleep(1)
        else:
            raise InterruptedError("Input transfer cancelled.")
        signed = response.json()
        try:
            with client.stream("GET", signed["url"]) as response:
                yield response
        finally:
            client.delete(signed["cleanup"]).raise_for_status()


class WorkerTransport(ABC):
    """Abstract control-plane and telemetry transport used by ``WorkerAgent``."""

    mode: str = "direct"

    @abstractmethod
    def telemetry_status_url(self, job_id: str) -> str:
        """Return the ``SIMPLETUNER_WORKER_STATUS_URL`` passed to training subprocesses."""

    @abstractmethod
    def telemetry_token(self) -> str:
        """Return the ``X-Worker-Token`` header value used by training subprocesses."""

    @abstractmethod
    def telemetry_extra_env(self) -> dict[str, str]:
        """Return optional extra environment variables for training subprocesses."""

    @abstractmethod
    async def register(
        self,
        *,
        name: str,
        gpu_info: dict[str, Any],
        persistent: bool,
        revision: str | None,
        package_version: str | None,
        code_revision: str | None,
        session_id: str,
        update_enabled: bool,
        current_job_id: str | None,
        max_lifetime_seconds: int | None = None,
        worker_uptime_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Register the worker and return orchestrator reconciliation instructions."""

    @abstractmethod
    def iter_commands(
        self,
        *,
        worker_id: str,
        session_id: str,
        worker_uptime_seconds: float,
        capabilities: dict[str, str],
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield decoded JSON command dictionaries from the control stream."""

    @abstractmethod
    async def send_heartbeat(self, payload: dict[str, Any]) -> None:
        """Send a periodic worker heartbeat."""

    @abstractmethod
    async def report_job_status(self, job_id: str, payload: dict[str, Any], *, session_id: str | None = None) -> None:
        """Send a job lifecycle status update."""

    async def close(self) -> None:
        """Release any open transport resources."""
        return None


class DirectTransport(WorkerTransport):
    """Direct HTTP + SSE transport to the SimpleTuner orchestrator."""

    mode = "direct"

    def __init__(self, orchestrator_url: str, worker_token: str):
        self.orchestrator_url = orchestrator_url.rstrip("/")
        self.worker_token = worker_token
        self._stream = None

    async def close(self) -> None:
        if self._stream is not None:
            await self._stream.aclose()
            self._stream = None

    def update_token(self, token: str) -> None:
        self.worker_token = token

    def telemetry_status_url(self, job_id: str) -> str:
        return f"{self.orchestrator_url}/api/workers/job/{job_id}/status"

    def telemetry_token(self) -> str:
        return self.worker_token

    def telemetry_extra_env(self) -> dict[str, str]:
        return {}

    async def register(
        self,
        *,
        name: str,
        gpu_info: dict[str, Any],
        persistent: bool,
        revision: str | None,
        package_version: str | None,
        code_revision: str | None,
        session_id: str,
        update_enabled: bool,
        current_job_id: str | None,
        max_lifetime_seconds: int | None = None,
        worker_uptime_seconds: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": name,
            "gpu_info": gpu_info,
            "persistent": persistent,
            "revision": revision,
            "package_version": package_version,
            "code_revision": code_revision,
            "session_id": session_id,
            "update_enabled": update_enabled,
            "current_job_id": current_job_id,
        }
        if max_lifetime_seconds is not None:
            payload["max_lifetime_seconds"] = max_lifetime_seconds
            payload["worker_uptime_seconds"] = worker_uptime_seconds
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.orchestrator_url}/api/workers/register",
                headers={"X-Worker-Token": self.worker_token},
                json=payload,
                timeout=30,
            )
            response.raise_for_status()
            return response.json()

    async def iter_commands(
        self,
        *,
        worker_id: str,
        session_id: str,
        worker_uptime_seconds: float,
        capabilities: dict[str, str],
    ) -> AsyncIterator[dict[str, Any]]:
        params = {
            "worker_id": worker_id,
            "session_id": session_id,
            "worker_uptime_seconds": worker_uptime_seconds,
            **capabilities,
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(None)) as client:
            async with client.stream(
                "GET",
                f"{self.orchestrator_url}/api/workers/stream",
                headers={"X-Worker-Token": self.worker_token},
                params=params,
            ) as response:
                response.raise_for_status()
                self._stream = response
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    try:
                        data = json.loads(line[6:])
                    except json.JSONDecodeError:
                        logger.warning("Invalid JSON on worker SSE stream: %s", line)
                        continue
                    if isinstance(data, dict):
                        yield data

    async def send_heartbeat(self, payload: dict[str, Any]) -> None:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.orchestrator_url}/api/workers/heartbeat",
                headers={"X-Worker-Token": self.worker_token},
                json=payload,
                timeout=15,
            )
            response.raise_for_status()

    async def report_job_status(self, job_id: str, payload: dict[str, Any], *, session_id: str | None = None) -> None:
        headers = {"X-Worker-Token": self.worker_token}
        if session_id:
            headers["X-Worker-Session"] = session_id
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.orchestrator_url}/api/workers/job/{job_id}/status",
                headers=headers,
                json=payload,
                timeout=10,
            )
            response.raise_for_status()


class CloudflareTransport(WorkerTransport):
    """Outbound WebSocket + Durable Object HTTP transport via a Cloudflare Relay Worker."""

    mode = "cloudflare"

    def __init__(
        self,
        relay_url: str,
        worker_token: str,
        *,
        relay_token: str | None = None,
        worker_id: str | None = None,
    ):
        self.relay_url = relay_url.rstrip("/")
        self.worker_token = worker_token
        self.relay_token = relay_token or worker_token
        self.worker_id = worker_id
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._session_id: str | None = None

    def _relay_headers(self, *, session_id: str | None = None) -> dict[str, str]:
        headers = {
            "X-Worker-Token": self.relay_token,
            "X-SimpleTuner-Worker-Token": self.worker_token,
        }
        if session_id:
            headers["X-Worker-Session"] = session_id
        return headers

    def telemetry_status_url(self, job_id: str) -> str:
        return f"{self.relay_url}/api/jobs/{quote(job_id, safe='')}/status"

    def telemetry_token(self) -> str:
        return self.relay_token

    def telemetry_extra_env(self) -> dict[str, str]:
        env = {
            "SIMPLETUNER_WORKER_TRANSPORT": "cloudflare",
            "SIMPLETUNER_CF_RELAY_URL": self.relay_url,
            "SIMPLETUNER_CF_RELAY_TOKEN": self.relay_token,
            "SIMPLETUNER_CF_WORKER_TOKEN": self.worker_token,
        }
        if self.worker_id:
            env["SIMPLETUNER_WORKER_ID"] = self.worker_id
        return env

    async def register(
        self,
        *,
        name: str,
        gpu_info: dict[str, Any],
        persistent: bool,
        revision: str | None,
        package_version: str | None,
        code_revision: str | None,
        session_id: str,
        update_enabled: bool,
        current_job_id: str | None,
        max_lifetime_seconds: int | None = None,
        worker_uptime_seconds: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": name,
            "gpu_info": gpu_info,
            "persistent": persistent,
            "revision": revision,
            "package_version": package_version,
            "code_revision": code_revision,
            "session_id": session_id,
            "update_enabled": update_enabled,
            "current_job_id": current_job_id,
            "transport": "cloudflare",
        }
        if max_lifetime_seconds is not None:
            payload["max_lifetime_seconds"] = max_lifetime_seconds
            payload["worker_uptime_seconds"] = worker_uptime_seconds

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.relay_url}/api/workers/register",
                headers={"X-Worker-Token": self.worker_token, "X-Relay-Token": self.relay_token},
                json=payload,
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
        if self.worker_id and self.worker_id != data["worker_id"]:
            raise ValueError("Relay registration does not match the enrolled worker ID")
        self.worker_id = data["worker_id"]
        self._session_id = session_id
        return data

    async def iter_commands(
        self,
        *,
        worker_id: str,
        session_id: str,
        worker_uptime_seconds: float,
        capabilities: dict[str, str],
    ) -> AsyncIterator[dict[str, Any]]:
        self.worker_id = worker_id
        ws_url = http_to_ws_url(
            self.relay_url,
            f"/ws/worker/{quote(worker_id, safe='')}",
            query={"session_id": session_id, "health_probe": "1"},
        )
        headers = self._relay_headers(session_id=session_id)
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(ws_url, headers=headers, heartbeat=30.0) as ws:
                self._ws = ws
                probes = set()
                try:
                    # Announce presence + registration envelope to the orchestrator via WorkerPoolDO.
                    await ws.send_json(
                        {
                            "type": "worker_register",
                            "worker_id": worker_id,
                            "worker_token": self.worker_token,
                            "session_id": session_id,
                            "worker_uptime_seconds": worker_uptime_seconds,
                            "capabilities": capabilities,
                        }
                    )
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            try:
                                envelope = json.loads(msg.data)
                            except json.JSONDecodeError:
                                logger.warning("Invalid JSON on Cloudflare relay WebSocket")
                                continue
                            if not isinstance(envelope, dict):
                                continue
                            if envelope.get("type") == "health.probe":
                                # Keep the command stream available for job controls during a slow read.
                                task = asyncio.create_task(self._answer_probe(session, ws, session_id, envelope))
                                probes.add(task)
                                task.add_done_callback(probes.discard)
                                continue
                            if envelope.get("type") == "reconnect":
                                break
                            if envelope.get("type") in ("pong", "heartbeat.ack"):
                                continue
                            if envelope.get("type") == "command" and isinstance(envelope.get("command"), dict):
                                yield envelope["command"]
                            else:
                                yield envelope
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                finally:
                    self._ws = None
                    for task in probes:
                        task.cancel()
                    await asyncio.gather(*probes, return_exceptions=True)

    async def _answer_probe(self, session, ws, session_id, envelope):
        probe_id = envelope.get("id")
        if not isinstance(probe_id, str) or not re.fullmatch(r"[a-f0-9]{32}", probe_id):
            return
        digest = None
        try:
            url = URL(envelope["url"], encoded=True)
            if (
                url.scheme == "https"
                and url.user is None
                and (url.host or "").endswith(".r2.cloudflarestorage.com")
                and url.raw_path.endswith(f"/health/{probe_id}")
                and "X-Amz-Signature" in url.query
            ):
                async with session.get(url, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=5)) as response:
                    if response.status == 200 and response.content_length == 32:
                        digest = hashlib.sha256(await response.content.readexactly(32)).hexdigest()
        except (aiohttp.ClientError, TimeoutError, asyncio.IncompleteReadError, ValueError, TypeError, KeyError):
            # Do not log or forward exceptions containing the signed URL.
            pass
        if not ws.closed:
            await ws.send_json(
                {
                    "type": "health.result",
                    "id": probe_id,
                    "worker_token": self.worker_token,
                    "session_id": session_id,
                    "digest": digest,
                }
            )

    async def send_heartbeat(self, payload: dict[str, Any]) -> None:
        ws = self._ws
        if ws is not None and not ws.closed:
            await ws.send_json(
                {
                    "type": "heartbeat",
                    "worker_id": self.worker_id,
                    "session_id": self._session_id,
                    "worker_token": self.worker_token,
                    "payload": payload,
                }
            )
            return

    async def directives(self, job_id, acknowledged):
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.relay_url}/api/jobs/{quote(job_id, safe='')}/directives",
                headers=self._relay_headers(session_id=self._session_id),
                json={"acknowledged": acknowledged},
            )
            response.raise_for_status()
            return response.json()["directives"]

    async def report_job_status(self, job_id: str, payload: dict[str, Any], *, session_id: str | None = None) -> None:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                self.telemetry_status_url(job_id),
                headers=self._relay_headers(session_id=session_id),
                json=payload,
                timeout=30,
            )
            response.raise_for_status()

    async def close(self) -> None:
        if self._ws is not None and not self._ws.closed:
            await self._ws.close()
        self._ws = None


def build_worker_transport(config: Any) -> WorkerTransport:
    """Create the configured ``WorkerTransport`` for a ``WorkerConfig``."""
    mode = normalize_worker_transport_mode(getattr(config, "transport", "direct"))
    if mode == "cloudflare":
        relay_url = getattr(config, "relay_url", None)
        if not relay_url:
            raise ValueError("Cloudflare worker transport requires --relay-url or SIMPLETUNER_CF_RELAY_URL")
        return CloudflareTransport(
            relay_url=relay_url,
            worker_token=config.worker_token,
            relay_token=getattr(config, "relay_token", None),
            worker_id=getattr(config, "worker_id", None),
        )
    if not getattr(config, "orchestrator_url", None):
        raise ValueError("Direct worker transport requires --orchestrator-url or SIMPLETUNER_ORCHESTRATOR_URL")
    return DirectTransport(
        orchestrator_url=config.orchestrator_url,
        worker_token=config.worker_token,
    )
