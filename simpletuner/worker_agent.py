"""
Worker agent for connecting to SimpleTuner orchestration panel.

Usage:
    # Via command line
    simpletuner worker \\
        --orchestrator-url https://panel.example.com \\
        --worker-token abc123...

    # Via environment variables
    SIMPLETUNER_ORCHESTRATOR_URL=https://panel.example.com \\
    SIMPLETUNER_WORKER_TOKEN=abc123... \\
    simpletuner worker
"""

import argparse
import asyncio
import copy
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic, sleep, time
from typing import Any, Dict, Optional
from uuid import uuid4

import httpx

from simpletuner import __version__
from simpletuner.code_version import get_code_version
from simpletuner.helpers.training.system_metrics import SystemMetricsSampler
from simpletuner.worker_artifacts import return_worker_outputs, wants_worker_outputs
from simpletuner.worker_checkpoint import checkpoint_receipt_path
from simpletuner.worker_dataset_copy import DatasetCopy, expire_dataset_copies
from simpletuner.worker_enrollment import WorkerEnrollmentError, worker_token_from_file
from simpletuner.worker_protocol import (
    GPU_CIRCUIT_BREAKER_ENABLED_ENV,
    GPU_SLOWDOWN_POLLS_ENV,
    WORKER_HEARTBEAT_SECONDS,
    WORKER_JSON_INPUTS,
    WORKER_LOG_TAIL_SIZE,
    WORKER_UI_FIELDS,
    redact_dataset_config,
)
from simpletuner.worker_throughput import ThroughputEndpoint
from simpletuner.worker_transport import WorkerTransport, build_worker_transport, normalize_worker_transport_mode
from simpletuner.worker_update import clean_revision, restart_worker, update_worker_checkout, worker_checkout

logger = logging.getLogger(__name__)
PROCESS_SESSION_ID = uuid4().hex


@dataclass
class WorkerConfig:
    orchestrator_url: str
    worker_token: str
    name: str
    persistent: bool = False
    worker_token_file: Path | None = None
    max_lifetime: int | None = None
    transport: str = "direct"
    relay_url: str | None = None
    relay_token: str | None = None
    worker_id: str | None = None

    @property
    def control_url(self) -> str:
        return self.relay_url if self.transport == "cloudflare" else self.orchestrator_url

    def relay_headers(self) -> dict[str, str]:
        return {"X-Relay-Token": self.relay_token} if self.transport == "cloudflare" else {}

    def control_headers(self) -> dict[str, str]:
        return {"X-Worker-Token": self.worker_token, **self.relay_headers()}

    @classmethod
    def from_env(cls) -> "WorkerConfig":
        return cls.from_args(argparse.Namespace())

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "WorkerConfig":
        transport = normalize_worker_transport_mode(
            getattr(args, "transport", None) or os.environ.get("SIMPLETUNER_WORKER_TRANSPORT") or "direct"
        )
        relay_url = getattr(args, "relay_url", None) or os.environ.get("SIMPLETUNER_CF_RELAY_URL")
        relay_token = getattr(args, "relay_token", None) or os.environ.get("SIMPLETUNER_CF_RELAY_TOKEN")
        worker_id = getattr(args, "worker_id", None) or os.environ.get("SIMPLETUNER_WORKER_ID")
        url = getattr(args, "orchestrator_url", None) or os.environ.get("SIMPLETUNER_ORCHESTRATOR_URL")
        token = getattr(args, "worker_token", None)
        path = getattr(args, "worker_token_file", None)
        if not token and not path:
            token = os.environ.get("SIMPLETUNER_WORKER_TOKEN")
            path = os.environ.get("SIMPLETUNER_WORKER_TOKEN_FILE")
        if transport == "cloudflare":
            if not relay_url:
                raise ValueError("Cloudflare worker transport requires --relay-url or SIMPLETUNER_CF_RELAY_URL")
            if not relay_token:
                raise ValueError("Cloudflare worker transport requires --relay-token or SIMPLETUNER_CF_RELAY_TOKEN")
            if not (token or path) or (token and path):
                raise ValueError("Set exactly one worker token or worker token file")
        elif not url or not (token or path) or (token and path):
            raise ValueError("Set the orchestrator URL and exactly one worker token or worker token file")
        lifetime = getattr(args, "max_lifetime", None)
        return cls(
            max_lifetime=lifetime,
            orchestrator_url=url.rstrip("/") if url else "",
            worker_token=token or "",
            worker_token_file=Path(path).expanduser() if path else None,
            name=getattr(args, "name", None) or os.environ.get("SIMPLETUNER_WORKER_NAME") or socket.gethostname(),
            persistent=lifetime is not None
            or getattr(args, "persistent", False)
            or os.environ.get("SIMPLETUNER_WORKER_PERSISTENT", "").lower() == "true",
            transport=transport,
            relay_url=relay_url.rstrip("/") if relay_url else None,
            relay_token=relay_token or None,
            worker_id=worker_id or None,
        )


def detect_gpu_info() -> Dict[str, Any]:
    """Detect GPU information"""
    try:
        import torch

        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
            return {
                "name": names[0],
                "devices": [{"index": i, "name": name} for i, name in enumerate(names)],
                "nccl_group_check": torch.distributed.is_available() and torch.distributed.is_nccl_available(),
                "distributed_address": (
                    (os.environ.get("SIMPLETUNER_WORKER_ADDRESS") or socket.gethostname()) if len(set(names)) == 1 else None
                ),
                "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
                "count": len(names),
                "driver": torch.version.cuda,
                "accelerator": "cuda",
            }
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {
                "name": "Apple Silicon",
                "vram_gb": None,
                "count": 1,
                "accelerator": "mps",
            }
    except ImportError:
        # torch is not installed; fall back to nvidia-smi detection
        pass

    # Fallback to nvidia-smi
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split("\n")
            name, vram_mb = lines[0].split(", ")
            return {
                "name": name.strip(),
                "vram_gb": round(int(vram_mb) / 1024, 1),
                "count": len(lines),
                "accelerator": "cuda",
            }
    except (FileNotFoundError, subprocess.TimeoutExpired):
        # nvidia-smi not available or timed out
        pass

    return {"name": "Unknown", "vram_gb": None, "count": 0, "accelerator": None}


class WorkerAgent:
    """Agent that connects to orchestrator and executes training jobs"""

    def __init__(self, config: WorkerConfig):
        self.config = config
        self._started_at = monotonic()
        self.session_id = PROCESS_SESSION_ID
        configured_checkout = os.environ.get("SIMPLETUNER_WORKER_UPDATE_CHECKOUT")
        if configured_checkout is not None and not config.persistent:
            raise ValueError("Source updates require a persistent worker.")
        self._update_checkout, self.revision = worker_checkout(Path(__file__), configured_checkout)
        self.code_revision = self.revision
        self.package_version = __version__
        if not self.revision:
            code = get_code_version()
            if code.source:
                # The display can compare source code even when unrelated local files preclude a managed update.
                self.code_revision = code.revision if code.source_dirty is False else None
                if not self.code_revision:
                    self.package_version = None
        self._throughput = ThroughputEndpoint()
        self.worker_id: Optional[str] = config.worker_id
        self.transport: WorkerTransport = build_worker_transport(config)
        self._directive_acks: dict[str, list[int]] = {}
        self._pending_transport_switch: dict[str, Any] | None = None
        self._reconnect_transport: bool = False
        self.current_job: Optional[Dict[str, Any]] = None
        self._job_directories = ExitStack()
        self._dataset_copy: DatasetCopy | None = None
        self._copy_start: asyncio.Task | None = None
        self._expiry_task: asyncio.Task | None = None
        self._stopping_job: dict | None = None
        self.shutdown_requested = False
        self.training_process: Optional[Any] = None
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._runtime_relay = None
        self._log_tail = ""
        self._job_config_path: Path | None = None
        self._response_tasks: set[asyncio.Task] = set()
        self._dataset_preflight_task: asyncio.Task | None = None
        self._inference_task: asyncio.Task | None = None
        self._finished_inference_id: str | None = None
        self._system_metrics = SystemMetricsSampler(output_dir=Path.cwd())

    @staticmethod
    def _is_async_process(process: Any) -> bool:
        """Return whether a process uses asyncio's subprocess interface.

        Args:
            process: Training process owned by this Worker.

        Returns:
            True when the process must be awaited through asyncio.
        """
        return isinstance(process, asyncio.subprocess.Process)

    def _is_process_running(self, process: Any) -> bool:
        """Return whether either supported subprocess type is still active.

        Args:
            process: Training process owned by this Worker.

        Returns:
            True while the process has not reached a terminal status.
        """
        if self._is_async_process(process):
            return process.returncode is None
        return process.poll() is None

    async def run(self):
        """Main entry point"""
        # Setup signal handlers
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._handle_shutdown_signal)

        logger.info(f"Worker agent starting: {self.config.name}")
        logger.info(f"Orchestrator URL: {self.config.orchestrator_url}")
        logger.info(f"Persistent: {self.config.persistent}")

        while not self.shutdown_requested:
            try:
                await self._register()
                await self._run_event_loop()
            except (httpx.ReadError, httpx.StreamClosed):
                if not self._reconnect_transport:
                    logger.warning("Worker connection closed, reconnecting in 10s")
                    await asyncio.sleep(10)
            except WorkerEnrollmentError:
                raise
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 401:
                    logger.error("Invalid worker token, exiting")
                    break
                if e.response.status_code == 410:
                    logger.info("Peer job ended, exiting")
                    break
                logger.error(f"HTTP error: {e}, reconnecting in 10s...")
                await asyncio.sleep(10)
            except Exception as e:
                logger.error(f"Worker error: {e}, reconnecting in 10s...")
                await asyncio.sleep(10)

        planned_restart = self._lifetime_elapsed() and self.current_job and self.current_job.get("worker_session_id")
        if planned_restart:
            await self._report_durable_checkpoint()
        await self._stop_current_job(report_cancelled=not planned_restart)
        logger.info("Worker agent stopped")

    def _lifetime_elapsed(self) -> bool:
        return self.config.max_lifetime is not None and monotonic() - self._started_at >= self.config.max_lifetime

    def _handle_shutdown_signal(self):
        """Handle SIGTERM/SIGINT for graceful shutdown"""
        logger.info("Shutdown signal received")
        self.shutdown_requested = True

        self._stopping_job = self.current_job
        if self.training_process and self._is_process_running(self.training_process):
            logger.info("Sending SIGTERM to training process")
            self.training_process.terminate()

    async def _register(self):
        """Register with orchestrator"""
        gpu_info = detect_gpu_info()
        gpu_info["hostname"] = socket.gethostname()
        gpu_info["worker_replay_protocol"] = 1
        gpu_info["durable_worker_checkpoints"] = True
        gpu_info["checkpoint_storage"] = True
        gpu_info["dataset_copy"] = True
        gpu_info["independent_checkpoint_source"] = True
        gpu_info["worker_rollover_protocol"] = 1
        logger.info(f"Detected GPU: {gpu_info}")

        if self.config.worker_token_file and not self.config.worker_token:
            async with httpx.AsyncClient(headers=self.config.relay_headers()) as client:
                self.config.worker_token = await worker_token_from_file(
                    self.config.worker_token_file, self.config.control_url, client
                )
            self.transport = build_worker_transport(self.config)

        data = await self.transport.register(
            name=self.config.name,
            gpu_info=gpu_info,
            persistent=self.config.persistent,
            revision=self.revision,
            package_version=self.package_version,
            code_revision=self.code_revision,
            session_id=self.session_id,
            max_lifetime_seconds=self.config.max_lifetime,
            worker_uptime_seconds=monotonic() - self._started_at if self.config.max_lifetime is not None else None,
            update_enabled=self._update_checkout is not None,
            current_job_id=self.current_job["job_id"] if self.current_job else None,
        )

        self.worker_id = data["worker_id"]
        logger.info(f"Registered as worker: {self.worker_id} (transport={self.transport.mode})")

        # Handle reconciliation instructions
        if data.get("resume_job"):
            # The training monitor still owns the active job.
            logger.info(f"Resuming job: {data['resume_job']['job_id']}")
        elif data.get("abandon_job"):
            logger.info(f"Abandoning job: {data['abandon_job']}")
            await self._stop_current_job()

    def _apply_pending_transport_switch(self) -> bool:
        """Apply a deferred transport switch once the worker is idle."""
        switch = self._pending_transport_switch
        if not switch or self.current_job is not None:
            return False
        target = normalize_worker_transport_mode(switch.get("transport"))
        relay_url = switch.get("relay_url") or self.config.relay_url
        relay_token = switch.get("relay_token") or self.config.relay_token
        if target == "cloudflare" and not (relay_url and relay_token):
            logger.warning("Ignoring switch_transport without Cloudflare relay credentials")
            self._pending_transport_switch = None
            return False
        if target == "direct" and switch.get("orchestrator_url"):
            self.config.orchestrator_url = switch["orchestrator_url"].rstrip("/")
        if target == "direct" and not self.config.orchestrator_url:
            logger.warning("Ignoring switch_transport to direct without orchestrator_url")
            self._pending_transport_switch = None
            return False
        self.config.transport = target
        self.config.relay_url = relay_url.rstrip("/") if relay_url else None
        self.config.relay_token = relay_token
        self.config.worker_id = self.worker_id
        self.transport = build_worker_transport(self.config)
        self._pending_transport_switch = None
        self._reconnect_transport = True
        logger.info("Switched worker transport to %s; reconnecting", target)
        return True

    async def _run_event_loop(self):
        """Connect to control stream (direct SSE or Cloudflare relay WebSocket) and process events."""
        self._reconnect_transport = False
        active = self.transport
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        capabilities = {
            "manual_controls": "true",
            "runtime_config": "true",
            "latency_test": "true",
            "throughput_test": "true",
            "dataset_config": "true",
            "checkpoint_browsing": "true",
            "model_inventory": "true",
            "checkpoint_gallery": "true" if self.transport.mode == "direct" else "false",
            "model_cache": "true",
            "checkpoint_inference": "true" if self.transport.mode == "direct" else "false",
            "dataset_preflight": "true",
        }

        try:
            logger.info("Connecting to worker control stream (transport=%s)", self.transport.mode)
            if self._runtime_relay:
                self._runtime_relay.wake.set()
            async for event in active.iter_commands(
                worker_id=self.worker_id or "",
                session_id=self.session_id,
                worker_uptime_seconds=monotonic() - self._started_at,
                capabilities=capabilities,
            ):
                if self.shutdown_requested or self._reconnect_transport:
                    break
                await self._handle_event(event)
                if self._pending_transport_switch and self.current_job is None:
                    self._apply_pending_transport_switch()
                if self.shutdown_requested or self._reconnect_transport:
                    break
        finally:
            await active.close()
            self._throughput.close()
            if self._inference_task:
                await self._stop_current_job()
            if self._dataset_preflight_task and not self._dataset_preflight_task.done():
                self._dataset_preflight_task.cancel()
                await asyncio.gather(self._dataset_preflight_task, return_exceptions=True)
            if self._heartbeat_task:
                self._heartbeat_task.cancel()
                try:
                    await self._heartbeat_task
                except asyncio.CancelledError:
                    # Heartbeat task cancellation is expected during shutdown
                    pass

    async def _handle_sse_line(self, line: str):
        """Process a line from SSE stream"""
        if not line or not line.startswith("data: "):
            return

        try:
            event = json.loads(line[6:])
        except json.JSONDecodeError:
            logger.warning("Invalid SSE data from orchestrator")
            return

        await WorkerAgent._handle_event(self, event)

    async def _handle_event(self, event: dict[str, Any]):
        """Process a decoded control event from either direct SSE or Cloudflare relay."""
        event_type = event.get("type")
        logger.debug(f"Received event: {event_type}")

        if event_type == "job_submit":
            if event.get("dataset_copy") and not self.current_job:
                # Keep receiving cancellation requests during a large download.
                self._copy_start = self._start_response(self._receive_job(event))
                await asyncio.sleep(0)
            else:
                await self._receive_job(event)
        elif event_type == "worker_update":
            await self._update_source(event)
        elif event_type == "runtime_config":
            if self._runtime_relay and self._runtime_relay.execution == event["execution_id"]:
                self._runtime_relay.wake.set()
        elif event_type == "job_manual_action":
            self._signal_manual_action(event)
        elif event_type == "job_dataset_config":
            self._start_dataset_config_response(event)
        elif event_type == "throughput_test":
            session = event["session"]
            if event["action"] == "listen":
                try:
                    port = await self._throughput.listen(session, event["tickets"], event["full"], event["lifetime"])
                except OSError:
                    port = "Listener unavailable"
                self._start_response(self._send_probe_result("throughput", event["request_id"], result=port))
            elif event["action"] == "measure":
                self._start_response(self._measure_throughput(event))
            elif event["action"] == "close" and session == self._throughput.session:
                self._throughput.close()
        elif event_type == "latency_test":
            self._start_response(self._send_latency_result(event))
        elif event_type == "dataset_preflight":
            if self._dataset_preflight_task is None or self._dataset_preflight_task.done():
                self._dataset_preflight_task = self._start_response(self._run_dataset_preflight(event))
        elif event_type == "inference_check":
            from simpletuner.worker_inference import check

            self._start_response(asyncio.to_thread(check, self.config, event))
        elif event_type == "checkpoint_inference":
            if not self.current_job:
                self.current_job = {"job_id": event["job_id"], "type": event_type}
                self._log_tail = ""
                self._inference_task = self._start_response(self._run_inference(event))
                await asyncio.sleep(0)
        elif event_type == "model_cache":
            await self._handle_model_cache(event)
        elif event_type == "job_checkpoints":
            self._start_response(self._send_job_checkpoints(event))
        elif event_type == "job_checkpoint_gallery":
            self._start_response(self._send_checkpoint_gallery(event))
        elif (
            event_type == "job_pause_for_restart"
            and self.current_job
            and self.current_job["job_id"] == event.get("job_id")
            and self.current_job.get("attempt") == event.get("attempt")
            and self.session_id == event.get("worker_session_id")
        ):
            await self._stop_current_job(report_cancelled=False)
        elif event_type == "job_cancel" and self.current_job and self.current_job["job_id"] == event.get("job_id"):
            await self._stop_current_job()
        elif event_type == "switch_transport":
            self._pending_transport_switch = event
            if self.current_job is None:
                self._apply_pending_transport_switch()
            else:
                logger.info(
                    "Deferring transport switch to %s until active job %s finishes",
                    event.get("transport"),
                    self.current_job.get("job_id"),
                )
        elif event_type == "shutdown":
            logger.info(f"Shutdown requested: {event.get('reason', 'unknown')}")
            self.shutdown_requested = True
        elif event_type == "ping":
            pass  # Keepalive, no action needed

    async def _run_inference(self, event):
        from simpletuner.worker_inference import run

        try:
            await run(self.config, event)
        except httpx.HTTPError as exc:
            logger.warning("Could not report inference status: %s", type(exc).__name__)
        finally:
            self.current_job = None
            self._inference_task = None
            self._finished_inference_id = event["job_id"]
            await self._send_heartbeat()

    async def _update_source(self, event: dict) -> None:
        if event.get("session_id") != self.session_id:
            return
        try:
            if time() >= event["deadline"]:
                raise ValueError("The source update request expired before reaching the worker.")
            if self._update_checkout is None or self.revision is None:
                raise ValueError("Source updates are not enabled for this worker.")
            if (
                self.shutdown_requested
                or self.current_job is not None
                or (self.training_process is not None and self._is_process_running(self.training_process))
                or (self._dataset_preflight_task is not None and not self._dataset_preflight_task.done())
            ):
                raise ValueError("The worker is not idle.")
            await asyncio.to_thread(
                update_worker_checkout,
                self._update_checkout,
                event["branch"],
                event["expected_revision"],
                self.revision,
            )
            if self.shutdown_requested:
                raise ValueError("The worker shut down before it could restart.")
            restart_worker()
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            if isinstance(exc, OSError):
                message = "The worker could not update or restart its process."
            elif isinstance(exc, subprocess.TimeoutExpired):
                message = "A Git command timed out."
            else:
                message = str(exc)
            logger.error("Worker source update failed: %s", message)
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.post(
                        f"{self.config.control_url}/api/workers/update-failed",
                        headers=self.config.control_headers(),
                        json={"request_id": event["request_id"], "session_id": self.session_id, "error": message},
                        timeout=10,
                    )
                    response.raise_for_status()
            except httpx.HTTPError:
                logger.warning("Could not report the worker source update failure.")

    async def _send_latency_result(self, event: dict) -> None:
        from simpletuner.worker_latency import ping_peers

        results = await ping_peers(event["targets"])
        await self._send_probe_result("latency", event["request_id"], results=results)

    async def _measure_throughput(self, event):
        result = await self._throughput.measure_targets(event["session"], event["targets"], event["full"])
        await self._send_probe_result("throughput", event["request_id"], result=result)

    async def _run_dataset_preflight(self, event: dict) -> None:
        from simpletuner.worker_dataset_preflight import PREFLIGHT_WORKER_TIMEOUT, DatasetProbeResult, ProbeError

        dataloader = event.get("dataloader")
        source = "managed" if dataloader is not None else "worker"
        env = {**os.environ, "SIMPLETUNER_SKIP_TORCH": "1", **event.get("dataset_token_env", {})}
        payload = json.dumps(
            {"config": event["config"], "dataloader": dataloader, "topology": event.get("topology")}
        ).encode()
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "simpletuner.worker_dataset_preflight",
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            output, _ = await asyncio.wait_for(process.communicate(payload), PREFLIGHT_WORKER_TIMEOUT)
            if process.returncode:
                result = DatasetProbeResult(source=source, error=ProbeError.PROBE_FAILED)
            else:
                result = DatasetProbeResult.model_validate_json(output)
        except TimeoutError:
            result = DatasetProbeResult(source=source, error=ProbeError.TIMED_OUT)
        except (OSError, ValueError):
            result = DatasetProbeResult(source=source, error=ProbeError.PROBE_FAILED)
        finally:
            if process is not None and process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.communicate()
        await self._send_probe_result("dataset-preflight", event["request_id"], result=result.model_dump(mode="json"))

    async def _handle_model_cache(self, event):
        from simpletuner.model_cache import CacheAction, model_cache

        result = None
        try:
            action = CacheAction.model_validate(event["command"])
            if action.action == "list" or (
                not self.current_job and not (self._dataset_preflight_task and not self._dataset_preflight_task.done())
            ):
                result = await asyncio.to_thread(model_cache, action)
        except (OSError, ValueError) as exc:
            logger.warning("Model cache request failed: %s", type(exc).__name__)
        await self._send_probe_result("model-cache", event["request_id"], result=result)

    async def _send_probe_result(self, kind, request_id, **payload):
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.config.control_url}/api/workers/{kind}-result",
                    headers=self.config.control_headers(),
                    json={"request_id": request_id, **payload},
                    timeout=5,
                )
                response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Could not deliver %s measurements: %s", kind, exc)

    def _start_dataset_config_response(self, event: dict) -> None:
        job, config_path = self.current_job, self._job_config_path
        if (
            not job
            or job["job_id"] != event.get("job_id")
            or job.get("group_check")
            or (job.get("distributed") or {}).get("node_rank", 0) != 0
            or config_path is None
        ):
            return
        self._start_response(self._send_dataset_config(job, config_path, event["request_id"]))

    def _start_response(self, response) -> asyncio.Task:
        task = asyncio.create_task(response)
        self._response_tasks.add(task)
        task.add_done_callback(self._response_tasks.discard)
        return task

    @staticmethod
    def _read_dataset_config(config_path: Path) -> list[dict]:
        from simpletuner.helpers.configuration.json_file import worker_dataloader_path

        config = json.loads(config_path.read_text(encoding="utf-8"))
        dataloader_path = worker_dataloader_path(config)
        if not dataloader_path.is_file():
            raise FileNotFoundError
        datasets = json.loads(dataloader_path.read_text(encoding="utf-8"))
        if not isinstance(datasets, list) or not all(isinstance(dataset, dict) for dataset in datasets):
            raise ValueError("Expected a list of datasets")
        from simpletuner.helpers.data_backend.s3_settings import resolve_s3_options

        for dataset in datasets:
            if dataset.get("type") != "webshart":
                continue
            webshart = dataset.get("webshart") or {}
            source = dataset.get("source") or webshart.get("source") or ""
            if not source.startswith("s3://"):
                continue
            keys = {"region_name": "aws_region_name", "endpoint_url": "aws_endpoint_url"}
            explicit = {key: dataset[field] for key, field in keys.items() if dataset.get(field)}
            resolved = resolve_s3_options(explicit, use_profile_credentials=False)
            for key, field in keys.items():
                if key in resolved:
                    dataset[field] = resolved[key]

        return redact_dataset_config(datasets)

    def _reported_datasets(self, job, config_path):
        if job.get("dataset_copy"):
            # Saved history must reference the source folders after the worker cache expires.
            return redact_dataset_config(job["dataloader"])
        return self._read_dataset_config(config_path)

    async def _send_dataset_config(self, job: dict, config_path: Path, request_id: str) -> None:
        try:
            dataloader = await asyncio.to_thread(self._reported_datasets, job, config_path)
        except (OSError, ValueError):
            dataloader = None
        if self.current_job is not job:
            return

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.config.control_url}/api/workers/job/{job['job_id']}/datasets",
                    headers=self.config.control_headers(),
                    json={"request_id": request_id, "dataloader": dataloader},
                    timeout=5,
                )
                if response.status_code not in (404, 409):
                    response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Could not return the worker dataset configuration: %s", type(exc).__name__)

    @staticmethod
    def _job_directory(job_id: str, node_rank: int | None = None) -> Path:
        directory = Path(f"/tmp/simpletuner_job_{job_id}")
        return directory if node_rank is None else directory / f"node-{node_rank}"

    @staticmethod
    def _checkpoint_output_dir(config_path: Path) -> Path:
        from simpletuner.helpers.configuration.json_file import normalize_args
        from simpletuner.simpletuner_sdk.server.services.field_registry import field_registry

        config = json.loads(config_path.read_text(encoding="utf-8"))
        output_args = {key: value for key, value in config.items() if key.lstrip("-") == "output_dir"}
        prefix = "--output_dir="
        output_dir = next(
            (arg.removeprefix(prefix) for arg in reversed(normalize_args(output_args)) if arg.startswith(prefix)),
            field_registry.get_field("output_dir").default_value,
        )
        if not output_dir:
            raise ValueError("The training output directory is empty")
        return Path(output_dir)

    @staticmethod
    def _read_job_checkpoints(config_path: Path, *, names_only: bool = False) -> list[dict]:
        from simpletuner.simpletuner_sdk.server.services.checkpoints_service import (
            CHECKPOINT_PREVIEW_BUDGET,
            CheckpointsService,
        )

        output_dir = WorkerAgent._checkpoint_output_dir(config_path)
        if names_only:
            return CheckpointsService.list_output_checkpoint_names(output_dir)
        previews = CheckpointsService(preview_byte_budget=CHECKPOINT_PREVIEW_BUDGET)
        return previews.list_output_checkpoints(output_dir, include_previews=True)

    async def _send_job_checkpoints(self, event: dict) -> None:
        job_id = event["job_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
            return
        directory = self._job_directory(job_id, 0 if event["distributed"] else None)
        config = directory / "config.json"
        field = "model_inventory" if event.get("model_inventory") else "checkpoints"
        try:
            if field == "model_inventory":
                from simpletuner.helpers.models.hdit_plus.disk_use_estimator import job_model_inventory

                result = await asyncio.to_thread(job_model_inventory, config)
            else:
                result = await asyncio.to_thread(
                    self._read_job_checkpoints, config, names_only=event.get("names_only", False)
                )
        except (OSError, ValueError) as exc:
            logger.warning("Could not read %s for job %s: %s", field, job_id, type(exc).__name__)
            result = None

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.config.control_url}/api/workers/job/{job_id}/checkpoints",
                    headers=self.config.control_headers(),
                    json={"request_id": event["request_id"], field: result},
                    timeout=5,
                )
                if response.status_code != 404:
                    response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Could not return checkpoints for job %s: %s", job_id, type(exc).__name__)

    async def _send_checkpoint_gallery(self, event: dict) -> None:
        from simpletuner.simpletuner_sdk.server.services.checkpoints_service import (
            CHECKPOINTS_SERVICE,
            CheckpointsServiceError,
        )

        job_id = event["job_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
            return
        operation = "chunk" if "name" in event else "page"

        def read():
            directory = self._job_directory(job_id, 0 if event["distributed"] else None)
            output_dir = self._checkpoint_output_dir(directory / "config.json")
            checkpoint = event["checkpoint_name"]
            if operation == "chunk":
                return CHECKPOINTS_SERVICE.gallery_chunk(output_dir, checkpoint, event["name"], event["offset"])
            return CHECKPOINTS_SERVICE.gallery_page(
                output_dir, checkpoint, offset=event["offset"], limit=event["limit"], images_only=event["images_only"]
            )

        try:
            result = await asyncio.to_thread(read)
        except (CheckpointsServiceError, OSError, ValueError) as exc:
            logger.warning("Could not read checkpoint media for job %s: %s", job_id, type(exc).__name__)
            result = None
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.config.control_url}/api/workers/job/{job_id}/checkpoint-gallery",
                    headers=self.config.control_headers(),
                    json={"request_id": event["request_id"], operation: result},
                    timeout=5,
                )
                if response.status_code != 404:
                    response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Could not return checkpoint media for job %s: %s", job_id, type(exc).__name__)

    def _signal_manual_action(self, event: Dict[str, Any]) -> None:
        action = event.get("action")
        if action not in ("validation", "checkpoint") or not self.current_job:
            return
        if (
            event.get("job_id") != self.current_job["job_id"]
            or not self.training_process
            or not self._is_process_running(self.training_process)
        ):
            return

        path = self._signal_file
        counts = json.loads(path.read_text())
        request_id = event.get("checkpoint_request_id") if action == "checkpoint" else None
        if request_id is not None:
            if event.get("worker_session_id") not in (None, self.session_id):
                return
            if (
                self.current_job.get("checkpoint_request_id") == request_id
                or checkpoint_receipt_path(path, request_id).is_file()
            ):
                return
            self.current_job["checkpoint_request_id"] = request_id
            counts["durable_checkpoint"] = request_id
            if root := event.get("checkpoint_base_uri"):
                counts["checkpoint_base_uri"] = root
            else:
                counts.pop("checkpoint_base_uri", None)
        else:
            key = f"manual_{action}"
            counts[key] = counts.get(key, 0) + 1
        self._write_triggers(counts)

    def _write_triggers(self, counts: dict) -> None:
        pending = self._signal_file.with_suffix(".tmp")
        pending.write_text(json.dumps(counts))
        pending.replace(self._signal_file)

    async def _report_durable_checkpoint(self) -> None:
        job = self.current_job
        if not job or not (request_id := job.get("checkpoint_request_id")):
            return
        receipt = checkpoint_receipt_path(self._signal_file, request_id)
        if not receipt.is_file():
            return
        payload = {"request_id": request_id, **json.loads(receipt.read_text(encoding="utf-8"))}
        job_id = job["job_id"]
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.config.control_url}/api/workers/job/{job_id}/durable-checkpoint",
                    headers=self.config.control_headers(),
                    json=payload,
                    timeout=10,
                )
                if response.status_code != 409:
                    response.raise_for_status()
        except httpx.HTTPError:
            return
        if self.current_job is job and job.get("checkpoint_request_id") == request_id:
            if response.is_success and payload.get("uri"):
                counts = json.loads(self._signal_file.read_text())
                counts["accepted_checkpoint"] = request_id
                self._write_triggers(counts)
            job.pop("checkpoint_request_id")

    @staticmethod
    def _claim_replay_output(path: Path, nonce: str, rank: int) -> None:
        """Let each assigned rank enter a new, server-identified output directory once."""
        if not re.fullmatch(r"[0-9a-f]{32}", nonce):
            raise ValueError("Invalid worker replay output identity.")
        marker = path / f".simpletuner-replay-{nonce}"
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            if path.is_symlink() or not path.is_dir():
                raise ValueError("The retry output path already exists and is not a regular directory.") from None
            # The rank that won mkdir publishes the marker immediately. A process
            # interrupted before doing so leaves an unclaimed directory, which must not be reused.
            deadline = monotonic() + 1
            while not marker.is_file() and monotonic() < deadline:
                sleep(0.025)
            if marker.is_symlink() or not marker.is_file():
                raise ValueError("The retry output directory is not owned by this replay.") from None
        else:
            marker.touch(exist_ok=False)

        try:
            marker.with_name(f"{marker.name}-rank-{rank}").touch(exist_ok=False)
        except FileExistsError:
            raise ValueError("This rank has already claimed the retry output directory.") from None

    @staticmethod
    def _prepare_replay_inputs(event, config, job_dir):
        """Record the effective launch input, then verify it before applying replay-only output changes."""
        from hashlib import sha256

        from simpletuner.helpers.configuration.json_file import normalize_args, worker_dataloader_path
        from simpletuner.simpletuner_sdk.server.services.field_registry import field_registry

        args = dict(arg.removeprefix("--").partition("=")[::2] for arg in normalize_args(config))
        configured_output = Path(args.get("output_dir") or field_registry.get_field("output_dir").default_value)
        output_dir = configured_output.resolve()
        resume = args.get("resume_from_checkpoint")
        checkpoint = None
        details = {"checkpoint_kind": "none"}
        if resume not in (None, "", "None"):
            # The normal trainer resolves a bare checkpoint name inside output_dir.
            details["checkpoint_kind"] = "unverifiable"
            if resume not in {"latest", ".", ".."} and Path(resume).name == resume:
                candidate = (output_dir / resume).resolve()
                if candidate.is_dir() and candidate.parent == output_dir:
                    details.update(
                        checkpoint_kind="local", checkpoint_path_sha256=sha256(os.fsencode(candidate)).hexdigest()
                    )
                    checkpoint = candidate

        data = event.get("dataloader")
        local_data = None
        if data is not None:
            dataset_bytes = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        else:
            path = worker_dataloader_path(config)
            try:
                local_data = path.read_bytes() if path.is_file() else None
            except FileNotFoundError:
                local_data = None
            dataset_bytes = local_data
        if dataset_bytes is not None:
            if plan := event.get("dataset_copy"):
                dataset_bytes += plan["fingerprint"].encode()
            details["dataset_sha256"] = sha256(dataset_bytes).hexdigest()
        # Each Cog prediction gets a fresh scratch directory. Only its prefix changes on rollover.
        output_identity = output_dir
        if event.get("worker_session_id") and os.environ.get("SIMPLETUNER_COG_WORKER") == "1":
            if not configured_output.is_absolute() and output_dir.is_relative_to(Path.cwd()):
                output_identity = output_dir.relative_to(Path.cwd())
        launch_settings = [sorted(args.items()), str(output_identity), os.environ.get("CUDA_VISIBLE_DEVICES")]
        inputs = {key: config[key] for key in WORKER_JSON_INPUTS if isinstance(config.get(key), dict)}
        if inputs:
            launch_settings.append(json.dumps(inputs, sort_keys=True))
        details["config_sha256"] = sha256(json.dumps(launch_settings).encode()).hexdigest()

        replay = event.get("replay_input")
        if replay is not None:
            if replay != details:
                raise ValueError("Original worker launch config, dataset config, or checkpoint input changed.")
            if details["checkpoint_kind"] == "unverifiable" or dataset_bytes is None:
                raise ValueError("The original worker launch input cannot be verified.")
            replay_output = output_dir.with_name(f"{output_dir.name}-retry-{event['job_id']}")
            rank = (event.get("distributed") or {}).get("node_rank", 0)
            if not event.get("worker_resume"):
                WorkerAgent._claim_replay_output(replay_output, event["replay_output_nonce"], rank)
            config.pop("--output_dir", None)
            config["output_dir"] = str(replay_output)
            config.pop("--delete_invalid_checkpoints", None)
            config["delete_invalid_checkpoints"] = False

        if local_data is not None:
            with NamedTemporaryFile(dir=job_dir, prefix="worker-dataloader-", suffix=".json", delete=False) as handle:
                handle.write(local_data)
            config.pop("--data_backend_config", None)
            config["data_backend_config"] = handle.name
        event["launch_input"] = details
        return checkpoint if replay is not None else None

    async def _receive_job(self, event):
        try:
            await self._start_job(event)
        except Exception as exc:
            if self._stopping_job is self.current_job and self.current_job:
                return
            logger.exception("Could not start training")
            await self._report_job_status("failed", error=str(exc))
            self._release_inputs()
            self.current_job = None
            self.training_process = None

    def _release_inputs(self):
        if self._dataset_copy:
            self._dataset_copy.release()
            self._dataset_copy = None
        self._job_directories.close()

    async def _start_job(self, event: Dict[str, Any]):
        """Start a training job received from the orchestrator.

        Args:
            event: Job payload containing the training configuration and job ID.
        """
        if self.current_job:
            logger.warning("Already running a job, ignoring new job request")
            return

        if event.get("worker_session_id") not in (None, self.session_id):
            return

        credentials = event.pop("dataset_token_env", {})
        delivery = event.pop("output_credentials", {})
        self.current_job = {key: value for key, value in event.items() if key not in {"hf_token", "checkpoint_input"}}
        expected_revision = event.get("expected_worker_revision")
        if expected_revision is not None or self._update_checkout is not None:
            if expected_revision is not None and self.revision != expected_revision:
                raise ValueError("The worker is not running the required source revision.")
            if self._update_checkout is not None:
                revision = await asyncio.to_thread(clean_revision, self._update_checkout)
            else:
                _, revision = await asyncio.to_thread(worker_checkout, Path(__file__), None)
            if revision != self.revision:
                raise ValueError("The worker checkout no longer matches the running process revision.")

        self._log_tail = ""
        job_id = event["job_id"]
        logger.info(f"Starting job: {job_id}")

        # Write config files to temp directory
        distributed = event.get("distributed")
        job_dir = self._job_directory(job_id, distributed["node_rank"] if distributed else None)
        job_dir.mkdir(parents=True, exist_ok=True)

        config_path = job_dir / "config.json"
        is_kubeflow_job = event.get("provider") == "kubeflow"
        job_config = copy.deepcopy(event["config"])
        checkpoint = None
        if event.get("provider") == "worker" and not event.get("group_check"):
            checkpoint = await asyncio.to_thread(self._prepare_replay_inputs, event, job_config, job_dir)
            self.current_job["launch_input"] = event["launch_input"]
        # Older snapshots include worker controls in the verified launch input.
        for field in WORKER_UI_FIELDS:
            job_config.pop(field, None)
            job_config.pop(f"--{field}", None)
        if event.get("checkpoint_source") and not event.get("worker_resume"):
            from simpletuner.checkpoint_storage import restore_worker_checkpoint

            resume_dir = self._job_directories.enter_context(TemporaryDirectory(dir=job_dir, prefix="resume-"))
            checkpoint = await asyncio.to_thread(restore_worker_checkpoint, event, delivery, self.config, Path(resume_dir))
            job_config.pop("--resume_from_checkpoint", None)
            job_config["resume_from_checkpoint"] = checkpoint.name
        if resume := event.get("worker_resume"):
            for kind in ("config", "dataset"):
                digest = f"{kind}_sha256"
                if not resume[digest] or event["launch_input"].get(digest) != resume[digest]:
                    raise ValueError(f"The worker launch {kind} could not be verified against the previous attempt.")
            for key in ("resume_from_checkpoint", "init_lora", "init_lora_step"):
                job_config.pop(key, None)
                job_config.pop(f"--{key}", None)
            job_config["resume_from_checkpoint"] = resume["uri"]
        for key in WORKER_JSON_INPUTS:
            if isinstance(job_config.get(key), dict):
                path = job_dir / f"{key}.json"
                path.write_text(json.dumps(job_config[key]), encoding="utf-8")
                job_config[key] = str(path)
        dataloader = event.get("dataloader")
        if plan := event.get("dataset_copy"):
            job = self.current_job
            lease = DatasetCopy(self.config.control_url, self.worker_id, plan)
            logger.info("Preparing %d local dataset files (%d bytes)", plan["count"], plan["bytes"])
            dataloader = await asyncio.to_thread(
                lease.prepare, self.config, job_id, dataloader, lambda: self._stopping_job is job or self.shutdown_requested
            )
            self._dataset_copy = lease
            if self._stopping_job is job or self.shutdown_requested:
                return
        if event.get("provider") in ("kubeflow", "worker") and dataloader is not None:
            dataloader_path = job_dir / "dataloader.json"
            with dataloader_path.open("w", encoding="utf-8") as handle:
                json.dump(dataloader, handle)
            job_config.pop("--data_backend_config", None)
            job_config["data_backend_config"] = str(dataloader_path)
        elif dataloader is not None:
            dataloader_path = job_dir / "dataloader.yaml"
            import yaml

            with dataloader_path.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(dataloader, handle)

        gpu_ids = event.get("gpu_ids")
        if gpu_ids:
            for key in ("num_processes", "num_machines"):
                job_config.pop("--" + key, None)
            job_config.update(num_processes=len(gpu_ids), num_machines=1)
        if distributed:
            job_config["num_machines"] = distributed["nnodes"]
            job_config["num_processes"] = distributed["nproc_per_node"] * distributed["nnodes"]
            for launcher_option in ("machine_rank", "main_process_ip", "main_process_port", "same_network"):
                job_config.pop(launcher_option, None)
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(job_config, handle)
        self._job_config_path = config_path

        self._signal_file = job_dir / "triggers.json"
        self._signal_file.write_text("{}")

        # Set up environment
        env = os.environ.copy()
        cache_setting = "SIMPLETUNER_RANK_LOCAL_INDUCTOR_CACHE_ROOT"
        if not event.get("group_check") and (cache_root := env.get(cache_setting)):
            # Interrupted compiles can leave partial libraries that Inductor reuses by filename.
            Path(cache_root).mkdir(parents=True, exist_ok=True)
            env[cache_setting] = self._job_directories.enter_context(TemporaryDirectory(dir=cache_root, prefix="launch-"))
        self._runtime_relay = None
        if execution := event.get("runtime_execution"):
            from simpletuner.helpers.training.runtime_config.relay import RuntimeRelay

            path = job_dir / "runtime.sqlite"
            env.update(
                SIMPLETUNER_RUNTIME_CONFIG_DB=str(path),
                SIMPLETUNER_RUNTIME_EXECUTION=execution,
                SIMPLETUNER_RUNTIME_RECOVERY=json.dumps(event["runtime_recovery"]),
            )
            if (not distributed or distributed["node_rank"] == 0) and self.config.control_url:
                self._runtime_relay = RuntimeRelay(path, execution, job_id, self.config)
        env.pop("SIMPLETUNER_REPLAY_LOCAL_CHECKPOINT", None)
        env.pop("SIMPLETUNER_WORKER_RESUME_CHECKPOINT", None)
        env.pop("SIMPLETUNER_CHECKPOINT_HUB", None)
        if event.get("checkpoint_hub"):
            env["SIMPLETUNER_CHECKPOINT_HUB"] = event["checkpoint_hub"]
        if event.get("worker_resume"):
            env["SIMPLETUNER_WORKER_RESUME_CHECKPOINT"] = "1"
        if checkpoint is not None:
            env["SIMPLETUNER_REPLAY_LOCAL_CHECKPOINT"] = str(checkpoint)
        upload_endpoint = event.get("upload_endpoint") or ""
        env.update(
            {
                "CONFIG_PATH": str(config_path),
                "SIMPLETUNER_JOB_ID": job_id,
                "SIMPLETUNER_ACCELERATE_SIGNAL_FILE": str(self._signal_file),
                "SIMPLETUNER_WORKER_STATUS_URL": self.transport.telemetry_status_url(job_id),
                "SIMPLETUNER_WORKER_TOKEN": self.transport.telemetry_token(),
                "SIMPLETUNER_CONFIG_BACKEND": "json",
            }
        )
        if self.config.orchestrator_url and upload_endpoint:
            env["SIMPLETUNER_UPLOAD_ENDPOINT"] = f"{self.config.orchestrator_url}{upload_endpoint}"
            env["SIMPLETUNER_UPLOAD_TOKEN"] = event.get("upload_token", "")
        if self.transport.mode == "direct":
            for key in ("SIMPLETUNER_CF_RELAY_URL", "SIMPLETUNER_CF_RELAY_TOKEN", "SIMPLETUNER_CF_WORKER_TOKEN"):
                env.pop(key, None)
            env["SIMPLETUNER_WORKER_TRANSPORT"] = "direct"
        env.update(self.transport.telemetry_extra_env())
        if self.transport.mode == "cloudflare" and event.get("attempt") is not None:
            env["SIMPLETUNER_WORKER_ATTEMPT"] = str(event["attempt"])
        else:
            env.pop("SIMPLETUNER_WORKER_ATTEMPT", None)
        if self.transport.mode == "cloudflare" or event.get("worker_session_id"):
            env["SIMPLETUNER_WORKER_SESSION_ID"] = self.session_id
        else:
            env.pop("SIMPLETUNER_WORKER_SESSION_ID", None)
        if "gpu_circuit_breaker_enabled" in event:
            env[GPU_CIRCUIT_BREAKER_ENABLED_ENV] = str(int(event["gpu_circuit_breaker_enabled"]))
        if "gpu_slowdown_polls" in event:
            env[GPU_SLOWDOWN_POLLS_ENV] = str(event["gpu_slowdown_polls"])
        if gpu_ids:
            mask = env.get("CUDA_VISIBLE_DEVICES")
            visible = mask.split(",") if mask is not None else None
            env["CUDA_VISIBLE_DEVICES"] = ",".join(visible[i].strip() if visible is not None else str(i) for i in gpu_ids)
        if credentials:
            from simpletuner.helpers.data_backend.hub_credentials import config_names, token_env

            for name in config_names(job_config):
                key = token_env(name)
                if key in credentials:
                    env[key] = credentials[key]
        for key in ("SIMPLETUNER_OUTPUT_ACCESS_KEY", "SIMPLETUNER_OUTPUT_SECRET_KEY"):
            if key in delivery:
                env[key] = delivery[key]
        if event.get("hf_token"):
            env["HF_TOKEN"] = event["hf_token"]
        if is_kubeflow_job:
            env["SIMPLETUNER_PUBLISH_FINAL_ARTIFACTS"] = "true"

        # Report starting status
        await self._report_job_status("starting")
        if self._stopping_job or self.shutdown_requested:
            return

        # Launch training subprocess
        # Use the same Python interpreter
        cmd = [sys.executable, "-m", "simpletuner.train"]
        if distributed or (gpu_ids and len(gpu_ids) > 1):
            env["SIMPLETUNER_DISTRIBUTED_WORKER"] = "1"
            if distributed:
                launch_args = [
                    f"--nnodes={distributed['nnodes']}",
                    f"--nproc-per-node={distributed['nproc_per_node']}",
                    f"--node-rank={distributed['node_rank']}",
                    f"--master-addr={distributed['master_addr']}",
                    f"--master-port={distributed['master_port']}",
                ]
            else:
                launch_args = ["--standalone", "--local-addr=127.0.0.1", f"--nproc-per-node={len(gpu_ids)}"]
            module = "simpletuner.worker_group_check" if event.get("group_check") else "simpletuner.train"
            cmd = [sys.executable, "-m", "torch.distributed.run", *launch_args, "--module", module]

        logger.info(f"Launching training: {' '.join(cmd)}")
        if is_kubeflow_job or event.get("group_check"):
            self.training_process = await asyncio.create_subprocess_exec(
                *cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        else:
            self.training_process = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

        # Monitor in background
        asyncio.create_task(self._monitor_training(job_dir))

    async def _monitor_training(self, job_dir: Path):
        """Monitor the training subprocess and report its terminal status.

        Args:
            job_dir: Per-job directory containing materialized configuration.
        """
        job = self.current_job
        process = self.training_process
        if process is None:
            raise RuntimeError("Training process is not initialized")

        relay = self._runtime_relay
        relay_task = asyncio.create_task(relay.run()) if relay else None
        check_error = None
        if job.get("group_check"):
            try:
                output, _ = await asyncio.wait_for(process.communicate(), timeout=90)
                self._log_tail = output.decode("utf-8", errors="replace")[-WORKER_LOG_TAIL_SIZE:]
            except asyncio.TimeoutError:
                check_error = "Timed out after 90 seconds during the NCCL group check"
                if process.returncode is None:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.communicate(), timeout=10)
                    except asyncio.TimeoutError:
                        process.kill()
                        await process.communicate()
            exit_code = process.returncode
        elif self._is_async_process(process):
            await self._report_job_status("running")
            if process.stdout:
                while line := await process.stdout.readline():
                    logger.info("[training] %s", line.decode("utf-8", errors="replace").rstrip())
            exit_code = await process.wait()
        else:
            await self._report_job_status("training")
            if process.stdout:
                while line := await asyncio.to_thread(process.stdout.readline, WORKER_LOG_TAIL_SIZE):
                    logger.info("[training] %s", line.rstrip())
                    if self.current_job is job:
                        self._log_tail = (self._log_tail + line)[-WORKER_LOG_TAIL_SIZE:]
            exit_code = await asyncio.to_thread(process.wait)
        if relay_task:
            relay.finished = True
            relay.wake.set()
            await relay_task
            if self._runtime_relay is relay:
                self._runtime_relay = None
        if self.current_job is not job or self._stopping_job is job:
            return
        self._release_inputs()
        await self._report_durable_checkpoint()
        if self.current_job is not job or self._stopping_job is job:
            return
        logger.info(f"Training finished with exit code: {exit_code}")

        output_error = None
        if (
            exit_code == 0
            and not job.get("group_check")
            and (job.get("distributed") or {}).get("node_rank", 0) == 0
            and wants_worker_outputs(job.get("config") or {})
        ):

            def still_assigned():
                return self.current_job is job and self._stopping_job is not job

            logger.info("Returning %s output files to the orchestrator", job["job_id"])
            try:
                output_dir = await asyncio.to_thread(self._checkpoint_output_dir, job_dir / "config.json")
                await return_worker_outputs(
                    output_dir,
                    orchestrator=self.config.control_url,
                    worker_token=self.config.worker_token,
                    relay_headers=self.config.relay_headers(),
                    job_id=job["job_id"],
                    still_assigned=still_assigned,
                )
            except (httpx.HTTPError, OSError, ValueError):
                logger.exception("Failed to return completed job %s outputs", job["job_id"])
                output_error = "Training finished, but the orchestrator did not receive the output archive."
            if not still_assigned():
                return

        if exit_code == 0 and not check_error and not output_error:
            await self._report_job_status("completed")
        else:
            error = check_error or output_error or f"Training exited with code {exit_code}"
            if job.get("group_check") and not check_error:
                error = f"NCCL check exited with code {exit_code} on {self.config.name}. See the worker log for details."
            await self._report_job_status("failed", error=error)

        if self.current_job is not job or self._stopping_job is job:
            return

        # Cleanup
        self.current_job = None
        self.training_process = None

        if job.get("group_check"):
            await self._send_heartbeat()
            return

        # Ephemeral workers check for more jobs or shut down
        if not self.config.persistent:
            has_more = await self._check_queue()
            if not has_more:
                logger.info("No more jobs queued, shutting down ephemeral worker")
                self.shutdown_requested = True

    async def _stop_current_job(self, *, report_cancelled: bool = True):
        """Stop the current training job"""
        if self._inference_task:
            self._inference_task.cancel()
            await asyncio.gather(self._inference_task, return_exceptions=True)
            return
        self._stopping_job = self.current_job
        if self._copy_start:
            await self._copy_start
            self._copy_start = None
        process = self.training_process
        if process and self._is_process_running(process):
            logger.info("Stopping current job")
            process.terminate()

            # Wait for graceful shutdown
            if self._is_async_process(process):
                try:
                    await asyncio.wait_for(process.wait(), timeout=30)
                except asyncio.TimeoutError:
                    logger.warning("Training process did not stop, killing")
                    process.kill()
                    await process.wait()
            else:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    logger.warning("Training process did not stop, killing")
                    process.kill()

        if self.current_job and report_cancelled:
            await self._report_job_status("cancelled")

        self._release_inputs()
        self.current_job = None
        self.training_process = None
        self._stopping_job = None

    async def _report_job_status(self, status: str, error: Optional[str] = None):
        """Report job status to orchestrator"""
        if not self.current_job:
            return

        job_id = self.current_job["job_id"]
        payload = {"status": status, "error": error}
        job = self.current_job
        if job.get("attempt") is not None:
            payload["attempt"] = job["attempt"]
        if status == "starting" and job.get("launch_input"):
            payload["launch_input"] = job["launch_input"]
        config_path = self._job_config_path
        if (
            status == "starting"
            and config_path is not None
            and job.get("provider") in ("worker", "kubeflow")
            and not job.get("group_check")
            and (job.get("distributed") or {}).get("node_rank", 0) == 0
        ):
            try:
                payload["dataloader"] = await asyncio.to_thread(self._reported_datasets, job, config_path)
            except (OSError, ValueError):
                pass
        terminal = status in {"completed", "failed", "cancelled"}
        if terminal and self._log_tail:
            payload["log_tail"] = self._log_tail

        session_id = self.session_id if self.transport.mode == "cloudflare" or job.get("worker_session_id") else None
        while self.current_job is job:
            try:
                await self.transport.report_job_status(job_id, payload, session_id=session_id)
                return
            except httpx.HTTPError as exc:
                logger.error("Failed to report job status: %s", exc)
                if not terminal or self.shutdown_requested:
                    return
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code not in (408, 429)
                    and not exc.response.is_server_error
                ):
                    return
                # Keep the job attached across reconnects until the server acknowledges the result.
                await asyncio.sleep(WORKER_HEARTBEAT_SECONDS)

    async def _heartbeat_loop(self):
        """Send periodic heartbeats"""
        while not self.shutdown_requested:
            await self._send_heartbeat()
            if self._pending_transport_switch and self.current_job is None:
                previous = self.transport
                if self._apply_pending_transport_switch():
                    await previous.close()
                    return
            if not self._expiry_task or self._expiry_task.done():
                self._expiry_task = self._start_response(asyncio.to_thread(expire_dataset_copies))
            await asyncio.sleep(WORKER_HEARTBEAT_SECONDS)

    async def _poll_directives(self, job_id):
        acknowledged = self._directive_acks.get(job_id, [])
        pending = await self.transport.directives(job_id, acknowledged)
        self._directive_acks = {job_id: []}
        for directive in pending:
            if not self.current_job or self.current_job["job_id"] != job_id:
                break
            action = directive["action"]
            event = {**directive["payload"], "job_id": job_id}
            if action in ("validation", "validate", "checkpoint"):
                event.update(type="job_manual_action", action="validation" if action == "validate" else action)
            elif action == "cancel":
                event.update(type="job_cancel")
            elif action == "runtime_config":
                event.update(type="runtime_config")
            if action != "continue":
                await self._handle_event(event)
            self._directive_acks[job_id].append(directive["id"])

    async def _send_heartbeat(self):
        """Send heartbeat to orchestrator"""
        await self._report_durable_checkpoint()
        system_metrics = None
        try:
            system_metrics = await asyncio.to_thread(self._system_metrics.sample)
        except Exception:
            logger.warning("Could not sample worker system metrics", exc_info=True)

        payload = {
            "worker_id": self.worker_id,
            **({"session_id": self.session_id} if self.config.max_lifetime is not None else {}),
            "status": "busy" if self.current_job else "idle",
            "current_job_id": self.current_job["job_id"] if self.current_job else None,
        }
        if self.current_job and self._log_tail:
            payload["log_tail"] = self._log_tail
        if not self.current_job and self._finished_inference_id:
            payload["finished_inference_id"] = self._finished_inference_id
        if system_metrics:
            payload["system_metrics"] = system_metrics

        try:
            await self.transport.send_heartbeat(payload)
            if self.transport.mode == "cloudflare" and payload["current_job_id"]:
                await self._poll_directives(payload["current_job_id"])
            if payload.get("finished_inference_id") == self._finished_inference_id:
                self._finished_inference_id = None
        except Exception as e:
            logger.warning(f"Heartbeat failed: {e}")

    async def _check_queue(self) -> bool:
        """Check if there are more jobs queued for this worker"""
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{self.config.control_url}/api/workers/queue",
                    headers=self.config.control_headers(),
                    params={"worker_id": self.worker_id},
                    timeout=10,
                )
                if response.status_code == 200:
                    data = response.json()
                    return data.get("has_jobs", False)
        except Exception as e:
            logger.warning(f"Queue check failed: {e}")
        return False


def main():
    """Entry point for worker agent"""
    parser = argparse.ArgumentParser(description="SimpleTuner Worker Agent")
    from simpletuner.cli.worker import add_worker_arguments

    add_worker_arguments(parser)
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Get config from args or environment
    config = WorkerConfig.from_args(args)

    agent = WorkerAgent(config)
    asyncio.run(agent.run())


if __name__ == "__main__":
    main()
