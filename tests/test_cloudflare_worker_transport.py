"""Tests for Cloudflare worker transport, outbound relay bridge, and per-worker transport overrides."""

from __future__ import annotations

import argparse
import asyncio
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.routes import workers as workers_route
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth import UserStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.stores.base import BaseAuthStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloudflare_config import save_cloudflare_config
from simpletuner.simpletuner_sdk.server.services.cloudflare_relay import save_relay_config
from simpletuner.simpletuner_sdk.server.services.cloudflare_relay_bridge import CloudflareRelayBridge
from simpletuner.simpletuner_sdk.server.services.worker_credentials import generate_worker_token, hash_token
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository
from simpletuner.worker_agent import WorkerAgent, WorkerConfig
from simpletuner.worker_transport import (
    CloudflareTransport,
    DirectTransport,
    build_worker_transport,
    http_to_ws_url,
    normalize_worker_transport_mode,
    normalize_worker_transport_override,
)


def _fake_admin(user_id: int = 1):
    return SimpleNamespace(
        id=user_id,
        username="admin",
        has_permission=lambda perm: True,
        is_admin=True,
    )


class WorkerTransportUnitTests(unittest.TestCase):
    def test_transport_normalization_and_ws_url_conversion(self):
        self.assertEqual(normalize_worker_transport_mode("direct"), "direct")
        self.assertEqual(normalize_worker_transport_mode("CLOUDFLARE"), "cloudflare")
        with self.assertRaises(ValueError):
            normalize_worker_transport_mode("invalid")

        self.assertEqual(normalize_worker_transport_override("inherit"), "inherit")
        self.assertEqual(normalize_worker_transport_override("cloudflare"), "cloudflare")
        with self.assertRaises(ValueError):
            normalize_worker_transport_override("invalid")

        self.assertEqual(
            http_to_ws_url("https://relay.example.workers.dev/", "/ws/worker/w-1", {"session_id": "abc"}),
            "wss://relay.example.workers.dev/ws/worker/w-1?session_id=abc",
        )
        self.assertEqual(
            http_to_ws_url("http://127.0.0.1:8787", "ws/orchestrator"),
            "ws://127.0.0.1:8787/ws/orchestrator",
        )

    def test_worker_config_supports_cloudflare_cli_and_env(self):
        args = argparse.Namespace(
            transport="cloudflare",
            relay_url="https://relay.example.workers.dev/",
            relay_token="relay-worker-secret",
            worker_token="st_worker_tok",
            orchestrator_url=None,
            name="gpu-cf-1",
            persistent=True,
        )
        cfg = WorkerConfig.from_args(args)
        self.assertEqual(cfg.transport, "cloudflare")
        self.assertEqual(cfg.relay_url, "https://relay.example.workers.dev")
        self.assertEqual(cfg.relay_token, "relay-worker-secret")
        self.assertEqual(cfg.orchestrator_url, "")

        transport = build_worker_transport(cfg)
        self.assertIsInstance(transport, CloudflareTransport)
        self.assertEqual(
            transport.telemetry_status_url("job-42"),
            "https://relay.example.workers.dev/api/jobs/job-42/status",
        )
        self.assertEqual(transport.telemetry_token(), "relay-worker-secret")
        extra = transport.telemetry_extra_env()
        self.assertEqual(extra["SIMPLETUNER_WORKER_TRANSPORT"], "cloudflare")
        self.assertEqual(extra["SIMPLETUNER_CF_RELAY_URL"], "https://relay.example.workers.dev")
        self.assertEqual(extra["SIMPLETUNER_CF_RELAY_TOKEN"], "relay-worker-secret")

        with patch.dict(
            os.environ,
            {
                "SIMPLETUNER_WORKER_TRANSPORT": "cloudflare",
                "SIMPLETUNER_CF_RELAY_URL": "https://env-relay.workers.dev",
                "SIMPLETUNER_WORKER_TOKEN": "tok-env",
                "SIMPLETUNER_CF_RELAY_TOKEN": "relay-secret",
            },
            clear=True,
        ):
            env_cfg = WorkerConfig.from_env()
            self.assertEqual(env_cfg.transport, "cloudflare")
            self.assertEqual(env_cfg.relay_url, "https://env-relay.workers.dev")

        direct_cfg = WorkerConfig(
            orchestrator_url="https://panel.example.com",
            worker_token="tok-direct",
            name="gpu-direct-1",
        )
        direct_transport = build_worker_transport(direct_cfg)
        self.assertIsInstance(direct_transport, DirectTransport)
        self.assertEqual(
            direct_transport.telemetry_status_url("job-42"),
            "https://panel.example.com/api/workers/job/job-42/status",
        )

    def test_worker_agent_defers_transport_switch_while_busy(self):
        cfg = WorkerConfig(
            orchestrator_url="https://panel.example.com",
            worker_token="tok-1",
            name="gpu-1",
            transport="direct",
        )
        agent = WorkerAgent(cfg)
        agent.worker_id = "worker-1"
        agent.current_job = {"job_id": "job-running"}

        import asyncio

        asyncio.run(
            agent._handle_event(
                {
                    "type": "switch_transport",
                    "transport": "cloudflare",
                    "relay_url": "https://relay.example.workers.dev",
                    "relay_token": "cf-secret",
                }
            )
        )
        # Active job must not be interrupted; transport remains direct while pending.
        self.assertEqual(agent.transport.mode, "direct")
        self.assertFalse(agent._reconnect_transport)
        self.assertIsNotNone(agent._pending_transport_switch)

        # Once idle, pending switch applies cleanly.
        agent.current_job = None
        switched = agent._apply_pending_transport_switch()
        self.assertTrue(switched)
        self.assertEqual(agent.transport.mode, "cloudflare")
        self.assertTrue(agent._reconnect_transport)
        self.assertIsNone(agent._pending_transport_switch)


class CloudflareWorkerTransportIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        UserStore.reset_instance()
        self.addCleanup(UserStore.reset_instance)
        self._sqlite_patch = patch.object(BaseSQLiteStore, "_instances", {})
        self._auth_patch = patch.object(BaseAuthStore, "_instances", {})
        self._sqlite_patch.start()
        self._auth_patch.start()

        self.user_store = UserStore(self.root / "auth.db")
        self.user = await self.user_store.create_user(
            username="admin",
            email="admin@example.com",
            password="test-password-123!",
            is_admin=True,
        )
        self.job_store = AsyncJobStore(self.root)
        await self.job_store._ensure_initialized()
        self.enterContext(patch.object(AsyncJobStore, "get_instance", return_value=self.job_store))
        self.worker_repo = WorkerRepository(self.root / "workers.db")

        self._saved_streams = dict(workers_route.worker_streams)
        workers_route.worker_streams.clear()

    async def asyncTearDown(self):
        workers_route.worker_streams.clear()
        workers_route.worker_streams.update(self._saved_streams)
        self._auth_patch.stop()
        self._sqlite_patch.stop()
        self._tmp.cleanup()

    async def test_relay_registration_and_terminal_reports_use_real_worker_routes(self):
        from simpletuner.simpletuner_sdk.server.services import worker_repository
        from simpletuner.simpletuner_sdk.server.services.cloud.storage import job_repository

        token = generate_worker_token()
        worker_id = "worker-enrolled"
        await self.worker_repo.create_worker(
            Worker(
                worker_id=worker_id,
                name="gpu",
                worker_type=WorkerType.PERSISTENT,
                status=WorkerStatus.IDLE,
                token_hash=hash_token(token),
                user_id=self.user.id,
                transport="cloudflare",
            )
        )
        jobs = job_repository.JobRepository(self.root / "reports.db")
        self.enterContext(patch.object(worker_repository, "get_worker_repository", return_value=self.worker_repo))
        self.enterContext(patch.object(job_repository, "get_job_repository", return_value=jobs))
        bridge = CloudflareRelayBridge()
        session = "a" * 32

        async def call(path, body):
            return await bridge._worker_request(
                {"path": path, "worker_token": token, "session_id": session, "worker_id": worker_id, "body": body}
            )

        for _ in range(2):
            code, registration = await call(
                "register", {"session_id": session, "name": "gpu", "persistent": True, "gpu_info": {}}
            )
            self.assertEqual(code, 200, registration)
            self.assertEqual(registration["worker_id"], worker_id)
            self.assertEqual((await call("socket", {}))[0], 200)
        with self.assertRaises(workers_route.HTTPException):
            await bridge._worker_request(
                {"path": "socket", "worker_token": token, "worker_id": "someone-else", "session_id": session}
            )
        for state in ("completed", "cancelled", "failed"):
            job_id = "relay-" + state
            job = job_repository.UnifiedJob(
                job_id=job_id,
                job_type=job_repository.JobType.CLOUD,
                provider="worker",
                status="running",
                config_name="demo",
                created_at="2026-12-10T00:00:00Z",
                user_id=self.user.id,
                metadata={"worker_id": worker_id, "worker_session_id": session},
            )
            await jobs.add(job)
            await self.worker_repo.update_worker(worker_id, {"status": WorkerStatus.BUSY, "current_job_id": job_id})
            path = f"job/{job_id}/status"
            self.assertEqual((await call(path, {"status": "completed", "attempt": job.attempt + 1}))[0], 409)
            error = "training failed" if state == "failed" else None
            report = {"status": state, "error": error}
            self.assertEqual((await call(path, report))[0], 200)
            self.assertEqual((await call(path, report))[1]["terminal"], state)
            self.assertEqual((await call(path, {"status": "running"}))[0], 409)
            await bridge.handle_relay_event(
                {
                    "type": "worker.heartbeat",
                    "worker_id": worker_id,
                    "payload": {
                        "worker_token": token,
                        "session_id": session,
                        "payload": {"status": "idle", "current_job_id": None},
                    },
                }
            )
            saved = await jobs.get(job_id)
            self.assertEqual((saved.status, saved.error_message), (state, error))
            self.assertIsNotNone(saved.completed_at)
            worker = await self.worker_repo.get_worker(worker_id)
            self.assertEqual((worker.status, worker.current_job_id), (WorkerStatus.IDLE, None))

    async def test_idle_default_change_preserves_pinned_transport_and_closes_only_old_stream(self):
        from simpletuner.simpletuner_sdk.server.services import worker_repository

        self.enterContext(patch.object(worker_repository, "get_worker_repository", return_value=self.worker_repo))
        self.enterContext(
            patch.object(
                workers_route, "_relay_connection", return_value={"url": "https://relay.test", "worker_secret": "secret"}
            )
        )
        await save_cloudflare_config(self.job_store, {"default_worker_transport": "cloudflare"})
        for choice in ("inherit", "direct"):
            token = generate_worker_token()
            worker_id = f"worker-{choice}"
            await self.worker_repo.create_worker(
                Worker(
                    worker_id=worker_id,
                    name=choice,
                    worker_type=WorkerType.PERSISTENT,
                    status=WorkerStatus.IDLE,
                    token_hash=hash_token(token),
                    user_id=self.user.id,
                    transport=choice,
                )
            )
            stream = workers_route.WorkerStream(worker_uptime_seconds=1, transport="direct")
            workers_route.worker_streams[worker_id] = stream
            await workers_route.worker_heartbeat(workers_route.HeartbeatRequest(worker_id=worker_id, status="idle"), token)
            if choice == "direct":
                self.assertTrue(stream.empty())
            else:
                agent = WorkerAgent(WorkerConfig("https://panel.test", token, "gpu"))
                old = agent.transport
                old.close = AsyncMock()
                agent.current_job = {"job_id": "active"}
                await agent._handle_event(stream.get_nowait())
                self.assertIs(agent.transport, old)
                agent.current_job = None
                agent._send_heartbeat = AsyncMock()
                with patch.object(CloudflareTransport, "close") as close:
                    await asyncio.wait_for(agent._heartbeat_loop(), timeout=1)
                    old.close.assert_awaited_once()
                    close.assert_not_called()
                self.assertEqual(agent.config.control_url, "https://relay.test")

    async def test_worker_directives_use_command_handlers_and_acknowledge_processing(self):
        agent = WorkerAgent(
            WorkerConfig(
                "", "worker", "gpu", transport="cloudflare", relay_url="https://relay.example", relay_token="secret"
            )
        )
        agent.current_job = {"job_id": "job"}
        agent.transport.directives = AsyncMock(
            side_effect=[
                [
                    {"id": 1, "action": "continue", "payload": {}},
                    {"id": 2, "action": "validate", "payload": {}},
                    {"id": 3, "action": "runtime_config", "payload": {"execution_id": "active"}},
                ],
                [],
            ]
        )
        agent._runtime_relay = SimpleNamespace(execution="active", wake=asyncio.Event())
        with patch.object(agent, "_signal_manual_action") as signal:
            await agent._poll_directives("job")
            await agent._poll_directives("job")
            signal.assert_called_once_with({"job_id": "job", "type": "job_manual_action", "action": "validation"})
            self.assertTrue(agent._runtime_relay.wake.is_set())
            agent.transport.directives.assert_awaited_with("job", [1, 2, 3])

    async def test_concurrent_direct_and_cloudflare_workers_dispatch_via_bridge(self):
        direct_token = generate_worker_token()
        cf_token = generate_worker_token()

        direct_worker = Worker(
            worker_id="worker-direct",
            name="gpu-direct",
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.IDLE,
            token_hash=hash_token(direct_token),
            user_id=self.user.id,
            transport="direct",
        )
        cf_worker = Worker(
            worker_id="worker-cf",
            name="gpu-cf",
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.IDLE,
            token_hash=hash_token(cf_token),
            user_id=self.user.id,
            transport="cloudflare",
        )
        await self.worker_repo.create_worker(direct_worker)
        await self.worker_repo.create_worker(cf_worker)

        loaded_cf = await self.worker_repo.get_worker("worker-cf")
        self.assertIsNotNone(loaded_cf)
        self.assertEqual(loaded_cf.transport, "cloudflare")
        self.assertEqual(loaded_cf.effective_transport("direct"), "cloudflare")
        self.assertEqual(direct_worker.effective_transport("cloudflare"), "direct")

        # Direct SSE stream + Cloudflare relay bridge stream coexist in worker_streams.
        direct_stream = workers_route.WorkerStream(worker_uptime_seconds=10.0, transport="direct")
        workers_route.worker_streams["worker-direct"] = direct_stream

        bridge = CloudflareRelayBridge()
        bridge._relay_url = "https://relay.example.workers.dev"
        bridge._orchestrator_token = "orch-secret"
        dispatched: list[tuple[str, dict]] = []

        async def _fake_send_command(worker_id: str, command: dict) -> bool:
            dispatched.append((worker_id, command))
            return True

        bridge.send_command = _fake_send_command  # type: ignore[method-assign]

        with patch(
            "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
            return_value=self.worker_repo,
        ):
            await bridge.handle_relay_event(
                {
                    "type": "worker_register",
                    "worker_id": "worker-cf",
                    "worker_token": cf_token,
                    "session_id": "sess-cf-1",
                    "capabilities": {"checkpoint_gallery": "true", "manual_controls": "true"},
                    "registration": {"gpu_info": {"name": "H100", "count": 1}},
                }
            )

        self.assertTrue(workers_route.is_worker_connected("worker-direct"))
        self.assertTrue(workers_route.is_worker_connected("worker-cf"))
        self.assertEqual(workers_route.worker_streams["worker-cf"].transport, "cloudflare")

        ok = workers_route.push_group_commands(
            {
                "worker-direct": {"type": "job_submit", "job_id": "job-1"},
                "worker-cf": {"type": "job_submit", "job_id": "job-1"},
            }
        )
        self.assertTrue(ok)
        # Let scheduled relay dispatch task execute.
        import asyncio

        await asyncio.sleep(0)
        self.assertEqual(direct_stream.get_nowait()["job_id"], "job-1")
        self.assertEqual(dispatched, [("worker-cf", {"type": "job_submit", "job_id": "job-1"})])

        # Disconnecting the relay worker detaches only its own relay stream.
        await bridge.handle_relay_event({"type": "worker_disconnected", "worker_id": "worker-cf"})
        self.assertFalse(workers_route.is_worker_connected("worker-cf"))
        self.assertTrue(workers_route.is_worker_connected("worker-direct"))

    async def test_admin_routes_enrollment_command_configure_and_migrate(self):
        await save_cloudflare_config(self.job_store, {"default_worker_transport": "cloudflare"})
        from simpletuner.simpletuner_sdk.server.services.output_storage import Destination, OutputStore, StorageSettings

        targets = OutputStore(self.root / "targets.db")
        targets.save(
            self.user.id,
            StorageSettings(
                destinations=[
                    Destination(
                        name="Relay target",
                        kind="s3",
                        bucket="relay-data",
                        r2_jurisdiction="default",
                        endpoint="https://abc.r2.cloudflarestorage.com",
                        access_key="key",
                        secret_key="secret",
                        checkpoints=True,
                    )
                ]
            ),
        )
        await save_relay_config(
            self.job_store,
            self.user.id,
            url="https://simpletuner-relay.example.workers.dev",
            bucket="relay-data",
            orchestrator_token="orch-tok-1234567890",
            worker_secret="-worker-sec-1234567890",
            user_store=self.user_store,
        )

        app = FastAPI()
        app.include_router(workers_route.admin_router)
        app.dependency_overrides[workers_route.get_optional_user] = lambda: _fake_admin(self.user.id)

        with (
            patch.object(workers_route, "generate_worker_token", return_value="-worker-enrollment-value"),
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository",
                return_value=self.worker_repo,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.container.get_job_store",
                return_value=self.job_store,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloudflare_relay.UserStore",
                return_value=self.user_store,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.audit.audit_log",
                new=AsyncMock(),
            ),
        ):
            client = TestClient(app)
            create_resp = client.post(
                "/api/admin/workers",
                json={"name": "gpu-inherit", "worker_type": "persistent", "transport": "inherit"},
            )
            self.assertEqual(create_resp.status_code, 200, create_resp.text)
            created = create_resp.json()
            self.assertIn("--transport cloudflare", created["connection_command"])
            self.assertIn("https://simpletuner-relay.example.workers.dev", created["connection_command"])
            self.assertIn("--relay-token=-worker-sec-1234567890", created["connection_command"])

            worker_id = created["worker_id"]
            self.assertEqual(targets.read(self.user.id).resolve("worker", worker_id), "Relay target")
            from simpletuner.cli import main

            argv = shlex.split(created["connection_command"])
            self.assertNotIn("--orchestrator-url", argv)
            self.assertEqual(argv[argv.index("--worker-id") + 1], worker_id)
            with patch.object(sys, "argv", argv), patch.object(WorkerAgent, "run", new_callable=AsyncMock) as run:
                self.assertEqual(await asyncio.to_thread(main), 0)
                run.assert_awaited_once()

            # Simulate worker currently connected via direct SSE while idle -> migrate pushes switch_transport.
            stream = workers_route.WorkerStream(worker_uptime_seconds=5.0, transport="direct")
            workers_route.worker_streams[worker_id] = stream

            migrate_resp = client.post(f"/api/admin/workers/{worker_id}/migrate-transport")
            self.assertEqual(migrate_resp.status_code, 200, migrate_resp.text)
            mig = migrate_resp.json()
            self.assertTrue(mig["pushed"])
            self.assertFalse(mig["deferred"])
            self.assertEqual(mig["effective_transport"], "cloudflare")
            cmd = stream.get_nowait()
            self.assertEqual(cmd["type"], "switch_transport")
            self.assertEqual(cmd["transport"], "cloudflare")
            self.assertEqual(cmd["relay_url"], "https://simpletuner-relay.example.workers.dev")

            # Override per-worker transport to direct without interrupting workers.
            patch_resp = client.patch(f"/api/admin/workers/{worker_id}", json={"transport": "direct"})
            self.assertEqual(patch_resp.status_code, 200, patch_resp.text)
            self.assertEqual(patch_resp.json()["transport"], "direct")

            list_resp = client.get("/api/admin/workers")
            self.assertEqual(list_resp.status_code, 200, list_resp.text)
            item = next(w for w in list_resp.json()["workers"] if w["worker_id"] == worker_id)
            self.assertEqual(item["transport"], "direct")
            self.assertEqual(item["effective_transport"], "direct")
            self.assertEqual(item["active_transport"], "direct")

    def test_modal_worker_template_contains_transport_controls(self):
        template = Path("simpletuner/templates/partials/admin/modal_worker.html").read_text(encoding="utf-8")
        self.assertIn('id="worker-transport"', template)
        self.assertIn('x-model="workerConfig.transport"', template)
        self.assertIn("migrateWorkerTransport()", template)

    async def test_validation_notification_has_string_event_and_structured_data(self):
        from simpletuner.simpletuner_sdk.server.services import sse_manager

        manager = sse_manager.SSEManager()
        connection = await manager.add_connection(SimpleNamespace(client=None, headers={}))
        with patch.object(sse_manager, "get_sse_manager", return_value=manager):
            await CloudflareRelayBridge().handle_relay_event({"type": "job.validation", "job_id": "run", "delivery_id": "a"})
        message = connection.queue.get_nowait()
        self.assertEqual(message["event"], "job_validation")
        self.assertEqual(message["data"]["delivery_id"], "a")

    async def test_relay_bridge_wire_protocol_matches_worker_js(self):
        import json as _json

        import httpx

        from simpletuner.cloudflare_relay import RELAY_WORKER_SCRIPT

        js_source = RELAY_WORKER_SCRIPT.read_text(encoding="utf-8")
        # Verify exact route & event strings exist in packaged Worker JS.
        for token in (
            '"/api/workers/dispatch"',
            'data.type === "dispatch"',
            'suffix === "/directive"',
            "worker.connected",
            "worker.disconnected",
            "worker.heartbeat",
            "worker.event",
            "worker.request",
            "job.validation",
            "job.milestone",
        ):
            self.assertIn(token, js_source)

        bridge = CloudflareRelayBridge()
        bridge._relay_url = "https://relay.example.workers.dev"
        bridge._orchestrator_token = "orch-tok"

        requests_seen: list[tuple[str, str, dict | None]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = _json.loads(request.content.decode()) if request.content else None
            requests_seen.append((request.method, request.url.path, body))
            if request.url.path == "/api/workers/dispatch":
                self.assertEqual(body["worker_id"], "worker-1")
                self.assertEqual(body["event"]["type"], "job_cancel")
                return httpx.Response(202, json={"delivered": False, "queued": True})
            if request.url.path == "/api/jobs/job-9/directive":
                self.assertEqual(body["action"], "checkpoint")
                return httpx.Response(202, json={"ok": True, "queued": "checkpoint"})
            if request.url.path == "/api/jobs/job-9":
                return httpx.Response(200, json={"state": {}, "milestones": [], "validations": []})
            return httpx.Response(404)

        real_client = httpx.AsyncClient
        with patch(
            "simpletuner.simpletuner_sdk.server.services.cloudflare_relay_bridge.httpx.AsyncClient",
            side_effect=lambda *a, **kw: real_client(transport=httpx.MockTransport(_handler)),
        ):
            self.assertTrue(await bridge.push_command_http("worker-1", {"type": "job_cancel", "job_id": "job-9"}))
            self.assertTrue(await bridge.push_job_directive("job-9", "checkpoint", {"step": 100}))
            state = await bridge.fetch_job_state("job-9")
            self.assertEqual(state, {"state": {}, "milestones": [], "validations": []})

        # Verify dotted events from WorkerPoolDO / JobDO are handled and broadcast to SSE.
        sse_events: list[tuple[str, dict]] = []

        async def _fake_broadcast(event_type: str, data: dict) -> None:
            sse_events.append((event_type, data))

        bridge._broadcast_sse = _fake_broadcast  # type: ignore[method-assign]
        await bridge.handle_relay_event({"type": "worker.connected", "worker_id": "worker-dot"})
        self.assertFalse(workers_route.is_worker_connected("worker-dot"))
        await bridge.handle_relay_event({"type": "job.validation", "job_id": "job-9", "delivery_id": "d1", "step": 10})
        await bridge.handle_relay_event({"type": "job.milestone", "job_id": "job-9", "payload": {"event": "saved"}})
        self.assertEqual([e[0] for e in sse_events], ["job_validation", "job_milestone"])
        await bridge.handle_relay_event({"type": "worker.disconnected", "worker_id": "worker-dot"})
        self.assertFalse(workers_route.is_worker_connected("worker-dot"))


if __name__ == "__main__":
    unittest.main()
