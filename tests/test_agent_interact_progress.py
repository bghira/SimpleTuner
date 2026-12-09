import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI

from simpletuner.simpletuner_sdk.server.routes import agents
from simpletuner.simpletuner_sdk.server.services.agents import interact
from simpletuner.simpletuner_sdk.server.services.agents.store import AgentStore
from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig
from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import AuthContext
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

NDJSON = "application/x-ndjson"
REPLY = {"reply": "Use this parameter", "action": {"type": "parameter_search", "query": "learning_rate"}}


class AgentInteractProgressTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        db = self.root / "jobs.db"
        for cls in (JobRepository, AgentStore, interact.InteractStore):
            cls.reset_instance()
            self.addCleanup(cls.reset_instance)
        JobRepository(db)
        self.app = FastAPI()
        self.app.state.agent_store = self.store = AgentStore(db)
        self.app.state.agent_interact_store = self.chat = interact.InteractStore(db)
        self.app.include_router(agents.router)
        self.user = User(id=1, email="admin@example.com", username="admin", is_admin=True)
        self.enterContext(
            patch.object(
                agents,
                "get_auth_context",
                side_effect=lambda _: AuthContext(user=self.user, is_authenticated=True, session_id="fixture"),
            )
        )
        self.release = self.root / "release"
        self.pid_file = self.root / "pid"

    def configure_codex(self, exit_code=0, overflow=False, truncate=False, tool_updates=0):
        cli = self.root / "codex"
        cli.write_text(
            f"""#!{sys.executable}
import os, sys, time
from pathlib import Path
sys.stdin.read()
Path({str(self.pid_file)!r}).write_text(str(os.getpid()))
if '--json' in sys.argv:
    print('{{"type":"turn.started","private":"secret"}}', flush=True)
    for _ in range({tool_updates}):
        time.sleep(0.2)
        print('{{"type":"item.updated","item":{{"type":"command_execution"}}}}', flush=True)
    while not Path({str(self.release)!r}).exists():
        time.sleep(0.01)
    if {overflow!r}:
        print("x" * 10000, flush=True)
    print('{{"type":"item.completed","item":{{"type":"agent_message","text":"private draft"}}}}', flush=True)
    if not {truncate!r}:
        print('{{"type":"turn.completed"}}', flush=True)
Path(sys.argv[sys.argv.index('--output-last-message')+1]).write_text({json.dumps(REPLY)!r})
sys.exit({exit_code})
"""
        )
        cli.chmod(0o700)
        self.store.save_config(AgentConfig(enabled=True, backend="codex"))
        return patch.object(interact, "backend_executable", return_value=str(cli))

    async def request(self, payload=None, accept=NDJSON, send_error=False):
        incoming, outgoing = asyncio.Queue(), asyncio.Queue()
        incoming.put_nowait(
            {"type": "http.request", "body": json.dumps(payload or {"message": "Help"}).encode(), "more_body": False}
        )
        path = "/api/agents/interact"
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [(b"host", b"localhost"), (b"content-type", b"application/json"), (b"accept", accept.encode())],
            "client": ("127.0.0.1", 12345),
            "server": ("localhost", 80),
        }

        async def send(message):
            await outgoing.put(message)
            if send_error and message["type"] == "http.response.body":
                raise OSError("Client closed")

        task = asyncio.create_task(self.app(scope, incoming.get, send))

        async def stop():
            if not task.done():
                incoming.put_nowait({"type": "http.disconnect"})
                await asyncio.wait_for(task, 5)

        self.addAsyncCleanup(stop)
        return incoming, outgoing, task

    async def next_message(self, outgoing):
        return await asyncio.wait_for(outgoing.get(), 5)

    async def next_frame(self, outgoing):
        message = await self.next_message(outgoing)
        self.assertEqual(message["type"], "http.response.body")
        self.assertTrue(message["more_body"])
        self.assertTrue(message["body"].endswith(b"\n"))
        return json.loads(message["body"])

    async def finish_response(self, outgoing, task):
        message = await self.next_message(outgoing)
        self.assertEqual(message, {"type": "http.response.body", "body": b"", "more_body": False})
        await asyncio.wait_for(task, 5)

    def assert_lease_released(self):
        with self.chat.transaction() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM agent_conversations WHERE lease IS NOT NULL").fetchone()[0], 0)

    async def test_cli_progress_arrives_before_final_and_matches_sync_result(self):
        with self.configure_codex():
            _, outgoing, task = await self.request()
            start = await self.next_message(outgoing)
            self.assertEqual(start["status"], 200)
            self.assertEqual(dict(start["headers"])[b"content-type"], NDJSON.encode())
            self.assertEqual(dict(start["headers"])[b"cache-control"], b"no-store, no-transform")
            self.assertEqual(dict(start["headers"])[b"x-accel-buffering"], b"no")
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "working"})
            self.assertFalse(task.done())
            self.assertTrue(outgoing.empty())
            self.release.touch()
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "responding"})
            terminal = await self.next_frame(outgoing)
            await self.finish_response(outgoing, task)
            self.assertEqual(terminal["type"], "result", terminal)
            result = terminal["result"]
            sid = result["session_id"]
            self.assertEqual(self.chat.history(sid, self.user.id)["messages"][-1]["content"], REPLY["reply"])

            _, outgoing, task = await self.request({"message": "Again", "session_id": sid}, accept=f"{NDJSON};q=0")
            self.assertEqual(dict((await self.next_message(outgoing))["headers"])[b"content-type"], b"application/json")
            following = json.loads((await self.next_message(outgoing))["body"])
            self.assertEqual(
                following, {**result, "retained_messages": 4, "revision": self.chat.history(sid, self.user.id)["revision"]}
            )
            self.assertNotEqual(result["revision"], following["revision"])
            await asyncio.wait_for(task, 5)
        self.assert_lease_released()

    async def test_repeated_tool_activity_outlives_idle_timeout_and_renews_lease(self):
        with (
            self.configure_codex(tool_updates=8),
            patch.object(interact, "TURN_TIMEOUT", 0.9),
            patch.object(interact, "LEASE_RENEW_INTERVAL", 0.3),
            patch.object(interact, "PROGRESS_REPEAT_INTERVAL", 1.0),
        ):
            _, outgoing, task = await self.request()
            await self.next_message(outgoing)
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "working"})
            with self.chat.transaction() as db:
                initial_deadline = db.execute("SELECT deadline FROM agent_conversations").fetchone()[0]
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "tool"})
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "tool"})
            with self.chat.transaction() as db:
                self.assertGreater(db.execute("SELECT deadline FROM agent_conversations").fetchone()[0], initial_deadline)
            with self.assertRaisesRegex(interact.InteractError, "already running"):
                self.chat.start(self.user.id, None, None, None)
            self.release.touch()
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "responding"})
            terminal = await self.next_frame(outgoing)
            self.assertEqual(terminal["type"], "result", terminal)
            self.assertEqual(terminal["result"]["reply"], REPLY["reply"])
            await self.finish_response(outgoing, task)
        self.assert_lease_released()

    async def test_idle_after_progress_returns_timeout_and_reaps_process(self):
        with self.configure_codex(tool_updates=1), patch.object(interact, "TURN_TIMEOUT", 0.9):
            _, outgoing, task = await self.request()
            await self.next_message(outgoing)
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "working"})
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "tool"})
            self.assertEqual(
                await self.next_frame(outgoing),
                {"type": "error", "status": 504, "detail": "Timed out waiting for the next agent update"},
            )
            await self.finish_response(outgoing, task)
            with self.assertRaises(ProcessLookupError):
                os.kill(int(self.pid_file.read_text()), 0)
        self.assert_lease_released()

    async def test_custom_backend_keeps_json_without_replaying_the_turn(self):
        cli = self.root / "custom.py"
        count = self.root / "count"
        cli.write_text(f"from pathlib import Path\nPath({str(count)!r}).open('a').write('1')\nprint({json.dumps(REPLY)!r})")
        self.store.save_config(
            AgentConfig(enabled=True, backend="custom", binary=sys.executable, arguments=f'"{cli}" "{{template}}"')
        )
        _, outgoing, task = await self.request()
        self.assertEqual(dict((await self.next_message(outgoing))["headers"])[b"content-type"], b"application/json")
        response = json.loads((await self.next_message(outgoing))["body"])
        await asyncio.wait_for(task, 5)
        sid = response["session_id"]
        self.assertEqual(
            response,
            {
                "session_id": sid,
                **REPLY,
                "revision": self.chat.history(sid, self.user.id)["revision"],
                "retained_messages": 2,
            },
        )
        self.assertEqual(count.read_text(), "1")

    async def test_cli_failure_returns_one_terminal_error_and_releases_lease(self):
        with self.configure_codex(exit_code=5):
            _, outgoing, task = await self.request()
            await self.next_message(outgoing)
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "working"})
            self.release.touch()
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "responding"})
            self.assertEqual(
                await self.next_frame(outgoing),
                {"type": "error", "status": 502, "detail": "The agent CLI exited with status 5"},
            )
            await self.finish_response(outgoing, task)
        self.assert_lease_released()

    async def test_truncated_cli_stream_cannot_publish_final_message_file(self):
        with self.configure_codex(truncate=True):
            _, outgoing, task = await self.request()
            await self.next_message(outgoing)
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "working"})
            self.release.touch()
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "responding"})
            terminal = await self.next_frame(outgoing)
            self.assertEqual((terminal["type"], terminal["status"]), ("error", 502))
            await self.finish_response(outgoing, task)
        self.assert_lease_released()

    async def test_output_limit_is_terminal_and_does_not_persist_reply(self):
        with self.configure_codex(overflow=True), patch.object(interact, "MAX_NATIVE_OUTPUT", 1024):
            _, outgoing, task = await self.request()
            await self.next_message(outgoing)
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "working"})
            self.release.touch()
            terminal = await self.next_frame(outgoing)
            self.assertEqual(terminal["type"], "error")
            self.assertEqual(terminal["status"], 502)
            await self.finish_response(outgoing, task)
        with self.chat.transaction() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM agent_conversations").fetchone()[0], 0)

    async def test_disconnect_or_failed_send_kills_quiet_cli_and_releases_lease(self):
        for send_error in (False, True):
            with self.subTest(send_error=send_error), self.configure_codex():
                incoming, outgoing, task = await self.request(send_error=send_error)
                await self.next_message(outgoing)
                self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "working"})
                if not send_error:
                    incoming.put_nowait({"type": "http.disconnect"})
                await asyncio.wait_for(task, 5)
                self.assertTrue(outgoing.empty())
                pid = int(self.pid_file.read_text())
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)
                self.assert_lease_released()

    async def test_configuration_change_terminates_stream_and_releases_lease(self):
        with self.configure_codex():
            _, outgoing, task = await self.request()
            await self.next_message(outgoing)
            self.assertEqual(await self.next_frame(outgoing), {"type": "progress", "status": "working"})
            self.store.save_config(AgentConfig())
            terminal = await self.next_frame(outgoing)
            self.assertEqual(terminal["type"], "error")
            self.assertEqual(terminal["status"], 409)
            await self.finish_response(outgoing, task)
        self.assert_lease_released()

    async def test_other_admin_cannot_continue_a_conversation(self):
        sid, lease, _, _ = self.chat.start(self.user.id, None, None, None)
        self.chat.finish(sid, lease, [{"role": "assistant", "content": "Private reply"}])
        self.user.id = 2
        with self.configure_codex():
            _, outgoing, task = await self.request({"message": "Continue", "session_id": sid})
            await self.next_message(outgoing)
            self.assertEqual(
                await self.next_frame(outgoing), {"type": "error", "status": 404, "detail": "Conversation not found"}
            )
            await self.finish_response(outgoing, task)
        self.assertFalse(self.pid_file.exists())
