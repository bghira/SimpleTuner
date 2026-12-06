import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from simpletuner.simpletuner_sdk.server.services.agents import context_window, interact
from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig, build_invocation

ACTION = {"type": "parameter_search", "query": "train_batch_size"}
ANSWER = json.dumps({"reply": "Réponse", "action": ACTION}, ensure_ascii=False)
BAIT = json.dumps({"reply": "not final", "action": {"type": "parameter_search", "query": "wrong"}})


def wire(*events):
    return "\n".join(json.dumps(event, ensure_ascii=False) for event in events).encode()


def claude_block(kind):
    return {
        "type": "stream_event",
        "event": {"type": "content_block_start", "content_block": {"type": kind, "text": BAIT, "input": BAIT}},
    }


class AgentCLIProgressTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        config = patch.multiple(interact, install_info=lambda: {"workspace": directory.name}, TURN_TIMEOUT=5)
        config.start()
        self.addCleanup(config.stop)

    def executable(self, body):
        path = self.root / "agent"
        path.write_text(f"#!{sys.executable}\nimport os, sys, time\nfrom pathlib import Path\n" + body)
        path.chmod(0o700)
        return str(path)

    async def ask(self, backend, body, progress):
        path = self.executable(body)
        cfg = AgentConfig(backend=backend, binary=path if backend == "custom" else "")
        return await interact.ask_cli(cfg, path, "Question", on_progress=progress)

    def test_live_flags_leave_sync_and_automation_unchanged(self):
        expected = {
            "codex": ("--json", "--output-last-message", "--ephemeral"),
            "ollama": ("--json", "--output-last-message", "--ephemeral", "--oss", "--local-provider", "ollama"),
            "claude": ("stream-json", "--verbose", "--include-partial-messages", "--no-session-persistence"),
            "gemini": ("stream-json",),
            "opencode": ("--format", "json", "--standalone", "--thinking"),
            "custom": (),
        }
        for backend, flags in expected.items():
            with self.subTest(backend=backend):
                cfg = AgentConfig(backend=backend, binary="agent" if backend == "custom" else "", model="model")
                common = (cfg, "Question", str(self.root))
                sync, _ = build_invocation(*common, chat_reply=self.root / "reply")
                live, _ = build_invocation(*common, chat_reply=self.root / "reply", chat_progress=True)
                automated, _ = build_invocation(*common, outcomes=True)
                self.assertEqual(interact.supports_live_progress(backend), backend != "custom")
                self.assertTrue(set(flags).issubset(live))
                self.assertNotIn("--include-partial-messages", sync + automated)
                if backend in {"codex", "ollama"}:
                    self.assertNotIn("--json", sync)
                    self.assertIn("--json", automated)
                elif backend in {"gemini", "claude"}:
                    self.assertIn("json", sync)
                    self.assertIn("stream-json", automated)
                elif backend == "opencode":
                    self.assertNotIn("--thinking", sync + automated)
                else:
                    self.assertEqual(live, sync)

    async def test_claude_context_window_is_learned_from_sync_and_live_results(self):
        cfg = AgentConfig(backend="claude", model="model-with-context-fixture")
        self.addCleanup(context_window.remember_claude_context, cfg.model, None)
        for progress, limit in ((None, 8000), (AsyncMock(), 6000)):
            event = {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "result": ANSWER,
                "modelUsage": {cfg.model: {"contextWindow": limit}},
            }
            path = self.executable(f"sys.stdout.buffer.write({wire(event)!r})\n")
            await interact.ask_cli(cfg, path, "Question", on_progress=progress)
            self.assertEqual(context_window.context_window_tokens(cfg), limit)

    async def test_live_native_signals_have_no_payload_and_only_terminal_text_is_returned(self):
        codex = (
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": "reasoning", "text": BAIT}},
            {"type": "item.started", "item": {"type": "command_execution", "command": BAIT}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": BAIT}},
            {"type": "turn.completed"},
        )
        fixtures = {
            "codex": codex,
            "ollama": codex,
            "claude": (
                {"type": "system", "subtype": "init"},
                claude_block("thinking"),
                claude_block("tool_use"),
                claude_block("text"),
                {"type": "assistant", "message": {"content": [{"type": "text", "text": BAIT}]}},
                {"type": "result", "subtype": "success", "is_error": False, "result": ANSWER},
            ),
            "gemini": (
                {"type": "init"},
                {"type": "message", "role": "user", "content": BAIT},
                {"type": "message", "role": "assistant", "content": BAIT, "delta": True},
                {"type": "tool_use", "tool_name": BAIT, "parameters": {"bait": BAIT}},
                {"type": "tool_result", "output": BAIT},
                {"type": "message", "role": "assistant", "content": ANSWER[:19], "delta": True},
                {"type": "message", "role": "assistant", "content": ANSWER[19:], "delta": True},
                {"type": "result", "status": "success"},
            ),
            "opencode": (
                {"type": "step_start"},
                {"type": "reasoning", "part": {"text": BAIT}},
                {"type": "tool_use", "part": {"tool": BAIT, "state": {"output": BAIT}}},
                {"type": "step_finish", "part": {"reason": "tool-calls"}},
                {"type": "step_start"},
                {"type": "step_finish", "part": {"reason": "stop", "messageID": "final"}},
                {"type": "text", "part": {"text": ANSWER, "messageID": "final"}},
            ),
        }
        expected = {
            "gemini": ["working", "responding", "tool", "responding"],
            "opencode": ["working", "thinking", "tool", "working", "responding"],
        }
        for backend, events in fixtures.items():
            with self.subTest(backend=backend):
                output = wire(*events)
                if backend in {"codex", "ollama"}:
                    final = f"Path(sys.argv[sys.argv.index('--output-last-message') + 1]).write_text({ANSWER!r})\n"
                else:
                    final = ""
                progress = AsyncMock()
                answer = await self.ask(backend, f"sys.stdout.buffer.write({output!r})\n" + final, progress)
                self.assertEqual(answer, ("Réponse", ACTION))
                self.assertEqual(
                    [call.args[0] for call in progress.await_args_list],
                    expected.get(backend, ["working", "thinking", "tool", "responding"]),
                )

    async def test_callback_runs_before_exit_and_frames_split_utf8(self):
        first = wire({"type": "init"}) + b"\r\n"
        last = wire(
            {"type": "message", "role": "assistant", "content": ANSWER, "delta": True},
            {"type": "result", "status": "success"},
        )
        i = last.index("é".encode()) + 1
        body = (
            f"os.write(1, {first!r})\n"
            "while not Path('ack').exists(): time.sleep(0.01)\n"
            f"os.write(1, {last[:i]!r})\n"
            "time.sleep(0.05)\n"
            f"os.write(1, {last[i:]!r})\n"
        )

        async def callback(kind):
            if kind == "working":
                (self.root / "ack").touch()

        self.assertEqual(await self.ask("gemini", body, callback), ("Réponse", ACTION))

    async def test_missing_error_or_malformed_terminal_never_returns_an_action(self):
        fixtures = (
            ("claude", wire({"type": "assistant", "message": {"content": [{"type": "text", "text": ANSWER}]}})),
            ("gemini", wire({"type": "message", "role": "assistant", "content": ANSWER})),
            (
                "gemini",
                wire(
                    {"type": "message", "role": "assistant", "content": ANSWER},
                    {"type": "result", "status": "error"},
                ),
            ),
            (
                "opencode",
                wire(
                    {"type": "step_start"},
                    {"type": "text", "part": {"text": ANSWER}},
                    {"type": "step_finish", "part": {"reason": "tool-calls"}},
                ),
            ),
            ("gemini", b'{"type":"result","status":"suc'),
        )
        for backend, output in fixtures:
            with self.subTest(backend=backend, output=output):
                with self.assertRaises(interact.InteractError) as caught:
                    await self.ask(backend, f"os.write(1, {output!r})", AsyncMock())
                self.assertEqual(caught.exception.status, 502)

    async def test_output_ceiling_kills_process_without_waiting_for_newline(self):
        body = "os.write(1, b'x' * 256)\ntime.sleep(10)\n"
        with (
            patch.object(interact, "MAX_NATIVE_OUTPUT", 128),
            self.assertRaisesRegex(interact.InteractError, "output limit"),
        ):
            await self.ask("gemini", body, AsyncMock())

    async def test_process_exit_and_timeout_override_a_native_success_result(self):
        output = wire(
            {"type": "message", "role": "assistant", "content": ANSWER},
            {"type": "result", "status": "success"},
        )
        with self.assertRaisesRegex(interact.InteractError, "exited with status 3"):
            await self.ask("gemini", f"os.write(1, {output!r})\nsys.exit(3)", AsyncMock())
        with patch.object(interact, "TURN_TIMEOUT", 0.1), self.assertRaises(interact.InteractError) as caught:
            await self.ask("gemini", f"os.write(1, {output!r})\ntime.sleep(10)", AsyncMock())
        self.assertEqual(caught.exception.status, 504)

    async def test_cancel_reaps_child_after_progress(self):
        ready = asyncio.Event()

        async def callback(kind):
            ready.set()

        body = "Path('pid').write_text(str(os.getpid()))\nos.write(1, b'{\"type\":\"init\"}\\n')\ntime.sleep(10)\n"
        task = asyncio.create_task(self.ask("gemini", body, callback))
        await asyncio.wait_for(ready.wait(), 3)
        pid = int((self.root / "pid").read_text())
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    async def test_custom_ignores_progress_and_keeps_plain_output_contract(self):
        progress = AsyncMock()
        self.assertEqual(await self.ask("custom", f"print({ANSWER!r})", progress), ("Réponse", ACTION))
        progress.assert_not_awaited()
