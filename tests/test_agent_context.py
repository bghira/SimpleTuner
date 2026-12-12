import json
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from simpletuner.simpletuner_sdk.server.services.agents import context_window
from simpletuner.simpletuner_sdk.server.services.agents.interact import CHAT_INSTRUCTIONS, InteractError, format_prompt
from simpletuner.simpletuner_sdk.server.services.agents.runner import provider_environment
from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig, build_invocation


class TestAgentContext(unittest.TestCase):
    def test_explicit_limit_and_auto_cap(self):
        cfg = AgentConfig(backend="gemini", model="gemini-2.5-flash", max_context_tokens=2_000_000)
        self.assertEqual(context_window.prompt_budget(cfg), 1_048_576)
        self.assertEqual(context_window.prompt_budget(cfg.model_copy(update={"max_context_tokens": 8000})), 8000)
        self.assertEqual(context_window.prompt_budget(cfg.model_copy(update={"max_context_tokens": None})), 1_048_576)
        self.assertIsNone(context_window.prompt_budget(AgentConfig(backend="gemini", model="auto")))
        with self.assertRaises(ValidationError):
            AgentConfig(max_context_tokens=0)

    def test_codex_uses_selected_model_and_native_override(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"CODEX_HOME": temp}, clear=True):
            root = Path(temp)
            (root / "config.toml").write_text('model = "alpha"\n')
            (root / "models_cache.json").write_text(
                json.dumps(
                    {
                        "models": [
                            {"slug": "alpha", "context_window": 8000},
                            {
                                "slug": "beta",
                                "context_window": 12000,
                                "max_context_window": 20000,
                                "effective_context_window_percent": 95,
                            },
                        ]
                    }
                )
            )
            self.assertEqual(context_window.context_window_tokens(AgentConfig()), 8000)
            self.assertEqual(context_window.context_window_tokens(AgentConfig(model="beta")), 11400)
            self.assertIsNone(context_window.context_window_tokens(AgentConfig(model="unknown")))
            (root / "config.toml").write_text("model_context_window = 4000\n")
            self.assertEqual(context_window.context_window_tokens(AgentConfig(model="beta")), 3800)

    def test_codex_native_context_changes_only_with_known_higher_user_window(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"CODEX_HOME": temp}, clear=True):
            root = Path(temp)
            workspace = root / "project"
            workspace.mkdir()
            cfg = AgentConfig(backend="codex", model="test", max_context_tokens=8000)
            self.assertIsNone(context_window.native_context_override(cfg, workspace))
            (root / "config.toml").write_text("model_context_window = 12000\n")
            limit = context_window.native_context_override(cfg, workspace)
            self.assertEqual(limit, 8000)
            args, _ = build_invocation(cfg, "prompt", workspace, chat_reply=Path("reply.txt"), native_context_tokens=limit)
            self.assertIn("model_context_window=8000", args)
            self.assertIsNone(
                context_window.native_context_override(cfg.model_copy(update={"max_context_tokens": 13000}), workspace)
            )
            self.assertIsNone(
                context_window.native_context_override(cfg.model_copy(update={"max_context_tokens": None}), workspace)
            )
            (workspace / ".codex").mkdir()
            (workspace / ".codex" / "config.toml").write_text("model_context_window = 4000\n")
            self.assertIsNone(context_window.native_context_override(cfg, workspace))

    def test_claude_observes_only_a_recent_unambiguous_context_window(self):
        cfg = AgentConfig(backend="claude", model="context-fixture[1m]")
        self.addCleanup(context_window.remember_claude_context, cfg.model, None)
        event = {
            "subtype": "success",
            "is_error": False,
            "modelUsage": {"context-fixture": {"contextWindow": 6000}, "subagent": {"contextWindow": 5000}},
        }
        self.assertIsNone(context_window.context_window_tokens(cfg))
        self.assertIsNone(context_window.claude_result_context(event, "unmatched"))
        limit = context_window.claude_result_context(event, cfg.model)
        context_window.remember_claude_context(cfg.model, limit)
        self.assertEqual(context_window.context_window_tokens(cfg), 6000)
        self.assertIsNone(context_window.context_window_tokens(cfg.model_copy(update={"model": "other"})))
        with patch.object(context_window, "monotonic", return_value=context_window.monotonic() + 400):
            self.assertIsNone(context_window.context_window_tokens(cfg))

    def test_ollama_prefers_running_context_over_model_capacity(self):
        with (
            patch.object(context_window, "ollama_base_url", return_value="http://127.0.0.1:11434/v1"),
            patch.object(context_window.requests, "Session") as http,
        ):
            session = http.return_value.__enter__.return_value
            session.get.return_value.json.return_value = {"models": [{"name": "test:latest", "context_length": 4096}]}
            self.assertEqual(context_window._ollama_limit("test"), 4096)
            session.post.assert_not_called()
            session.get.return_value.json.return_value = {"models": []}
            model_info = {"general.architecture": "test", "test.context_length": 64000}
            session.post.return_value.json.return_value = {"model_info": model_info}
            self.assertIsNone(context_window._ollama_limit("test"))
            session.post.return_value.json.return_value["parameters"] = "temperature 0.6\nnum_ctx 8192"
            self.assertEqual(context_window._ollama_limit("test"), 8192)

    def test_opencode_distinguishes_provider_and_model_and_reserves_output(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, {"XDG_CACHE_HOME": temp, "XDG_CONFIG_HOME": temp}, clear=True),
        ):
            root = Path(temp) / "opencode"
            root.mkdir()
            (root / "models.json").write_text(
                json.dumps(
                    {
                        "a": {"models": {"variant": {"limit": {"context": 5000, "output": 1000}}}},
                        "b": {"models": {"variant": {"limit": {"context": 10000, "input": 2500}}}},
                    }
                )
            )
            self.assertEqual(
                context_window.context_window_tokens(AgentConfig(backend="opencode", model="a/variant#high")), 4000
            )
            self.assertEqual(context_window.context_window_tokens(AgentConfig(backend="opencode", model="b/variant")), 2500)
            self.assertIsNone(context_window.context_window_tokens(AgentConfig(backend="opencode", model="c/variant")))

    def test_budget_includes_instructions_context_and_latest_form_answers(self):
        last = {"role": "user", "content": "latest 日本語", "form_response": {"values": {"label": "choice"}}}
        template = "template"
        context = {"environment": "training"}
        base = format_prompt(template, context, [last])
        self.assertTrue(base.startswith(CHAT_INSTRUCTIONS))
        turns = [{"role": "user", "content": "old " * 3000}, {"role": "assistant", "content": "old reply"}, last]
        byte_count = len(base.encode("utf-8"))
        self.assertEqual(format_prompt(template, context, turns, budget_tokens=byte_count), base)
        self.assertIn('"answers": {"label": "choice"}', base)
        with self.assertRaises(InteractError) as error:
            format_prompt(template, context, turns, budget_tokens=byte_count - 1)
        self.assertEqual(error.exception.status, 422)

    def test_opencode_can_opt_in_to_native_memory_database(self):
        with patch.dict(os.environ, {"OPENCODE_DB": ":memory:"}, clear=True):
            self.assertEqual(provider_environment("opencode")["OPENCODE_DB"], ":memory:")
            self.assertEqual(provider_environment("opencode", repair=True)["OPENCODE_DB"], ":memory:")
            self.assertNotIn("OPENCODE_DB", provider_environment("codex"))

    def test_unattended_job_permissions(self):
        for backend in ("codex", "ollama", "claude", "gemini", "opencode", "custom"):
            with self.subTest(backend=backend):
                cfg = AgentConfig(backend=backend, binary="custom-agent", arguments="--prompt {template}")
                argv, _ = build_invocation(cfg, "job", ".", outcomes=True, unattended=True)
                chat, _ = build_invocation(cfg, "chat", ".", chat_reply=Path("reply"))
                if backend == "codex":
                    self.assertIn("--approve-for-me", argv)
                    self.assertNotIn("--sandbox", argv)
                    self.assertNotIn("--approve-for-me", chat)
                elif backend == "ollama":
                    self.assertEqual(argv[:4], ["codex", "--ask-for-approval", "never", "exec"])
                    self.assertEqual(argv[argv.index("--sandbox") + 1], "workspace-write")
                    self.assertNotIn("--ask-for-approval", chat)
                elif backend == "claude":
                    self.assertEqual(argv[argv.index("--permission-mode") + 1], "auto")
                    self.assertEqual(chat[chat.index("--permission-mode") + 1], "acceptEdits")
                elif backend == "gemini":
                    policy = Path(argv[argv.index("--policy") + 1])
                    (rule,) = tomllib.loads(policy.read_text())["rule"]
                    self.assertFalse(rule["interactive"])
                    self.assertEqual(rule["decision"], "allow")
                    self.assertEqual(
                        rule["commandPrefix"], ["simpletuner jobs get", "simpletuner jobs logs", "simpletuner jobs retry"]
                    )
                    self.assertNotIn("--policy", chat)
                elif backend == "opencode":
                    self.assertIn("--auto", argv)
                    self.assertNotIn("--auto", chat)
                else:
                    self.assertEqual(argv, ["custom-agent", "--prompt", "job"])

    def test_native_no_persistence_applies_to_repair_and_interact(self):
        for backend, flag in (("codex", "--ephemeral"), ("ollama", "--ephemeral"), ("claude", "--no-session-persistence")):
            with self.subTest(backend=backend):
                cfg = AgentConfig(backend=backend, model="model")
                for options in ({"outcomes": True}, {"chat_reply": Path("reply.txt")}):
                    argv, _ = build_invocation(cfg, "prompt", ".", **options)
                    self.assertIn(flag, argv)
                    self.assertIn("--model", argv)
                    self.assertFalse({"--resume", "--continue"} & set(argv))
