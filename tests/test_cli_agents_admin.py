import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import call, patch

from simpletuner.cli.agents_admin import add_admin_parsers


class AgentsAdminCliTests(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        add_admin_parsers(self.parser.add_subparsers(required=True))
        patcher = patch("simpletuner.cli.agents_admin.request")
        self.request = patcher.start()
        self.addCleanup(patcher.stop)
        self.template = {
            "id": "template one",
            "name": "Validation review",
            "description": "Review training.",
            "prompt": "Review {config_name}.",
            "enabled": True,
            "events": ["job.failed"],
            "threshold": 2,
            "builtin": False,
        }

    def cli(self, *argv):
        args = self.parser.parse_args(argv)
        with redirect_stdout(io.StringIO()) as output:
            args.func(args)
        return output.getvalue()

    def test_config_update_preserves_every_unspecified_writable_field(self):
        config = {
            "enabled": True,
            "backend": "custom",
            "model": "example",
            "max_context_tokens": 100,
            "instruction_dirs": "/workspace/instructions",
            "binary": "/usr/bin/agent",
            "arguments": "--prompt={template}",
            "api_url": "https://example.test",
            "log_retention_jobs": 20,
        }
        self.request.side_effect = [{**config, "backend_ready": True, "install": {}}, config]
        self.cli("config", "set", "--no-enabled", "--model", "", "--auto-context-tokens")
        self.assertEqual(
            self.request.call_args_list,
            [
                call("GET", "/config"),
                call("PUT", "/config", {**config, "enabled": False, "model": "", "max_context_tokens": None}),
            ],
        )

    def test_launcher_only_sends_writable_fields(self):
        self.request.side_effect = [
            {"visible": True, "destination": "interact", "backend_ready": True},
            {"visible": False, "destination": "interact", "backend_ready": True},
        ]
        self.cli("config", "launcher", "--no-visible")
        self.request.assert_called_with("PUT", "/launcher", {"visible": False, "destination": "interact"})

    def test_models_text_and_json(self):
        self.request.return_value = {"models": ["example:latest"]}
        self.assertEqual(self.cli("config", "models"), "example:latest\n")
        self.assertEqual(json.loads(self.cli("config", "models", "--json")), self.request.return_value)
        self.request.assert_called_with("GET", "/ollama/models")

    def test_read_only_commands_and_delete(self):
        self.request.return_value = {"templates": [self.template]}
        self.assertEqual(self.cli("templates", "list"), "template one\tValidation review\n")
        self.assertEqual(json.loads(self.cli("templates", "show", self.template["id"])), self.template)
        self.request.return_value = {"success": True}
        self.assertEqual(json.loads(self.cli("templates", "delete", self.template["id"])), {"success": True})
        self.request.assert_called_with("DELETE", "/templates/template%20one")

    def test_create_utf8_prompt_with_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "prompt.txt"
            path.write_text("Vérifier {job_id}.", encoding="utf-8")
            self.request.return_value = self.template
            self.cli(
                "templates",
                "create",
                str(path),
                "--name",
                "Diagnostics",
                "--description",
                "Troubleshoot",
                "--enabled",
                "--event",
                "job.failed",
                "--threshold",
                "5",
            )
        self.request.assert_called_once_with(
            "POST",
            "/templates",
            {
                "name": "Diagnostics",
                "description": "Troubleshoot",
                "prompt": "Vérifier {job_id}.",
                "enabled": True,
                "events": ["job.failed"],
                "threshold": 5,
            },
        )

    def test_export_create_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "template.json"
            self.request.return_value = {"templates": [self.template]}
            self.cli("templates", "export", self.template["id"], "-o", str(path))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), self.template)
            self.request.return_value = {**self.template, "id": "new-id"}
            self.cli("templates", "create", str(path))
        self.request.assert_called_with("POST", "/templates", {k: v for k, v in self.template.items() if k != "id"})

    def test_update_prompt_preserves_existing_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "prompt.txt"
            path.write_text("Réviser {job_id}.\n", encoding="utf-8")
            self.request.side_effect = [{"templates": [self.template]}, self.template]
            self.cli("templates", "update", self.template["id"], str(path))
        payload = {**self.template, "prompt": "Réviser {job_id}.\n"}
        del payload["id"]
        self.request.assert_called_with("PUT", "/templates/template%20one", payload)

    def test_set_triggers_with_threshold_and_repeatable_events(self):
        self.request.side_effect = [{"templates": [self.template]}, self.template]
        self.cli(
            "templates",
            "triggers",
            self.template["id"],
            "--event",
            "job.failed",
            "--event",
            "job.completed",
            "--threshold",
            "3",
        )
        self.assertEqual(self.request.call_args.args[2]["events"], ["job.failed", "job.completed"])
        self.assertEqual(self.request.call_args.args[2]["threshold"], 3)

    def test_failure_threshold_uses_dedicated_patch(self):
        self.request.side_effect = [{"templates": [self.template]}, self.template]
        self.cli("templates", "triggers", self.template["id"], "--threshold", "3")
        self.request.assert_called_with(
            "PATCH", "/templates/template%20one/failure-trigger", {"enabled": True, "threshold": 3}
        )

    def test_disabled_triggers_can_clear_all_events(self):
        self.request.side_effect = [{"templates": [self.template]}, self.template]
        self.cli("templates", "triggers", self.template["id"], "--no-enabled", "--clear-events")
        self.assertEqual(self.request.call_args.args[2]["events"], [])
        self.assertFalse(self.request.call_args.args[2]["enabled"])

    def test_render_outputs_only_prompt_by_default_and_omits_unspecified_job(self):
        self.request.return_value = {"prompt": "Rendered.", "environment": "test"}
        self.assertEqual(self.cli("templates", "render", self.template["id"], "--env", "test"), "Rendered.\n")
        self.request.assert_called_once_with("POST", "/templates/template%20one/render", {"environment": "test"})

    def test_render_json_accepts_job(self):
        self.request.return_value = {"prompt": "Rendered.", "environment": "test", "job_id": "job"}
        self.assertEqual(
            json.loads(self.cli("templates", "render", self.template["id"], "--env", "test", "--job", "job", "--json")),
            self.request.return_value,
        )
        self.request.assert_called_once_with(
            "POST", "/templates/template%20one/render", {"environment": "test", "job_id": "job"}
        )

    def test_missing_template_is_an_error(self):
        self.request.return_value = {"templates": []}
        with self.assertRaisesRegex(ValueError, "Template not found"):
            self.cli("templates", "show", "missing")
