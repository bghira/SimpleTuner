import argparse
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from simpletuner.cli import agents_interact, agents_tui
from simpletuner.cli.cloud.api import CloudAPIError


class InteractCommandTests(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        agents_interact.add_interact_parser(self.parser.add_subparsers(required=True))

    def run_command(self, *argv, stdin=""):
        args = self.parser.parse_args(["interact", *argv])
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdin", io.StringIO(stdin)), redirect_stdout(out), redirect_stderr(err):
            code = args.func(args)
        return code, out.getvalue(), err.getvalue()

    def test_one_shot_and_progress_emit_separate_channels(self):
        result = {"session_id": "session", "revision": "new", "reply": "Example", "action": None}

        def turn(payload, status):
            status("thinking")
            self.assertEqual(
                payload,
                {
                    "message": "Train",
                    "session_id": "session",
                    "revision": "old",
                    "environment": "demo",
                    "include_datasets": True,
                },
            )
            return result

        with patch.object(agents_interact, "stream_turn", side_effect=turn):
            code, out, err = self.run_command(
                "--json", "--session", "session", "--revision", "old", "--env", "demo", "--include-datasets", stdin=" Train "
            )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), result)
        self.assertEqual(err, "thinking\n")

    def test_form_turn_sends_typed_answers_and_client_receipts(self):
        response = {"form_id": "form", "values": {"steps": 5}}
        receipt = {"requested": "demo", "active": "demo", "outcome": "switched"}
        result = {"session_id": "session", "revision": "new", "reply": "Done", "action": None}
        with patch.object(agents_interact, "stream_turn", return_value=result) as mocked:
            code, _, _ = self.run_command(
                "--session", "session", "--form-response", json.dumps(response), "--switch-result", json.dumps(receipt)
            )
        self.assertEqual(code, 0)
        self.assertEqual(
            mocked.call_args.args[0],
            {"session_id": "session", "include_datasets": False, "form_response": response, "switch_result": receipt},
        )

    def test_unsaved_edits_is_an_explicit_single_turn_hint(self):
        result = {"session_id": "session", "revision": "new", "reply": "Example", "action": None}
        with patch.object(agents_interact, "stream_turn", return_value=result) as turn:
            code, _, err = self.run_command("--prompt", "Status", "--unsaved-edits")
            self.assertEqual(code, 1)
            self.assertIn("--env", err)
            turn.assert_not_called()
            code, _, _ = self.run_command("--prompt", "Status", "--env", "demo", "--unsaved-edits")
            self.assertEqual(code, 0)
            self.assertTrue(turn.call_args.args[0]["unsaved_edits"])

    def test_edit_fetches_revision_if_not_presented(self):
        data = {"messages": [], "revision": "revision"}
        with patch.object(agents_interact, "request", return_value=data) as mocked:
            code, out, _ = self.run_command("--session", "session", "--edit", "0", "--prompt", "new message", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), data)
        self.assertEqual(
            mocked.call_args_list[1].args,
            (
                "PATCH",
                "/interact/session",
                {"operation": "edit", "index": 0, "content": "new message", "revision": "revision"},
            ),
        )

    def test_wait_fetches_until_conversation_resumes(self):
        start = {"wait": {"event": "validation_completed", "job_id": "job"}, "messages": [], "revision": "one"}
        end = {"wait": None, "messages": [], "revision": "two"}
        with patch.object(agents_interact, "history", side_effect=[start, end]), patch.object(agents_interact, "sleep"):
            code, out, err = self.run_command("--session", "session", "--wait", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), end)
        self.assertIn("validation_completed", err)

    def test_no_tty_and_no_prompt_explains_options(self):
        with patch.object(agents_interact, "stream_turn") as mocked:
            code, out, err = self.run_command()
        self.assertEqual(code, 1)
        self.assertFalse(out)
        self.assertIn("--prompt", err)
        mocked.assert_not_called()

    def test_server_error_has_no_json_result(self):
        with patch.object(agents_interact, "stream_turn", side_effect=CloudAPIError("Conversation changed.", 409)):
            code, out, err = self.run_command("--prompt", "Status", "--json")
        self.assertEqual(code, 1)
        self.assertFalse(out)
        self.assertIn("Conversation changed.", err)


class TerminalChatTests(unittest.TestCase):
    def setUp(self):
        args = argparse.Namespace(session=None, revision=None, environment="old", template=None, include_datasets=False)
        self.chat = agents_tui.Chat(args)

        class ImmediateThread:
            def __init__(self, *, target, daemon):
                self.target = target

            def start(self):
                self.target()

        self.enterContext(patch.object(agents_tui, "Thread", ImmediateThread))

    def load_action(self, action):
        self.chat.session = "session"
        self.chat.load({"messages": [{"role": "assistant", "content": "Example", "action": action}], "revision": "one"})

    def test_switch_is_opt_in_and_changes_only_context(self):
        self.load_action({"type": "switch_environment", "environment": "new"})
        with patch.object(agents_tui, "list_environments", return_value={"configs": [{"name": "new"}]}) as listing:
            self.assertEqual(self.chat.environment, "old")
            self.assertEqual(self.chat.receipt, {})
            self.chat.command("/switch", "")
            self.chat.receive()
            listing.assert_called_once_with()
        self.assertEqual(self.chat.environment, "new")
        self.assertEqual(self.chat.receipt, {"switch_result": {"requested": "new", "active": "new", "outcome": "switched"}})

    def test_unavailable_switch_reports_unchanged_context(self):
        self.load_action({"type": "switch_environment", "environment": "missing"})
        with patch.object(agents_tui, "list_environments", return_value={"configs": []}):
            self.chat.command("/switch", "")
            self.chat.receive()
        self.assertEqual(self.chat.environment, "old")
        self.assertEqual(
            self.chat.receipt, {"switch_result": {"requested": "missing", "active": "old", "outcome": "unavailable"}}
        )

    def test_single_lookup_result_selects_and_displays_details(self):
        self.load_action({"type": "parameter_search", "query": "batch"})
        field = {
            "name": "train_batch_size",
            "arg_name": None,
            "ui_label": "Batch size",
            "tab": "Training",
            "help_text": "Training batch size.",
        }
        with patch.object(agents_tui, "search_parameters", return_value={"count": 1, "results": [field]}) as search:
            self.chat.command("/lookup", "")
            self.chat.receive()
            search.assert_called_once_with("batch")
        self.assertIn("train_batch_size", "\n".join(self.chat.note))
        self.assertIn("Training batch size.", "\n".join(self.chat.note))
        self.assertEqual(self.chat.receipt, {"parameter_search_result": {"query": "batch", "outcome": "selected"}})

    def test_fill_uses_pending_form_and_updates_history(self):
        field = {"id": "steps", "label": "Steps", "required": True, "type": "number"}
        self.load_action({"type": "request_form", "title": "Settings", "form_id": "form", "fields": [field]})
        self.chat.command("/fill", "")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.chat.fill("NaN")
        result = {
            "session_id": "session",
            "revision": "two",
            "reply": "Done",
            "action": None,
            "retained_messages": 3,
            "user_message": {"role": "user", "content": "Submitted form"},
        }
        with patch.object(agents_tui, "stream_turn", return_value=result) as turn:
            self.chat.fill("12")
            self.chat.receive()
        self.assertEqual(turn.call_args.args[0]["form_response"], {"form_id": "form", "values": {"steps": 12}})
        self.assertEqual(turn.call_args.args[0]["revision"], "one")
        self.assertEqual(self.chat.revision, "two")
        self.assertIsNone(self.chat.form)
        self.assertEqual(self.chat.messages[-1]["content"], "Done")

    def test_browse_pagination_uses_server_cursor(self):
        self.load_action({"type": "request_form", "form_id": "form", "fields": []})
        page = {"currentPath": "/data", "directories": [], "files": [], "nextCursor": "cursor"}
        with patch.object(agents_tui, "browse_form", return_value=page) as browse:
            self.chat.command("/browse", "images /dataset with spaces")
            self.chat.receive()
            self.chat.command("/more", "")
            self.chat.receive()
        self.assertEqual(browse.call_args.args, ("session", "form", "images", "/dataset with spaces", "cursor"))
