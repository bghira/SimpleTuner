import asyncio
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from simpletuner.simpletuner_sdk.server.services.agents import interact
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from tests import test_agent_interact as chat_tests

FORM = {
    "type": "request_form",
    "title": "Training choices",
    "fields": [
        {"id": "subject", "label": "Subject", "type": "text", "required": True},
        {"id": "rank", "label": "Network rank", "type": "number", "required": True},
        {"id": "kind", "label": "Dataset kind", "type": "select", "required": True, "options": ["image", "video"]},
        {"id": "folder", "label": "Dataset folder", "type": "dataset_path", "required": False, "backend_id": "source"},
    ],
}


class AgentInteractFormsTest(unittest.TestCase):
    setUp = chat_tests.AgentInteractTest.setUp
    configure = chat_tests.AgentInteractTest.configure

    def open_form(self):
        self.configure(f"print({json.dumps({'reply': 'Tell me more', 'action': FORM})!r})")
        response = self.client.post(self.url, json={"message": "Help me pick settings"})
        self.assertEqual(response.status_code, 200, response.json())
        data = response.json()
        return data["session_id"], data["action"]

    def turn_payload(self, session_id, action, values):
        return {"session_id": session_id, "form_response": {"form_id": action["form_id"], "values": values}}

    def test_form_persists_and_sends_labeled_answers_not_actions_to_cli(self):
        session_id, action = self.open_form()
        self.assertRegex(action["form_id"], r"^[a-f0-9]{32}$")
        self.assertNotIn("backend_id", action["fields"][-1])
        persisted = self.client.get(f"{self.url}/{session_id}").json()["messages"][-1]
        self.assertEqual(persisted, {"role": "assistant", "content": "Tell me more", "action": action})

        self.configure(
            """import json, sys
prompt = json.loads(sys.argv[1].split("\\n\\n", 1)[1])
messages = prompt["messages"]
assert [message["role"] for message in messages] == ["user", "assistant", "user"]
assert all(set(message) == {"role", "content"} for message in messages[:-1])
assert set(messages[-1]) == {"role", "content", "answers"}
assert messages[-1]["answers"] == {"subject": "fox", "rank": 16, "kind": "image"}
assert 'Subject: "fox"' in messages[-1]["content"]
assert 'Network rank: 16' in messages[-1]["content"]
assert 'Dataset kind: "image"' in messages[-1]["content"]
print("All set")
"""
        )
        values = {"subject": "fox", "rank": 16, "kind": "image"}
        payload = self.turn_payload(session_id, action, values)
        answer = self.client.post(self.url, json=payload)
        self.assertEqual(answer.status_code, 200, answer.json())
        self.assertEqual(answer.json()["reply"], "All set")
        history = self.client.get(f"{self.url}/{session_id}").json()["messages"]
        self.assertEqual(history[-2], answer.json()["user_message"])
        self.assertEqual(history[-2]["form_response"], {"form_id": action["form_id"], "values": values})
        self.assertEqual(self.client.post(self.url, json=payload).status_code, 409)

    def test_form_requires_own_current_session_and_typed_values(self):
        session_id, action = self.open_form()
        values = {"subject": "fox", "rank": 16, "kind": "image"}
        valid = self.turn_payload(session_id, action, values)
        for invalid in (
            {},
            {**values, "subject": "   "},
            {**values, "rank": True},
            {**values, "rank": "16"},
            {**values, "kind": "Image"},
            {**values, "extra": "surprise"},
            {**values, "folder": 5},
            {**values, "subject": "a" * 2049},
        ):
            with self.subTest(invalid=str(invalid)[:80]):
                response = self.client.post(self.url, json=self.turn_payload(session_id, action, invalid))
                self.assertEqual(response.status_code, 422, response.json())
        self.assertEqual(self.client.post(self.url, json={**valid, "message": "also text"}).status_code, 422)
        self.assertEqual(self.client.post(self.url, json={"form_response": valid["form_response"]}).status_code, 422)

        owner = self.user
        self.user = User(id=2, email="other@example.com", username="other", is_admin=True)
        self.assertEqual(self.client.post(self.url, json=valid).status_code, 404)
        self.user = owner
        self.configure("print('Ordinary reply')")
        follow_up = self.client.post(self.url, json={"session_id": session_id, "message": "Never mind"})
        self.assertEqual(follow_up.status_code, 200, follow_up.json())
        self.assertEqual(self.client.post(self.url, json=valid).status_code, 409)

    def test_form_response_uses_lease_and_failed_turn_can_retry(self):
        session_id, action = self.open_form()
        payload = self.turn_payload(session_id, action, {"subject": "fox", "rank": 16, "kind": "image"})
        started, release = threading.Event(), threading.Event()

        async def held_turn(*args, **kwargs):
            started.set()
            await asyncio.to_thread(release.wait, 5)
            raise interact.InteractError(502, "CLI failed")

        with patch("simpletuner.simpletuner_sdk.server.routes.agents.ask_cli", held_turn), ThreadPoolExecutor() as pool:
            turn = pool.submit(self.client.post, self.url, json=payload)
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(self.client.post(self.url, json=payload).status_code, 409)
            finally:
                release.set()
            self.assertEqual(turn.result(timeout=5).status_code, 502)
        self.configure("print('All set')")
        self.assertEqual(self.client.post(self.url, json=payload).status_code, 200)

    def test_opted_in_paths_use_captured_backend_scope_without_replaying_environment(self):
        self.configure(f"print({json.dumps({'reply': 'Which directory?', 'action': FORM})!r})")
        context = {
            "environment": "original",
            "datasets": [{"id": "source", "can_browse": True}],
            "dataset_scopes": {"source": "original-scope"},
        }
        with patch("simpletuner.simpletuner_sdk.server.routes.agents.environment_context", return_value=context.copy()):
            response = self.client.post(
                self.url, json={"message": "Find my data", "environment": "original", "include_datasets": True}
            )
        self.assertEqual(response.status_code, 200, response.json())
        session_id, action = response.json()["session_id"], response.json()["action"]
        self.assertEqual(action["fields"][-1]["backend_id"], "source")
        self.assertNotIn("original-scope", response.text)
        self.assertNotIn("original-scope", self.client.get(f"{self.url}/{session_id}").text)
        self.configure(
            """import json, sys
prompt = json.loads(sys.argv[1].split("\\n\\n", 1)[1])
assert prompt["environment_context"] is None
assert '/dataset/chosen' in prompt["messages"][-1]["content"]
print("Thanks")
"""
        )
        values = {"subject": "fox", "rank": 16, "kind": "image", "folder": "chosen"}
        with patch(
            "simpletuner.simpletuner_sdk.server.services.agents.interact_datasets.validate_dataset_path",
            return_value="/dataset/chosen",
        ) as validate_path:
            answer = self.client.post(self.url, json=self.turn_payload(session_id, action, values))
        validate_path.assert_called_once_with("original", "source", "chosen", scope="original-scope")
        self.assertEqual(answer.status_code, 200, answer.json())
        self.assertEqual(answer.json()["user_message"]["form_response"]["values"]["folder"], "/dataset/chosen")

    def test_untrusted_form_definitions_are_ignored(self):
        text_field = FORM["fields"][0]
        for invalid in (
            {**FORM, "form_id": "0" * 32},
            {**FORM, "url": "https://example.com"},
            {**FORM, "fields": [text_field] * 2},
            {**FORM, "fields": [text_field] * 9},
            {**FORM, "fields": [{**text_field, "id": "__proto__"}]},
            {**FORM, "fields": [{**text_field, "type": "script"}]},
            {**FORM, "fields": [{**text_field, "required": "yes"}]},
            {**FORM, "fields": [{**text_field, "type": "select"}]},
            {**FORM, "fields": [{**text_field, "type": "select", "options": ["one", "one"]}]},
            {**FORM, "fields": [{**text_field, "oninput": "js()"}]},
        ):
            with self.subTest(invalid=invalid):
                raw = json.dumps({"reply": "Safe reply", "action": invalid})
                self.assertEqual(interact.parse_reply(raw), ("Safe reply", None))
