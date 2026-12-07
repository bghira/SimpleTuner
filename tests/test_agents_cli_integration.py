"""Exercise the installed CLI entry point against an isolated Agents API and harness."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import uvicorn
from fastapi import FastAPI, HTTPException, Request

from simpletuner.cli import agents_client
from simpletuner.simpletuner_sdk.server.routes import fields
from simpletuner.simpletuner_sdk.server.routes.agents import agent_admin, router
from simpletuner.simpletuner_sdk.server.services.agents.interact import InteractStore
from simpletuner.simpletuner_sdk.server.services.agents.store import AgentStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import AuthContext
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository


class AgentsCLIIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        app = FastAPI()
        for cls in (JobRepository, AgentStore, InteractStore):
            cls.reset_instance()
            self.addCleanup(cls.reset_instance)
        db = self.root / "jobs.db"
        JobRepository(db)
        app.state.agent_store = AgentStore(db)
        app.state.agent_interact_store = InteractStore(db)
        app.include_router(router)
        app.include_router(fields.router)

        def authenticate(request: Request):
            if request.headers.get("X-API-Key") != "cli-test-key":
                raise HTTPException(401, "Authentication required")
            user = User(id=1, email="admin@example.com", username="admin", is_admin=True)
            return AuthContext(user=user, is_authenticated=True, session_id="fixture")

        app.dependency_overrides[agent_admin] = authenticate
        app.dependency_overrides[fields.get_current_user] = authenticate
        sock = self.enterContext(socket.socket())
        sock.bind(("127.0.0.1", 0))
        self.env = {
            **os.environ,
            "SIMPLETUNER_HOST": "127.0.0.1",
            "SIMPLETUNER_PORT": str(sock.getsockname()[1]),
            "SIMPLETUNER_API_KEY": "cli-test-key",
            "SIMPLETUNER_SSL_ENABLED": "false",
        }
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off", ws="none"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(setattr, server, "should_exit", True)
        deadline = time.monotonic() + 5
        while not server.started:
            if time.monotonic() > deadline or not thread.is_alive():
                self.fail("Fixture API failed to start")
            time.sleep(0.01)

    def cli(self, *args, stdin=None, code=0):
        entry = Path(__file__).resolve().parents[1] / "st_cli.py"
        result = subprocess.run(
            [sys.executable, str(entry), "agents", *args],
            env=self.env,
            input=stdin or "",
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, code, result.stderr)
        return result.stdout

    def test_terminal_search_with_real_field_metadata(self):
        with patch.dict(os.environ, self.env):
            result = agents_client.search_parameters("learning_rate")
        self.assertIn("learning_rate", [field["name"] for field in result["results"]])

    def test_config_template_and_conversation_round_trip(self):
        self.assertIn("interact", self.cli())
        self.cli("interact", "--prompt", "hello", code=1)
        harness = self.root / "harness.py"
        harness.write_text(
            "import json, sys\n"
            "turn = json.loads(sys.argv[1].split('\\n\\n', 1)[1])\n"
            "assert 'Inspect {config_name}' == turn['template']\n"
            "print(json.dumps({'reply': 'turns=' + str(len(turn['messages'])), 'action': None}))\n",
            encoding="utf-8",
        )
        settings = json.loads(
            self.cli(
                "config",
                "set",
                "--enabled",
                "--backend",
                "custom",
                "--binary",
                sys.executable,
                "--arguments",
                f'"{harness}" "{{template}}"',
            )
        )
        self.assertTrue(settings["backend_ready"])
        prompt = self.root / "diagnose.txt"
        prompt.write_text("Inspect {config_name}", encoding="utf-8")
        saved = json.loads(self.cli("templates", "create", str(prompt), "--name", "Diagnosis"))
        template_id = saved["id"]
        exported = self.root / "template.json"
        self.cli("templates", "export", template_id, "--output", str(exported))
        self.cli("templates", "update", template_id, str(exported), "--description", "Operator template")
        rendered = self.cli("templates", "render", template_id, "--env", "demo")
        self.assertIn("Inspect demo", rendered)
        self.assertIn("last_context", rendered)
        first = json.loads(self.cli("interact", "--template", template_id, "--prompt", "hello", "--json"))
        self.assertEqual(first["reply"], "turns=1")
        session = first["session_id"]
        resumed = json.loads(
            self.cli(
                "interact", "--session", session, "--revision", first["revision"], "--stdin", "--json", stdin="follow up"
            )
        )
        self.assertEqual(resumed["reply"], "turns=3")
        self.cli("interact", "--session", session, "--rename", "New title")
        history = json.loads(self.cli("interact", "--session", session, "--history", "--json"))
        self.assertEqual(history["title"], "New title")
        self.assertEqual(len(history["messages"]), 4)
        self.cli("interact", "--session", session, "--revision", first["revision"], "--rewind", "0", code=1)
        self.assertEqual(json.loads(self.cli("runs", "list"))["runs"], [])
