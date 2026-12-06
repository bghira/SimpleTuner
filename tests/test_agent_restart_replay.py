"""A detached external agent can reauthenticate and replay after a web-process restart."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.services.agents.store import AgentStore
from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import AuthProvider
from simpletuner.simpletuner_sdk.server.services.cloud.auth.stores.base import BaseAuthStore
from simpletuner.simpletuner_sdk.server.services.cloud.auth.user_store import UserStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository

SERVER = """\
import sys

import uvicorn
from simpletuner.simpletuner_sdk.server.app import create_app

port = int(sys.argv[1])
app = create_app()
app.state.remote_access_origin = f"http://127.0.0.1:{port}"
app.state.remote_access_auth_required = True
uvicorn.run(app, host="127.0.0.1", port=port, access_log=False, timeout_graceful_shutdown=2)
"""

CLIENT = """\
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

root = Path(sys.argv[1])
origin = os.environ["SIMPLETUNER_AGENT_API_URL"]
token = os.environ["SIMPLETUNER_AGENT_CREDENTIAL"]
revision = "1" * 40
opener = build_opener(ProxyHandler({}))

def request(path, body=None):
    headers = {"X-API-Key": token}
    if body is not None:
        headers["Content-Type"] = "application/json"
    data = json.dumps(body).encode() if body is not None else None
    with opener.open(Request(origin + path, data=data, headers=headers), timeout=0.75) as response:
        return json.load(response)

original = "/api/cloud/jobs/original"
assert request(original)["job"]["job_id"] == "original"
(root / "connected").write_text(str(os.getpid()))

outage_seen = False
deadline = time.monotonic() + 50
while time.monotonic() < deadline and not (root / "abort").exists():
    try:
        job = request(original)
    except HTTPError:
        raise
    except (URLError, OSError):
        if not outage_seen:
            (root / "offline").touch()
        outage_seen = True
    else:
        if outage_seen:
            command = next(line for line in sys.argv[2].splitlines() if line.startswith("simpletuner jobs retry "))
            args = [revision if arg == "$FIX_SHA" else arg for arg in shlex.split(command)[1:]]
            result = subprocess.run([sys.executable, "-m", "simpletuner", *args], capture_output=True, timeout=20)
            assert result.returncode == 0, result.stderr.decode()
            first = json.loads(result.stdout)
            second = request(original + "/retry", {"require_revision": revision})
            assert first["job_id"] == second["job_id"]
            assert request("/api/cloud/jobs/" + first["job_id"])["job"]["job_id"] == first["job_id"]
            try:
                request("/api/cloud/jobs/unrelated/retry", {"require_revision": revision})
            except HTTPError as exc:
                assert exc.code == 403
            else:
                raise AssertionError("Unrelated retry unexpectedly allowed")
            print(f"Retried original as {first['job_id']} from PID {os.getpid()}", flush=True)
            print(json.dumps(dict(
                version=1, run_id=args[args.index("--idempotency-key") + 1], status="blocked",
                summary="Replay is queued on an offline worker.", original_failure_passed=False,
                last_context="The replay survived the server restart. Check the worker next.",
                pull_request=None, commit=revision,
            )), flush=True)
            break
    time.sleep(0.1)
else:
    raise RuntimeError("Restart or cleanup deadline reached")
"""


class AgentRestartReplayTests(unittest.TestCase):
    def run_until(self, predicate, hint, *, timeout=30, server=None):
        cutoff = time.monotonic() + timeout
        while time.monotonic() < cutoff:
            outcome = predicate()
            if outcome:
                return outcome
            if server is not None and server.poll() is not None:
                break
            time.sleep(0.1)
        output = self.log_path.read_text(errors="replace")[-8000:]
        runs = [self.agents.run(row["id"]) for row in self.agents.runs()]
        self.fail(f"{hint}\nRuns: {runs}\nServer log:\n{output}")

    @staticmethod
    def stop(process):
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)

    def test_same_external_agent_replays_over_http_after_orchestrator_restart(self):
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.enterContext(patch.object(BaseAuthStore, "_instances", {}))
        self.enterContext(patch.object(UserStore, "_instance", None))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        state = root / "state"
        db_path = state / "cloud" / "jobs.db"
        db_path.parent.mkdir(parents=True)
        self.log_path = root / "server.log"
        self.log_path.touch()
        client_path = root / "external_agent.py"
        client_path.write_text(dedent(CLIENT))

        jobs = JobRepository(db_path)
        self.agents = AgentStore(db_path)

        async def seed_offline_worker():
            owner = await UserStore(db_path).create_user(
                "owner@example.invalid", "owner", auth_provider=AuthProvider.OIDC, external_id="disposable-owner"
            )
            worker_repo = WorkerRepository(state / "cloud" / "workers.db")
            await worker_repo.create_worker(
                Worker("offline-worker", "Offline Worker", WorkerType.PERSISTENT, WorkerStatus.OFFLINE, "unused", owner.id)
            )
            return owner.id

        owner_id = asyncio.run(seed_offline_worker())
        metadata = {
            "config": {"output_dir": "fixture-output"},
            "dataloader": [{"id": "fixture-dataset"}],
            "target": "worker",
            "worker_id": "offline-worker",
            "worker_launch": {"workers": ["offline-worker"], "gpu_ids": [[0]]},
            "launch_inputs": {
                "offline-worker": {
                    "config_sha256": "2" * 64,
                    "dataset_sha256": "3" * 64,
                    "checkpoint_kind": "none",
                }
            },
        }
        with jobs.transaction() as db:
            db.execute(
                """INSERT INTO jobs(job_id,job_type,provider,status,config_name,created_at,user_id,metadata)
                   VALUES('original','local','worker','failed','example','2026-01-01',?,?)""",
                (owner_id, json.dumps(metadata)),
            )
        self.agents.save_config(
            AgentConfig(
                enabled=True,
                backend="custom",
                binary=sys.executable,
                arguments=f'"{client_path}" "{root}" "{{template}}"',
            )
        )

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        checkout = Path(__file__).resolve().parent.parent
        env = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT") if name in os.environ}
        env.update(
            SIMPLETUNER_STATE_DIR=str(state),
            SIMPLETUNER_CONFIG_DIR=str(state),
            SIMPLETUNER_AVATARS_DIR=str(root / "avatars"),
            PYTHONPATH=str(checkout),
        )

        def start():
            with self.log_path.open("ab") as log:
                process = subprocess.Popen(
                    [sys.executable, "-c", SERVER, str(port)],
                    cwd=root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            self.addCleanup(self.stop, process)
            return process

        def published_listener_is_ready():
            opener = build_opener(ProxyHandler({}))
            try:
                opener.open(f"http://127.0.0.1:{port}/api/cloud/jobs/original", timeout=0.5)
            except URLError as exc:
                return getattr(exc, "code", None) == 401
            return False

        first_process = start()
        self.run_until(
            published_listener_is_ready, "First server did not publish its authenticated listener", server=first_process
        )
        run = self.agents.manual("job-repair", "original")

        def stop_agent():
            (root / "abort").touch()
            deadline = time.monotonic() + 5
            while self.agents.run(run["id"])["status"] == "running" and time.monotonic() < deadline:
                time.sleep(0.1)

        self.addCleanup(stop_agent)
        connected = root / "connected"
        original_pid = self.run_until(
            lambda: connected.read_text() if connected.exists() else None,
            "Agent did not authenticate before restart",
            server=first_process,
        )

        self.stop(first_process)
        self.run_until((root / "offline").exists, "Agent never observed the listener go offline")
        self.assertEqual(self.agents.run(run["id"])["status"], "running")
        second_process = start()
        self.assertNotEqual(first_process.pid, second_process.pid)

        def result():
            record = self.agents.run(run["id"])
            return record if record["status"] in {"completed", "failed"} else None

        finished = self.run_until(result, "The original agent did not finish replay after restart", server=second_process)
        self.assertEqual(finished["status"], "failed", finished["output"])
        self.assertEqual(finished["outcome"]["status"], "blocked")
        self.assertFalse(finished["outcome"]["original_failure_passed"])
        self.assertIn(f"from PID {original_pid}", finished["output"])
        with jobs.transaction() as db:
            children = db.execute(
                "SELECT status,user_id,metadata,error_message FROM jobs WHERE json_extract(metadata,'$.parent_job_id')='original'"
            ).fetchall()
        self.assertEqual(len(children), 1)
        self.assertEqual(
            (children[0]["status"], children[0]["user_id"]), ("pending", owner_id), children[0]["error_message"]
        )
        replay = json.loads(children[0]["metadata"])
        self.assertEqual(replay["required_worker_revision"], "1" * 40)
        self.assertEqual(replay["agent_run_id"], run["id"])
