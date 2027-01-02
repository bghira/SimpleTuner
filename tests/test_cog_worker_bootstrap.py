"""Check that the Cog entrypoint selects the standard remote worker runtime."""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import runpy
import shutil
import signal
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.machinery import PathFinder
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch


def predict(predictor, **inputs):
    """Apply the declared Cog Input defaults, as the prediction server does."""
    defaults = {
        name: parameter.default.default for name, parameter in inspect.signature(predictor.predict).parameters.items()
    }
    return predictor.predict(**(defaults | inputs))


@unittest.skipUnless(importlib.util.find_spec("cog"), "Cog SDK is optional outside Cog builds")
class CogWorkerBootstrapTests(unittest.TestCase):
    def test_predictor_and_worker_use_the_packaged_source(self):
        with TemporaryDirectory() as directory, patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ):
            root = Path(directory).resolve()
            entrypoint = root / "predict.py"
            shutil.copyfile(Path(__file__).resolve().parents[1] / "predict.py", entrypoint)
            for source in (root, root / "SimpleTuner"):
                package = source / "simpletuner"
                package.mkdir(parents=True, exist_ok=True)
                (package / "__init__.py").touch()

            sys.path.insert(0, str(root))
            predictor = runpy.run_path(str(entrypoint))["Predictor"]
            with patch("subprocess.Popen") as spawn:
                spawn.return_value.wait.return_value = 0
                predictor._run_worker("https://orchestrator.example", "test-token", None, None)

            self.assertEqual(spawn.call_args.kwargs["env"]["SIMPLETUNER_COG_WORKER"], "1")
            worker_path = spawn.call_args.kwargs["env"]["PYTHONPATH"].split(os.pathsep)
            for name, path in (("predictor", sys.path), ("worker", worker_path)):
                with self.subTest(name=name):
                    spec = PathFinder.find_spec("simpletuner", path)
                    self.assertEqual(Path(spec.origin), root / "simpletuner" / "__init__.py")

    def test_worker_bootstrap_does_not_initialize_training(self):
        script = """
import os, sys
from unittest.mock import patch
from predict import Predictor

predictor = Predictor()
predictor.setup()
with patch("subprocess.Popen") as spawn:
    spawn.return_value.wait.return_value = 0
    predictor._run_worker("https://orchestrator.example", "test-token", None, None)
    assert spawn.call_args.kwargs["env"]["SIMPLETUNER_SKIP_TORCH"] == "1"
assert "SIMPLETUNER_SKIP_TORCH" not in os.environ
assert not {"simpletuner.cog", "torch", "diffusers"}.intersection(sys.modules)
"""
        env = os.environ.copy()
        env.pop("SIMPLETUNER_SKIP_TORCH", None)
        subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1], env=env, check=True)

    def test_worker_mode_and_validation(self):
        from cog import Secret

        from predict import Predictor

        predictor = Predictor()
        with patch.object(predictor, "_run_worker", return_value="stopped") as run:
            secret = Secret("test-token")
            result = predict(
                predictor,
                worker_orchestrator_url="https://orchestrator.example",
                worker_token=secret,
                worker_name="test-cog",
                worker_address="10.38.1.6",
            )
            self.assertEqual(result, "stopped")
            run.assert_called_once_with("https://orchestrator.example", "test-token", "test-cog", "10.38.1.6")
            with self.assertRaisesRegex(ValueError, "require both"):
                predict(predictor, worker_orchestrator_url="https://orchestrator.example")
            with self.assertRaisesRegex(ValueError, "training configuration"):
                predict(
                    predictor, worker_orchestrator_url="https://orchestrator.example", worker_token=secret, config_json="{}"
                )

    def test_cloudflare_worker_is_ephemeral_and_receives_only_relay_settings(self):
        from cog import Secret

        from predict import Predictor

        inputs = dict(
            worker_name="pool",
            worker_token=Secret("worker"),
            worker_relay_token=Secret("relay"),
            worker_relay_url="https://relay.example/",
        )
        with (
            patch.dict(
                os.environ,
                SIMPLETUNER_ORCHESTRATOR_URL="https://stale.example",
                SIMPLETUNER_WORKER_PERSISTENT="true",
                SIMPLETUNER_WORKER_ID="stale",
            ),
            patch("subprocess.Popen") as spawn,
        ):
            spawn.return_value.wait.return_value = 0
            predict(Predictor(), **inputs)
            env = spawn.call_args.kwargs["env"]
            self.assertEqual(env["SIMPLETUNER_WORKER_TRANSPORT"], "cloudflare")
            self.assertEqual(env["SIMPLETUNER_CF_RELAY_URL"], "https://relay.example")
            self.assertEqual(env["SIMPLETUNER_CF_RELAY_TOKEN"], "relay")
            self.assertEqual(env["SIMPLETUNER_WORKER_TOKEN"], "worker")
            for key in ("SIMPLETUNER_ORCHESTRATOR_URL", "SIMPLETUNER_WORKER_PERSISTENT", "SIMPLETUNER_WORKER_ID"):
                self.assertNotIn(key, env)
            for invalid in (
                {"worker_token": None},
                {"worker_relay_token": None},
                {"worker_relay_url": "http://relay.example"},
                {"worker_orchestrator_url": "https://direct.example"},
            ):
                with self.assertRaises(ValueError):
                    predict(Predictor(), **(inputs | invalid))
            spawn.assert_called_once()

    def test_timed_worker_deducts_input_staging_and_keeps_url_out_of_command(self):
        from cog import Secret

        from predict import Predictor

        with (
            patch("predict._stage_worker_inputs") as stage,
            patch("predict.time.monotonic", side_effect=[1, 62]),
            patch("subprocess.Popen") as spawn,
        ):
            spawn.return_value.wait.return_value = 0
            predict(
                Predictor(),
                worker_orchestrator_url="https://orchestrator.example",
                worker_token=Secret("token"),
                worker_max_lifetime="5.95h",
                worker_input_archive=Secret("signed"),
            )
            stage.assert_called_once_with("signed", Path(spawn.call_args.kwargs["cwd"]))
            self.assertEqual(spawn.call_args.args[0][-2:], ["--max-lifetime", "21359s"])
            self.assertNotIn("signed", spawn.call_args.args[0])

    def test_worker_stages_verified_inputs_only(self):
        import hashlib
        import io
        import tarfile

        from predict import _stage_worker_inputs

        for name, valid in [("data/00.tar", True), ("../unsafe.json", False), ("weights.pkl", False)]:
            with self.subTest(name=name), TemporaryDirectory() as directory, patch("requests.get") as request:
                data = io.BytesIO()
                with tarfile.open(mode="w", fileobj=data) as archive:
                    member = tarfile.TarInfo(name)
                    member.size = 4
                    archive.addfile(member, io.BytesIO(b"safe"))
                payload = data.getvalue()
                response = request.return_value.__enter__.return_value
                response.status_code = 200
                response.iter_content.return_value = [payload]
                url = "https://test.r2.cloudflarestorage.com/bucket/data.tar"
                root = Path(directory)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    _stage_worker_inputs(json.dumps(dict(url=url, sha256="bad")), root)
                self.assertFalse((root / "inputs").exists())
                spec = json.dumps(dict(url=url, sha256=hashlib.sha256(payload).hexdigest()))
                if valid:
                    _stage_worker_inputs(spec, root)
                    self.assertEqual((root / "inputs" / name).read_bytes(), b"safe")
                else:
                    with self.assertRaisesRegex(ValueError, "regular"):
                        _stage_worker_inputs(spec, root)

    def test_training_without_worker_inputs_still_uses_the_cog_runner(self):
        from predict import Predictor

        predictor = Predictor()
        runner = Mock()
        runner.return_value.run.return_value = {"output_dir": "outputs"}
        receiver = MagicMock()
        receiver.return_value.__enter__.return_value.url = "http://127.0.0.1:9999"
        receiver.build_webhook_config.return_value = {"url": "http://127.0.0.1:9999"}
        with (
            patch("simpletuner.cog.CogWebhookReceiver", receiver),
            patch("simpletuner.cog.SimpleTunerCogRunner", runner),
            patch.object(predictor, "_run_worker") as run_worker,
        ):
            predictor.setup()
            runner.assert_not_called()
            result = predict(predictor, config_json='{"model_family":"sdxl"}', max_train_steps=5, return_logs=False)
            self.assertIs(predictor.runner, runner.return_value)
            runner.assert_called_once_with()
        run_worker.assert_not_called()
        self.assertEqual(result, "Training complete. Output: outputs")
        self.assertEqual(predictor.runner.run.call_args.kwargs["base_config_dict"], {"model_family": "sdxl"})
        self.assertEqual(predictor.runner.run.call_args.kwargs["max_train_steps"], 5)

    def test_direct_cog_hub_publish_returns_the_same_destination_it_passes_to_training(self):
        from cog import Secret

        from predict import Predictor

        predictor = Predictor()
        predictor.runner = Mock()
        predictor.runner.run.return_value = {"output_dir": "outputs"}
        receiver = MagicMock()
        receiver.return_value.__enter__.return_value.url = "http://127.0.0.1:9999"
        with (
            patch("simpletuner.cog.CogWebhookReceiver", receiver),
            patch("simpletuner.helpers.publishing.hub_destination.HfApi") as api,
        ):
            api.return_value.whoami.return_value = {"name": "publisher"}
            url = predict(
                predictor,
                config_json='{"model_family":"sdxl"}',
                hub_model_id="example-checkpoint",
                hf_token=Secret("fixture-hf-token"),
                return_logs=False,
            )

        api.return_value.whoami.assert_called_once_with(token="fixture-hf-token")
        self.assertEqual(
            predictor.runner.run.call_args.kwargs["config_overrides"]["--hub_model_id"], "publisher/example-checkpoint"
        )
        self.assertEqual(url, "https://huggingface.co/publisher/example-checkpoint")

    def test_cog_cancellation_terminates_worker_process_group(self):
        from cog import CancelationException

        from predict import Predictor

        process = Mock(pid=12345)
        process.wait.side_effect = [CancelationException(), subprocess.TimeoutExpired("worker", 3), 0]
        with (
            patch("predict.subprocess.Popen", return_value=process) as spawn,
            patch("predict.os.killpg") as terminate_group,
            patch.dict(os.environ, {"SIMPLETUNER_WORKER_TOKEN_FILE": "obsolete", "SIMPLETUNER_WORKER_PERSISTENT": "true"}),
        ):
            with self.assertRaises(CancelationException):
                Predictor._run_worker("https://orchestrator.example", "test-token", None, None)
        self.assertNotIn("test-token", spawn.call_args.args[0])
        self.assertEqual(spawn.call_args.kwargs["env"]["SIMPLETUNER_WORKER_TOKEN"], "test-token")
        self.assertNotIn("SIMPLETUNER_WORKER_TOKEN_FILE", spawn.call_args.kwargs["env"])
        self.assertNotIn("SIMPLETUNER_WORKER_PERSISTENT", spawn.call_args.kwargs["env"])
        self.assertEqual(
            [call.args for call in terminate_group.call_args_list], [(12345, signal.SIGTERM), (12345, signal.SIGKILL)]
        )

    def test_worker_registers_and_handles_shutdown_over_http(self):
        from cog import Secret

        from predict import Predictor

        requests = []

        class Orchestrator(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self, media_type, body):
                self.send_response(200)
                self.send_header("Content-Type", media_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers["X-Worker-Token"], data))
                self.respond("application/json", b'{"worker_id":"test-worker"}')

            def do_GET(self):
                requests.append((self.path.split("?", 1)[0], self.headers["X-Worker-Token"], {}))
                self.respond("text/event-stream", b'data: {"type":"shutdown","reason":"test"}\n\n')

        with ThreadingHTTPServer(("127.0.0.1", 0), Orchestrator) as server:
            serving = threading.Thread(target=server.serve_forever)
            serving.start()
            try:
                actual_popen = subprocess.Popen

                def spawn(*args, **kwargs):
                    process = actual_popen(*args, **kwargs)
                    real_wait = process.wait
                    process.wait = lambda timeout=25: real_wait(timeout=timeout)
                    return process

                with patch("predict.subprocess.Popen", side_effect=spawn):
                    output = predict(
                        Predictor(),
                        worker_orchestrator_url=f"http://127.0.0.1:{server.server_port}",
                        worker_token=Secret("test-token"),
                        worker_name="test-cog",
                    )
            finally:
                server.shutdown()
                serving.join()
        self.assertEqual(output, "SimpleTuner worker stopped.")
        traffic = {path: (token, data) for path, token, data in requests}
        self.assertEqual(traffic["/api/workers/register"][0], "test-token")
        self.assertEqual(traffic["/api/workers/register"][1]["name"], "test-cog")
        self.assertFalse(traffic["/api/workers/register"][1]["persistent"])
        self.assertEqual(traffic["/api/workers/stream"][0], "test-token")
