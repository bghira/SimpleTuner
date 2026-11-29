import json
import os
import pickle
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from huggingface_hub import HfApi
from huggingface_hub.utils import build_hf_headers

from simpletuner.helpers.data_backend.hub_credentials import config_names, sdk_token, token_env, token_names
from simpletuner.simpletuner_sdk.server.routes import publishing
from simpletuner.simpletuner_sdk.server.services.dataset_credentials import dataset_token_environment
from simpletuner.simpletuner_sdk.server.services.worker_manager import WorkerManager


class DatasetSeatsTest(unittest.TestCase):
    def test_config(self):
        from simpletuner.helpers.configuration.cmd_args import parse_cmdline_args
        from simpletuner.helpers.configuration.json_file import normalize_args
        from tests.test_publishing_config_parsing import _base_args

        names = ["one", "two"]
        flags = normalize_args({"hf_dataset_token_names": names})
        args = parse_cmdline_args(input_args=_base_args() + flags, exit_on_error=True)
        self.assertEqual(config_names(args), tuple(names))
        for invalid in (["one", "one"], ["hf_private"], ["PATH"], {"one": 1}, "one,two"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                token_names(invalid)

    def test_sdk_reads_and_native_refresh_headers_share_a_seat(self):
        names = ("test_one", "test_two")
        env = {token_env(names[0]): "first", token_env(names[1]): "second", "RANK": "1"}
        with patch.dict(os.environ, env):
            token = sdk_token(names)
            api = HfApi(token=token)
            first = api._build_hf_headers()
            self.assertEqual(first["authorization"], "Bearer second")
            self.assertEqual(build_hf_headers(token=pickle.loads(pickle.dumps(token)))["authorization"], "Bearer first")
            self.assertEqual(first["authorization"], "Bearer second")
            self.assertEqual(build_hf_headers(token="publisher")["authorization"], "Bearer publisher")
            self.assertNotIn(b"second", pickle.dumps(token))

    def test_sdk_get_and_post_on_the_wire(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def send_json(self, body):
                seen.append((self.command, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_GET(self):
                self.send_json({"id": "owner/index", "sha": "a" * 40})

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_json([])

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            endpoint = f"http://127.0.0.1:{server.server_port}"
            try:
                with (
                    patch.dict(os.environ, {token_env("one"): "first", token_env("two"): "second", "RANK": "0"}),
                    patch("huggingface_hub.constants.ENDPOINT", endpoint),
                    patch("huggingface_hub.constants.HF_HUB_DISABLE_TELEMETRY", True),
                ):
                    api = HfApi(endpoint=endpoint, token=sdk_token(("one", "two")))
                    api.dataset_info("owner/index")
                    api.get_paths_info("owner/index", ["file"], repo_type="dataset")
                    api.dataset_info("owner/index")
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(seen, [("GET", "Bearer first"), ("POST", "Bearer second"), ("GET", "Bearer first")])


class DatasetVaultTest(unittest.IsolatedAsyncioTestCase):
    async def test_owner_only_credentials_in_submit_event(self):
        store = AsyncMock()
        user = SimpleNamespace(id=3)
        with (
            patch.object(publishing, "UserStore", return_value=store),
            patch("simpletuner.simpletuner_sdk.server.services.dataset_credentials.UserStore", return_value=store),
            patch.dict(os.environ, {"SIMPLETUNER_CREDENTIAL_KEY": "test-only-key"}),
        ):
            await publishing.save_dataset_token("one", publishing.DatasetCredential(token="demo-token"), user)
            owner, provider, name, ciphertext = store.set_provider_credential.await_args.args
            self.assertEqual((owner, provider, name), (3, "huggingface_dataset", "one"))
            self.assertNotIn("demo-token", ciphertext)

            async def lookup(user_id, provider_name, seat):
                return ciphertext if (user_id, provider_name, seat) == (owner, provider, name) else None

            store.get_provider_credential.side_effect = lookup
            config = {"hf_dataset_token_names": ["one", "worker_env"]}
            job = SimpleNamespace(
                job_id="test", user_id=3, upload_token=None, provider="worker", metadata={"config": config}
            )
            event = await WorkerManager._submit_event(job)
            self.assertEqual(event["dataset_token_env"], {token_env("one"): "demo-token"})
            self.assertNotIn("demo-token", json.dumps(job.metadata))
            self.assertEqual(await dataset_token_environment(config, 4), {})
            self.assertEqual(await dataset_token_environment(config, None), {})
