import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import call, patch

from simpletuner.cli import create_parser


class CLIWorkerSelectionTests(unittest.TestCase):
    def setUp(self):
        self.parser = create_parser()
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_submit_and_preview_preserve_machine_rank_order(self):
        command = ["jobs", "submit", "env", "--worker", "lead", "--worker", "member", "--allow-mixed-gpu-models"]
        with patch("simpletuner.cli.jobs.cloud_api_request") as request:
            request.return_value = {"success": True, "reason": "rank 0: lead, rank 1: member", "disk_warnings": ["Low disk"]}
            preview = self.parser.parse_args([*command, "--dry-run"])
            self.assertEqual(preview.func(preview), 0)
            submit = self.parser.parse_args(command)
            self.assertEqual(submit.func(submit), 0)
        self.assertEqual(self.output.getvalue().count("Warning: Low disk"), 2)
        self.assertEqual(
            request.call_args_list,
            [
                call(
                    "POST",
                    "/api/queue/submit",
                    data={
                        "config_name": "env",
                        "target": "auto",
                        "worker_ids": ["lead", "member"],
                        "allow_mixed_gpu_models": True,
                        "preview_workers": True,
                    },
                ),
                call(
                    "POST",
                    "/api/queue/submit",
                    data={
                        "config_name": "env",
                        "target": "auto",
                        "worker_ids": ["lead", "member"],
                        "allow_mixed_gpu_models": True,
                        "no_wait": False,
                        "any_gpu": False,
                        "for_approval": False,
                    },
                ),
            ],
        )

    def test_worker_selection_cannot_use_local_target(self):
        args = self.parser.parse_args(["jobs", "submit", "env", "--worker", "lead", "--target", "local"])
        with patch("simpletuner.cli.jobs.cloud_api_request") as request:
            self.assertEqual(args.func(args), 1)
        request.assert_not_called()

    def test_worker_json_bypasses_color_autoreset_on_piped_stdout(self):
        try:
            from colorama import AnsiToWin32
        except ImportError:
            self.skipTest("Colorama is not installed")

        cases = (
            (["list", "--json"], [{"id": "lead", "name": "hôte"}]),
            (["configure", "lead", "--address", "127.0.0.2"], {"distributed_address_override": "127.0.0.2"}),
        )
        for action, payload in cases:
            with self.subTest(action=action[0]):
                raw = io.BytesIO()
                pipe = io.TextIOWrapper(raw, encoding="utf-8")
                colored = AnsiToWin32(pipe, autoreset=True, strip=False, convert=False).stream
                args = self.parser.parse_args(["workers", *action])
                with redirect_stdout(colored), patch("simpletuner.cli.cloud.api.cloud_api_request", return_value=payload):
                    self.assertEqual(args.func(args), 0)
                self.assertEqual(json.loads(raw.getvalue()), payload)

    def test_dataset_preflight_json_preserves_rank_results_with_nonzero_exit(self):
        args = self.parser.parse_args(["workers", "test-datasets", "env", "lead", "member", "--format", "json"])
        payload = {"hosts": [{"name": "lead", "rank": 0, "status": "ok"}, {"name": "member", "rank": 1, "status": "error"}]}
        with patch("simpletuner.cli.worker_preflight.cloud_api_request", return_value=payload) as request:
            self.assertEqual(args.func(args), 1)
        self.assertEqual(json.loads(self.output.getvalue()), payload)
        request.assert_called_once_with(
            "POST", "/api/datasets/worker-preflight", {"environment": "env", "worker_ids": ["lead", "member"]}, timeout=45
        )

    def test_worker_list_json_supports_text_only_stdout(self):
        args = self.parser.parse_args(["workers", "list", "--json"])
        payload = [{"id": "lead", "name": "hôte"}]
        with patch("simpletuner.cli.cloud.api.cloud_api_request", return_value=payload):
            self.assertEqual(args.func(args), 0)
        self.assertEqual(json.loads(self.output.getvalue()), payload)

    def test_drain_resume_and_clearing_overrides_use_admin_routes(self):
        with patch("simpletuner.cli.cloud.api.cloud_api_request") as request:
            request.return_value = {"worker_id": "pool/lead", "status": "idle"}
            for action in ("drain", "resume"):
                args = self.parser.parse_args(["workers", action, "pool/lead"])
                self.assertEqual(args.func(args), 0)
            args = self.parser.parse_args(["workers", "configure", "pool/lead", "--address", "", "--gpu-ids"])
            self.assertEqual(args.func(args), 0)
        self.assertEqual(
            request.call_args_list,
            [
                call("POST", "/api/admin/workers/pool%2Flead/drain"),
                call("POST", "/api/admin/workers/pool%2Flead/resume"),
                call(
                    "PATCH",
                    "/api/admin/workers/pool%2Flead",
                    data={"distributed_address_override": None, "gpu_ids": None},
                ),
            ],
        )
