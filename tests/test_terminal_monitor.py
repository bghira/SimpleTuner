"""Regression coverage for job-scoped terminal monitoring."""

import base64
import io
import json
import os
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch


class TestJobControls(unittest.TestCase):
    @patch("simpletuner.cli.cloud.job_control.cloud_api_request")
    def test_manual_actions_select_job_id(self, api):
        from simpletuner.cli import create_parser

        api.side_effect = [
            [
                {"job_id": "first-job", "worker_id": "worker-a", "available": True},
                {"job_id": "second-job", "worker_id": "worker-b", "available": True},
            ],
            {"job_id": "second-job", "message": "Validation queued at the next gradient sync."},
        ]
        args = create_parser().parse_args(["jobs", "validate", "second-job"])
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(args.func(args), 0)
        api.assert_called_with("POST", "/api/training/validation/run?job_id=second-job&worker_id=worker-b")
        self.assertIn("queued", output.getvalue())

        api.side_effect = None
        api.return_value = [{"job_id": "first-job", "worker_id": "worker-a", "available": True}]
        api.reset_mock()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(args.func(args), 1)
        api.assert_called_once_with("GET", "/api/training/control-targets")

    @patch("simpletuner.cli.cloud.job_control.time.sleep")
    @patch("simpletuner.cli.cloud.job_control.log_snapshot")
    def test_both_follow_commands_read_rolling_worker_tails(self, snapshot, _sleep):
        from simpletuner.cli import create_parser

        for command in (["jobs"], ["cloud", "jobs"]):
            with self.subTest(command=command):
                snapshot.side_effect = [
                    {"status": "running", "streams": {"rank0": "first\nmiddle\n", "rank1": "peer line\n"}},
                    {"status": "completed", "streams": {"rank0": "middle\nlast!\n", "rank1": "peer line\n"}},
                ]
                args = create_parser().parse_args([*command, "logs", "specific-job", "--follow"])
                output = io.StringIO()
                with redirect_stdout(output):
                    self.assertEqual(args.func(args), 0)
                self.assertEqual(output.getvalue().count("middle"), 1)
                self.assertEqual(output.getvalue().count("peer line"), 1)
                self.assertIn("last!", output.getvalue())
                self.assertIn("--- Job completed ---", output.getvalue())


class TestLogStream(unittest.IsolatedAsyncioTestCase):
    async def test_permissions_rotation_and_completion_without_new_output(self):
        from simpletuner.simpletuner_sdk.server.routes.cloud import jobs
        from simpletuner.simpletuner_sdk.server.services.cloud.exceptions import PermissionDeniedError

        active = SimpleNamespace(job_id="job", status="running", user_id=2)
        terminal = SimpleNamespace(job_id="job", status="completed", user_id=2)
        store = SimpleNamespace(get_job=AsyncMock(side_effect=[active, active, active, terminal]))
        outsider = SimpleNamespace(id=1, has_permission=lambda _: False)
        owner = SimpleNamespace(id=2, has_permission=lambda _: False)
        logs = AsyncMock(
            side_effect=[
                {"rank0": "initial\ncommon\n", "rank1": "peer\n"},
                {"rank0": "common\nnewest\n", "rank1": "peer\n"},
                {"rank0": "common\nnewest\n", "rank1": "peer\n"},
            ]
        )
        with (
            patch.object(jobs, "get_job_store", return_value=store),
            patch.object(jobs, "fetch_job_log_streams", logs),
            patch.object(jobs.asyncio, "sleep", new_callable=AsyncMock),
        ):
            with self.assertRaises(PermissionDeniedError):
                await jobs.stream_job_logs("job", outsider)
            logs.assert_not_awaited()
            response = await jobs.stream_job_logs("job", owner)
            stream = "".join([event async for event in response.body_iterator])

        self.assertEqual(stream.count("[rank0] common"), 1)
        self.assertEqual(stream.count("[rank1] peer"), 1)
        self.assertIn("[rank0] newest", stream)
        self.assertTrue(stream.endswith("event: done\ndata: completed\n\n"))


class TestMonitorDetails(unittest.IsolatedAsyncioTestCase):
    async def test_completed_job_only_returns_its_own_operational_details(self):
        from unittest.mock import Mock

        from simpletuner.simpletuner_sdk.server.routes.cloud.jobs import monitor_job
        from simpletuner.simpletuner_sdk.server.services.callback_events import CallbackEvent, EventType
        from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob

        job = UnifiedJob(
            job_id="selected",
            job_type=JobType.LOCAL,
            provider="worker",
            status="completed",
            user_id=7,
            config_name="shared",
            created_at="2026-01-01",
            metadata={"dataloader": [{"token": "private"}]},
        )
        callbacks = Mock()
        callbacks.training_runs_since.return_value = (
            3,
            [
                {"job_id": "other", "progress": {"step": 20}},
                {"job_id": "selected", "progress": {"step": 5}},
            ],
        )
        callbacks.stream_since.return_value = [
            CallbackEvent(type=EventType.VALIDATION, job_id=job_id, index=index)
            for index, job_id in enumerate(("other", "selected"))
        ]
        user = Mock(id=7)
        user.has_permission.return_value = False
        with (
            patch(
                "simpletuner.simpletuner_sdk.server.routes.cloud.jobs.get_job_store",
                return_value=AsyncMock(get_job=AsyncMock(return_value=job)),
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.callback_service.get_default_callback_service",
                return_value=callbacks,
            ),
        ):
            detail = await monitor_job("selected", user)
        self.assertEqual(detail["progress"]["step"], 5)
        self.assertEqual([event["id"] for event in detail["validations"]], ["1"])
        self.assertNotIn("metadata", detail["job"])
        self.assertFalse(detail["can_cancel"])
        self.assertFalse(detail["can_run_manual_action"])


class TestMonitorValidationDownloads(unittest.IsolatedAsyncioTestCase):
    async def test_embedded_media_can_only_be_downloaded_by_job_viewers(self):
        from unittest.mock import Mock

        from fastapi import HTTPException

        from simpletuner.simpletuner_sdk.server.routes.cloud import jobs
        from simpletuner.simpletuner_sdk.server.services.callback_events import CallbackEvent
        from simpletuner.simpletuner_sdk.server.services.cloud.exceptions import PermissionDeniedError

        image = b"\x89PNG\r\n\x1a\n" + b"image" * 100
        encoded_image = base64.b64encode(image).decode()
        event = CallbackEvent.from_message(
            {
                "type": "training.validation",
                "job_id": "target",
                "images": [encoded_image, "https://example.invalid/image.png"],
                "videos": [{"src": "data:video/mp4;base64,dmlkZW8="}],
                "audios": [{"src": "data:audio/wav;base64,YXVkaW8="}],
            }
        ).with_index(10)
        outputs = jobs._validation_references(event)["outputs"]
        self.assertEqual([output["downloadable"] for output in outputs], [True, False, True, True])
        self.assertNotIn("base64", str(outputs))
        self.assertNotIn(encoded_image[:64], str(outputs))

        owner = SimpleNamespace(id=7, has_permission=lambda _: False)
        outsider = SimpleNamespace(id=8, has_permission=lambda _: False)
        with (
            patch.object(
                jobs,
                "get_job_store",
                return_value=SimpleNamespace(get_job=AsyncMock(return_value=SimpleNamespace(user_id=7))),
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.services.callback_service.get_default_callback_service",
                return_value=Mock(get_by_index=Mock(side_effect=lambda index: event if index == event.index else None)),
            ) as callbacks,
        ):
            with self.assertRaises(PermissionDeniedError):
                await jobs.download_validation_output("target", 10, "image", 1, outsider)
            callbacks.assert_not_called()

            for kind, media_type, extension in (
                ("image", "image/png", "png"),
                ("video", "video/mp4", "mp4"),
                ("audio", "audio/wav", "wav"),
            ):
                with self.subTest(kind=kind):
                    response = await jobs.download_validation_output("target", 10, kind, 1, owner)
                    self.assertEqual(response.body, image if kind == "image" else kind.encode())
                    self.assertEqual(response.headers["content-type"], media_type)
                    self.assertIn(f'.{extension}"', response.headers["content-disposition"])
            for target, event_id, kind, index in (
                ("different-job", 10, "image", 1),
                ("target", 9, "audio", 1),
                ("target", 10, "image", 2),
                ("target", 10, "video", 2),
                ("target", 10, "audio", 0),
            ):
                with self.subTest(target=target, event_id=event_id, kind=kind, index=index):
                    with self.assertRaises(HTTPException) as error:
                        await jobs.download_validation_output(target, event_id, kind, index, owner)
                    self.assertEqual(error.exception.status_code, 404)


class TestMonitorLogWrapping(unittest.TestCase):
    def test_wraps_ansi_and_unicode_log_rows_by_display_width(self):
        from wcwidth import wcswidth

        from simpletuner.cli.monitor import Monitor

        monitor = Monitor("target")
        monitor.pane = 1
        monitor.data["detail"] = {"job": {"job_id": "target", "status": "running"}}
        monitor.data["logs"] = {"logs": "\x1b[38:2:1:2:3m界éa\u0301\x1b[0m界界-tail\n\nlast"}
        for width in (3, 8, 24):
            with self.subTest(width=width):
                rows = monitor.lines(width)[3:]
                self.assertEqual("".join(rows), "界éa\u0301界界-taillast")
                self.assertIn("", rows)
                self.assertTrue(all(wcswidth(row) <= width for row in rows))

    def test_validation_reference_is_readable_across_terminal_rows(self):
        from simpletuner.cli.monitor import Monitor

        url = "https://example.org/validation/experiment/rank-1/sample-00042.png"
        monitor = Monitor("job")
        monitor.pane = 3
        monitor.data["detail"] = {
            "job": {"job_id": "job", "status": "completed"},
            "validations": [{"timestamp": "2026-01-01", "outputs": [{"reference": url}]}],
        }
        rows = monitor.lines(23)[3:]
        self.assertIn(url, "".join(rows))
        self.assertTrue(all(len(row) <= 23 for row in rows))


class TestMonitorDatasets(unittest.TestCase):
    def test_exact_job_ids_cached_terminal_snapshot_and_rejected_stale_results(self):
        from simpletuner.cli.cloud.api import CloudAPIError
        from simpletuner.cli.monitor import Monitor

        monitor = Monitor("first/worker")
        monitor.pane = 4
        first = {"job_id": "first/worker", "provider": "worker", "config_name": "same config", "status": "completed"}
        second = {**first, "job_id": "second-worker", "provider": "kubeflow"}

        def deliver(job_id, result=None, error=None):
            monitor.pending.add("datasets")
            monitor.results.put(("datasets", job_id, result, error))
            monitor.receive()

        monitor.data["detail"] = {"job": first}
        with patch.object(monitor, "_start") as start:
            monitor.refresh()
            request = start.call_args.args[2]
            self.assertEqual(request.args, ("/api/datasets/remote-config?environment=same+config&job_id=first%2Fworker",))
            self.assertEqual(start.call_args.kwargs["interval"], 5)
            payload = {
                "job_id": first["job_id"],
                "status": "completed",
                "source": "snapshot",
                "datasets": [
                    {
                        "id": "first-images",
                        "webshart": {"columns": ["pixels", "caption"], "source": "s3://" + "long-path/" * 12},
                    }
                ],
            }
            deliver(first["job_id"], payload)
            lines = monitor.lines(38)[2:]
            self.assertIn("Saved worker snapshot · Read-only", lines)
            self.assertIn('"caption"', "\n".join(lines))
            self.assertTrue(all(len(line) <= 38 for line in lines))

            start.reset_mock()
            monitor.refresh()
            self.assertNotIn("datasets", [call.args[0] for call in start.call_args_list])

            monitor.select(second["job_id"])
            monitor.data["detail"] = {"job": second}
            monitor.refresh()
            self.assertEqual(
                start.call_args.args[2].args, ("/api/datasets/remote-config?environment=same+config&job_id=second-worker",)
            )
            deliver(first["job_id"], payload)
            self.assertNotIn("first-images", "\n".join(monitor.lines()))
            deliver(second["job_id"], payload)
            self.assertIn("No dataset configuration returned for the selected job.", monitor.lines())
            deliver(
                second["job_id"], {"job_id": second["job_id"], "datasets": [], "source": "launch", "status": "completed"}
            )
            self.assertIn("Launch configuration · Read-only", monitor.lines())
            self.assertIn("No datasets configured.", monitor.lines())
            deliver(second["job_id"], error=CloudAPIError("Permission denied", status=403))
            self.assertNotIn("datasets", monitor.data)
            self.assertIn("Permission denied", monitor.lines())

        monitor.data["detail"] = {"job": {**second, "provider": "local"}}
        self.assertIn("Dataset configuration is available for worker and Kubeflow jobs.", monitor.lines())
        with patch.object(monitor, "_start") as start:
            monitor.refresh()
            self.assertNotIn("datasets", [call.args[0] for call in start.call_args_list])


class TestMonitorCheckpoints(unittest.TestCase):
    def test_refreshes_live_and_retries_final_inventory_until_success(self):
        from simpletuner.cli.cloud.api import CloudAPIError
        from simpletuner.cli.monitor import Monitor

        for final_status in ("completed", "failed", "cancelled"):
            with self.subTest(status=final_status):
                monitor = Monitor("selected")
                monitor.pane = 2
                job = {"job_id": "selected", "config_name": "same config", "status": "running"}
                payload = {"job_id": "selected", "checkpoints": [], "scope": "output-directory"}
                requests = []

                def get(path, *, timeout=None):
                    if path.startswith("/api/checkpoints"):
                        requests.append(path)
                        if len(requests) == 2:
                            raise CloudAPIError("Temporarily unavailable", status=504)
                        return payload
                    if path.startswith("/api/cloud/jobs/selected/monitor"):
                        return {"job": job}
                    return {"jobs": [job]}

                class InlineThread:
                    def __init__(self, *, target, daemon):
                        self.target = target

                    def start(self):
                        self.target()

                with (
                    patch.object(monitor, "_get", side_effect=get),
                    patch("simpletuner.cli.monitor.Thread", InlineThread),
                    patch("simpletuner.cli.monitor.monotonic") as clock,
                ):
                    clock.return_value = 1
                    monitor.refresh()
                    monitor.receive()
                    monitor.refresh()
                    monitor.receive()
                    self.assertEqual(monitor.data["checkpoints"], payload)
                    self.assertEqual(requests, ["/api/checkpoints?environment=same+config&job_id=selected&names_only=true"])

                    job["status"] = final_status
                    clock.return_value = 6
                    monitor.refresh()
                    monitor.receive()
                    self.assertIn("Temporarily unavailable", monitor.errors["checkpoints"])
                    clock.return_value = 11
                    monitor.refresh()
                    monitor.receive()
                    self.assertEqual(len(requests), 3)
                    self.assertNotIn("checkpoints", monitor.errors)
                    self.assertEqual(monitor.data["checkpoints"], payload)

                    clock.return_value = 100
                    monitor.refresh()
                    monitor.receive()
                    self.assertEqual(len(requests), 3)


@unittest.skipUnless(os.name == "posix" and shutil.which("tput"), "A Unix PTY and xterm terminfo are required")
class TestTerminalMonitor(unittest.TestCase):
    def test_retains_exact_job_reconnects_and_exits_during_http_request(self):
        import fcntl
        import pty
        import termios

        target_id = "target-run-full-id"
        other_id = "other-run-full-id"
        target = {"job_id": target_id, "config_name": "same-config", "status": "running", "provider": "worker"}
        other = {**target, "job_id": other_id}
        state = {"phase": "initial"}
        selected_paths = []
        slow_request = threading.Event()
        release = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                phase = state["phase"]
                status = 200
                if self.path == "/api/cloud/jobs?limit=100&summary=true":
                    payload = {"jobs": [target, other] if phase == "initial" else [other, target]}
                elif self.path == f"/api/cloud/jobs/{target_id}/monitor":
                    selected_paths.append(self.path)
                    if phase == "slow":
                        slow_request.set()
                        release.wait(8)
                    if phase == "offline":
                        status, payload = 503, {"detail": "Temporary disconnect"}
                    else:
                        job = {**target, "status": "completed"} if phase in {"end", "slow"} else target
                        payload = {
                            "job": job,
                            "can_cancel": phase == "initial",
                            "validations": [
                                {
                                    "id": "10",
                                    "timestamp": "2026-01-01T00:00:00Z",
                                    "outputs": [
                                        {"kind": "image", "index": 1, "reference": "Image 1", "downloadable": True},
                                        {"kind": "audio", "index": 1, "reference": "Audio 1", "downloadable": True},
                                    ],
                                }
                            ],
                        }
                elif self.path == f"/api/cloud/jobs/{target_id}/logs":
                    selected_paths.append(self.path)
                    lines = "INITIAL LOG\nSHARED LINE" if phase in {"initial", "offline"} else "SHARED LINE\nROTATED LOG"
                    payload = {"logs": "SCROLL START\n" + ("filler\n" * 16) + lines + "\n" + ("A" * 79) + "WRAPPED END"}
                elif self.path == f"/api/cloud/jobs/{target_id}/validation/10/image/1":
                    selected_paths.append(self.path)
                    status, payload = 403, {"detail": "Validation download denied"}
                elif self.path == f"/api/cloud/jobs/{target_id}/validation/10/audio/1":
                    selected_paths.append(self.path)
                    if self.headers.get("X-API-Key") == "test-monitor-key":
                        self.send_response(200)
                        self.send_header("Content-Type", "audio/wav")
                        self.send_header("Content-Disposition", 'attachment; filename="validation-10-audio-1.wav"')
                        self.end_headers()
                        self.wfile.write(b"wave data")
                        return
                    status, payload = 401, {"detail": "Authentication required"}
                elif self.path == f"/api/datasets/remote-config?environment=same-config&job_id={target_id}":
                    selected_paths.append(self.path)
                    payload = {
                        "job_id": target_id,
                        "status": "completed",
                        "source": "snapshot",
                        "datasets": [{"id": "TARGET DATASET"}],
                    }
                elif self.path.startswith(f"/api/metrics/training/jobs/{target_id}?"):
                    selected_paths.append(self.path)
                    payload = {"records": []}
                else:
                    status, payload = 404, {"detail": "Unexpected target"}
                    selected_paths.append(self.path)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                try:
                    self.wfile.write(json.dumps(payload).encode())
                except BrokenPipeError:
                    pass

            def log_message(self, *_args):
                pass

        def until(marker, *, timeout=12):
            deadline = time.monotonic() + timeout
            output = b""
            while time.monotonic() < deadline:
                ready, _, _ = select.select([master], [], [], min(0.1, max(0, deadline - time.monotonic())))
                if ready:
                    output += os.read(master, 65536)
                    if marker in output:
                        return
            self.fail(f"Terminal output never contained {marker!r}: {output[-3000:]!r}")

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            master, slave = pty.openpty()
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 112, 0, 0))
            env = {
                **os.environ,
                "TERM": "xterm",
                "SIMPLETUNER_SKIP_TORCH": "1",
                "SIMPLETUNER_HOST": "127.0.0.1",
                "SIMPLETUNER_PORT": str(server.server_port),
                "SIMPLETUNER_SSL_ENABLED": "false",
                "SIMPLETUNER_API_KEY": "test-monitor-key",
                "PYTHONPATH": str(Path.cwd()),
            }
            destination = tempfile.TemporaryDirectory()
            self.addCleanup(destination.cleanup)
            process = subprocess.Popen(
                [sys.executable, "-m", "simpletuner", "monitor", target_id],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                env=env,
                cwd=destination.name,
            )
            os.close(slave)
            try:
                until(b"target-run-full-id")
                os.write(master, b"\t")
                until(b"WRAPPED END", timeout=4)
                os.write(master, b"\x1b[5~")
                until(b"SCROLL START", timeout=4)
                os.write(master, b"\x1b[6~")
                until(b"WRAPPED END", timeout=4)
                state["phase"] = "offline"
                until(b"Temporary disconnect", timeout=6)
                state["phase"] = "reconnected"
                until(b"ROTATED LOG", timeout=6)
                state["phase"] = "end"
                until(b"completed", timeout=6)
                os.write(master, b"\t\t")
                until(b"D download output", timeout=5)
                os.write(master, b"d2\r")
                until(b"Saved validation-10-audio-1-", timeout=5)
                [download] = Path(destination.name).glob("*.wav")
                self.assertEqual(download.read_bytes(), b"wave data")
                os.write(master, b"d1\r")
                until(b"Validation download denied", timeout=5)
                self.assertEqual(list(Path(destination.name).glob("validation-*")), [download])
                os.write(master, b"\t")
                until(b"TARGET DATASET", timeout=5)
                state["phase"] = "slow"
                self.assertTrue(slow_request.wait(6))
                os.write(master, b"q")
                until(b"\x1b[?1049l", timeout=1.5)
                self.assertEqual(process.wait(timeout=5), 0)
                self.assertTrue(selected_paths)
                self.assertTrue(all(target_id in path for path in selected_paths), selected_paths)
            finally:
                release.set()
                if process.poll() is None:
                    process.kill()
                    process.wait()
                os.close(master)
                server.shutdown()
