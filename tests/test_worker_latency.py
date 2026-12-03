"""Worker-to-worker latency probes and authenticated matrix replies."""

import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from simpletuner import worker_latency as probe
from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.routes import workers as routes
from simpletuner.simpletuner_sdk.server.services import worker_latency as latency


class PeerPingTestCase(unittest.IsolatedAsyncioTestCase):
    async def test_single_echo_reports_rtt_and_failures(self):
        for output, code, expected in [
            (b"64 bytes from peer: time=1.93 ms", 0, 1.93),
            (b"Reply from peer: time<1ms", 0, "<1 ms"),
            (b"100% packet loss", 1, "No reply"),
            (b"ping: socket: Operation not permitted", 2, "Ping unavailable"),
        ]:
            process = Mock(returncode=code, communicate=AsyncMock(return_value=(output, None)))
            with patch.object(asyncio, "create_subprocess_exec", AsyncMock(return_value=process)) as start:
                self.assertEqual(await probe.ping_peer("node.internal"), expected)
                self.assertEqual(start.await_args.args[-1], "node.internal")
        with patch.object(asyncio, "create_subprocess_exec", side_effect=FileNotFoundError):
            self.assertEqual(await probe.ping_peer("::1"), "Ping unavailable")
        with self.assertRaises(ValueError):
            await probe.ping_peer("-f")

    async def test_timeout_reaps_process(self):
        process = Mock(returncode=None, communicate=AsyncMock(side_effect=TimeoutError), wait=AsyncMock())
        with patch.object(asyncio, "create_subprocess_exec", AsyncMock(return_value=process)):
            self.assertEqual(await probe.ping_peer("node"), "No reply")
        process.kill.assert_called_once()
        process.wait.assert_awaited_once()


class WorkerLatencyMatrixTestCase(unittest.IsolatedAsyncioTestCase):
    async def test_partial_results_request_ownership_and_cleanup(self):
        workers = [Worker(name, name, WorkerType.PERSISTENT, WorkerStatus.IDLE, "hash", 1) for name in ("a", "b", "c", "d")]
        workers[0].gpu_info["hostname"] = "source"
        workers[1].gpu_info["distributed_address"] = "old-address"
        workers[1].distributed_address_override = "new-address"
        workers[2].gpu_info["hostname"] = "-f"
        repo = Mock(list_workers=AsyncMock(return_value=workers))
        queues = {key: asyncio.Queue() for key in ("a", "b", "c")}
        with (
            patch.object(latency, "get_worker_repository", return_value=repo),
            patch.dict(routes.worker_streams, queues, clear=True),
            patch.object(routes, "latency_test_workers", {"a", "b"}),
        ):
            test = asyncio.create_task(latency.measure_worker_latency(["a", "b", "c", "d"]))
            event_a = await asyncio.wait_for(queues["a"].get(), 1)
            event_b = await asyncio.wait_for(queues["b"].get(), 1)
            self.assertEqual(event_a["targets"], {"b": "new-address"})
            self.assertEqual(event_b["targets"], {"a": "source"})

            def reply(source, results):
                latency.accept_latency_result(
                    source, latency.LatencyResult(request_id=event_a["request_id"], results=results)
                )

            with self.assertRaises(HTTPException) as busy:
                await latency.measure_worker_latency(["a", "b"])
            self.assertEqual(busy.exception.status_code, 409)
            with self.assertRaises(HTTPException) as other_worker:
                reply("c", {"b": 1})
            self.assertEqual(other_worker.exception.status_code, 409)
            with self.assertRaises(HTTPException) as wrong_targets:
                reply("a", {"c": 1})
            self.assertEqual(wrong_targets.exception.status_code, 422)
            reply("b", {"a": "No reply"})
            reply("a", {"b": 0.25})
            matrix = await test
            self.assertEqual(matrix["a"], {"b": 0.25, "c": "No address", "d": "No address"})
            self.assertEqual(matrix["b"]["a"], "No reply")
            self.assertEqual(set(matrix["c"].values()), {"Update agent"})
            self.assertEqual(set(matrix["d"].values()), {"Disconnected"})
            with self.assertRaises(HTTPException):
                reply("a", {"b": 1})

    async def test_selection_and_admin_permission(self):
        with self.assertRaises(ValidationError):
            latency.LatencyRequest(worker_ids=["a", "a"])
        with self.assertRaises(HTTPException) as denied:
            await routes.worker_latency_test(latency.LatencyRequest(worker_ids=["a", "b"]), user=None)
        self.assertEqual(denied.exception.status_code, 403)
