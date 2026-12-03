import asyncio
import secrets
import unittest
from itertools import combinations, permutations
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from fastapi import HTTPException

from simpletuner import worker_throughput as tcp
from simpletuner.simpletuner_sdk.server.services import worker_throughput as service


class ThroughputTestCase(unittest.IsolatedAsyncioTestCase):
    def test_parallel_rounds_cover_every_link_and_respect_duplex(self):
        for count in range(2, 12):
            workers = list(range(count))
            for full in (True, False):
                rounds = service.throughput_rounds(workers, full)
                edges = []
                for wave in rounds:
                    edges.extend(wave)
                    if not full:
                        self.assertTrue({a for a, _ in wave}.isdisjoint({b for _, b in wave}))
                if full:
                    self.assertEqual(len(rounds), 1)
                expected = combinations(workers, 2) if full else permutations(workers, 2)
                self.assertCountEqual(edges, expected)

    async def test_real_transfer_both_modes_and_one_use_tickets(self):
        a, b = tcp.ThroughputEndpoint(), tcp.ThroughputEndpoint()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        for full in [False, True]:
            ticket = secrets.token_hex(32)
            port = await b.listen("run", [ticket], full, 10)
            await a.listen("run", [], full, 10)
            peer = {"b": {"address": "127.0.0.1", "port": port, "ticket": ticket}}
            with patch.object(tcp, "TRANSFER_SECONDS", 0.05):
                forward, reverse = (await a.measure_targets("run", peer, full))["b"]
                self.assertGreater(forward, 0)
                if full:
                    self.assertGreater(reverse, 0)
                else:
                    self.assertIsNone(reverse)
                self.assertEqual(await a.measure_targets("run", peer, full), {"b": "Transfer failed"})
            b.close()
            with self.assertRaises(OSError):
                await asyncio.open_connection("127.0.0.1", port)

    async def test_wrong_listener_receives_no_benchmark_payload(self):
        finished = asyncio.get_running_loop().create_future()

        async def wrong_listener(reader, writer):
            await reader.readexactly(32)
            writer.write(b"?" * 32)
            await writer.drain()
            finished.set_result(await reader.read())
            writer.close()

        async with await asyncio.start_server(wrong_listener, "127.0.0.1", 0) as server:
            peer = {"address": "127.0.0.1", "port": server.sockets[0].getsockname()[1], "ticket": secrets.token_hex(32)}
            with self.assertRaises(ValueError):
                await tcp.ThroughputEndpoint().measure(peer, True)
            self.assertEqual(await asyncio.wait_for(finished, 1), b"")

    async def test_expiry_closes_abandoned_listener(self):
        endpoint = tcp.ThroughputEndpoint()
        self.addCleanup(endpoint.close)
        port = await endpoint.listen("run", [], False, 0.01)
        await asyncio.sleep(0.05)
        self.assertIsNone(endpoint.session)
        with self.assertRaises(OSError):
            await asyncio.open_connection("127.0.0.1", port)

    async def test_offline_and_older_workers_report_status_without_waiting(self):
        from simpletuner.simpletuner_sdk.server.routes import workers as routes

        repo = Mock(
            list_workers=AsyncMock(
                return_value=[Mock(worker_id=key, distributed_address="localhost") for key in ("offline", "legacy")]
            )
        )
        with (
            patch.object(service, "get_worker_repository", return_value=repo),
            patch.dict(routes.worker_streams, {"legacy": routes.WorkerStream(None)}, clear=True),
        ):
            result = await service.measure_throughput(
                service.ThroughputRequest(worker_ids=["legacy", "offline"], duplex="full")
            )
            self.assertEqual(result, {"legacy": {"offline": "Update agent"}, "offline": {"legacy": "Disconnected"}})
            with self.assertRaises(HTTPException) as forbidden:
                await routes.worker_throughput_test(
                    service.ThroughputRequest(worker_ids=["legacy", "offline"], duplex="half"), None
                )
            self.assertEqual(forbidden.exception.status_code, 403)

    async def test_worker_cannot_reply_for_another_host_or_change_assigned_result_shape(self):
        request_id = uuid4()
        future = asyncio.get_running_loop().create_future()
        with patch.dict(service._pending, {request_id: ("a", {"b"}, True, future)}):
            for worker, result, code in [("b", {"b": [1, 2]}, 409), ("a", {"a": [1, 2]}, 422), ("a", {"b": [1, None]}, 422)]:
                with self.assertRaises(HTTPException) as rejected:
                    service.accept_reply(worker, service.ThroughputReply(request_id=request_id, result=result))
                self.assertEqual(rejected.exception.status_code, code)
            service.accept_reply("a", service.ThroughputReply(request_id=request_id, result={"b": [1, 2]}))
            self.assertEqual(future.result(), {"b": (1, 2)})
