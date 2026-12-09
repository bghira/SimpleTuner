import asyncio
import json
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from simpletuner.simpletuner_sdk.server.middleware.remote_access import RemoteAccessGate
from simpletuner.simpletuner_sdk.server.routes.workers import router
from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository
from simpletuner.worker_enrollment import worker_token_from_file


class WorkerEnrollmentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        WorkerRepository.reset_instance()
        self.addCleanup(WorkerRepository.reset_instance)
        self.repo = WorkerRepository(self.root / "workers.db")
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_repository.get_worker_repository", return_value=self.repo
            )
        )
        app = FastAPI()
        app.state.remote_access_auth_required = True
        app.add_middleware(RemoteAccessGate)
        app.include_router(router)
        self.origin = "https://panel.example"
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=self.origin)
        )
        self.worker_id, self.ticket = self.repo.issue_enrollment("studio", 17)
        self.path = self.root / "worker.credentials"
        self.path.write_text(self.ticket)
        self.path.chmod(0o600)

    async def test_lost_exchange_response_restarts_with_same_worker_then_registers(self):
        real_post = self.client.post

        async def lose_response(*args, **kwargs):
            result = await real_post(*args, **kwargs)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.headers["cache-control"], "no-store")
            raise httpx.ReadError("Connection interrupted")

        with patch.object(self.client, "post", lose_response), self.assertRaises(httpx.ReadError):
            await worker_token_from_file(self.path, self.origin, self.client)
        pending = json.loads(self.path.read_text())
        token = await worker_token_from_file(self.path, self.origin, self.client)
        self.assertNotIn(self.ticket, self.path.read_text())
        self.assertNotIn(pending["claim"], self.path.read_text())
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with patch.object(self.client, "post", side_effect=AssertionError("credential already exchanged")):
            self.assertEqual(await worker_token_from_file(self.path, self.origin, self.client), token)
        body = {"name": "studio", "gpu_info": {"count": 1}, "persistent": False}
        for rejected in (self.ticket, pending["claim"]):
            result = await self.client.post("/api/workers/register", headers={"X-Worker-Token": rejected}, json=body)
            self.assertEqual(result.status_code, 401)
        result = await self.client.post("/api/workers/register", headers={"X-Worker-Token": token}, json=body)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["worker_id"], self.worker_id)
        self.assertEqual((await self.repo.get_worker(self.worker_id)).user_id, 17)
        self.assertIsNone(self.repo.exchange_enrollment(self.ticket, pending["claim"]))
        await self.repo.update_worker(self.worker_id, {"token_hash": self.repo.hash_token("rotated")})
        self.assertIsNone(self.repo.exchange_enrollment(self.ticket, pending["claim"]))
        await self.repo.delete_worker(self.worker_id)
        self.assertIsNone(self.repo.exchange_enrollment(self.ticket, pending["claim"]))

    async def test_first_claim_wins_and_expiry_does_not_create_a_worker(self):
        results = await asyncio.gather(
            *(asyncio.to_thread(self.repo.exchange_enrollment, self.ticket, secrets.token_hex(32)) for _ in range(6))
        )
        self.assertEqual(sum(value is not None for value in results), 1)
        worker_id, ticket = self.repo.issue_enrollment("unused", 17)
        with self.repo.transaction() as db:
            db.execute("UPDATE worker_enrollments SET expires_at=0 WHERE worker_id=?", (worker_id,))
        result = await self.client.post(
            "/api/workers/enroll", headers={"X-Worker-Token": ticket, "X-Worker-Claim": secrets.token_hex(32)}
        )
        self.assertEqual(result.status_code, 401)
        self.assertIsNone(await self.repo.get_worker(worker_id))
        self.path.write_text(ticket)
        with self.assertRaisesRegex(ValueError, "fresh ticket"):
            await worker_token_from_file(self.path, self.origin, self.client)

    async def test_rejects_insecure_transport_or_credential_file(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            await worker_token_from_file(self.path, "http://panel.example", self.client)
        self.path.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "private"):
            await worker_token_from_file(self.path, self.origin, self.client)
        self.assertIsNone(await self.repo.get_worker(self.worker_id))
