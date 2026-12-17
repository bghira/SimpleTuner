import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from simpletuner.simpletuner_sdk.server.routes import audit
from simpletuner.simpletuner_sdk.server.services.cloud.audit import AuditEventType, AuditStore


class AuditLogTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(AuditStore, "_instance", None))
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.audit.get_default_config_dir",
                return_value=Path(directory),
            )
        )
        self.enterContext(patch.object(AuditStore, "_forward_to_webhook"))
        self.store = AuditStore()
        self.enterContext(patch.object(audit, "get_audit_store", return_value=self.store))
        app = FastAPI()
        app.include_router(audit.router)
        app.dependency_overrides[audit.check_audit_access] = lambda: None
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        )

    async def test_filtered_security_events(self):
        async def record(event, username, target):
            return await self.store.log(event, "example", actor_username=username, target_id=target)

        failed = AuditEventType.AUTH_LOGIN_FAILED
        match = await record(failed, "alice", "A")
        await record(failed, "bob", "A")
        await record(failed, "alice", "B")
        await record(AuditEventType.AUTH_LOGIN_SUCCESS, "alice", "A")
        await record(AuditEventType.PERMISSION_DENIED, "alice", "A")
        params = {"target_id": "A", "actor_username": "alice", "event_type": failed.value}
        for url in ("/api/audit", "/api/audit/security"):
            with self.subTest(url=url):
                response = await self.client.get(url, params=params)
                self.assertEqual([e["id"] for e in response.json()["entries"]], [match])
                self.assertEqual((await self.client.get(url, params={"limit": 501})).status_code, 422)
        params["event_type"] = AuditEventType.AUTH_LOGIN_SUCCESS.value
        response = await self.client.get("/api/audit/security", params=params)
        self.assertEqual(response.json()["entries"], [])

    async def test_new_events_do_not_shift_the_next_page(self):
        event = AuditEventType.PERMISSION_DENIED
        first = await self.store.log(event, "first", actor_id=0)
        second = await self.store.log(event, "second", actor_id=0)
        params = {"limit": 1, "actor_id": 0}
        page = (await self.client.get("/api/audit", params=params)).json()
        self.assertEqual(page["entries"][0]["id"], second)
        self.assertTrue(page["has_more"])
        await self.store.log(event, "newer", actor_id=0)
        params["before_id"] = second
        page = (await self.client.get("/api/audit", params=params)).json()
        self.assertEqual(page["entries"][0]["id"], first)
        self.assertFalse(page["has_more"])
