"""Relay runtime commands between worker SSE delivery and the rank-zero trainer."""

import asyncio
import logging
from contextlib import closing

import httpx

from .journal import RuntimeJournal

logger = logging.getLogger(__name__)


class RuntimeRelay:
    def __init__(self, path, execution, job_id, config):
        self.path = path
        self.execution = execution
        self.url = f"{config.orchestrator_url}/api/workers/job/{job_id}/runtime-config"
        self.token = config.worker_token
        self.wake = asyncio.Event()
        self.finished = False
        with closing(RuntimeJournal(path)) as journal:
            journal.begin(execution)

    async def run(self):
        with closing(RuntimeJournal(self.path, self.execution)) as journal:
            async with httpx.AsyncClient(headers={"X-Worker-Token": self.token}, timeout=5) as client:
                await self._sync(journal, client)

    async def _sync(self, journal, client):
        request = None
        while True:
            if not journal.ready():
                if self.finished:
                    return
                await asyncio.sleep(0.2)
                continue
            result = None
            if request:
                entry = journal.lookup(request["request_id"])
                if entry["status"] == "queued":
                    if self.finished:
                        return
                    await asyncio.sleep(0.1)
                    continue
                result = {k: v for k, v in entry.items() if k not in ("request", "created", "actor")}
            body = {"execution_id": self.execution, "snapshot": journal.snapshot(), "result": result}
            self.wake.clear()
            try:
                response = await client.post(self.url, json=body)
                if response.status_code in (401, 403, 404, 409):
                    return
                response.raise_for_status()
            except httpx.HTTPError as exc:
                logger.warning("Runtime acknowledgement unavailable: %s", type(exc).__name__)
                if self.finished:
                    return
                await asyncio.sleep(1)
                continue
            request = response.json()["request"]
            if self.finished:
                return
            if request:
                journal.enqueue(request, None)
            else:
                await self.wake.wait()
