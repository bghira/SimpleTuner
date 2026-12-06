"""Limit each agent credential to its repair run, including on an SSO listener."""

import asyncio

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from ..services.agents.runner import TOKEN_PREFIX
from ..services.cloud.auth.middleware import AuthContext
from ..services.cloud.auth.models import User


class AgentAccessGate:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            return await self.app(scope, receive, send)
        key = Headers(scope=scope).get("x-api-key", "")
        if not key.startswith(TOKEN_PREFIX):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        store = getattr(scope["app"].state, "agent_store", None)
        run = await asyncio.to_thread(store.authorize, key) if store else None
        if not run:
            return await JSONResponse({"detail": "Agent credential is invalid or expired"}, 401)(scope, receive, send)
        path = scope["path"]
        method = scope["method"]
        allowed = set()
        if method == "GET":
            for job_id in [run["job_id"], *run["children"]]:
                for suffix in ("", "/logs", "/logs/stream", "/monitor"):
                    allowed.add(f"/api/cloud/jobs/{job_id}{suffix}")
            allowed.update(f"/api/admin/workers/{w}/revision" for w in run["worker_ids"])
        elif method == "POST":
            allowed = {f"/api/cloud/jobs/{run['job_id']}/retry", "/api/system/shutdown"}
            for worker in run["worker_ids"]:
                allowed.update(f"/api/admin/workers/{worker}/{action}" for action in ("update", "resume"))
        if path not in allowed:
            return await JSONResponse({"detail": "Outside agent run scope"}, 403)(scope, receive, send)
        user = User(
            id=-1,
            username="simpletuner-agent",
            email="agent@simpletuner.invalid",
            display_name="SimpleTuner system agent",
            metadata={"agent_run_id": run["id"]},
            _effective_permissions={"job.view.all", "job.submit", "admin.workers"},
        )
        scope["remote_access_auth"] = AuthContext(user=user, is_authenticated=True)
        scope["simpletuner_agent_run"] = run
        return await self.app(scope, receive, send)
