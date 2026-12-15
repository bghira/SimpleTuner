"""Require explicit credentials while the orchestrator publishes its listener."""

import re

from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse
from starlette.websockets import WebSocket

from ..services.cloud.auth.middleware import get_auth_context, get_auth_context_ws


class RemoteAccessGate:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind not in {"http", "websocket"} or not getattr(scope["app"].state, "remote_access_auth_required", False):
            return await self.app(scope, receive, send)
        scope["remote_access_auth_required"] = True
        path = scope["path"]
        if kind == "http":
            method = scope["method"]
            # Only these existing machine endpoints enforce their own credentials.
            if (
                (method == "GET" and path in {"/api/workers/stream", "/api/workers/queue"})
                or (
                    method == "POST"
                    and (
                        path
                        in {
                            "/api/webhooks/replicate/prediction",
                            "/api/workers/register",
                            "/api/workers/enroll",
                            "/api/workers/heartbeat",
                            "/api/workers/latency-result",
                            "/api/workers/throughput-result",
                            "/api/workers/inference/probe",
                            "/api/workers/dataset-preflight-result",
                            "/api/workers/model-cache-result",
                            "/api/workers/update-failed",
                        }
                        or re.fullmatch(
                            r"/api/workers/job/[^/]+/(status|validation|milestone|datasets|checkpoints|durable-checkpoint)",
                            path,
                        )
                    )
                )
                or (
                    method in {"PUT", "POST", "DELETE"}
                    and re.fullmatch(r"/api/workers/job/[^/]+/output-archive/[^/]+", path)
                )
                or (method == "GET" and re.fullmatch(r"/api/workers/inference/(probe/[^/]+|[^/]+/file/\d+)", path))
                or (method == "POST" and re.fullmatch(r"/api/workers/inference/[^/]+/(status|output)", path))
                or (method == "GET" and re.fullmatch(r"/api/workers/job/[^/]+/(resume-checkpoint|dataset-copy)", path))
                or (method == "PUT" and path.startswith("/api/cloud/storage/"))
            ):
                return await self.app(scope, receive, send)
            if (
                method == "GET"
                and (
                    (path.startswith("/static/") and not path.startswith("/static/avatars/"))
                    or path
                    in {
                        "/favicon.ico",
                        "/api/system/remote-access/probe",
                        "/api/users/meta/auth-status",
                        "/api/auth/external/available",
                        "/api/auth/external/oidc/start",
                        "/api/auth/external/oidc/callback",
                        "/api/auth/external/oidc/callback-redirect",
                    }
                )
                or (
                    method == "POST"
                    and path in {"/api/auth/login", "/api/auth/external/ldap/login", "/api/webhooks/replicate/probe"}
                )
            ):
                return await self.app(scope, receive, send)
            request = Request(scope, receive)
            auth = await get_auth_context(request)
        else:
            auth = await get_auth_context_ws(WebSocket(scope, receive, send))
        if (
            auth.user
            and auth.user.is_active
            and not (auth.user.username == "local" and auth.user.email == "local@localhost")
        ):
            scope["remote_access_auth"] = auth
            return await self.app(scope, receive, send)
        if kind == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        if method == "GET" and path.rstrip("/") in {"", "/web", "/web/login", "/web/trainer"}:
            if path != "/web/trainer":
                return await RedirectResponse("/web/trainer")(scope, receive, send)
            from ..routes.web import templates

            response = templates.TemplateResponse(
                request=request,
                name="trainer_htmx.html",
                context={"tabs": [], "configs": [], "defaults": {}, "webui_defaults": {}, "webui_theme": "dark"},
            )
        else:
            response = JSONResponse({"detail": "Authentication required"}, status_code=401)
        return await response(scope, receive, send)
