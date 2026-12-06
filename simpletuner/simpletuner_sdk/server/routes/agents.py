"""Administrator configuration, template editing and run history for notification agents."""

from shutil import which
from urllib.parse import urlsplit

import requests
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ..services.agents.runner import executable_search_path, ollama_base_url
from ..services.agents.store import AgentStore
from ..services.agents.templates import EVENTS, VARIABLES, AgentConfig, AgentTemplate, FailureTrigger, install_info, loopback
from ..services.cloud.auth.middleware import get_auth_context


async def agent_admin(request: Request):
    auth = await get_auth_context(request)
    auth.require_permission("admin.config")
    if not auth.user or not auth.user.is_admin:
        raise HTTPException(403, "Agent administration requires an administrator")
    if not (auth.api_key or auth.session_id):
        # The implicit local administrator can run a binary as the server user.
        # Verify both peer and Host to exclude remote clients and DNS rebinding.
        if (
            not request.client
            or not loopback(request.client.host)
            or not loopback(request.url.hostname or "")
            or any(name in request.headers for name in ("forwarded", "x-forwarded-for", "x-real-ip"))
        ):
            raise HTTPException(403, "Sign in as an administrator to manage agents remotely")
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc != request.url.netloc:
        raise HTTPException(403, "Cross-origin agent administration is unavailable")
    return auth


router = APIRouter(prefix="/api/agents", tags=["agents"], dependencies=[Depends(agent_admin)])


def store_for_request(request: Request) -> AgentStore:
    return request.app.state.agent_store


def config_view(cfg):
    search_path = executable_search_path()
    installed = {name: which(name, path=search_path) is not None for name in ("codex", "claude", "gemini", "opencode")}
    return dict(**cfg, install=install_info(), events=EVENTS, variables=VARIABLES, installed=installed)


@router.get("/config")
def config(store: AgentStore = Depends(store_for_request)):
    return config_view(store.config())


@router.get("/ollama/models")
def ollama_models():
    try:
        response = requests.get(f"{ollama_base_url()}/models", timeout=(2, 4), allow_redirects=False)
        response.raise_for_status()
        models = [item["id"] for item in response.json()["data"]]
        if not all(isinstance(name, str) and name for name in models):
            raise ValueError("Invalid model identifier")
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, "Could not list Ollama models. Start Ollama and check its server address.") from exc
    return {"models": sorted(set(models))}


@router.put("/config")
def save_config(payload: AgentConfig, store: AgentStore = Depends(store_for_request)):
    store.save_config(payload)
    return config_view(payload.model_dump())


@router.get("/templates")
def templates(store: AgentStore = Depends(store_for_request)):
    return {"templates": store.templates()}


class TemplateRequest(AgentTemplate):
    builtin: bool | None = Field(default=None, exclude=True)


@router.post("/templates", status_code=201)
def create_template(payload: TemplateRequest, store: AgentStore = Depends(store_for_request)):
    return store.save_template(payload, builtin=payload.builtin)


@router.put("/templates/{template_id}")
def update_template(template_id: str, payload: TemplateRequest, store: AgentStore = Depends(store_for_request)):
    try:
        return store.save_template(payload, template_id, builtin=payload.builtin)
    except KeyError as exc:
        raise HTTPException(404, exc.args[0]) from exc


@router.patch("/templates/{template_id}/failure-trigger")
def update_failure_trigger(template_id: str, payload: FailureTrigger, store: AgentStore = Depends(store_for_request)):
    try:
        return store.save_template(payload, template_id)
    except KeyError as exc:
        raise HTTPException(404, exc.args[0]) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.delete("/templates/{template_id}")
def delete_template(template_id: str, store: AgentStore = Depends(store_for_request)):
    try:
        store.delete_template(template_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"success": True}


@router.get("/training-jobs")
def training_jobs(environment: str, auth=Depends(agent_admin), store: AgentStore = Depends(store_for_request)):
    owner = None if auth.has_permission("job.view.all") else auth.user.id
    return {"jobs": store.training_jobs(environment, owner)}


@router.get("/runs")
def runs(store: AgentStore = Depends(store_for_request)):
    return {"runs": store.runs(), "unread_failure": store.unread_failure()}


@router.get("/runs/{run_id}")
def get_run(run_id: str, store: AgentStore = Depends(store_for_request)):
    try:
        return store.run(run_id)
    except KeyError as exc:
        raise HTTPException(404, exc.args[0]) from exc


class AcknowledgeRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(pattern=r"^[0-9a-f]{32}$")


@router.post("/runs/{run_id}/acknowledge", status_code=204)
def acknowledge_run(run_id: str, payload: AcknowledgeRunRequest, store: AgentStore = Depends(store_for_request)):
    try:
        store.acknowledge(run_id, payload.version)
    except KeyError as exc:
        raise HTTPException(404, exc.args[0]) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    template_id: str = Field(min_length=1, max_length=128)
    job_id: str = Field(min_length=1, max_length=256)


@router.post("/runs", status_code=202)
def start_run(payload: RunRequest, store: AgentStore = Depends(store_for_request)):
    try:
        return store.manual(payload.template_id, payload.job_id)
    except KeyError as exc:
        raise HTTPException(404, exc.args[0]) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
