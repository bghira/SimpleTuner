"""Administrator configuration, template editing and run history for notification agents."""

import asyncio
from shutil import which
from urllib.parse import urlsplit

import requests
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..services.agents.interact import (
    FORM_VALIDATION_TIMEOUT,
    ChatRequest,
    FormResponse,
    InteractError,
    InteractStore,
    ask_cli,
    backend_ready,
    environment_context,
    form_answer,
    format_prompt,
    issue_form,
    load_backend,
    pending_form,
)
from ..services.agents.runner import executable_search_path, ollama_base_url
from ..services.agents.store import AgentStore
from ..services.agents.templates import (
    EVENTS,
    VARIABLES,
    AgentConfig,
    AgentLauncherPreferences,
    AgentTemplate,
    FailureTrigger,
    install_info,
    loopback,
)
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


def config_view(cfg, launcher: AgentLauncherPreferences):
    search_path = executable_search_path()
    installed = {name: which(name, path=search_path) is not None for name in ("codex", "claude", "gemini", "opencode")}
    return dict(
        **cfg,
        install=install_info(),
        events=EVENTS,
        variables=VARIABLES,
        installed=installed,
        backend_ready=backend_ready(cfg),
        launcher=launcher.model_dump(),
    )


@router.get("/config")
def config(store: AgentStore = Depends(store_for_request)):
    return config_view(store.config(), store.launcher_preferences())


@router.get("/launcher")
def launcher(response: Response, store: AgentStore = Depends(store_for_request)):
    response.headers["Cache-Control"] = "no-store"
    return dict(**store.launcher_preferences().model_dump(), backend_ready=backend_ready(store.config()))


@router.put("/launcher")
def save_launcher(payload: AgentLauncherPreferences, response: Response, store: AgentStore = Depends(store_for_request)):
    response.headers["Cache-Control"] = "no-store"
    store.save_launcher_preferences(payload)
    return dict(**payload.model_dump(), backend_ready=backend_ready(store.config()))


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
    return config_view(payload.model_dump(), store.launcher_preferences())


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


@router.get("/runs/{run_id}/log")
def session_log(
    run_id: str,
    response: Response,
    after: int = Query(default=0, ge=0, le=2**63 - 1),
    limit: int = Query(default=32, ge=1, le=64),
    store: AgentStore = Depends(store_for_request),
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return store.session_log(run_id, after, limit)
    except KeyError as exc:
        raise HTTPException(404, exc.args[0]) from exc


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


def interact_store(request: Request) -> InteractStore:
    return request.app.state.agent_interact_store


@router.get("/interact")
def interact_metadata(response: Response, store: AgentStore = Depends(store_for_request)):
    response.headers["Cache-Control"] = "no-store"
    return {
        "backend": store.config()["backend"],
        "templates": [{"id": item["id"], "name": item["name"]} for item in store.templates()],
    }


@router.get("/interact/{session_id}")
def interact_history(session_id: str, response: Response, auth=Depends(agent_admin), chat=Depends(interact_store)):
    response.headers["Cache-Control"] = "no-store"
    try:
        return chat.history(session_id, auth.user.id)
    except InteractError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@router.get("/interact/{session_id}/forms/{form_id}/browse")
def interact_browse_dataset(
    session_id: str,
    form_id: str,
    response: Response,
    field_id: str = Query(min_length=1, max_length=128),
    path: str | None = Query(default=None, max_length=1024),
    cursor: str | None = Query(default=None, max_length=4096),
    auth=Depends(agent_admin),
    chat: InteractStore = Depends(interact_store),
):
    from ..services.agents.interact_datasets import browse_dataset_path

    response.headers["Cache-Control"] = "no-store"
    try:
        action, environment, scopes = chat.pending_form(session_id, auth.user.id, form_id)
        field = next((field for field in action["fields"] if field["id"] == field_id), None)
        backend_id = field.get("backend_id") if field and field["type"] == "dataset_path" else None
        if not environment or not backend_id or backend_id not in scopes:
            raise InteractError(404, "Dataset path field not found.")
        return browse_dataset_path(environment, backend_id, path, scope=scopes[backend_id], cursor=cursor)
    except InteractError as exc:
        raise HTTPException(exc.status, str(exc), headers={"Cache-Control": "no-store"}) from exc


def _prepare_turn(payload: ChatRequest, store: AgentStore):
    settings = store.config()
    try:
        cfg, executable = load_backend(settings)
    except ValidationError as exc:
        raise InteractError(409, "Check the agent tool configuration before starting a chat") from exc
    if executable is None:
        raise InteractError(409, "Enable and configure an available agent tool before starting a chat")
    template = None
    if payload.template_id:
        if payload.session_id:
            raise InteractError(422, "Select a template only when starting a new conversation")
        selected = next((entry for entry in store.templates() if entry["id"] == payload.template_id), None)
        if selected is None:
            raise InteractError(404, "Template not found")
        template = selected["prompt"]
    context = (
        environment_context(payload.environment, include_datasets=payload.include_datasets) if payload.environment else None
    )
    return settings, cfg, executable, template, context


async def _run_turn(store: AgentStore, settings: dict, cfg: AgentConfig, executable: str, prompt: str):
    task = asyncio.create_task(ask_cli(cfg, executable, prompt))
    try:
        while True:
            await asyncio.wait({task}, timeout=1)
            if settings != await asyncio.to_thread(store.config):
                raise InteractError(409, "The agent configuration changed during this turn. Please try again")
            if task.done():
                return task.result()
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _form_user_message(payload: FormResponse, previous: list[dict]) -> dict:
    form, environment, scopes = pending_form(previous, payload.form_id)
    if environment is None:
        return form_answer(form, payload)

    from ..services.agents.interact_datasets import validate_dataset_path

    def validate_path(backend_id: str, value: str) -> str:
        return validate_dataset_path(environment, backend_id, value, scope=scopes[backend_id])

    try:
        async with asyncio.timeout(FORM_VALIDATION_TIMEOUT):
            return await asyncio.to_thread(form_answer, form, payload, validate_path)
    except TimeoutError as exc:
        raise InteractError(504, "The dataset path could not be verified in time") from exc


@router.post("/interact")
async def interact_turn(
    payload: ChatRequest,
    response: Response,
    auth=Depends(agent_admin),
    chat: InteractStore = Depends(interact_store),
    store: AgentStore = Depends(store_for_request),
):
    response.headers["Cache-Control"] = "no-store"
    try:
        settings, cfg, executable, template, context = await asyncio.to_thread(_prepare_turn, payload, store)
        dataset_scopes = context.pop("dataset_scopes", {}) if context else {}
        session_id, lease, template, previous = await asyncio.to_thread(
            chat.start, auth.user.id, payload.session_id, payload.template_id, template
        )
        completed = None
        try:
            if payload.form_response is None:
                user_message = {"role": "user", "content": payload.message}
            else:
                user_message = await _form_user_message(payload.form_response, previous)
            messages = [*previous, user_message]
            prompt = format_prompt(template, context, messages)
            reply, action = await _run_turn(store, settings, cfg, executable, prompt)
            assistant_message = {"role": "assistant", "content": reply}
            if action and action["type"] == "request_form":
                action, scope = issue_form(action, context["environment"] if context else None, dataset_scopes)
                assistant_message["action"] = action
                if scope:
                    assistant_message["form_scope"] = scope
            completed = [*messages, assistant_message]
        finally:
            await asyncio.to_thread(chat.finish, session_id, lease, completed)
        result = {"session_id": session_id, "reply": reply, "action": action}
        if payload.form_response is not None:
            result["user_message"] = user_message
        return result
    except InteractError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
