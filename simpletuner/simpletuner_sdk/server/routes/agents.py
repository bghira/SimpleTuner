"""Administrator configuration, template editing and run history for notification agents."""

import asyncio
import json
import logging
import os
import sqlite3
from contextlib import aclosing
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from typing import Annotated, Awaitable, Callable
from urllib.parse import urlsplit

import requests
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.responses import StreamingResponse

from ..services.agents.context_window import context_window_tokens, prompt_budget
from ..services.agents.event_waits import WaitForEventAction
from ..services.agents.interact import (
    FORM_VALIDATION_TIMEOUT,
    MAX_ARGV_PROMPT,
    MAX_REPLY,
    MAX_STDIN_PROMPT,
    ChatRequest,
    FormResponse,
    HistoryChange,
    InteractError,
    InteractStore,
    ProgressKind,
    ask_cli,
    backend_ready,
    environment_context,
    form_answer,
    format_prompt,
    issue_form,
    load_backend,
    pending_form,
    supports_live_progress,
    training_environment_name,
    turn_idle_timeout,
)
from ..services.agents.interact_config import config_report
from ..services.agents.run_summary import render_summary, run_summary
from ..services.agents.runner import agent_api_url, executable_search_path, ollama_base_url, runtime_prompt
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
from ..services.agents.validation_review import validation_page, write_review_sheet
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


def config_view(cfg, launcher: AgentLauncherPreferences, context_limit: int | None):
    search_path = executable_search_path()
    installed = {name: which(name, path=search_path) is not None for name in ("codex", "claude", "gemini", "opencode")}
    return dict(
        **cfg,
        install=install_info(),
        events=EVENTS,
        variables=VARIABLES,
        installed=installed,
        backend_ready=backend_ready(cfg),
        context_window_tokens=context_limit,
        launcher=launcher.model_dump(),
    )


@router.get("/config")
def config(store: AgentStore = Depends(store_for_request)):
    cfg = store.config()
    return config_view(cfg, store.launcher_preferences(), context_window_tokens(AgentConfig.model_validate(cfg)))


@router.get("/run-summary")
async def get_run_summary(response: Response, job_id: str | None = Query(None, min_length=1, max_length=160)):
    response.headers["Cache-Control"] = "no-store"
    summary = await run_summary(job_id)
    if summary is None:
        raise HTTPException(404, "Training run not found")
    return summary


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
    limit = context_window_tokens(payload)
    if limit is not None and payload.max_context_tokens is not None and payload.max_context_tokens > limit:
        payload = payload.model_copy(update={"max_context_tokens": limit})
    store.save_config(payload)
    return config_view(payload.model_dump(), store.launcher_preferences(), limit)


@router.get("/templates")
def templates(store: AgentStore = Depends(store_for_request)):
    return {"templates": store.templates()}


class TemplateRequest(AgentTemplate):
    builtin: bool | None = Field(default=None, exclude=True)


class TemplateRenderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    environment: str = Field(min_length=1, max_length=256)
    job_id: str | None = Field(default=None, min_length=1, max_length=256)


@router.post("/templates/{template_id}/render")
def render_template(
    template_id: str,
    payload: TemplateRenderRequest,
    request: Request,
    response: Response,
    auth=Depends(agent_admin),
    store: AgentStore = Depends(store_for_request),
):
    response.headers["Cache-Control"] = "no-store"
    template = next((item for item in store.templates() if item["id"] == template_id), None)
    if template is None:
        raise HTTPException(404, "Agent template does not exist")
    if payload.job_id is not None:
        owner = None
        if not auth.has_permission("job.view.all"):
            auth.require_permission("job.view.own")
            owner = auth.user.id
        try:
            attempt, job_context = store.preview_job_context(payload.job_id, payload.environment, owner)
        except KeyError as exc:
            raise HTTPException(404, exc.args[0]) from exc
    else:
        try:
            environment = training_environment_name(payload.environment)
        except InteractError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        job_context = {
            "config_name": environment,
            "provider": None,
            "status": None,
            "worker_ids": [],
            "last_context": None,
            "prior_attempt": None,
        }
        attempt = None

    cfg = AgentConfig.model_validate(store.config())
    origin = getattr(request.app.state, "remote_access_origin", "http://localhost:8001")
    _, prompt, _ = runtime_prompt(
        template["prompt"],
        cfg,
        job_context,
        api_url=agent_api_url(cfg, origin),
        job_id=payload.job_id,
        attempt=attempt,
        event="manual",
        run_id="<preview>",
        wait_wake=None,
    )
    return {
        "prompt": prompt,
        "template_id": template_id,
        "environment": job_context["config_name"],
        "job_id": payload.job_id,
    }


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


RunPageSize = Annotated[int, Query(ge=1, le=100)]


@router.get("/runs")
def runs(
    store: AgentStore = Depends(store_for_request),
    archived: bool = False,
    page: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
    page_size: RunPageSize = 100,
):
    history = store.runs(archived=archived, limit=page_size + 1, offset=page * page_size)
    has_completed = bool(history) if archived else store.has_current_runs("completed")
    return {
        "runs": history[:page_size],
        "has_more": len(history) > page_size,
        "unread_failure": store.unread_failure(),
        "has_completed": has_completed,
        "can_clear_history": has_completed or (not archived and store.has_current_runs("failed")),
    }


@router.post("/runs/archive-completed")
def archive_completed_runs(
    store: AgentStore = Depends(store_for_request), run_id: str | None = None, page_size: RunPageSize = 100
):
    archived = store.archive_completed_runs(run_id)
    return {"archived": archived, **runs(store, page_size=page_size)}


@router.post("/runs/clear-completed")
def clear_completed_runs(
    store: AgentStore = Depends(store_for_request), archived: bool = False, page_size: RunPageSize = 100
):
    cleared = store.clear_run_history(archived=archived, include_failed=False)
    return {"cleared": cleared, **runs(store, archived, page_size=page_size)}


@router.post("/runs/clear-history")
def clear_history(store: AgentStore = Depends(store_for_request), page_size: RunPageSize = 100):
    cleared = store.clear_run_history()
    return {"cleared": cleared, **runs(store, page_size=page_size)}


@router.get("/runs/unread-failure")
def unread_failure(response: Response, store: AgentStore = Depends(store_for_request)):
    response.headers["Cache-Control"] = "no-store"
    return {"unread_failure": store.unread_failure()}


@router.post("/runs/acknowledge-all")
def acknowledge_all_runs(store: AgentStore = Depends(store_for_request)):
    count = store.acknowledge_all_failures()
    return {"acknowledged": count, "unread_failure": store.unread_failure()}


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


@router.get("/interact/sessions")
def interact_sessions(response: Response, auth=Depends(agent_admin), chat=Depends(interact_store)):
    response.headers["Cache-Control"] = "no-store"
    return {"sessions": chat.sessions(auth.user.id)}


class SessionTitle(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=80)


@router.put("/interact/{session_id}/title", status_code=204)
def rename_interact_session(session_id: str, payload: SessionTitle, auth=Depends(agent_admin), chat=Depends(interact_store)):
    try:
        chat.rename(session_id, auth.user.id, payload.title)
    except InteractError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@router.get("/interact/{session_id}")
def interact_history(session_id: str, response: Response, auth=Depends(agent_admin), chat=Depends(interact_store)):
    response.headers["Cache-Control"] = "no-store"
    try:
        return chat.history(session_id, auth.user.id)
    except InteractError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@router.delete("/interact/{session_id}/wait")
def cancel_chat_wait(
    session_id: str,
    response: Response,
    revision: str | None = Query(None, pattern=r"^[a-f0-9]{64}$"),
    auth=Depends(agent_admin),
    chat=Depends(interact_store),
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return chat.cancel_wait(session_id, auth.user.id, revision)
    except InteractError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@router.patch("/interact/{session_id}")
def change_interact_history(
    session_id: str, payload: HistoryChange, response: Response, auth=Depends(agent_admin), chat=Depends(interact_store)
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return chat.change_history(session_id, auth.user.id, payload)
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


async def _run_turn(
    store: AgentStore,
    settings: dict,
    cfg: AgentConfig,
    executable: str,
    prompt: str,
    *,
    on_activity: Callable[[], Awaitable[None]],
    image_path: Path | None = None,
    enrollment_dir: Path | None = None,
    on_progress: Callable[[ProgressKind], Awaitable[None]] | None = None,
):
    task = asyncio.create_task(
        ask_cli(
            cfg,
            executable,
            prompt,
            on_activity=on_activity,
            on_progress=on_progress,
            image_path=image_path,
            enrollment_dir=enrollment_dir,
        )
    )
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


async def _answer_chat(
    payload, user, store, prepared, template, messages, *, renew_lease, on_progress=None, wake=None, enrollment_url=None
):
    settings, cfg, executable, _, context = prepared
    dataset_scopes = context.pop("dataset_scopes", {}) if context else {}
    files = [
        str(path)
        for directory in cfg.directories()
        for name in ("AGENTS.md", "CLAUDE.md")
        if (path := directory / name).is_file()
    ]
    if files:
        context = {**(context or {}), "instruction_files": files}
    if wake:
        context = {**(context or {}), "wake_result": wake}
    budget = await asyncio.to_thread(prompt_budget, cfg)
    byte_limit = MAX_STDIN_PROMPT if cfg.backend in {"codex", "ollama", "claude"} else MAX_ARGV_PROMPT
    prompt = format_prompt(template, context, messages, budget_tokens=budget, byte_limit=byte_limit)
    async with turn_idle_timeout(renew_lease) as activity:

        async def run(text, *, image_path=None, enrollment_dir=None):
            await activity()
            result = await _run_turn(
                store,
                settings,
                cfg,
                executable,
                text,
                on_activity=activity,
                on_progress=on_progress,
                image_path=image_path,
                enrollment_dir=enrollment_dir,
            )
            await activity()
            return result

        reply, action = await run(prompt)
        if wake and action and action["type"] in {"run_summary", "review_validation_images"}:
            action.setdefault("job_id", wake["job_id"])
        if action and action["type"] == "run_summary":
            reply = render_summary(await run_summary(action.get("job_id")))
            if len(reply) > MAX_REPLY:
                reply = reply[: MAX_REPLY - 40].rsplit("\n", 1)[0] + "\nAdditional rows omitted from chat."
            action = None
        elif action and action["type"] == "enroll_worker":
            if not enrollment_url or wake:
                raise InteractError(
                    403, "Worker enrollment requires an interactive request with worker administration permission"
                )
            from ..services.cloud.audit import AuditEventType, audit_log
            from ..services.worker_repository import get_worker_repository
            from .workers import is_worker_connected

            repo = get_worker_repository()
            worker_id, ticket = await asyncio.to_thread(repo.issue_enrollment, action["name"], user.id)

            await audit_log(
                AuditEventType.CONFIG_CHANGED,
                "Issued worker enrollment from agent chat",
                actor_id=user.id,
                actor_username=user.username,
                target_type="worker",
                target_id=worker_id,
            )
            with TemporaryDirectory(prefix="simpletuner-enrollment-") as directory:
                path = Path(directory) / "enrollment"
                with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
                    stream.write(ticket)
                enrollment = {
                    "worker_id": worker_id,
                    "name": action["name"],
                    "private_file": str(path),
                    "orchestrator_url": enrollment_url,
                    "instructions": (
                        "Use the existing requested host or provision it using the site instructions. Transfer private_file as an opaque "
                        "file over the approved transport to a fresh, writable mode-0600 file on the worker. "
                        "Never read or print the file or kubeconfig. The ticket expires in ten minutes. Start "
                        "simpletuner worker --worker-token-file PATH --name NAME --orchestrator-url URL there "
                        "under the worker supervisor. Use this dashboard via reachable HTTPS or a loopback tunnel. "
                        "The worker replaces the file during enrollment; preserve it on restart. Report errors "
                        "accurately. Enroll only the requested worker; start training only when requested."
                    ),
                }
                followup = format_prompt(
                    template,
                    {**(context or {}), "worker_enrollment": enrollment},
                    messages,
                    budget_tokens=budget,
                    byte_limit=byte_limit,
                )
                reply, _ = await run(followup, enrollment_dir=path.parent)
                reply = reply.replace(ticket, "[redacted]").replace(str(path), "[enrollment file]")
            worker = await repo.get_worker(worker_id)
            state = "awaiting registration"
            if worker and worker.connected_at:
                state = "online" if is_worker_connected(worker_id) else "registered, disconnected"
            status = f"Dashboard worker {worker_id}: {state}."
            if worker and worker.gpu_info:
                gpu = worker.gpu_info
                status += f" Reported GPUs: {gpu.get('count', 0)} ({str(gpu.get('name', 'unknown'))[:128]})."
            reply = reply[: MAX_REPLY - len(status) - 2] + "\n\n" + status
            action = None
        elif action and action["type"] == "review_validation_images":
            page = await validation_page(action, payload.environment, user)
            with TemporaryDirectory(prefix="simpletuner-validation-review-") as directory:
                sheet = Path(directory) / "samples.jpg"
                report = await asyncio.to_thread(write_review_sheet, page, sheet)
                reply = report
                if sheet.is_file():
                    followup = format_prompt(
                        template,
                        {**(context or {}), "validation_samples": report},
                        messages,
                        budget_tokens=budget,
                        byte_limit=byte_limit,
                    )
                    try:
                        analysis, _ = await run(followup, image_path=sheet)
                    except InteractError as exc:
                        if exc.status != 502:
                            raise
                        analysis = (
                            f"Image review could not be completed. {exc}. Check that the configured model accepts images."
                        )
                    reply = analysis[: MAX_REPLY - len(report) - 2] + "\n\n" + report
            action = None
        elif action and action["type"] in {"inspect_config", "preview_config"}:
            report = await asyncio.to_thread(config_report, action, payload.environment, payload.unsaved_edits)
            if action["type"] == "inspect_config" and payload.environment:
                followup = format_prompt(
                    template,
                    {**context, "lookup_result": report},
                    messages,
                    budget_tokens=budget,
                    byte_limit=byte_limit,
                )
                explanation, _ = await run(followup)
                reply = explanation[: MAX_REPLY - len(report) - 2] + "\n\n" + report
            else:
                reply = report
            action = None
    wait = None
    if action and action["type"] == "wait_for_event":
        requested = WaitForEventAction.model_validate(action)
        job_id = requested.job_id or (wake and wake["job_id"])
        from ..services.cloud.storage.job_repository import get_job_repository

        jobs = get_job_repository()
        if job_id:
            job = await jobs.get(job_id)
            candidates = [job] if job else []
        else:
            candidates = await jobs.list_active_training_jobs(payload.environment)
        available = [
            j
            for j in candidates
            if j.provider != "captionflow"
            and not (j.metadata or {}).get("group_check")
            and j.can_access(user.id, user.has_permission("job.view.all"))
        ]
        if len(available) == 1:
            wait = requested.model_copy(update={"job_id": available[0].job_id})
            reply = f"Listening for {wait.event} on {wait.job_id}. I’ll check back in {wait.timeout_seconds} seconds if it doesn’t arrive."
        else:
            reply = (
                ("Choose a training job ID for this wait: " + ", ".join(j.job_id for j in available[:16]))
                if available
                else "No matching training job was found for this wait."
            )
        action = None
    assistant_message = {"role": "assistant", "content": reply}
    if wait:
        assistant_message["wait_scope"] = {"environment": payload.environment, "include_datasets": payload.include_datasets}
    if action and action["type"] == "request_form":
        action, scope = issue_form(action, payload.environment, dataset_scopes)
        assistant_message["action"] = action
        if scope:
            assistant_message["form_scope"] = scope
    elif action and action["type"] in {"parameter_search", "switch_environment"}:
        assistant_message["action"] = action
    return assistant_message, action, wait


async def _execute_turn(payload, user, chat, store, prepared, *, on_progress=None, enrollment_url=None):
    template = prepared[3]
    start = asyncio.create_task(
        asyncio.to_thread(chat.start, user.id, payload.session_id, payload.template_id, template, payload.revision)
    )
    try:
        session_id, lease, template, previous = await asyncio.shield(start)
    except asyncio.CancelledError:
        # A SQLite call already running in the thread can acquire a lease after cancellation.
        acquired = (await asyncio.gather(start, return_exceptions=True))[0]
        if not isinstance(acquired, BaseException):
            await asyncio.to_thread(chat.finish, acquired[0], acquired[1], None)
        raise
    completed = wait = None
    try:
        if payload.form_response is None:
            user_message = {"role": "user", "content": payload.message}
        else:
            user_message = await _form_user_message(payload.form_response, previous)
        last_action = previous[-1].get("action") if previous else None
        switch = payload.switch_result
        if switch and last_action == {"type": "switch_environment", "environment": switch.requested}:
            previous[-1]["switch_result"] = switch.model_dump()
        feedback = payload.parameter_search_result
        if feedback is not None:
            if last_action == {"type": "parameter_search", "query": feedback.query}:
                previous[-1]["parameter_search_result"] = feedback.model_dump()
        messages = [*previous, user_message]
        assistant_message, action, wait = await _answer_chat(
            payload,
            user,
            store,
            prepared,
            template,
            messages,
            renew_lease=lambda: chat.renew_lease(session_id, lease),
            enrollment_url=enrollment_url,
            on_progress=on_progress,
        )
        completed = [*messages, assistant_message]
    finally:
        try:
            saved = await asyncio.to_thread(chat.finish, session_id, lease, completed, wait)
        except InteractError:
            await asyncio.to_thread(chat.finish, session_id, lease, None)
            raise
    result = {"session_id": session_id, "reply": assistant_message["content"], "action": action, **saved}
    if payload.form_response is not None:
        result["user_message"] = user_message
    return result


async def resume_chat_wait(claim, chat, store):
    from ..services.cloud.auth.user_store import UserStore

    row, lease, wake = claim
    previous = json.loads(row["messages"])
    completed = wait = None
    reason = f"Received {wake['event']}" if wake["reason"] == "event" else f"Timed out waiting for {wake['requested_event']}"
    heading = f"{reason} on {wake['job_id']}."
    try:
        user = await UserStore().get_user(row["owner"])
        if not user or not user.is_active or not user.is_admin or not user.has_permission("admin.config"):
            raise InteractError(403, "The conversation owner no longer has agent access.")
        scope = previous[-1].get("wait_scope", {})
        payload = ChatRequest(message="Continue the pending conversation", **scope)
        prepared = await asyncio.to_thread(_prepare_turn, payload, store)
        message, _, wait = await _answer_chat(
            payload,
            user,
            store,
            prepared,
            row["template"],
            previous,
            renew_lease=lambda: chat.renew_lease(row["id"], lease),
            wake=wake,
        )
        message["content"] = (heading + "\n\n" + message["content"])[:MAX_REPLY]
        completed = [*previous, message]
    except Exception as exc:
        logging.getLogger(__name__).exception("Could not continue agent chat %s", row["id"])
        detail = str(exc) if isinstance(exc, InteractError) else "See the orchestrator log for details."
        completed = [*previous, {"role": "assistant", "content": f"{heading} I could not continue. {detail}"}]
    finally:
        try:
            await asyncio.to_thread(chat.finish, row["id"], lease, completed, wait)
        except InteractError as exc:
            if exc.status != 409:
                raise
            await asyncio.to_thread(chat.finish, row["id"], lease, None)
            logging.getLogger(__name__).info("Discarded a superseded chat continuation for %s", row["id"])
        except sqlite3.OperationalError:
            logging.getLogger(__name__).exception("Could not save chat continuation %s. Its lease will expire.", row["id"])


async def dispatch_chat_waits(chat, store):
    async with asyncio.TaskGroup() as group:
        while True:
            try:
                claimed = await asyncio.to_thread(chat.claim_wake)
            except sqlite3.OperationalError:
                logging.getLogger(__name__).exception("Could not check pending agent conversations")
                await asyncio.sleep(5)
                continue
            if claimed:
                group.create_task(resume_chat_wait(claimed, chat, store))
            else:
                await asyncio.sleep(1)


_NDJSON = "application/x-ndjson"
_INTERACT_HEADERS = {"Cache-Control": "no-store", "Vary": "Accept"}


def _accepts_progress(request: Request) -> bool:
    for value in request.headers.getlist("accept"):
        for entry in value.split(","):
            media_type, *params = entry.split(";")
            if media_type.strip().lower() != _NDJSON:
                continue
            quality = next(
                (value for key, _, value in (param.partition("=") for param in params) if key.strip().lower() == "q"),
                "1",
            )
            try:
                if 0 < float(quality) <= 1:
                    return True
            except ValueError:
                continue
    return False


async def _turn_events(payload, user, chat, store, prepared, *, enrollment_url=None):
    queue = asyncio.Queue(maxsize=16)

    async def progress(status: ProgressKind):
        if queue.full():
            queue.get_nowait()
        queue.put_nowait(status)

    def frame(**record):
        return json.dumps(record) + "\n"

    task = asyncio.create_task(
        _execute_turn(payload, user, chat, store, prepared, on_progress=progress, enrollment_url=enrollment_url)
    )
    next_status = asyncio.create_task(queue.get())
    try:
        while True:
            await asyncio.wait({task, next_status}, return_when=asyncio.FIRST_COMPLETED)
            if next_status.done():
                yield frame(type="progress", status=next_status.result())
                next_status = asyncio.create_task(queue.get())
            elif task.done():
                break
        try:
            result = task.result()
        except InteractError as exc:
            yield frame(type="error", detail=str(exc), status=exc.status)
        except Exception:
            logging.getLogger(__name__).exception("Interactive agent turn failed")
            yield frame(type="error", detail="The agent turn failed", status=500)
        else:
            yield frame(type="result", result=result)
    finally:
        for pending in (task, next_status):
            if not pending.done():
                pending.cancel()
        await asyncio.gather(task, next_status, return_exceptions=True)


class _InteractProgressResponse(StreamingResponse):
    async def __call__(self, scope, receive, send):
        # Watch for disconnect even while the CLI is quiet and there is nothing to send.
        async def stream():
            async with aclosing(self.body_iterator):
                try:
                    await self.stream_response(send)
                except OSError:
                    pass  # ASGI servers can also report a closed connection through send().

        sender = asyncio.create_task(stream())
        disconnected = asyncio.create_task(self.listen_for_disconnect(receive))
        try:
            done, _ = await asyncio.wait({sender, disconnected}, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in (sender, disconnected):
                if not task.done():
                    task.cancel()
            await asyncio.gather(sender, disconnected, return_exceptions=True)


@router.post("/interact")
async def interact_turn(
    payload: ChatRequest,
    request: Request,
    response: Response,
    auth=Depends(agent_admin),
    chat: InteractStore = Depends(interact_store),
    store: AgentStore = Depends(store_for_request),
):
    response.headers.update(_INTERACT_HEADERS)
    try:
        prepared = await asyncio.to_thread(_prepare_turn, payload, store)
        enrollment_url = None
        if auth.has_permission("admin.workers"):
            remote = getattr(request.app.state, "remote_access", None)
            enrollment_url = (remote and remote.advertised_url) or agent_api_url(prepared[1], str(request.base_url))
        if _accepts_progress(request) and supports_live_progress(prepared[1].backend):
            return _InteractProgressResponse(
                _turn_events(payload, auth.user, chat, store, prepared, enrollment_url=enrollment_url),
                media_type=_NDJSON,
                headers={**_INTERACT_HEADERS, "Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
            )
        return await _execute_turn(payload, auth.user, chat, store, prepared, enrollment_url=enrollment_url)
    except InteractError as exc:
        raise HTTPException(exc.status, str(exc), headers=_INTERACT_HEADERS) from exc
