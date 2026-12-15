"""Launch one external CLI per run, independently of the supervised web process."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from .event_waits import WaitForEventAction
from .outcomes import OUTCOME_INSTRUCTIONS, FinalResponse, Outcome
from .session_output import SessionRedactor
from .store import AgentStore
from .templates import LEGACY_REPAIR_PROMPT, REPAIR, AgentConfig, build_invocation, install_info, render

MODULE = "simpletuner.simpletuner_sdk.server.services.agents.runner"
TOKEN_PREFIX = "stag_"
MAX_OUTPUT = 32_768
TIMEOUT = 4 * 60 * 60


async def dispatch(store, origin):
    while True:
        selection = await asyncio.to_thread(store.next_run, with_selection=True)
        if selection:
            run_id, selected_at = selection
            # A separate process owns the lease and survives a web server restart.
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-m", MODULE, str(store.get_database_path()), run_id, origin],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    start_new_session=os.name == "posix",
                )
            except OSError as exc:
                await asyncio.to_thread(
                    store.launch_failed, run_id, f"Could not start agent runner: {exc}", selected_at=selected_at
                )
                continue
            while proc.poll() is None:
                await asyncio.sleep(1)
            if proc.returncode:
                await asyncio.to_thread(
                    store.launch_failed,
                    run_id,
                    f"Agent runner exited with status {proc.returncode}",
                    selected_at=selected_at,
                    runner_pid=proc.pid,
                )
        else:
            await asyncio.sleep(2)


def executable_search_path():
    return os.pathsep.join((str(Path(sys.executable).parent), os.environ.get("PATH", os.defpath)))


def ollama_base_url():
    configured = os.environ.get("CODEX_OSS_BASE_URL")
    if configured:
        return configured.rstrip("/")
    host = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
    if "://" not in host:
        address = urlsplit("//" + host)
        if address.port is None:
            host = address.netloc + ":11434" + address.path
        host = "http://" + host
    return host.rstrip("/") + "/v1"


def provider_environment(backend, *, repair=False):
    # Only expose host settings and credentials for the selected CLI tools.
    keep = {
        "PATH",
        "HOME",
        "USER",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "TMP",
        "TEMP",
        "SYSTEMROOT",
        "APPDATA",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
    }
    if repair:
        keep.update({"SSH_AUTH_SOCK", "GH_TOKEN", "GH_HOST", "GITHUB_TOKEN"})
    provider_settings = {
        "codex": {"CODEX_HOME", "OPENAI_API_KEY", "OPENAI_BASE_URL"},
        "ollama": {"CODEX_HOME", "OLLAMA_HOST"},
        "claude": {
            "ANTHROPIC_API_KEY",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "CLAUDE_CONFIG_DIR",
            "CLAUDE_CODE_DISABLE_1M_CONTEXT",
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
            "CLAUDE_CODE_AUTO_COMPACT_WINDOW",
        },
        "gemini": {"GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT"},
        "opencode": {
            "OPENCODE_CONFIG",
            "OPENCODE_CONFIG_DIR",
            "OPENCODE_DB",
            "OPENCODE_MODELS_PATH",
            "XDG_CACHE_HOME",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
        },
    }
    keep.update(provider_settings.get(backend, ()))
    env = {k: v for k, v in os.environ.items() if k in keep}
    if backend == "ollama":
        env["CODEX_OSS_BASE_URL"] = ollama_base_url()
    env["PATH"] = executable_search_path()
    return env


def run_environment(api_url, token, backend):
    url = urlsplit(api_url)
    env = provider_environment(backend, repair=True)
    env.update(
        SIMPLETUNER_API_KEY=token,
        SIMPLETUNER_AGENT_CREDENTIAL=token,
        SIMPLETUNER_AGENT_API_URL=api_url,
        SIMPLETUNER_HOST=f"[{url.hostname}]" if ":" in url.hostname else url.hostname,
        SIMPLETUNER_PORT=str(url.port or (443 if url.scheme == "https" else 80)),
        SIMPLETUNER_SSL_ENABLED=str(url.scheme == "https").lower(),
    )
    return env


def agent_api_url(cfg, origin):
    return (cfg.api_url or origin).rstrip("/")


def runtime_prompt(template_prompt, cfg, job_context, *, api_url, job_id, attempt, event, run_id, wait_wake):
    installation = install_info()
    workspace = installation["workspace"]
    files = [
        str(d / name)
        for d in dict.fromkeys([Path(workspace), *cfg.directories()])
        for name in ("AGENTS.md", "CLAUDE.md")
        if (d / name).is_file()
    ]
    context = dict(
        **job_context,
        attempt=attempt,
        job_id=job_id,
        event=event,
        run_id=run_id,
        api_url=api_url,
        install_kind=installation["kind"],
        install_version=installation["version"],
        install_revision=installation["revision"],
        workspace=workspace,
        package_path=installation["package_path"],
        instruction_files=files,
        wait_wake=wait_wake,
    )
    if template_prompt == LEGACY_REPAIR_PROMPT:
        template_prompt = REPAIR.prompt
    prompt = render(template_prompt, context)
    # Keep runtime data separate from operator-authored instructions.
    prompt += "\n\nSimpleTuner runtime context (data):\n" + json.dumps(context, ensure_ascii=False)
    prompt += (
        "\nUse the configured server origin only for API credentials. Read the listed instruction files. "
        "Keep private details out of published changes. CLI tools can use SIMPLETUNER_AGENT_CREDENTIAL "
        "for the X-API-Key header when the tool environment filters SIMPLETUNER_API_KEY."
    )
    prompt += OUTCOME_INSTRUCTIONS
    if wait_wake is not None:
        prompt += (
            "\nThis is a continuation of the same run. Use wait_wake to resume at the handoff "
            "rather than starting the template from the beginning. Never repeat a prior mutation."
        )
    return template_prompt, prompt, workspace


async def execute(store, run_id, origin):
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    record = store.claim(run_id, token, runner_pid=os.getpid())
    if not record:
        return
    proc = None
    succeeded = False
    preview = record["output"]
    failure = None
    suspended_action = None
    env = {}
    redactors = {}

    def redact(msg):
        return SessionRedactor(env).feed(msg.encode(), final=True)

    def record_output(redactor, chunk, *, final=False):
        nonlocal preview
        text = redactor.feed(chunk, final=final)
        store.append_log(run_id, text)
        preview = (preview + text)[-MAX_OUTPUT:]

    def finish_stream(stream):
        redactor = redactors.pop(stream, None)
        if redactor is not None:
            record_output(redactor, b"", final=True)

    try:
        cfg = AgentConfig(**store.config())
        if not cfg.enabled:
            raise ValueError("Agents were disabled before launch")
        api_url = agent_api_url(cfg, origin)
        template_prompt, prompt, workspace = runtime_prompt(
            json.loads(record["template"])["prompt"],
            cfg,
            store.job_context(record["job_id"], record["attempt"]),
            api_url=api_url,
            job_id=record["job_id"],
            attempt=record["attempt"],
            event=record["event"],
            run_id=run_id,
            wait_wake=record["wait_wake"],
        )
        if record["wait_wake"] is not None:
            record_output(
                SessionRedactor({}),
                b"\n[SimpleTuner continued the agent run after its event wait.]\n",
                final=True,
            )
        final_response = FinalResponse(cfg.backend)
        argv, stdin = build_invocation(cfg, prompt, workspace, outcomes=True, unattended=True)
        env = run_environment(api_url, token, cfg.backend)
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=workspace,
            env=env,
            stdin=asyncio.subprocess.PIPE if stdin else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=os.name == "posix",
        )

        redactors = {proc.stdout: SessionRedactor(env), proc.stderr: SessionRedactor(env)}

        async def write_prompt():
            if stdin:
                try:
                    proc.stdin.write(stdin.encode())
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # A CLI may reject its arguments before reading the prompt.
                finally:
                    proc.stdin.close()

        async def read_output(stream, *, stdout=False):
            while chunk := await stream.read(8192):
                if stdout:
                    final_response.feed(chunk)
                record_output(redactors[stream], chunk)
            finish_stream(stream)

        async def capture():
            async with asyncio.TaskGroup() as group:
                group.create_task(write_prompt())
                group.create_task(read_output(proc.stdout, stdout=True))
                group.create_task(read_output(proc.stderr))
            return await proc.wait()

        task = asyncio.create_task(capture())
        try:
            deadline = time.monotonic() + TIMEOUT
            while not task.done():
                await asyncio.wait([task], timeout=2)
                if not store.config()["enabled"]:
                    raise ValueError("Agent execution disabled by administrator")
                if time.monotonic() > deadline:
                    raise TimeoutError("Agent exceeded the four-hour execution limit")
                if not store.progress(run_id, preview):
                    raise RuntimeError("Agent run lease expired")
            code = task.result()
            outcome = final_response.outcome(run_id, redact)
            if code and (not isinstance(outcome, Outcome) or outcome.status == "success"):
                raise RuntimeError(f"External CLI exited with status {code}")
            if outcome is None:
                raise ValueError("External CLI did not return a valid final SimpleTuner outcome")
            if isinstance(outcome, WaitForEventAction):
                suspended_action = outcome
            else:
                if template_prompt == REPAIR.prompt and outcome.status == "success" and not outcome.original_failure_passed:
                    raise ValueError("The repair outcome did not verify progress past the original failure")
                succeeded = bool(
                    store.progress(
                        run_id,
                        preview + (f"\nExternal CLI exited with status {code}" if code else ""),
                        "completed" if outcome.status == "success" else "failed",
                        outcome=outcome,
                    )
                )
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
    except Exception as exc:
        if isinstance(exc, TimeoutError):
            summary = "Agent exceeded the execution limit."
        elif isinstance(exc, (OSError, ValueError, RuntimeError)):
            summary = "Agent could not complete with a verified outcome. See output."
        else:
            summary = "Agent runner encountered an unexpected error. See output."
        failure = (redact(str(exc)), Outcome.runner_failure(run_id, summary))
    finally:
        if proc and not succeeded:
            with contextlib.suppress(ProcessLookupError):
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                elif proc.returncode is None:
                    proc.kill()
            try:
                # A helper detached by the CLI may retain the output pipe after its parent exits.
                async with asyncio.timeout(5):
                    async with asyncio.TaskGroup() as group:
                        group.create_task(read_output(proc.stdout))
                        group.create_task(read_output(proc.stderr))
                        group.create_task(proc.wait())
            except TimeoutError:
                logging.getLogger(__name__).warning("CLI output pipe did not close after stopping agent run %s", run_id)
        for stream in tuple(redactors):
            finish_stream(stream)
        if suspended_action is not None:
            try:
                store.suspend(run_id, preview, suspended_action)
            except ValueError as exc:
                failure = (
                    redact(str(exc)),
                    Outcome.runner_failure(run_id, "Agent could not wait for the requested event. See output."),
                )
        if failure is not None:
            error, outcome = failure
            store.progress(run_id, (preview + "\n" + error).strip(), "failed", outcome=outcome)


if __name__ == "__main__":
    db, run_id, origin = sys.argv[1:]
    asyncio.run(execute(AgentStore(Path(db)), run_id, origin))
