"""Discover a context ceiling without changing the CLI's own context settings."""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

import requests

from .runner import ollama_base_url
from .templates import AgentConfig, loopback

# Explicit models from Gemini CLI's core/tokenLimits.ts, not the CLI's generic fallback.
_GEMINI_CONTEXT = {
    "gemini-2.5-pro": 1_048_576,
    "gemini-2.5-flash": 1_048_576,
    "gemini-2.5-flash-lite": 1_048_576,
    "gemini-3-pro-preview": 1_048_576,
    "gemini-3-flash-preview": 1_048_576,
    "gemini-3.1-pro-preview": 1_048_576,
    "gemma-4-31b-it": 256_000,
    "gemma-4-26b-a4b-it": 256_000,
}


# Only keep numbers reported by recent completed Claude turns, never session contents.
_CLAUDE_OBSERVATIONS: OrderedDict[tuple, tuple[float, int]] = OrderedDict()
_CLAUDE_OBSERVATION_LOCK = Lock()
_CLAUDE_OBSERVATION_TTL = 300


def claude_result_context(event: dict, model: str) -> int | None:
    if event.get("subtype") != "success" or event.get("is_error") is not False:
        return None
    usage = _table(event, "modelUsage")
    if model:
        matched = _table(usage, model) or _table(usage, model.removesuffix("[1m]"))
        if matched:
            return _positive(matched.get("contextWindow"))
    if len(usage) == 1:
        # A default or alias can be resolved from an unambiguous terminal event.
        record = next(iter(usage.values()))
        return _positive(record.get("contextWindow")) if isinstance(record, dict) else None
    return None


def _claude_context_key(model: str) -> tuple:
    return (
        model,
        *(
            os.environ.get(name)
            for name in (
                "ANTHROPIC_BASE_URL",
                "CLAUDE_CONFIG_DIR",
                "CLAUDE_CODE_DISABLE_1M_CONTEXT",
                "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
            )
        ),
    )


def remember_claude_context(model: str, limit: int | None) -> None:
    key = _claude_context_key(model)
    with _CLAUDE_OBSERVATION_LOCK:
        _CLAUDE_OBSERVATIONS.pop(key, None)
        if limit is not None:
            _CLAUDE_OBSERVATIONS[key] = (monotonic() + _CLAUDE_OBSERVATION_TTL, limit)
        if len(_CLAUDE_OBSERVATIONS) > 32:
            _CLAUDE_OBSERVATIONS.popitem(last=False)


def _claude_limit(model: str) -> int | None:
    with _CLAUDE_OBSERVATION_LOCK:
        expires, limit = _CLAUDE_OBSERVATIONS.get(_claude_context_key(model), (0, None))
        return limit if monotonic() < expires else None


def _positive(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _minimum(*values) -> int | None:
    return min((v for value in values if (v := _positive(value)) is not None), default=None)


def _read(path: Path, *, toml=False) -> dict:
    try:
        with path.open("rb") as stream:
            data = stream.read(16 * 1024 * 1024 + 1)
        if len(data) <= 16 * 1024 * 1024:
            parsed = tomllib.loads(data.decode("utf-8")) if toml else json.loads(data)
            if isinstance(parsed, dict):
                return parsed
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _table(value, *keys):
    for key in keys:
        if not isinstance(value, dict):
            return {}
        value = value.get(key)
    return value if isinstance(value, dict) else {}


def _codex_limit(cfg: AgentConfig) -> int | None:
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    native = _read(home / "config.toml", toml=True)
    profile = native.get("profile")
    if isinstance(profile, str):
        native.update(_table(native, "profiles", profile))
    configured = _positive(native.get("model_context_window"))
    if cfg.backend == "ollama":
        return configured
    model = cfg.model or native.get("model")
    # A provider override can route the same identifier to an unrelated server.
    if not model or native.get("model_provider", "openai") != "openai" or os.environ.get("OPENAI_BASE_URL"):
        return configured
    catalog = native.get("model_catalog_json")
    if isinstance(catalog, str):
        catalog_path = Path(catalog).expanduser()
        models = _read(catalog_path if catalog_path.is_absolute() else home / catalog_path).get("models", ())
    else:
        models = _read(home / "models_cache.json").get("models", ())

    def find_model(entries):
        if not isinstance(entries, (list, tuple)):
            return {}
        return next((entry for entry in entries if isinstance(entry, dict) and entry.get("slug") == model), {})

    matched = find_model(models)
    if not matched:
        return configured
    base = configured or _positive(matched.get("context_window"))
    # Codex permits larger explicit windows, but limits them to the catalog's maximum.
    window = _minimum(base, matched.get("max_context_window"))
    percent = _positive(matched.get("effective_context_window_percent"))
    return _positive(window * percent // 100) if window and percent is not None and percent <= 100 else window


def _ollama_limit(model: str) -> int | None:
    endpoint = ollama_base_url()
    host = urlsplit(endpoint)
    if (
        not model
        or not endpoint.endswith("/v1")
        or host.scheme not in {"http", "https"}
        or not host.hostname
        or not loopback(host.hostname)
    ):
        return None
    name = model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"
    base = endpoint.removesuffix("/v1")
    with requests.Session() as session:
        session.trust_env = False
        try:
            running = session.get(base + "/api/ps", timeout=(0.5, 1), allow_redirects=False)
            running.raise_for_status()
            for entry in running.json().get("models", ()):
                if entry.get("name", entry.get("model")) == name:
                    if limit := _positive(entry.get("context_length")):
                        return limit
            info = session.post(base + "/api/show", json={"model": model}, timeout=(0.5, 1), allow_redirects=False)
            info.raise_for_status()
            data = info.json()
            parameters = re.search(r"(?m)^num_ctx\s+(\d+)\s*$", data.get("parameters") or "")
            model_info = _table(data, "model_info")
            architecture = model_info.get("general.architecture")
            # The architecture limit alone does not tell us the runtime allocation.
            if parameters:
                return _minimum(int(parameters[1]), model_info.get(f"{architecture}.context_length"))
        except (requests.RequestException, ValueError, AttributeError, TypeError):
            return None


def _opencode_limit(model: str) -> int | None:
    provider, sep, model_id = model.partition("#")[0].partition("/")
    if not sep:
        return None
    override = os.environ.get("OPENCODE_CONFIG")
    catalog = os.environ.get("OPENCODE_MODELS_PATH")
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "opencode"
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "opencode"
    configured_dir = Path(os.environ.get("OPENCODE_CONFIG_DIR") or config)
    limits = []
    paths = dict.fromkeys(
        (
            Path(catalog) if catalog else cache / "models.json",
            config / "opencode.json",
            configured_dir / "opencode.json",
            Path(override) if override else None,
        )
    )
    for path in paths:
        if path is None:
            continue
        data = _read(path)
        registry = data.get("providers", data.get("provider", data))
        record = _table(registry, provider, "models", model_id, "limit")
        window, input_limit, output = (_positive(record.get(key)) for key in ("context", "input", "output"))
        if input_limit is None and window and output and output < window:
            input_limit = window - output
        limits.append(_minimum(window, input_limit))
    return _minimum(*limits)


def context_window_tokens(cfg: AgentConfig) -> int | None:
    if cfg.backend == "codex":
        return _codex_limit(cfg)
    if cfg.backend == "ollama":
        return _minimum(_codex_limit(cfg), _ollama_limit(cfg.model))
    if cfg.backend == "gemini":
        return _GEMINI_CONTEXT.get(cfg.model)
    if cfg.backend == "opencode":
        return _opencode_limit(cfg.model)
    if cfg.backend == "claude":
        return _claude_limit(cfg.model)
    return None


def prompt_budget(cfg: AgentConfig) -> int | None:
    return _minimum(cfg.max_context_tokens, context_window_tokens(cfg))


def native_context_override(cfg: AgentConfig, workspace: str) -> int | None:
    requested = cfg.max_context_tokens
    if cfg.backend != "codex" or requested is None:
        return None
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    user_config = home / "config.toml"
    native = _read(user_config, toml=True)
    # Only lower a context already set explicitly in the user's CLI settings. A
    # trusted project layer can override it, so leave Codex in charge in that case.
    if (
        native.get("profile")
        or native.get("model_provider", "openai") != "openai"
        or os.environ.get("OPENAI_BASE_URL")
        or not _positive(native.get("model_context_window"))
    ):
        return None
    root = Path(workspace)
    if any(
        (project := path / ".codex" / "config.toml") != user_config and project.is_file() for path in (root, *root.parents)
    ):
        return None
    limit = _codex_limit(cfg)
    return requested if limit is not None and requested < limit else None
