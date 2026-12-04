import json
import os
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from simpletuner.helpers.data_backend.dataset_types import get_arg_value
from simpletuner.helpers.training.multi_process import _get_rank
from simpletuner.helpers.training.state_tracker import StateTracker

_PLACEHOLDER_PATTERN = re.compile(r"\{([^{}]+)\}")


def resolve_string_placeholders(
    value: str, *, variables: Mapping[str, object] | None = None, environment: Mapping[str, str] | None = None
) -> str:
    """Resolve supported placeholders in a string value."""

    if not isinstance(value, str):
        return value

    def _replace(match: re.Match[str]) -> str:
        token = match.group(1)
        if token.startswith("env:"):
            return (os.environ if environment is None else environment).get(token[4:], "")
        if token.startswith("rank_group:") and variables is not None and "global_rank" in variables:
            size = token.removeprefix("rank_group:")
            if not re.fullmatch(r"[1-9][0-9]*", size):
                raise ValueError("rank_group requires a positive integer group size, for example {rank_group:2}")
            return str(int(variables["global_rank"]) // int(size))
        if variables is not None and token in variables:
            resolved = variables[token]
            return "" if resolved is None else str(resolved)
        return match.group(0)

    return _PLACEHOLDER_PATTERN.sub(_replace, value)


def resolve_value_placeholders(
    value: Any, *, variables: Mapping[str, object] | None = None, environment: Mapping[str, str] | None = None
) -> Any:
    """Recursively resolve placeholders in strings nested inside lists and dicts."""

    if isinstance(value, str):
        return resolve_string_placeholders(value, variables=variables, environment=environment)
    if isinstance(value, list):
        return [resolve_value_placeholders(item, variables=variables, environment=environment) for item in value]
    if isinstance(value, tuple):
        return tuple(resolve_value_placeholders(item, variables=variables, environment=environment) for item in value)
    if isinstance(value, dict):
        return {
            key: resolve_value_placeholders(item, variables=variables, environment=environment)
            for key, item in value.items()
        }
    return value


def resolve_dataset_config_placeholders(
    backend: dict,
    args,
    *,
    global_rank: int | None = None,
    environment: Mapping[str, str] | None = None,
    resolve_rank: bool = True,
) -> dict:
    """Resolve dataset templates in the process that opens the backend."""
    variables = {
        "model_family": get_arg_value(args, "model_family", ""),
        "output_dir": get_arg_value(args, "output_dir") or os.path.join(os.getcwd(), ".simpletuner_output"),
        "id": backend.get("id") or "",
    }
    if resolve_rank:
        variables["global_rank"] = _get_rank() if global_rank is None else global_rank
    return resolve_value_placeholders(backend, variables=variables, environment=environment)


def render_modelspec_comment(value: Any, *, variables: Mapping[str, object] | None = None) -> str | None:
    """Normalize and render a modelspec comment value."""

    if value is None:
        return None

    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    value = parsed
            except (json.JSONDecodeError, ValueError):
                pass

    if isinstance(value, list):
        value = "\n".join(str(item) for item in value)
    elif not isinstance(value, str):
        value = str(value)

    value = value.strip()
    if not value:
        return None

    value = resolve_string_placeholders(value, variables=variables)
    return value or None


def build_modelspec_template_values(now: datetime | None = None) -> dict[str, str]:
    """Build dynamic template values for modelspec metadata expansion."""

    timestamp = now or datetime.now(tz=timezone.utc)
    return {
        "current_step": str(StateTracker.get_global_step()),
        "current_epoch": str(StateTracker.get_epoch()),
        "timestamp": timestamp.isoformat(),
    }
