"""Read-only, targeted inspection of saved WebUI settings."""

import json
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..field_registry.types import ConfigField, FieldType

Key = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,95}$")]
Choice = Annotated[str, Field(max_length=128)]


class InspectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["inspect_config"]
    fields: list[Key] = Field(min_length=1, max_length=8)


class PreviewConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    type: Literal["preview_config"]
    changes: dict[Key, bool | int | float | Choice] = Field(min_length=1, max_length=8)


def _shareable(field: ConfigField, value: object) -> bool:
    if field.field_type == FieldType.NUMBER:
        return type(value) is int or (type(value) is float and math.isfinite(value))
    if field.field_type == FieldType.CHECKBOX:
        return type(value) is bool
    return field.field_type == FieldType.SELECT and any(
        type(value) is type(choice["value"]) and value == choice["value"] for choice in field.choices or []
    )


def config_report(action: dict, environment: str | None, unsaved: bool) -> str:
    from ..configs_service import CONFIGS_SERVICE, ConfigServiceError
    from ..field_registry_wrapper import lazy_field_registry

    if not environment:
        return "Select an environment and enable ‘Provide extra info to agent’ to inspect its saved settings."
    try:
        config = CONFIGS_SERVICE.get_config(environment)["config"]
    except ConfigServiceError:
        return "The selected saved environment could not be read."
    preview = action["type"] == "preview_config"
    title = "Configuration preview (no changes applied)" if preview else "Saved WebUI configuration"
    lines = [f"{title} · {environment}"]
    if unsaved:
        lines.append("The browser has unsaved edits. This snapshot uses the saved configuration.")
    values = {key.removeprefix("--"): value for key, value in config.items()}
    for key in dict.fromkeys(action["changes"] if preview else action["fields"]):
        field = lazy_field_registry.get_field(key)
        if (
            not field
            or field.name != key
            or field.field_type not in (FieldType.NUMBER, FieldType.CHECKBOX, FieldType.SELECT)
        ):
            lines.append(f"{key}: unavailable for inspection")
            continue
        raw = values.get(key)
        saved = raw is not None and raw != ""
        current = field.default_value
        if saved:
            default = field.default_value if field.field_type == FieldType.SELECT else None
            current = CONFIGS_SERVICE.convert_value_by_type(raw, field.field_type, default, field.allow_empty)
        if (current is not None or saved) and not _shareable(field, current):
            lines.append(f"{key}: unavailable for inspection")
            continue
        source = "saved environment" if saved else "WebUI default"
        if current is None:
            source = "unset"
        value = json.dumps(current, ensure_ascii=False)
        if preview:
            proposed = action["changes"][key]
            if not _shareable(field, proposed):
                lines.append(f"{key}: unsupported proposed value")
                continue
            value += " → " + json.dumps(proposed, ensure_ascii=False)
        lines.append(f"{key}: {value} ({source})")
    return "\n".join(lines)
