"""Snapshot orchestrator-managed JSON files before queueing a remote launch."""

import json
from pathlib import Path

from simpletuner.worker_protocol import WORKER_JSON_INPUTS

from ..utils.paths import resolve_config_path


def _managed_json(value, config_dir: Path, field: str, expected: type):
    if not isinstance(value, str) or not value.lower().endswith(".json"):
        return value
    resolved = resolve_config_path(value, config_dir=config_dir, check_cwd_first=False)
    root = config_dir.resolve()
    if resolved is None:
        path = Path(value).expanduser()
        if path.is_absolute() and path.resolve().is_relative_to(root) and "{env:" not in value:
            raise ValueError(f"Missing managed {field} file: {path.name}")
        return value
    source = resolved.resolve()
    if not source.is_relative_to(root):
        return value
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read {field} from {source.name}: {exc}") from exc
    if not isinstance(data, expected):
        if field == "data_backend_config":
            raise ValueError("The selected dataset configuration must contain a list of datasets.")
        raise ValueError(f"The {field} file must contain a JSON object.")
    return data


def resolve_worker_dataset_snapshot(config: dict, config_dir: Path) -> tuple[dict, list[dict] | None]:
    if not isinstance(config, dict):
        raise ValueError("The selected environment must contain a model configuration object.")
    config = {key.removeprefix("--"): value for key, value in config.items()}
    field = "data_backend_config"
    data = _managed_json(config.get(field), config_dir, field, list)
    if isinstance(data, list):
        config.pop(field, None)
        return config, data
    return config, None


def resolve_worker_config_snapshot(config: dict, config_dir: Path) -> tuple[dict, list[dict] | None]:
    config, dataloader = resolve_worker_dataset_snapshot(config, config_dir)
    if str(config.get("lora_type", "standard")).lower() == "standard":
        config.pop("lycoris_config", None)
    for field in WORKER_JSON_INPUTS:
        if field in config:
            config[field] = _managed_json(config[field], config_dir, field, dict)
    return config, dataloader
