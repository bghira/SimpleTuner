"""Compare saved model environments and consolidate their local and worker histories."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from simpletuner.checkpoint_storage import is_checkpoint_name
from simpletuner.helpers.configuration.sanitization import make_public_config_serializable, should_skip_public_config_key

from .checkpoints_service import CHECKPOINTS_SERVICE
from .cloud.storage.job_repository import get_job_repository
from .config_store import ConfigMetadata, ConfigStore, config_revision
from .configs_service import CONFIGS_SERVICE, ConfigServiceError
from .environment_metrics import has_metrics, merge_local_metrics
from .environment_outputs import check_unshared, move_environment_outputs, resolve_output_dir, validate_output_dir
from .git_repo_service import GIT_REPO_SERVICE
from .webui_state import WebUIStateStore

_merge_lock = threading.Lock()


@dataclass
class _Environment:
    name: str
    path: Path
    metadata: ConfigMetadata
    settings: dict[str, Any]
    keys: dict[str, str]

    @property
    def output(self) -> str | None:
        return self.settings.get("output_dir") or None

    @property
    def created_timestamp(self) -> float:
        return datetime.fromisoformat(self.metadata.created_at).timestamp()

    def summary(self) -> dict:
        return {
            "name": self.name,
            "modified_at": self.metadata.modified_at,
            "output_dir": self.output,
            "has_metrics": bool(self.output and "://" not in self.output and has_metrics(resolve_output_dir(self.output))),
        }


def _load(store: ConfigStore, name: str) -> _Environment:
    path = store._get_config_path(name)
    if path.parent.is_symlink() or path.is_symlink() or store._metadata_file_path(path).is_symlink():
        raise ValueError("Linked environment configurations cannot be merged.")
    if path.parent != store.config_dir and name != "default" and (store.config_dir / f"{name}.json").exists():
        raise ValueError(f"Resolve duplicate flat and folder configurations for '{name}' before merging.")
    saved, metadata = store.load_config(name)
    if not isinstance(saved, dict):
        raise ValueError(f"'{name}' is not a model configuration.")
    settings, keys = {}, {}
    for raw, value in saved.items():
        key = raw.removeprefix("--")
        if key in settings and json.dumps(value, sort_keys=True) != json.dumps(settings[key], sort_keys=True):
            raise ValueError(f"Resolve conflicting aliases for '{key}' in '{name}' before merging.")
        settings[key] = value
        keys[key] = raw
    if settings.get("output_dir") is not None and not isinstance(settings["output_dir"], str):
        raise ValueError(f"Invalid output directory in '{name}'.")
    return _Environment(name, path, metadata, settings, keys)


def _compare(store: ConfigStore, names: list[str]) -> tuple[dict, list[_Environment]]:
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Select at least two distinct environments.")
    available = {entry["name"] for entry in store.list_configs()}
    for name in names:
        if not CHECKPOINTS_SERVICE._is_basename(name) or store._normalize_name(name) != name:
            raise ValueError("Invalid environment name.")
        if name not in available or not store._get_config_path(name).is_file():
            raise ConfigServiceError("A selected environment no longer exists. Refresh the list and try again.", 409)
    envs = [_load(store, name) for name in sorted(names)]
    envs.sort(key=lambda env: datetime.fromisoformat(env.metadata.modified_at).timestamp(), reverse=True)
    differences = []
    for key in sorted(set().union(*(env.settings for env in envs))):
        values = {env.name: env.settings[key] for env in envs if key in env.settings}
        if len(values) != len(envs) or len({json.dumps(v, sort_keys=True) for v in values.values()}) > 1:
            sensitive = should_skip_public_config_key(key) or any(
                make_public_config_serializable(value) != value for value in values.values()
            )
            differences.append({"key": key, "values": values, "sensitive": sensitive})
    revision = config_revision(
        {"environments": [(env.name, str(env.path), env.settings, env.metadata.model_dump()) for env in envs]}
    )
    return {
        "revision": revision,
        "environments": [env.summary() for env in envs],
        "target": "default" if "default" in names else envs[0].name,
        "differences": differences,
    }, envs


def preview_merge(names: list[str]) -> dict:
    preview, envs = _compare(CONFIGS_SERVICE._get_store(), names)
    get_job_repository().check_environment_merge(names)
    preview["version_order"] = [env.name for env in sorted(envs, key=lambda env: env.created_timestamp)]
    return preview


def _resolve(preview: dict, envs: list[_Environment], choices: dict) -> dict:
    settings = envs[0].settings.copy()
    values = {diff["key"]: diff["values"] for diff in preview["differences"]}
    names = {env.name for env in envs}
    for key, choice in choices.items():
        if key not in values:
            raise ValueError(f"'{key}' is not a differing setting.")
        if set(choice) == {"source"} and isinstance(choice["source"], str) and choice["source"] in names:
            source = choice["source"]
            if source in values[key]:
                settings[key] = values[key][source]
            else:
                settings.pop(key, None)
        elif set(choice) == {"value"}:
            value = choice["value"]
            types = {type(original) for original in values[key].values() if original is not None}
            if float in types:
                types.add(int)
            if value is not None and types and type(value) not in types:
                raise ValueError(f"Use the same value type as a saved '{key}' setting.")
            if key == "output_dir" and (not isinstance(value, str) or not value.strip()):
                raise ValueError("Enter a valid output directory.")
            json.dumps(value, allow_nan=False)
            settings[key] = value
        else:
            raise ValueError(f"Choose one environment or enter a value for '{key}'.")
    return settings


def _merge_outputs(
    stack: ExitStack, store: ConfigStore, preview: dict, destination: str | None, move: bool
) -> dict[Path, Path]:
    outputs = {env["name"]: env["output_dir"] for env in preview["environments"]}
    sources = [
        env["output_dir"] for env in preview["environments"] if env["has_metrics"] and env["output_dir"] != destination
    ]
    if not move and not sources:
        return {}
    if not destination or destination not in outputs.values():
        raise ValueError("Select an existing output_dir from these environments to keep their metrics and outputs.")
    others = []
    for entry in store.list_configs():
        if entry["name"] not in outputs:
            config, _ = store.load_config(entry["name"])
            value = config.get("--output_dir") or config.get("output_dir")
            if isinstance(value, str) and value:
                others.append(value)
    moved = {}
    if move:
        moved = stack.enter_context(move_environment_outputs(outputs, destination, other_outputs=others))
    if sources:
        target = validate_output_dir(destination)
        check_unshared([target], others)
        stack.enter_context(merge_local_metrics([validate_output_dir(value) for value in sources], target))
    return moved


def _relocate_resume(settings: dict, envs: list[_Environment], choices: dict, moved: dict[Path, Path]) -> None:
    """Keep an explicit resume selection attached to its checkpoint after a name collision."""
    resume = settings.get("resume_from_checkpoint")
    if not isinstance(resume, str) or "://" in resume or not is_checkpoint_name(Path(resume).name):
        return
    path = Path(resume).expanduser()
    if path.parent == Path("."):
        choice = choices.get("resume_from_checkpoint", {"source": envs[0].name})
        origin = next((env.output for env in envs if env.name == choice.get("source")), None)
        if origin and (relocated := moved.get(resolve_output_dir(origin) / path)):
            settings["resume_from_checkpoint"] = relocated.name
    elif relocated := moved.get(path.resolve()):
        settings["resume_from_checkpoint"] = str(relocated)


def _record_versions(store: ConfigStore, envs: list[_Environment], kept: _Environment, archive: Path) -> None:
    # The archive already contains every saved config, including the target before it was overwritten.
    versions = {}
    history = {}
    head = GIT_REPO_SERVICE.get_head_commit(store.config_dir)["commit"]
    for env in envs:
        versions.update(env.metadata.merged_versions)
        relative = env.path.relative_to(store.config_dir)
        versions[(Path(archive.name) / relative).as_posix()] = env.created_timestamp
        history.update(env.metadata.merged_git_history)
        if env != kept and head and GIT_REPO_SERVICE.log(store.config_dir, env.path, limit=1, ref=head):
            history[relative.as_posix()] = head
    history.pop(kept.path.relative_to(store.config_dir).as_posix(), None)
    kept.metadata.merged_versions = versions
    kept.metadata.merged_git_history = history


def _save_merge(
    stack: ExitStack, store: ConfigStore, envs: list[_Environment], target: str, settings: dict, merge_versions: bool
) -> bool:
    state = WebUIStateStore()
    defaults = state.load_defaults()
    active = store.get_active_config()
    kept = next(env for env in envs if env.name == target)
    root = state.base_dir / "environment-merges"
    root.mkdir(exist_ok=True, mode=0o700)
    archive = Path(tempfile.mkdtemp(dir=root))
    retire = []
    for env in envs:
        for path in (env.path, store._metadata_file_path(env.path)):
            backup = archive / path.relative_to(store.config_dir)
            if path.exists():
                backup.parent.mkdir(exist_ok=True)
                shutil.copy2(path, backup)
                stack.callback(shutil.copy2, backup, path)
                if env != kept:
                    retire.append(path)
            elif env == kept:
                stack.callback(path.unlink, missing_ok=True)
    if merge_versions:
        _record_versions(store, envs, kept, archive)
    keys = {key: raw for env in reversed(envs) for key, raw in env.keys.items()}
    keys.update(kept.keys)
    saved = {keys[key]: value for key, value in settings.items()}
    identity = {key: settings.get(key) for key in ("model_type", "model_family", "model_flavour", "lora_type")}
    store.save_config(target, saved, metadata=kept.metadata.model_copy(update=identity), overwrite=True)
    involved = active in {env.name for env in envs}
    if involved and active != target:
        stack.callback(state.save_defaults, defaults)
        state.save_defaults(replace(defaults, active_config=target))
    for path in retire:
        path.unlink()
    return involved


def merge_environments(
    names: list[str],
    target: str,
    revision: str,
    choices: dict,
    move_outputs: bool,
    owner: int,
    *,
    snapshot_paths: list[Path] | None = None,
    merge_versions: bool = False,
) -> dict:
    with _merge_lock, ExitStack() as outputs, ExitStack() as stack:
        store = CONFIGS_SERVICE._get_store()
        preview, envs = _compare(store, names)
        if preview["revision"] != revision:
            raise ConfigServiceError("An environment changed. Reopen Merge to review the latest values.", 409)
        if target not in names or ("default" in names and target != "default"):
            raise ValueError("Keep a selected environment. Default must be kept when selected.")
        settings = _resolve(preview, envs, choices)
        validation = store.validate_config({f"--{key}": value for key, value in settings.items()})
        if not validation.is_valid:
            raise ValueError(" ".join(validation.errors))
        jobs = get_job_repository()
        jobs.check_environment_merge(names)
        moved = _merge_outputs(outputs, store, preview, settings.get("output_dir"), move_outputs)
        if moved:
            _relocate_resume(settings, envs, choices, moved)
        if move_outputs or any(env["has_metrics"] for env in preview["environments"]):
            jobs.check_environment_merge(names)
            if _compare(store, names)[0]["revision"] != revision:
                raise ConfigServiceError("An environment changed during the merge. Review the latest values.", 409)
        archived = [name for name in names if name != target]
        if snapshot_paths is not None:
            snapshot_paths.extend(
                path
                for env in envs
                for path in (env.path, store._metadata_file_path(env.path))
                if env.name == target or path.exists()
            )
        active = _save_merge(stack, store, envs, target, settings, merge_versions)
        jobs.merge_worker_metrics(archived, target, owner)
        stack.pop_all()
        CONFIGS_SERVICE._invalidate_active_config_cache()
        CHECKPOINTS_SERVICE.invalidate_environments(names)
        return {"target": target, "archived": archived, "active": active, "moved": len(moved)}
