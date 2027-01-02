"""Git-aware helpers layered on top of ConfigStore semantics."""

from __future__ import annotations

import asyncio
import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from fastapi import status

from simpletuner.simpletuner_sdk.server.services import cloudflare_artifacts
from simpletuner.simpletuner_sdk.server.services.config_store import ConfigStore
from simpletuner.simpletuner_sdk.server.services.git_repo_service import (
    GIT_REPO_SERVICE,
    GitAuthorization,
    GitRepoError,
    GitStatus,
)
from simpletuner.simpletuner_sdk.server.services.webui_state import WebUIStateStore
from simpletuner.simpletuner_sdk.server.utils.paths import resolve_config_path


@dataclass(frozen=True)
class HeadInfo:
    """Current HEAD commit information for pre-submit checks."""

    repo_present: bool
    commit: Optional[str] = None  # full SHA
    abbrev: Optional[str] = None  # short SHA (7 chars)
    branch: Optional[str] = None
    is_dirty: bool = False
    dirty_count: int = 0
    dirty_paths: Optional[List[str]] = None


class GitConfigError(Exception):
    """Domain error raised when config-aware git operations fail."""

    def __init__(self, message: str, status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@dataclass(frozen=True)
class SnapshotPreferences:
    """User preferences controlling git behaviour on save."""

    auto_commit: bool = False
    require_clean: bool = False
    include_untracked: bool = False
    push_on_snapshot: bool = False
    default_message: Optional[str] = None


class GitConfigService:
    """Map config names to file paths and perform scoped git operations."""

    def __init__(self):
        self._store_cache: Dict[str, ConfigStore] = {}

    # ---------------------------
    # Helpers
    # ---------------------------
    def _get_store(self, config_type: str = "model") -> ConfigStore:
        """Retrieve a ConfigStore using persisted defaults when available."""
        cache_key = config_type
        if cache_key in self._store_cache:
            return self._store_cache[cache_key]
        try:
            defaults = WebUIStateStore().load_defaults()
            if defaults.configs_dir:
                store = ConfigStore(config_dir=Path(defaults.configs_dir).expanduser(), config_type=config_type)
                self._store_cache[cache_key] = store
                return store
        except Exception:
            # If loading persisted defaults fails, fall back to the default ConfigStore.
            pass
        store = ConfigStore(config_type=config_type)
        self._store_cache[cache_key] = store
        return store

    def _resolve_path(self, name_or_path: str, config_type: str = "model") -> Path:
        """Resolve a config name or path to an absolute file path."""
        store = self._get_store(config_type)
        candidate = Path(name_or_path).expanduser()

        if candidate.is_absolute() or candidate.parts[:1] == (".",):
            resolved = resolve_config_path(str(candidate), config_dir=store.config_dir, check_cwd_first=True)
            if resolved:
                return resolved.resolve()
            raise GitConfigError(f"Config path not found: {name_or_path}", status.HTTP_404_NOT_FOUND)

        # Fallback to ConfigStore path resolution
        target = store._get_config_path(name_or_path)  # noqa: SLF001 - deliberate reuse
        config_root = Path(store.config_dir).expanduser().resolve()
        resolved_target = Path(target).expanduser().resolve()
        try:
            resolved_target.relative_to(config_root)
        except ValueError as exc:
            raise GitConfigError(
                "Config path is outside the configs directory; access denied",
                status.HTTP_400_BAD_REQUEST,
            ) from exc
        if not resolved_target.exists():
            raise GitConfigError(f"Config '{name_or_path}' not found", status.HTTP_404_NOT_FOUND)
        return resolved_target

    def _ensure_tracked_location(self, path: Path, config_dir: Path) -> None:
        try:
            path.relative_to(config_dir.resolve())
        except ValueError as exc:
            raise GitConfigError(
                "Config path is outside the configs directory; git snapshot skipped",
                status.HTTP_400_BAD_REQUEST,
            ) from exc

    def _status(self, config_type: str = "model") -> Tuple[GitStatus, Path]:
        store = self._get_store(config_type)
        repo_status = GIT_REPO_SERVICE.discover_repo(store.config_dir)
        return repo_status, Path(store.config_dir).expanduser().resolve()

    def reset_cache(self) -> None:
        """Clear cached ConfigStore instances (e.g., after configs_dir changes)."""
        self._store_cache.clear()

    # ---------------------------
    # Public API
    # ---------------------------
    def is_git_ready(self, config_type: str = "model") -> GitStatus:
        """Return git readiness information for the configs directory."""
        repo_status, _ = self._status(config_type)
        return repo_status

    def _history_metadata(self, path: Path, config_type: str) -> dict:
        if config_type != "model":
            return {}
        store = self._get_store(config_type)
        self._ensure_tracked_location(path, store.config_dir)
        return store._load_metadata_sidecar(path) or {}

    def _archived_config(self, path: Path, config_type: str, commit: str) -> str:
        versions = self._history_metadata(path, config_type).get("merged_versions", {})
        key = commit.removeprefix("merge:")
        if key not in versions or not re.fullmatch(r"[a-zA-Z0-9_-]+/[^/\\:\x00]+(?:\.json|/config\.json)", key):
            raise GitConfigError("Unknown environment version.", status.HTTP_404_NOT_FOUND)
        root = (WebUIStateStore().base_dir / "environment-merges").resolve()
        backup = root / key
        if backup.resolve() != backup or not backup.is_file():
            raise GitConfigError("The local merge backup is unavailable.", status.HTTP_404_NOT_FOUND)
        return backup.read_text(encoding="utf-8")

    def _merged_sources(self, history: dict) -> dict[str, tuple[Path, str]]:
        store = self._get_store("model")
        if not isinstance(history, dict):
            raise GitConfigError("Invalid merged version history.", status.HTTP_400_BAD_REQUEST)
        sources = {}
        for source, ref in history.items():
            match = re.fullmatch(r"([^/\\:\x00]+)(?:\.json|/config\.json)", source)
            candidate = store.config_dir.resolve() / source
            if (
                not match
                or match[1] in (".", "..")
                or candidate.resolve() != candidate
                or not isinstance(ref, str)
                or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", ref)
            ):
                raise GitConfigError("Invalid merged version history.", status.HTTP_400_BAD_REQUEST)
            sources[source] = (candidate, ref)
        return sources

    def _version_source(self, path: Path, config_type: str, source: str | None) -> tuple[Path, str] | None:
        if source is None:
            return None
        metadata = self._history_metadata(path, config_type)
        sources = self._merged_sources(metadata.get("merged_git_history", {}))
        if source not in sources:
            raise GitConfigError("Unknown version source.", status.HTTP_400_BAD_REQUEST)
        return sources[source]

    def history_for_config(self, name_or_path: str, config_type: str = "model", skip: int = 0, limit: int = 20):
        path = self._resolve_path(name_or_path, config_type)
        metadata = self._history_metadata(path, config_type)
        versions = metadata.get("merged_versions", {})
        start = max(0, skip)
        end = start + max(1, limit)
        commits = []
        for key, timestamp in versions.items():
            original = Path(key)
            name = original.parent.name if len(original.parts) == 3 else original.stem
            commits.append({"commit": f"merge:{key}", "environment": name, "timestamp": timestamp})
        if GIT_REPO_SERVICE.get_head_commit(path.parent)["commit"]:
            sources = self._merged_sources(metadata.get("merged_git_history", {}))
            if not sources and not versions:
                return GIT_REPO_SERVICE.log(path.parent, path, skip=skip, limit=limit)
            commits.extend(GIT_REPO_SERVICE.log(path.parent, path, limit=end))
            for source, (original, ref) in sources.items():
                log = GIT_REPO_SERVICE.log(path.parent, original, limit=end, ref=ref)
                commits.extend({**entry, "source": source} for entry in log)
        commits.sort(key=lambda entry: entry["timestamp"], reverse=True)
        return commits[start:end]

    def diff_for_config(
        self,
        name_or_path: str,
        config_type: str = "model",
        commit: Optional[str] = None,
        max_bytes: int = 100_000,
        max_lines: int = 500,
        source: str | None = None,
    ):
        path = self._resolve_path(name_or_path, config_type)
        if commit and commit.startswith("merge:"):
            archived = self._archived_config(path, config_type, commit)

            def lines(data: str) -> list[str]:
                return (json.dumps(json.loads(data), indent=2, sort_keys=True) + "\n").splitlines(True)

            content = difflib.unified_diff(
                lines(archived), lines(path.read_text(encoding="utf-8")), "Saved version", "Current"
            )
            return GIT_REPO_SERVICE.format_diff(path.name, "".join(content), max_bytes, max_lines)
        repo_status, _ = self._status(config_type)
        if not repo_status.repo_present:
            raise GitConfigError("Repository not initialized", status.HTTP_404_NOT_FOUND)
        return GIT_REPO_SERVICE.diff(
            path.parent,
            path,
            commit=commit,
            max_bytes=max_bytes,
            max_lines=max_lines,
            source=self._version_source(path, config_type, source),
        )

    async def remote_action(
        self,
        action: Literal["push", "pull"],
        config_type: str,
        user_id: int,
        remote: str | None = None,
        branch: str | None = None,
    ) -> None:
        directory = self._get_store(config_type).config_dir
        operation = GIT_REPO_SERVICE.push if action == "push" else GIT_REPO_SERVICE.pull
        status_obj = await asyncio.to_thread(GIT_REPO_SERVICE.discover_repo, directory)
        requested = (remote or "").strip()
        target = status_obj.remote if requested in ("", "origin") else requested
        artifacts = cloudflare_artifacts.parse_remote(target)
        if not artifacts:
            await asyncio.to_thread(operation, directory, remote, branch)
            return

        if target != status_obj.remote:
            raise GitRepoError("Connect the Artifacts repository as origin before syncing.", 409)
        token = await cloudflare_artifacts.git_token(user_id, **artifacts, scope="write" if action == "push" else "read")
        await asyncio.to_thread(
            operation, directory, target, branch or status_obj.branch, auth=GitAuthorization(target, token)
        )

    async def snapshot_configs(
        self,
        names_or_paths: Sequence[str],
        message: str,
        config_type: str = "model",
        include_untracked: bool = False,
        push_on_snapshot: bool = False,
        *,
        user_id: int,
    ) -> Dict[str, object]:
        if not names_or_paths:
            raise GitConfigError("No configuration paths provided", status.HTTP_400_BAD_REQUEST)

        paths = [self._resolve_path(item, config_type) for item in names_or_paths]
        return await self._snapshot_paths(paths, message, config_type, include_untracked, push_on_snapshot, user_id)

    async def _snapshot_paths(
        self,
        paths: Sequence[Path],
        message: str,
        config_type: str,
        include_untracked: bool,
        push_on_snapshot: bool,
        user_id: int,
    ) -> Dict[str, object]:
        store = self._get_store(config_type)
        for path in paths:
            self._ensure_tracked_location(path.resolve(), Path(store.config_dir))

        result = await asyncio.to_thread(
            GIT_REPO_SERVICE.stage_and_commit, store.config_dir, paths, message, include_untracked=include_untracked
        )

        if push_on_snapshot:
            try:
                await self.remote_action("push", config_type, user_id)
            except GitRepoError:
                # Surface push errors but keep commit success
                result["push_error"] = "Push failed; verify remote and credentials."

        return result

    def restore_config(
        self, name_or_path: str, config_type: str = "model", commit: Optional[str] = None, source: str | None = None
    ):
        path = self._resolve_path(name_or_path, config_type)
        store = self._get_store(config_type)
        self._ensure_tracked_location(path, Path(store.config_dir))
        if commit and commit.startswith("merge:"):
            data = self._archived_config(path, config_type, commit)
            GIT_REPO_SERVICE.restore_model_version(path, data)
            return {"message": "Restored saved environment version."}
        return GIT_REPO_SERVICE.restore_path(
            store.config_dir, path, commit=commit, source=self._version_source(path, config_type, source)
        )

    async def snapshot_on_save(
        self,
        name: str,
        config_type: str,
        prefs: SnapshotPreferences,
        message: Optional[str] = None,
        *,
        user_id: int,
        merged_paths: Optional[Sequence[Path]] = None,
    ) -> Optional[Dict[str, object]]:
        repo_status, _ = self._status(config_type)
        if not repo_status.repo_present:
            return None

        # Merges check cleanliness before changing the target and retiring sources.
        if merged_paths is None and prefs.require_clean and repo_status.dirty_paths:
            raise GitConfigError(
                "Working tree has uncommitted changes; clean or commit before saving.",
                status.HTTP_409_CONFLICT,
            )

        if not prefs.auto_commit:
            return None

        final_message = (message or prefs.default_message or "").strip() or f"env:{name} update"
        paths = merged_paths if merged_paths is not None else [self._resolve_path(name, config_type)]
        return await self._snapshot_paths(
            paths, final_message, config_type, prefs.include_untracked, prefs.push_on_snapshot, user_id
        )

    def get_head_info(self, config_type: str = "model") -> HeadInfo:
        """Get current HEAD commit info and dirty status for pre-submit checks."""
        repo_status, config_dir = self._status(config_type)

        if not repo_status.repo_present:
            return HeadInfo(repo_present=False)

        # Get HEAD commit hash using public API
        store = self._get_store(config_type)
        head_data = GIT_REPO_SERVICE.get_head_commit(store.config_dir)
        commit = head_data.get("commit")
        abbrev = head_data.get("abbrev")

        dirty_paths = repo_status.dirty_paths or []

        return HeadInfo(
            repo_present=True,
            commit=commit,
            abbrev=abbrev,
            branch=repo_status.branch,
            is_dirty=len(dirty_paths) > 0,
            dirty_count=len(dirty_paths),
            dirty_paths=dirty_paths,
        )

    def snapshot_directory(
        self,
        message: str,
        config_type: str = "model",
        include_untracked: bool = True,
    ) -> Dict[str, object]:
        """Commit all changes in the configs directory.

        Returns dict with 'commit' (full SHA) and 'abbrev' (short SHA) keys.
        """
        store = self._get_store(config_type)
        config_dir = Path(store.config_dir).expanduser().resolve()

        repo_status, _ = self._status(config_type)
        if not repo_status.repo_present:
            raise GitConfigError("Repository not initialized", status.HTTP_404_NOT_FOUND)

        # Stage all changes in config directory
        try:
            has_staged = GIT_REPO_SERVICE.stage_all(config_dir, include_untracked=include_untracked)
        except GitRepoError as exc:
            raise GitConfigError(f"Failed to stage changes: {exc.message}", status.HTTP_500_INTERNAL_SERVER_ERROR)

        # Check if there's anything to commit
        if not has_staged:
            # Nothing staged - just return current HEAD
            head_info = self.get_head_info(config_type)
            return {
                "message": "No changes to commit",
                "commit": head_info.commit,
                "abbrev": head_info.abbrev,
                "was_dirty": False,
            }

        # Commit (ensure_identity and commit are handled by the public API)
        try:
            commit_result = GIT_REPO_SERVICE.commit(config_dir, message)
        except GitRepoError as exc:
            raise GitConfigError(f"Failed to commit: {exc.message}", status.HTTP_500_INTERNAL_SERVER_ERROR)

        return {
            "message": "Committed changes",
            "commit_message": message,
            "commit": commit_result.get("commit"),
            "abbrev": commit_result.get("abbrev"),
            "was_dirty": True,
        }


GIT_CONFIG_SERVICE = GitConfigService()
