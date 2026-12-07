"""Service helpers for checkpoint management operations."""

from __future__ import annotations

import base64
import errno
import os
import stat
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import status
from PIL import Image

from simpletuner.helpers.utils.checkpoint_manager import CheckpointManager
from simpletuner.simpletuner_sdk.server.services.cloud.base import UnifiedJob
from simpletuner.simpletuner_sdk.server.services.config_store import ConfigStore
from simpletuner.simpletuner_sdk.server.services.webui_state import WebUIStateStore

GALLERY_PAGE_SIZE = 4
GALLERY_CHUNK_SIZE = 1024 * 1024
GALLERY_MAX_THUMBNAIL_PIXELS = 24_000_000
GALLERY_MAX_THUMBNAIL_SOURCE_BYTES = 32 * 1024 * 1024
CHECKPOINT_PREVIEW_BUDGET = 8 * 1024 * 1024
ASSET_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".jxl": "image/jxl",
    ".mp4": "video/mp4",
    ".avi": "video/x-msvideo",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}
THUMBNAIL_FORMATS = ("PNG", "JPEG", "WEBP", "GIF")


class CheckpointsServiceError(Exception):
    """Domain error raised when checkpoint service operations fail."""

    def __init__(self, message: str, status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class CheckpointsService:
    """Coordinator for checkpoint-related operations."""

    def __init__(self, *, preview_byte_budget: int | None = None) -> None:
        self._preview_byte_budget = preview_byte_budget
        self._managers: Dict[str, CheckpointManager] = {}
        self._preview_cache: Dict[str, Dict[str, Any]] = {}

    def _get_config_store(self) -> ConfigStore:
        """Return a ConfigStore using user defaults when available."""
        try:
            defaults = WebUIStateStore().load_defaults()
            if defaults.configs_dir:
                expanded_dir = Path(defaults.configs_dir).expanduser()
                return ConfigStore(config_dir=expanded_dir, config_type="model")
        except Exception:
            pass
        return ConfigStore(config_type="model")

    def _get_output_dir(self, environment_id: str, *, require_contained: bool = False) -> str:
        """
        Get the output directory for a given environment.

        Args:
            environment_id: The environment (config) name.

        Returns:
            The output directory path.

        Raises:
            CheckpointsServiceError: If environment not found or output_dir not configured.
        """
        name = environment_id.strip()
        if name.lower().endswith(".json"):
            name = name[:-5].strip()
        if not self._is_basename(name):
            raise CheckpointsServiceError("Invalid environment name.", status.HTTP_400_BAD_REQUEST)

        store = self._get_config_store()
        if require_contained and not store._get_config_path(name).resolve().is_relative_to(store.config_dir.resolve()):
            raise CheckpointsServiceError("Invalid environment name.", status.HTTP_400_BAD_REQUEST)

        try:
            config, metadata = store.load_config(environment_id)
        except FileNotFoundError as exc:
            raise CheckpointsServiceError(
                f"Environment '{environment_id}' not found",
                status.HTTP_404_NOT_FOUND,
            ) from exc

        # Check for output_dir in config
        output_dir = config.get("--output_dir") or config.get("output_dir")

        if not output_dir:
            raise CheckpointsServiceError(
                f"Environment '{environment_id}' does not have an output_dir configured",
                status.HTTP_400_BAD_REQUEST,
            )

        # Expand user paths and resolve
        expanded_dir = os.path.expanduser(str(output_dir))
        return expanded_dir

    def _get_checkpoint_manager(self, environment_id: str) -> CheckpointManager:
        """
        Get or create a CheckpointManager for an environment.

        Args:
            environment_id: The environment (config) name.

        Returns:
            CheckpointManager instance.
        """
        if environment_id not in self._managers:
            output_dir = self._get_output_dir(environment_id)
            self._managers[environment_id] = CheckpointManager(output_dir)

        return self._managers[environment_id]

    def list_checkpoints(self, environment_id: str, sort_by: str = "step-desc") -> Dict[str, Any]:
        """
        List checkpoints from environment's output directory.

        Args:
            environment_id: The environment (config) name.
            sort_by: Sort order - one of "step-desc", "step-asc", "size-desc".

        Returns:
            Dictionary with checkpoint list and metadata.
        """
        try:
            manager = self._get_checkpoint_manager(environment_id)
            checkpoints = manager.list_checkpoints(include_metadata=True)

            # Always calculate size for each checkpoint
            for ckpt in checkpoints:
                ckpt_path = ckpt.get("path")
                if ckpt_path and os.path.exists(ckpt_path):
                    try:
                        size = sum(
                            os.path.getsize(os.path.join(dirpath, filename))
                            for dirpath, dirnames, filenames in os.walk(ckpt_path)
                            for filename in filenames
                        )
                        ckpt["size_bytes"] = size
                    except Exception:
                        ckpt["size_bytes"] = 0
                else:
                    ckpt["size_bytes"] = 0

            # Apply sorting
            if sort_by == "step-asc":
                checkpoints.sort(key=lambda x: x.get("step", 0), reverse=False)
            elif sort_by == "step-desc":
                checkpoints.sort(key=lambda x: x.get("step", 0), reverse=True)
            elif sort_by == "size-desc":
                checkpoints.sort(key=lambda x: x.get("size_bytes", 0), reverse=True)

            preview_service = CheckpointsService(preview_byte_budget=CHECKPOINT_PREVIEW_BUDGET)
            previews = [preview_service.build_checkpoint_preview(environment_id, manager, ckpt) for ckpt in checkpoints]

            return {
                "environment": environment_id,
                "checkpoints": previews,
                "count": len(previews),
                "sort_by": sort_by,
            }

        except CheckpointsServiceError:
            raise
        except Exception as e:
            raise CheckpointsServiceError(
                f"Failed to list checkpoints: {str(e)}",
                status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from e

    @staticmethod
    def local_job_output_dir(job: UnifiedJob) -> Path:
        metadata = job.metadata or {}
        config = metadata.get("runtime_config") or {}
        output_dir = (
            metadata.get("output_directory") or config.get("--output_dir") or config.get("output_dir") or job.output_url
        )
        if not isinstance(output_dir, str) or not output_dir or "://" in output_dir:
            raise CheckpointsServiceError("This job has no recorded local output directory.", 409)
        return Path(output_dir)

    def list_local_job_checkpoints(self, job: UnifiedJob, *, names_only: bool = False) -> list[dict]:
        try:
            return self.list_output_checkpoints(self.local_job_output_dir(job), names_only=names_only)
        except OSError as exc:
            raise CheckpointsServiceError("The recorded local output directory could not be read.", 409) from exc

    @contextmanager
    def _gallery_directory(self, output_dir: Path, checkpoint_name: str):
        if (
            not checkpoint_name.startswith("checkpoint-")
            or checkpoint_name.endswith("-tmp")
            or not self._is_basename(checkpoint_name)
        ):
            raise CheckpointsServiceError("Checkpoint not found.", 404)
        output_dir = output_dir.expanduser().resolve()
        if os.name == "nt":
            checkpoint_path = output_dir / checkpoint_name
            if not checkpoint_path.is_dir() or checkpoint_path.resolve() != checkpoint_path:
                raise CheckpointsServiceError("Checkpoint not found.", 404)
            assets_path = checkpoint_path / "assets"
            yield assets_path if assets_path.is_dir() and assets_path.resolve() == assets_path else None
            return
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        try:
            output = os.open(output_dir, flags)
            try:
                checkpoint = os.open(checkpoint_name, flags, dir_fd=output)
            finally:
                os.close(output)
        except OSError as exc:
            raise CheckpointsServiceError("Checkpoint not found.", 404) from exc
        try:
            try:
                assets = os.open("assets", flags, dir_fd=checkpoint)
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                    raise CheckpointsServiceError("Checkpoint assets could not be read.", 409) from exc
                assets = None
            try:
                yield assets
            finally:
                if assets is not None:
                    os.close(assets)
        finally:
            os.close(checkpoint)

    @staticmethod
    def _is_basename(name: str) -> bool:
        return bool(name) and name not in (".", "..") and not any(character in name for character in "/\\:\x00")

    @classmethod
    @contextmanager
    def _gallery_file(cls, directory: int | Path | None, name: str):
        if directory is None or not cls._is_basename(name) or Path(name).suffix.lower() not in ASSET_MIMES:
            raise CheckpointsServiceError("Checkpoint asset not found.", 404)
        try:
            if isinstance(directory, Path):
                path = directory / name
                if not path.is_file() or path.resolve() != path:
                    raise FileNotFoundError(name)
                fd = os.open(path, os.O_RDONLY | os.O_BINARY)
            else:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        except OSError as exc:
            raise CheckpointsServiceError("Checkpoint asset not found.", 404) from exc
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise CheckpointsServiceError("Checkpoint asset not found.", 404)
            yield handle, info.st_size

    def gallery_page(self, output_dir: Path, checkpoint_name: str, *, offset: int, limit: int, images_only: bool) -> dict:
        if offset < 0 or not 1 <= limit <= GALLERY_PAGE_SIZE:
            raise CheckpointsServiceError("Invalid gallery page.", 400)
        with self._gallery_directory(output_dir, checkpoint_name) as directory:
            if directory is None:
                return {"assets": [], "next_offset": None}
            candidates = []
            with os.scandir(directory) as entries:
                for entry in entries:
                    suffix = Path(entry.name).suffix.lower()
                    if suffix in ASSET_MIMES and entry.is_file(follow_symlinks=False):
                        mime = ASSET_MIMES[suffix]
                        if not images_only or mime.startswith("image/"):
                            candidates.append((entry.name, mime))
            candidates.sort()
            assets = []
            for name, mime in candidates[offset : offset + limit]:
                try:
                    with self._gallery_file(directory, name) as (handle, size):
                        asset = {"name": name, "mime": mime, "size": size}
                        if images_only:
                            thumbnail = self._gallery_thumbnail(handle, size)
                            if thumbnail is not None:
                                asset["mime"] = "image/jpeg"
                                asset["data"] = thumbnail
                        assets.append(asset)
                except CheckpointsServiceError:
                    continue
        return {"assets": assets, "next_offset": offset + limit if offset + limit < len(candidates) else None}

    @staticmethod
    def _gallery_thumbnail(handle, size: int) -> str | None:
        if size > GALLERY_MAX_THUMBNAIL_SOURCE_BYTES:
            return None
        try:
            # The JPEG XL plugin decodes before reporting dimensions.
            with Image.open(handle, formats=THUMBNAIL_FORMATS) as image:
                if image.width * image.height > GALLERY_MAX_THUMBNAIL_PIXELS:
                    return None
                image.thumbnail((640, 640))
                thumbnail = BytesIO()
                image.convert("RGB").save(thumbnail, format="JPEG", quality=80)
        except (OSError, ValueError, Image.DecompressionBombError):
            return None
        return "data:image/jpeg;base64," + base64.b64encode(thumbnail.getvalue()).decode("ascii")

    def gallery_chunk(self, output_dir: Path, checkpoint_name: str, name: str, offset: int) -> dict:
        if offset < 0:
            raise CheckpointsServiceError("Invalid asset offset.", 400)
        with self._gallery_directory(output_dir, checkpoint_name) as directory:
            with self._gallery_file(directory, name) as (handle, size):
                handle.seek(offset)
                return {
                    "mime": self._guess_mime(Path(name).suffix),
                    "size": size,
                    "data": base64.b64encode(handle.read(GALLERY_CHUNK_SIZE)).decode("ascii"),
                }

    @staticmethod
    def list_output_checkpoint_names(output_dir: Path) -> list[dict]:
        manager = CheckpointManager(str(output_dir.expanduser()))
        return [
            {"name": checkpoint["name"], "step": checkpoint["step"]}
            for checkpoint in manager.list_checkpoints(include_metadata=False, require_directory=True)
        ]

    def list_output_checkpoints(
        self, output_dir: Path, *, include_previews: bool = False, names_only: bool = False
    ) -> list[dict]:
        if names_only:
            return self.list_output_checkpoint_names(output_dir)
        manager = CheckpointManager(str(output_dir.expanduser().resolve()))
        checkpoints = []
        for checkpoint in manager.list_checkpoints(include_metadata=False):
            path = Path(checkpoint["path"])
            try:
                info = path.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(info.st_mode):
                continue

            files = []
            file_count = size = 0
            for directory, children, names in os.walk(path):
                children.sort()
                for name in sorted(names):
                    file = Path(directory) / name
                    try:
                        entry = file.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(entry.st_mode):
                        file_count += 1
                        size += entry.st_size
                        if len(files) < 25:
                            files.append(file.relative_to(path).as_posix())
            checkpoint.update(modified_at=info.st_mtime, size_bytes=size, files=files, file_count=file_count)
            if include_previews:
                checkpoint = self.build_checkpoint_preview(manager.output_dir, manager, checkpoint)
            checkpoints.append(checkpoint)
        return checkpoints

    def validate_checkpoint(self, environment_id: str, checkpoint_name: str) -> Dict[str, Any]:
        """
        Validate a checkpoint for resuming training.

        Simplified validation: check if has .safetensors OR pytorch_model.bin + training_state.json.

        Args:
            environment_id: The environment (config) name.
            checkpoint_name: Name of the checkpoint (e.g., "checkpoint-1000").

        Returns:
            Dictionary with validation results.
        """
        try:
            manager = self._get_checkpoint_manager(environment_id)
            is_valid, error_message = manager.validate_checkpoint(checkpoint_name)

            result = {
                "environment": environment_id,
                "checkpoint": checkpoint_name,
                "valid": is_valid,
            }

            if error_message:
                result["error"] = error_message
            else:
                result["message"] = "Checkpoint is valid for resuming training"

            return result

        except CheckpointsServiceError:
            raise
        except Exception as e:
            raise CheckpointsServiceError(
                f"Failed to validate checkpoint: {str(e)}",
                status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from e

    def preview_cleanup(self, environment_id: str, limit: int) -> Dict[str, Any]:
        """
        Preview what checkpoints would be deleted by cleanup operation.

        Args:
            environment_id: The environment (config) name.
            limit: Maximum number of checkpoints to keep.

        Returns:
            Dictionary with checkpoints that would be removed.
        """
        try:
            manager = self._get_checkpoint_manager(environment_id)
            checkpoints = manager.list_checkpoints(include_metadata=False)

            # Sort by step number
            checkpoints.sort(key=lambda x: x.get("step", 0), reverse=False)

            # Determine which checkpoints would be removed
            to_remove = []
            if len(checkpoints) > limit:
                num_to_remove = len(checkpoints) - limit
                to_remove = checkpoints[:num_to_remove]

            removal_previews = [self.build_checkpoint_preview(environment_id, manager, ckpt) for ckpt in to_remove]

            return {
                "environment": environment_id,
                "limit": limit,
                "total_checkpoints": len(checkpoints),
                "checkpoints_to_remove": removal_previews,
                "count_to_remove": len(removal_previews),
                "checkpoints_to_keep": len(checkpoints) - len(removal_previews),
            }

        except CheckpointsServiceError:
            raise
        except Exception as e:
            raise CheckpointsServiceError(
                f"Failed to preview cleanup: {str(e)}",
                status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from e

    def execute_cleanup(self, environment_id: str, limit: int) -> Dict[str, Any]:
        """
        Execute cleanup operation to remove old checkpoints.

        Args:
            environment_id: The environment (config) name.
            limit: Maximum number of checkpoints to keep.

        Returns:
            Dictionary with cleanup results.
        """
        try:
            manager = self._get_checkpoint_manager(environment_id)

            # Get preview first
            preview = self.preview_cleanup(environment_id, limit)
            to_remove = preview["checkpoints_to_remove"]

            # Execute cleanup
            manager.cleanup_checkpoints(limit=limit)

            for removed in to_remove:
                cache_key = f"{environment_id}:{removed.get('name')}"
                self._preview_cache.pop(cache_key, None)

            return {
                "environment": environment_id,
                "limit": limit,
                "removed_checkpoints": to_remove,
                "count_removed": len(to_remove),
                "message": f"Successfully removed {len(to_remove)} checkpoint(s)",
            }

        except CheckpointsServiceError:
            raise
        except Exception as e:
            raise CheckpointsServiceError(
                f"Failed to execute cleanup: {str(e)}",
                status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from e

    def delete_checkpoint(self, environment_id: str, checkpoint_name: str) -> Dict[str, Any]:
        """Remove a specific checkpoint directory."""
        try:
            manager = self._get_checkpoint_manager(environment_id)
            checkpoint_path = os.path.join(manager.output_dir, checkpoint_name)

            if not os.path.exists(checkpoint_path):
                raise CheckpointsServiceError(
                    f"Checkpoint '{checkpoint_name}' not found",
                    status.HTTP_404_NOT_FOUND,
                )

            manager.remove_checkpoint(checkpoint_name)

            return {
                "environment": environment_id,
                "checkpoint": checkpoint_name,
                "message": f"Checkpoint '{checkpoint_name}' deleted",
            }

        except CheckpointsServiceError:
            raise
        except Exception as e:
            raise CheckpointsServiceError(
                f"Failed to delete checkpoint: {str(e)}",
                status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from e

    def list_environment_checkpoint_names(self, environment_id: str) -> list[dict]:
        try:
            return self.list_output_checkpoint_names(Path(self._get_output_dir(environment_id)))
        except OSError as exc:
            raise CheckpointsServiceError(
                f"Failed to read checkpoints: {exc}", status.HTTP_500_INTERNAL_SERVER_ERROR
            ) from exc

    def get_checkpoints_for_resume(self, environment_id: str) -> Dict[str, Any]:
        """
        Get checkpoints formatted for resume dropdown.

        Returns simplified list with just name and step for UI dropdown.

        Args:
            environment_id: The environment (config) name.

        Returns:
            Dictionary with simplified checkpoint list.
        """
        choices = self.resume_choices(self.list_environment_checkpoint_names(environment_id))
        return {"environment": environment_id, "checkpoints": choices, "count": len(choices)}

    @staticmethod
    def resume_choices(checkpoints: list[dict]) -> list[dict]:
        return [
            {
                "name": checkpoint["name"],
                "step": checkpoint["step"],
                "label": f"{checkpoint['name']} (step {checkpoint['step']})",
            }
            for checkpoint in sorted(checkpoints, key=lambda entry: entry["step"], reverse=True)
        ]

    def build_checkpoint_preview(
        self,
        environment_id: str,
        manager: CheckpointManager,
        checkpoint: Dict[str, Any],
    ) -> Dict[str, Any]:
        name = checkpoint.get("name")
        checkpoint_path = checkpoint.get("path")
        cache_key = f"{environment_id}:{name}"
        mtime = None
        assets_mtime = None
        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                mtime = os.path.getmtime(checkpoint_path)
                assets_dir = os.path.join(checkpoint_path, "assets")
                if os.path.exists(assets_dir):
                    assets_mtime = os.path.getmtime(assets_dir)
            except OSError:
                mtime = None

        cached = self._preview_cache.get(cache_key)
        if cached and cached.get("mtime") == mtime and cached.get("assets_mtime") == assets_mtime:
            cached_data = cached.get("data")
            if cached_data:
                return dict(cached_data)

        preview = dict(checkpoint)

        is_valid = False
        error_message: Optional[str] = None
        if name:
            try:
                state_path = Path(manager.output_dir) / name / "training_state.json"
                if (
                    self._preview_byte_budget is not None
                    and state_path.exists()
                    and (state_path.is_symlink() or not state_path.is_file() or state_path.stat().st_size > 1024 * 1024)
                ):
                    raise ValueError("Invalid training state file")
                is_valid, error_message = manager.validate_checkpoint(name)
            except Exception:
                is_valid = False
                error_message = "Failed to validate checkpoint"

        if checkpoint_path:
            preview.setdefault("files", self._list_checkpoint_files(checkpoint_path))

        assets = self._load_checkpoint_assets(checkpoint_path)
        asset_map = {asset["name"]: asset.get("data") for asset in assets if asset.get("data")}

        readme = self._load_checkpoint_readme(checkpoint_path, asset_map)

        preview["validation"] = {
            "valid": is_valid,
            "error": error_message,
        }
        preview["assets"] = assets
        if readme is not None:
            preview["readme"] = readme
        if mtime is not None:
            preview["modified_at"] = mtime

        # Ensure size field is available (alias for size_bytes)
        if "size_bytes" in preview:
            preview["size"] = preview["size_bytes"]

        self._preview_cache[cache_key] = {"mtime": mtime, "assets_mtime": assets_mtime, "data": dict(preview)}

        if len(self._preview_cache) > 128:
            excess = len(self._preview_cache) - 128
            for key in list(self._preview_cache.keys())[:excess]:
                self._preview_cache.pop(key, None)

        return preview

    def _load_checkpoint_assets(self, checkpoint_path: Optional[str], limit: int = 4) -> List[Dict[str, Any]]:
        assets: List[Dict[str, Any]] = []
        if not checkpoint_path:
            return assets

        assets_dir = Path(checkpoint_path) / "assets"
        if not assets_dir.is_dir() or assets_dir.is_symlink() or assets_dir.parent.is_symlink():
            return assets

        candidates = sorted(
            (path for path in assets_dir.iterdir() if path.suffix.lower() in ASSET_MIMES),
            key=lambda p: p.name,
        )

        for asset_path in candidates[:limit]:
            encoded = self._encode_asset(asset_path)
            if encoded:
                assets.append(encoded)

        return assets

    def _encode_asset(self, asset_path: Path) -> Optional[Dict[str, Any]]:
        try:
            data = self._read_preview_bytes(asset_path)
            if not data and self._preview_byte_budget is not None:
                return None
            mime = self._guess_mime(asset_path.suffix)
            encoded = base64.b64encode(data).decode("utf-8")
            return {
                "name": asset_path.name,
                "mime": mime,
                "data": f"data:{mime};base64,{encoded}",
                "size": asset_path.stat().st_size,
            }
        except Exception:
            return None

    def _read_preview_bytes(self, path: Path, *, limit: int | None = None) -> bytes:
        if self._preview_byte_budget is None:
            return path.read_bytes()

        remaining = self._preview_byte_budget
        if limit is not None:
            remaining = min(remaining, limit)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > remaining:
            raise OSError("Preview file is unavailable within the response budget")
        with path.open("rb") as handle:
            data = handle.read(remaining + 1)
        if len(data) > remaining:
            raise OSError("Preview file exceeded the response budget")
        self._preview_byte_budget -= len(data)
        return data

    @staticmethod
    def _guess_mime(suffix: str) -> str:
        return ASSET_MIMES.get(suffix.lower(), "image/png")

    def _load_checkpoint_readme(
        self,
        checkpoint_path: Optional[str],
        asset_map: Dict[str, Optional[str]],
    ) -> Optional[Dict[str, Any]]:
        if not checkpoint_path:
            return None

        readme_path = Path(checkpoint_path) / "README.md"
        if not readme_path.exists():
            return None

        try:
            if self._preview_byte_budget is None:
                raw_content = readme_path.read_text(encoding="utf-8")
            else:
                raw_content = self._read_preview_bytes(readme_path, limit=64 * 1024).decode("utf-8")
        except Exception:
            return None

        front_matter, body = self._split_front_matter(raw_content)
        if body and asset_map and self._preview_byte_budget is None:
            body = self._replace_asset_paths(body, asset_map)

        return {
            "front_matter": front_matter,
            "body": body,
        }

    @staticmethod
    def _split_front_matter(content: str) -> Tuple[Optional[str], str]:
        if not content:
            return None, ""

        stripped = content.lstrip()
        if not stripped.startswith("---"):
            return None, content

        lines = content.splitlines()
        if not lines or lines[0].strip() != "---":
            return None, content

        closing_index = None
        for idx, line in enumerate(lines[1:], start=1):
            if line.strip() == "---":
                closing_index = idx
                break

        if closing_index is None:
            return None, content

        front_matter_lines = lines[1:closing_index]
        body_lines = lines[closing_index + 1 :]

        front_matter = "\n".join(front_matter_lines).strip() or None
        body = "\n".join(body_lines).lstrip("\n")

        return front_matter, body

    @staticmethod
    def _replace_asset_paths(text: str, asset_map: Dict[str, Optional[str]]) -> str:
        result = text
        for name, data_uri in asset_map.items():
            if not data_uri:
                continue
            result = result.replace(f"(assets/{name})", f"({data_uri})")
            result = result.replace(f"(./assets/{name})", f"({data_uri})")
            result = result.replace(f"./assets/{name}", data_uri)
            result = result.replace(f"assets/{name}", data_uri)
        return result

    def _list_checkpoint_files(self, checkpoint_path: Optional[str], limit: int = 25) -> List[str]:
        if not checkpoint_path:
            return []

        path_obj = Path(checkpoint_path)
        if not path_obj.exists() or not path_obj.is_dir():
            return []

        files: List[str] = []
        for file_path in sorted(path_obj.iterdir(), key=lambda p: p.name):
            if file_path.is_file():
                files.append(file_path.name)
            if len(files) >= limit:
                break

        return files

    def get_retention_config(self, environment_id: str) -> Dict[str, Any]:
        """
        Get checkpoint retention configuration for an environment.

        Args:
            environment_id: The environment (config) name.

        Returns:
            Dictionary with retention configuration.
        """
        try:
            store = self._get_config_store()
            config, metadata = store.load_config(environment_id)

            # Get retention limit from config, default to 10
            retention_limit = config.get("--checkpoints_total_limit") or config.get("checkpoints_total_limit") or 10

            return {
                "environment": environment_id,
                "retention_limit": int(retention_limit),
            }

        except FileNotFoundError as exc:
            raise CheckpointsServiceError(
                f"Environment '{environment_id}' not found",
                status.HTTP_404_NOT_FOUND,
            ) from exc
        except Exception as e:
            raise CheckpointsServiceError(
                f"Failed to get retention config: {str(e)}",
                status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from e

    def update_retention_config(self, environment_id: str, retention_limit: int) -> Dict[str, Any]:
        """
        Update checkpoint retention configuration for an environment.

        Args:
            environment_id: The environment (config) name.
            retention_limit: Maximum number of checkpoints to keep.

        Returns:
            Dictionary with updated retention configuration.
        """
        if retention_limit < 1:
            raise CheckpointsServiceError(
                "Retention limit must be at least 1",
                status.HTTP_400_BAD_REQUEST,
            )

        try:
            store = self._get_config_store()
            config, metadata = store.load_config(environment_id)

            # Update the config
            config["--checkpoints_total_limit"] = retention_limit

            # Save back to store
            store.save_config(environment_id, config, metadata)

            return {
                "environment": environment_id,
                "retention_limit": retention_limit,
                "message": "Retention configuration updated successfully",
            }

        except FileNotFoundError as exc:
            raise CheckpointsServiceError(
                f"Environment '{environment_id}' not found",
                status.HTTP_404_NOT_FOUND,
            ) from exc
        except Exception as e:
            raise CheckpointsServiceError(
                f"Failed to update retention config: {str(e)}",
                status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from e


# Singleton instance used by routes
CHECKPOINTS_SERVICE = CheckpointsService()
