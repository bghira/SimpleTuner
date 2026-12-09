"""Checkpoint management utilities for SimpleTuner."""

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

CHECKPOINT_MANIFEST_FILENAME = "checkpoint_manifest.json"
CHECKPOINT_GUARD_FILENAME = ".guard"


class CheckpointManager:
    """Manages checkpoint operations including listing, validation, and cleanup."""

    def __init__(self, output_dir: str):
        """Initialize CheckpointManager with output directory.

        Args:
            output_dir: Directory where checkpoints are stored
        """
        self.output_dir = output_dir

    def list_checkpoints(self, include_metadata: bool = True, *, require_directory: bool = False) -> List[Dict[str, any]]:
        """List all available checkpoints in the output directory.

        Args:
            include_metadata: Whether to include checkpoint metadata
            require_directory: Whether to exclude files and symbolic links

        Returns:
            List of checkpoint information dictionaries
        """
        checkpoints = []

        try:
            with os.scandir(self.output_dir) as entries:
                checkpoint_dirs = [
                    entry.name
                    for entry in entries
                    if entry.name.startswith("checkpoint-")
                    and not entry.name.endswith("-tmp")
                    and (not require_directory or entry.is_dir(follow_symlinks=False))
                ]
        except FileNotFoundError:
            return checkpoints

        for checkpoint_dir in checkpoint_dirs:
            checkpoint_path = os.path.join(self.output_dir, checkpoint_dir)
            info = {
                "name": checkpoint_dir,
                "path": checkpoint_path,
                "step": self._extract_step_from_name(checkpoint_dir),
            }

            if include_metadata:
                metadata = self._load_checkpoint_metadata(checkpoint_path)
                if metadata:
                    info.update(metadata)

            checkpoints.append(info)

        # Sort by step number (descending)
        checkpoints.sort(key=lambda x: x.get("step", 0), reverse=True)
        return checkpoints

    def get_latest_checkpoint(self, require_guard: bool = False) -> Optional[str]:
        """Get the path to the latest checkpoint.

        Args:
            require_guard: Only consider checkpoints with the completion guard.

        Returns:
            Checkpoint directory name or None if no checkpoints exist
        """
        try:
            dirs = os.listdir(self.output_dir) if os.path.exists(self.output_dir) else []
            checkpoint_dirs = [d for d in dirs if d.startswith("checkpoint") and not d.endswith("tmp")]
            if require_guard:
                checkpoint_dirs = [d for d in checkpoint_dirs if self.has_guard(d)]
            checkpoint_dirs = sorted(checkpoint_dirs, key=lambda x: int(x.split("-")[1]))
            return checkpoint_dirs[-1] if checkpoint_dirs else None
        except Exception as e:
            logger.debug(f"Error getting latest checkpoint: {e}")
            return None

    def has_guard(self, checkpoint_name: str) -> bool:
        """Return whether a checkpoint has the final completion guard."""
        return os.path.exists(os.path.join(self.output_dir, checkpoint_name, CHECKPOINT_GUARD_FILENAME))

    def validate_checkpoint(self, checkpoint_name: str) -> Tuple[bool, Optional[str]]:
        """Validate a checkpoint for resuming training.

        Args:
            checkpoint_name: Name of the checkpoint (e.g., "checkpoint-1000")

        Returns:
            Tuple of (is_valid, error_message)
        """
        checkpoint_path = os.path.join(self.output_dir, checkpoint_name)

        # Check if checkpoint exists
        if not os.path.exists(checkpoint_path):
            return False, f"Checkpoint '{checkpoint_name}' does not exist"

        # Check for required files
        required_files = ["training_state.json"]
        missing_files = []

        for file in required_files:
            file_path = os.path.join(checkpoint_path, file)
            if not os.path.exists(file_path):
                missing_files.append(file)

        if missing_files:
            return False, f"Checkpoint missing required files: {', '.join(missing_files)}"

        weight_candidates = [
            "pytorch_model.bin",
            "model.safetensors",
            "diffusion_pytorch_model.safetensors",
            "pytorch_lora_weights.safetensors",
            "adapter_model.safetensors",
        ]
        # Full-model saves use the trained component's subfolder.
        weight_candidates.extend(
            f"{component}/diffusion_pytorch_model.safetensors"
            for component in (
                "transformer",
                "unet",
                "controlnet",
                "prior",
                "dit",
                "ace_step_transformer",
                "language_model",
                "split_files/diffusion_models",
            )
        )

        if not any((Path(checkpoint_path) / candidate).is_file() for candidate in weight_candidates):
            return False, "Checkpoint is missing model or adapter weight files"

        # Validate training state
        try:
            training_state_path = os.path.join(checkpoint_path, "training_state.json")
            with open(training_state_path, "r") as f:
                training_state = json.load(f)

            if "global_step" not in training_state:
                return False, "Invalid training state: missing global_step"

        except (json.JSONDecodeError, IOError) as e:
            return False, f"Failed to read training state: {str(e)}"

        return True, None

    def write_manifest(self, checkpoint_path: str, metadata: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        """Write a manifest file listing checkpoint contents for remote resume."""
        root = Path(checkpoint_path)
        if not root.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")
        files = [
            str(path.relative_to(root).as_posix())
            for path in root.rglob("*")
            if path.is_file()
            and path.name
            not in {
                CHECKPOINT_MANIFEST_FILENAME,
                CHECKPOINT_GUARD_FILENAME,
                f"{CHECKPOINT_GUARD_FILENAME}.tmp",
            }
        ]
        files.sort()
        manifest: Dict[str, object] = {
            "version": 1,
            "checkpoint": root.name,
            "files": files,
            "metadata": metadata or {},
        }
        manifest_path = root / CHECKPOINT_MANIFEST_FILENAME
        with manifest_path.open("w") as handle:
            json.dump(manifest, handle, indent=2)
        return manifest

    def write_guard(self, checkpoint_path: str) -> None:
        """Write the checkpoint completion guard as the final checkpoint file."""
        root = Path(checkpoint_path)
        if not root.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")
        guard_path = root / CHECKPOINT_GUARD_FILENAME
        guard_tmp_path = root / f"{CHECKPOINT_GUARD_FILENAME}.tmp"
        with guard_tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("complete\n")
        guard_tmp_path.replace(guard_path)

    def load_manifest(self, checkpoint_path: str) -> Optional[Dict[str, object]]:
        """Load a checkpoint manifest if present."""
        manifest_path = Path(checkpoint_path) / CHECKPOINT_MANIFEST_FILENAME
        if not manifest_path.exists():
            return None
        with manifest_path.open("r") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return None
        return data

    def verify_staged_checkpoint(self, checkpoint_path: str, rank: int) -> None:
        """Check the local copy before a multi-node DDP rank begins restoring state."""
        root = Path(checkpoint_path)
        manifest = self.load_manifest(checkpoint_path)
        required = {f"random_states_{rank}.pkl"}
        if manifest is not None:
            required.update(manifest["files"])
        missing = sorted(name for name in required if not (root / name).is_file())
        if missing:
            raise FileNotFoundError(f"Checkpoint {root.name} is missing files on rank {rank}: {', '.join(missing)}")

    def cleanup_checkpoints(
        self,
        limit: int,
        suffix: Optional[str] = None,
        protected_checkpoint: Optional[str] = None,
    ):
        """Clean up old checkpoints, preserving a specified checkpoint when provided.

        Args:
            limit: Maximum number of checkpoints to keep
            suffix: Optional suffix to filter checkpoints
            protected_checkpoint: Optional checkpoint path or name to preserve
        """
        # Remove temp checkpoints first
        self._remove_temp_checkpoints()

        # Get filtered checkpoints
        checkpoints = self._filter_checkpoints(suffix)
        checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

        # Remove old checkpoints if we exceed the limit
        if len(checkpoints) > limit:
            num_to_remove = len(checkpoints) - limit
            protected_name = os.path.basename(os.path.normpath(protected_checkpoint)) if protected_checkpoint else None
            removal_candidates = [checkpoint for checkpoint in checkpoints if checkpoint != protected_name]
            removing_checkpoints = removal_candidates[:num_to_remove]

            logger.debug(f"{len(checkpoints)} checkpoints exist, removing {len(removing_checkpoints)} checkpoints")
            logger.debug(f"Removing checkpoints: {', '.join(removing_checkpoints)}")

            for checkpoint in removing_checkpoints:
                self.remove_checkpoint(checkpoint)

    def cleanup_temp_checkpoints(self):
        """Remove temporary checkpoints without rotating completed checkpoints."""
        self._remove_temp_checkpoints()

    def remove_checkpoint(self, checkpoint_name: str):
        """Remove a specific checkpoint.

        Args:
            checkpoint_name: Name of the checkpoint to remove
        """
        checkpoint_path = os.path.join(self.output_dir, checkpoint_name)
        try:
            logger.debug(f"Removing {checkpoint_path}")
            shutil.rmtree(checkpoint_path, ignore_errors=True)
        except Exception as e:
            logger.error(f"Failed to remove directory: {checkpoint_path}")
            logger.error(str(e))

    def _filter_checkpoints(self, suffix: Optional[str] = None) -> List[str]:
        """Filter checkpoints by suffix.

        Args:
            suffix: Optional suffix to filter by

        Returns:
            List of checkpoint names
        """
        checkpoints_keep = []
        checkpoints = os.listdir(self.output_dir) if os.path.exists(self.output_dir) else []

        for checkpoint in checkpoints:
            parts = checkpoint.split("-")
            base = parts[0]
            checkpoint_suffix = None

            if len(parts) < 2:
                continue
            elif len(parts) > 2:
                checkpoint_suffix = parts[-1]

            if base != "checkpoint":
                continue
            if suffix and checkpoint_suffix and suffix != checkpoint_suffix:
                continue
            if (suffix and not checkpoint_suffix) or (checkpoint_suffix and not suffix):
                continue

            checkpoints_keep.append(checkpoint)

        return checkpoints_keep

    def _remove_temp_checkpoints(self):
        """Remove any temporary checkpoints."""
        temp_checkpoints = self._filter_checkpoints("tmp")
        for checkpoint in temp_checkpoints:
            self.remove_checkpoint(checkpoint)

    def _extract_step_from_name(self, checkpoint_name: str) -> int:
        """Extract step number from checkpoint name.

        Args:
            checkpoint_name: Name like "checkpoint-1000" or "checkpoint-1000-rolling"

        Returns:
            Step number or 0 if extraction fails
        """
        try:
            parts = checkpoint_name.split("-")
            if len(parts) >= 2:
                return int(parts[1])
        except (ValueError, IndexError):
            pass
        return 0

    def _load_checkpoint_metadata(self, checkpoint_path: str) -> Optional[Dict[str, any]]:
        """Load metadata from checkpoint training state.

        Args:
            checkpoint_path: Path to checkpoint directory

        Returns:
            Dictionary with metadata or None
        """
        training_state_path = os.path.join(checkpoint_path, "training_state.json")

        if not os.path.exists(training_state_path):
            return None

        try:
            with open(training_state_path, "r") as f:
                state = json.load(f)

            return {
                "global_step": state.get("global_step", 0),
                "epoch": state.get("epoch", 0),
                "loss": state.get("loss", 0.0),
                "learning_rate": state.get("learning_rate", 0.0),
                "timestamp": os.path.getmtime(training_state_path),
            }
        except (json.JSONDecodeError, IOError):
            return None
