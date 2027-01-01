import base64
import json
import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, mock_open, patch

from PIL import Image

from simpletuner.simpletuner_sdk.server.services.checkpoints_service import (
    GALLERY_CHUNK_SIZE,
    CheckpointsService,
    CheckpointsServiceError,
)


class TestCheckpointsService(unittest.TestCase):
    """Test cases for CheckpointsService."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.service = CheckpointsService()
        self.environment_id = "test-env"
        self.output_dir = "/fake/output/dir"

        # Mock ConfigStore and WebUIStateStore
        self.config_store_patcher = patch("simpletuner.simpletuner_sdk.server.services.checkpoints_service.ConfigStore")
        self.webui_state_patcher = patch("simpletuner.simpletuner_sdk.server.services.checkpoints_service.WebUIStateStore")

        self.mock_config_store_class = self.config_store_patcher.start()
        self.mock_webui_state_class = self.webui_state_patcher.start()

        # Set up default mocks
        mock_defaults = MagicMock()
        mock_defaults.configs_dir = None
        self.mock_webui_state_class.return_value.load_defaults.return_value = mock_defaults

        self.mock_config_store = MagicMock()
        self.mock_config_store_class.return_value = self.mock_config_store

    def tearDown(self) -> None:
        """Clean up test fixtures."""
        self.config_store_patcher.stop()
        self.webui_state_patcher.stop()

    def test_open_gallery_pages_all_supported_assets_without_following_links(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        assets = root / "checkpoint-1" / "assets"
        assets.mkdir(parents=True)
        for index in range(6):
            Image.new("RGB", (900, 300)).save(assets / f"{index}.png")
        (assets / "clip.mp4").write_bytes(b"v" * GALLERY_CHUNK_SIZE + b"tail")
        (assets / "original.jxl").write_bytes(b"jxl")
        (root / "private.png").write_bytes(b"private")
        (assets / "private.png").symlink_to(root / "private.png")
        (assets / "weights.safetensors").touch()
        (root / "checkpoint-2").symlink_to(root / "checkpoint-1", target_is_directory=True)
        (root / "checkpoint-3").mkdir()
        (root / "checkpoint-3" / "assets").symlink_to(assets, target_is_directory=True)

        page = self.service.gallery_page(root, "checkpoint-1", offset=0, limit=4, images_only=False)
        self.assertEqual([asset["name"] for asset in page["assets"]], ["0.png", "1.png", "2.png", "3.png"])
        self.assertEqual(page["next_offset"], 4)
        page = self.service.gallery_page(root, "checkpoint-1", offset=4, limit=4, images_only=False)
        self.assertEqual([asset["name"] for asset in page["assets"]], ["4.png", "5.png", "clip.mp4", "original.jxl"])
        self.assertIsNone(page["next_offset"])
        self.assertNotIn("data", page["assets"][0])
        chunk = self.service.gallery_chunk(root, "checkpoint-1", "clip.mp4", 0)
        self.assertEqual(len(base64.b64decode(chunk["data"])), GALLERY_CHUNK_SIZE)
        chunk = self.service.gallery_chunk(root, "checkpoint-1", "clip.mp4", GALLERY_CHUNK_SIZE)
        self.assertEqual(base64.b64decode(chunk["data"]), b"tail")

        page = self.service.gallery_page(root, "checkpoint-1", offset=4, limit=4, images_only=True)
        self.assertEqual([asset["name"] for asset in page["assets"]], ["4.png", "5.png", "original.jxl"])
        self.assertEqual(page["assets"][-1], {"name": "original.jxl", "mime": "image/jxl", "size": 3})
        thumbnail = base64.b64decode(page["assets"][0]["data"].split(",", 1)[1])
        with Image.open(BytesIO(thumbnail)) as image:
            self.assertEqual(image.size, (640, 213))
            self.assertEqual(image.format, "JPEG")
        with patch("simpletuner.simpletuner_sdk.server.services.validation_media.GALLERY_MAX_THUMBNAIL_PIXELS", 2):
            page = self.service.gallery_page(root, "checkpoint-1", offset=0, limit=2, images_only=True)
            self.assertEqual(len(page["assets"]), 2)
            self.assertTrue(all("data" not in asset for asset in page["assets"]))

        for checkpoint, name in (
            ("checkpoint-1", "private.png"),
            ("checkpoint-1", "../private.png"),
            ("checkpoint-1", "weights.safetensors"),
            ("checkpoint-2", "0.png"),
            ("checkpoint-3", "0.png"),
        ):
            with self.subTest(checkpoint=checkpoint, name=name), self.assertRaises(CheckpointsServiceError) as error:
                self.service.gallery_chunk(root, checkpoint, name, 0)
            self.assertEqual(error.exception.status_code, 404)

    def test_environment_gallery_rejects_outside_config_paths(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        configs = root / "configs"
        configs.mkdir()
        (root / "external.json").write_text("{}")
        (configs / "linked.json").symlink_to(root / "external.json")
        self.mock_config_store.config_dir = configs
        self.mock_config_store._get_config_path.side_effect = lambda name: configs / f"{name}.json"
        for name in ("../external", "...json", "/external", r"C:\external", r"..\external", "linked"):
            with self.subTest(name=name), self.assertRaises(CheckpointsServiceError) as error:
                self.service._get_output_dir(name, require_contained=True)
            self.assertEqual(error.exception.status_code, 400)
        self.mock_config_store.load_config.assert_not_called()

    def _setup_config_mock(self, output_dir: str = None) -> None:
        """Helper to set up config store mock with output_dir.

        Args:
            output_dir: Output directory to return, defaults to self.output_dir
        """
        if output_dir is None:
            output_dir = self.output_dir

        config = {"--output_dir": output_dir}
        metadata = {"name": self.environment_id}
        self.mock_config_store.load_config.return_value = (config, metadata)

    def _create_mock_checkpoint_manager(self) -> MagicMock:
        """Helper to create a mock CheckpointManager.

        Returns:
            Mock CheckpointManager instance
        """
        mock_manager = MagicMock()
        return mock_manager

    def test_invalidate_environments_reloads_merged_output_and_preserves_other_previews(self) -> None:
        self._setup_config_mock()
        old = self.service._get_checkpoint_manager("run")
        other = self.service._get_checkpoint_manager("run-longer")
        self.service._preview_cache = {"run:checkpoint-1": {}, "run-longer:checkpoint-1": {}}
        self._setup_config_mock("output/merged")
        self.service.invalidate_environments(["run"])
        new = self.service._get_checkpoint_manager("run")
        self.assertIsNot(new, old)
        self.assertEqual(new.output_dir, "output/merged")
        self.assertIs(self.service._get_checkpoint_manager("run-longer"), other)
        self.assertEqual(self.service._preview_cache, {"run-longer:checkpoint-1": {}})

    def test_list_checkpoints(self) -> None:
        """Test listing checkpoints from output_dir."""
        self._setup_config_mock()

        mock_checkpoints = [
            {"name": "checkpoint-1000", "step": 1000, "path": "/fake/output/dir/checkpoint-1000"},
            {"name": "checkpoint-2000", "step": 2000, "path": "/fake/output/dir/checkpoint-2000"},
            {"name": "checkpoint-500", "step": 500, "path": "/fake/output/dir/checkpoint-500"},
        ]

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = mock_checkpoints.copy()
            mock_manager_class.return_value = mock_manager

            result = self.service.list_checkpoints(self.environment_id)

            self.assertEqual(result["environment"], self.environment_id)
            self.assertEqual(result["count"], 3)
            self.assertEqual(result["sort_by"], "step-desc")

            # Should be sorted by step descending
            checkpoints = result["checkpoints"]
            self.assertEqual(checkpoints[0]["step"], 2000)
            self.assertEqual(checkpoints[1]["step"], 1000)
            self.assertEqual(checkpoints[2]["step"], 500)

            mock_manager.list_checkpoints.assert_called_once_with(include_metadata=True)

    def test_list_checkpoints_with_sorting_step_asc(self) -> None:
        """Test listing checkpoints with step-asc sorting."""
        self._setup_config_mock()

        mock_checkpoints = [
            {"name": "checkpoint-1000", "step": 1000},
            {"name": "checkpoint-2000", "step": 2000},
            {"name": "checkpoint-500", "step": 500},
        ]

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = mock_checkpoints.copy()
            mock_manager_class.return_value = mock_manager

            result = self.service.list_checkpoints(self.environment_id, sort_by="step-asc")

            checkpoints = result["checkpoints"]
            self.assertEqual(checkpoints[0]["step"], 500)
            self.assertEqual(checkpoints[1]["step"], 1000)
            self.assertEqual(checkpoints[2]["step"], 2000)
            self.assertEqual(result["sort_by"], "step-asc")

    def test_list_checkpoints_with_sorting_size_desc(self) -> None:
        """Test listing checkpoints with size-desc sorting."""
        self._setup_config_mock()

        mock_checkpoints = [
            {"name": "checkpoint-1000", "step": 1000, "path": "/fake/output/dir/checkpoint-1000"},
            {"name": "checkpoint-2000", "step": 2000, "path": "/fake/output/dir/checkpoint-2000"},
            {"name": "checkpoint-500", "step": 500, "path": "/fake/output/dir/checkpoint-500"},
        ]

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = mock_checkpoints.copy()
            mock_manager_class.return_value = mock_manager

            # Mock os.walk to return different sizes for each checkpoint
            def mock_walk_side_effect(path):
                if "checkpoint-1000" in path:
                    return [("/fake/path", [], ["file1.bin"])]
                elif "checkpoint-2000" in path:
                    return [("/fake/path", [], ["file1.bin", "file2.bin", "file3.bin"])]
                elif "checkpoint-500" in path:
                    return [("/fake/path", [], ["file1.bin", "file2.bin"])]
                return []

            with (
                patch("os.walk", side_effect=mock_walk_side_effect),
                patch("os.path.exists", return_value=True),
                patch("os.path.getsize", return_value=1000),
            ):
                result = self.service.list_checkpoints(self.environment_id, sort_by="size-desc")

                checkpoints = result["checkpoints"]
                # checkpoint-2000 should be first (3 files = 3000 bytes)
                # checkpoint-500 should be second (2 files = 2000 bytes)
                # checkpoint-1000 should be last (1 file = 1000 bytes)
                self.assertEqual(checkpoints[0]["name"], "checkpoint-2000")
                self.assertEqual(checkpoints[0]["size_bytes"], 3000)
                self.assertEqual(checkpoints[1]["name"], "checkpoint-500")
                self.assertEqual(checkpoints[1]["size_bytes"], 2000)
                self.assertEqual(checkpoints[2]["name"], "checkpoint-1000")
                self.assertEqual(checkpoints[2]["size_bytes"], 1000)

    def test_list_checkpoints_empty_dir(self) -> None:
        """Test when no checkpoints exist."""
        self._setup_config_mock()

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = []
            mock_manager_class.return_value = mock_manager

            result = self.service.list_checkpoints(self.environment_id)

            self.assertEqual(result["environment"], self.environment_id)
            self.assertEqual(result["count"], 0)
            self.assertEqual(result["checkpoints"], [])

    def test_list_checkpoints_environment_not_found(self) -> None:
        """Test listing checkpoints when environment doesn't exist."""
        self.mock_config_store.load_config.side_effect = FileNotFoundError("Config not found")

        with self.assertRaises(CheckpointsServiceError) as ctx:
            self.service.list_checkpoints("nonexistent-env")

        self.assertEqual(ctx.exception.status_code, 404)
        self.assertIn("not found", ctx.exception.message)

    def test_list_checkpoints_no_output_dir(self) -> None:
        """Test listing checkpoints when output_dir is not configured."""
        config = {}  # No output_dir
        metadata = {"name": self.environment_id}
        self.mock_config_store.load_config.return_value = (config, metadata)

        with self.assertRaises(CheckpointsServiceError) as ctx:
            self.service.list_checkpoints(self.environment_id)

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("does not have an output_dir configured", ctx.exception.message)

    def test_validate_checkpoint_valid(self) -> None:
        """Test validating a valid checkpoint."""
        self._setup_config_mock()

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.validate_checkpoint.return_value = (True, None)
            mock_manager_class.return_value = mock_manager

            result = self.service.validate_checkpoint(self.environment_id, "checkpoint-1000")

            self.assertEqual(result["environment"], self.environment_id)
            self.assertEqual(result["checkpoint"], "checkpoint-1000")
            self.assertTrue(result["valid"])
            self.assertIn("valid for resuming training", result["message"])
            self.assertNotIn("error", result)

            mock_manager.validate_checkpoint.assert_called_once_with("checkpoint-1000")

    def test_validate_checkpoint_missing_files(self) -> None:
        """Test when checkpoint is missing required files."""
        self._setup_config_mock()

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            error_msg = "Checkpoint missing required files: pytorch_model.bin"
            mock_manager.validate_checkpoint.return_value = (False, error_msg)
            mock_manager_class.return_value = mock_manager

            result = self.service.validate_checkpoint(self.environment_id, "checkpoint-1000")

            self.assertEqual(result["environment"], self.environment_id)
            self.assertEqual(result["checkpoint"], "checkpoint-1000")
            self.assertFalse(result["valid"])
            self.assertEqual(result["error"], error_msg)
            self.assertNotIn("message", result)

    def test_validate_checkpoint_invalid_training_state(self) -> None:
        """Test when checkpoint has invalid training state."""
        self._setup_config_mock()

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            error_msg = "Invalid training state: missing global_step"
            mock_manager.validate_checkpoint.return_value = (False, error_msg)
            mock_manager_class.return_value = mock_manager

            result = self.service.validate_checkpoint(self.environment_id, "checkpoint-1000")

            self.assertFalse(result["valid"])
            self.assertEqual(result["error"], error_msg)

    def test_preview_cleanup(self) -> None:
        """Test cleanup preview logic."""
        self._setup_config_mock()

        mock_checkpoints = [
            {"name": "checkpoint-500", "step": 500, "path": "/tmp/checkpoint-500"},
            {"name": "checkpoint-1000", "step": 1000, "path": "/tmp/checkpoint-1000"},
            {"name": "checkpoint-1500", "step": 1500, "path": "/tmp/checkpoint-1500"},
            {"name": "checkpoint-2000", "step": 2000, "path": "/tmp/checkpoint-2000"},
            {"name": "checkpoint-2500", "step": 2500, "path": "/tmp/checkpoint-2500"},
        ]

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = mock_checkpoints.copy()
            mock_manager.validate_checkpoint.return_value = (True, None)
            mock_manager_class.return_value = mock_manager

            result = self.service.preview_cleanup(self.environment_id, limit=3)

            self.assertEqual(result["environment"], self.environment_id)
            self.assertEqual(result["limit"], 3)
            self.assertEqual(result["total_checkpoints"], 5)

            # Should remove oldest checkpoints (500, 1000) to keep only 3
            to_remove = result["checkpoints_to_remove"]
            self.assertEqual(len(to_remove), 2)
            self.assertEqual(to_remove[0]["name"], "checkpoint-500")
            self.assertEqual(to_remove[1]["name"], "checkpoint-1000")

    def test_preview_cleanup_no_removal_needed(self) -> None:
        """Test cleanup preview when no removal is needed."""
        self._setup_config_mock()

        mock_checkpoints = [
            {"name": "checkpoint-1000", "step": 1000},
            {"name": "checkpoint-2000", "step": 2000},
        ]

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = mock_checkpoints.copy()
            mock_manager_class.return_value = mock_manager

            result = self.service.preview_cleanup(self.environment_id, limit=5)

            self.assertEqual(result["total_checkpoints"], 2)
            self.assertEqual(result["count_to_remove"], 0)
            self.assertEqual(result["checkpoints_to_keep"], 2)
            self.assertEqual(result["checkpoints_to_remove"], [])

    def test_execute_cleanup(self) -> None:
        """Test actual cleanup execution."""
        self._setup_config_mock()

        mock_checkpoints = [
            {"name": "checkpoint-500", "step": 500, "path": "/tmp/checkpoint-500"},
            {"name": "checkpoint-1000", "step": 1000, "path": "/tmp/checkpoint-1000"},
            {"name": "checkpoint-1500", "step": 1500, "path": "/tmp/checkpoint-1500"},
            {"name": "checkpoint-2000", "step": 2000, "path": "/tmp/checkpoint-2000"},
        ]

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = mock_checkpoints.copy()
            mock_manager.validate_checkpoint.return_value = (True, None)
            mock_manager_class.return_value = mock_manager

            result = self.service.execute_cleanup(self.environment_id, limit=2)

            self.assertEqual(result["environment"], self.environment_id)
            self.assertEqual(result["limit"], 2)
            self.assertEqual(result["count_removed"], 2)
            self.assertIn("Successfully removed 2 checkpoint(s)", result["message"])

            # Verify removed checkpoints
            removed = result["removed_checkpoints"]
            self.assertEqual(len(removed), 2)
            self.assertEqual(removed[0]["name"], "checkpoint-500")
            self.assertEqual(removed[1]["name"], "checkpoint-1000")

            # Verify cleanup_checkpoints was called
            mock_manager.cleanup_checkpoints.assert_called_once_with(limit=2)

    def test_execute_cleanup_error_handling(self) -> None:
        """Test cleanup execution error handling."""
        self._setup_config_mock()

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.side_effect = Exception("Disk error")
            mock_manager_class.return_value = mock_manager

            with self.assertRaises(CheckpointsServiceError) as ctx:
                self.service.execute_cleanup(self.environment_id, limit=2)

            self.assertEqual(ctx.exception.status_code, 500)
            # Error occurs during preview phase which is called by execute_cleanup
            self.assertIn("Failed to preview cleanup", ctx.exception.message)

    def test_get_checkpoints_for_resume(self) -> None:
        """Test resume dropdown endpoint."""
        self._setup_config_mock()

        mock_checkpoints = [
            {"name": "checkpoint-500", "step": 500},
            {"name": "checkpoint-1000", "step": 1000},
            {"name": "checkpoint-2000", "step": 2000},
        ]

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = mock_checkpoints.copy()
            mock_manager_class.return_value = mock_manager

            result = self.service.get_checkpoints_for_resume(self.environment_id)

            self.assertEqual(result["environment"], self.environment_id)
            self.assertEqual(result["count"], 3)

            # Should be sorted by step descending (most recent first)
            checkpoints = result["checkpoints"]
            self.assertEqual(checkpoints[0]["name"], "checkpoint-2000")
            self.assertEqual(checkpoints[0]["step"], 2000)
            self.assertEqual(checkpoints[0]["label"], "checkpoint-2000 (step 2000)")

            self.assertEqual(checkpoints[1]["name"], "checkpoint-1000")
            self.assertEqual(checkpoints[2]["name"], "checkpoint-500")

            mock_manager.list_checkpoints.assert_called_once_with(include_metadata=False, require_directory=True)

    def test_get_checkpoints_for_resume_empty(self) -> None:
        """Test resume dropdown with no checkpoints."""
        self._setup_config_mock()

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = []
            mock_manager_class.return_value = mock_manager

            result = self.service.get_checkpoints_for_resume(self.environment_id)

            self.assertEqual(result["environment"], self.environment_id)
            self.assertEqual(result["count"], 0)
            self.assertEqual(result["checkpoints"], [])

    def test_checkpoint_manager_caching(self) -> None:
        """Test that CheckpointManager instances are cached per environment."""
        self._setup_config_mock()

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = []
            mock_manager_class.return_value = mock_manager

            # Call twice with same environment
            self.service.list_checkpoints(self.environment_id)
            self.service.list_checkpoints(self.environment_id)

            # CheckpointManager should only be instantiated once
            mock_manager_class.assert_called_once_with(self.output_dir)

    def test_output_dir_with_alternative_key(self) -> None:
        """Test that output_dir can be specified without -- prefix."""
        config = {"output_dir": self.output_dir}  # Without --
        metadata = {"name": self.environment_id}
        self.mock_config_store.load_config.return_value = (config, metadata)

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = []
            mock_manager_class.return_value = mock_manager

            result = self.service.list_checkpoints(self.environment_id)

            # Should work with either key format
            self.assertEqual(result["environment"], self.environment_id)
            mock_manager_class.assert_called_once_with(self.output_dir)

    def test_output_dir_expansion(self) -> None:
        """Test that output_dir paths are expanded (e.g., ~ to home directory)."""
        config = {"--output_dir": "~/output"}
        metadata = {"name": self.environment_id}
        self.mock_config_store.load_config.return_value = (config, metadata)

        with (
            patch("simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager") as mock_manager_class,
            patch("os.path.expanduser") as mock_expand,
        ):
            mock_expand.return_value = "/training/output"
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = []
            mock_manager_class.return_value = mock_manager

            self.service.list_checkpoints(self.environment_id)

            # Should expand path
            mock_expand.assert_called_once_with("~/output")
            mock_manager_class.assert_called_once_with("/training/output")

    def test_config_store_with_custom_configs_dir(self) -> None:
        """Test that ConfigStore respects custom configs_dir from WebUIStateStore."""
        mock_defaults = MagicMock()
        mock_defaults.configs_dir = "/custom/configs"
        self.mock_webui_state_class.return_value.load_defaults.return_value = mock_defaults

        # Create new service instance to trigger config store initialization
        service = CheckpointsService()

        # Trigger _get_config_store by attempting an operation
        config = {"--output_dir": self.output_dir}
        metadata = {"name": self.environment_id}
        self.mock_config_store.load_config.return_value = (config, metadata)

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.return_value = []
            mock_manager_class.return_value = mock_manager

            service.list_checkpoints(self.environment_id)

            # ConfigStore should be initialized with custom directory
            self.mock_config_store_class.assert_called()

    def test_list_checkpoints_general_exception(self) -> None:
        """Test that general exceptions are wrapped in CheckpointsServiceError."""
        self._setup_config_mock()

        with patch(
            "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointManager"
        ) as mock_manager_class:
            mock_manager = self._create_mock_checkpoint_manager()
            mock_manager.list_checkpoints.side_effect = RuntimeError("Unexpected error")
            mock_manager_class.return_value = mock_manager

            with self.assertRaises(CheckpointsServiceError) as ctx:
                self.service.list_checkpoints(self.environment_id)

            self.assertEqual(ctx.exception.status_code, 500)
            self.assertIn("Failed to list checkpoints", ctx.exception.message)
            self.assertIn("Unexpected error", ctx.exception.message)


if __name__ == "__main__":
    unittest.main()
