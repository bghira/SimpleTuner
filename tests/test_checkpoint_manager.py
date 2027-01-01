import tempfile
import unittest
from pathlib import Path

from simpletuner.helpers.utils.checkpoint_manager import CheckpointManager


class CheckpointDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.manager = CheckpointManager(str(self.output))

    def test_latest_ignores_unrelated_entries_and_temporary_saves(self):
        for name in ("checkpoint-9", "checkpoint-100-rolling", "checkpoint-200-tmp", "checkpoint-notes", "checkpoints"):
            (self.output / name).mkdir()
        self.manager.write_guard(str(self.output / "checkpoint-9"))
        (self.output / "checkpoint-300").touch()
        (self.output / "checkpoint-400").symlink_to(self.output / "checkpoint-9", target_is_directory=True)

        self.assertEqual(self.manager.get_latest_checkpoint(), "checkpoint-100-rolling")
        self.assertEqual(self.manager.get_latest_checkpoint(require_guard=True), "checkpoint-9")
        listed = self.manager.list_checkpoints(include_metadata=False, require_directory=True)
        self.assertEqual([entry["name"] for entry in listed], ["checkpoint-100-rolling", "checkpoint-9"])

    def test_rotation_only_counts_checkpoint_directories(self):
        for suffix in ("", "-rolling"):
            with self.subTest(suffix=suffix):
                for step in ("9", "100", "notes"):
                    (self.output / f"checkpoint-{step}{suffix}").mkdir()
                (self.output / f"checkpoint-200{suffix}").touch()

                self.manager.cleanup_checkpoints(limit=1, suffix=suffix.lstrip("-") or None)

                self.assertFalse((self.output / f"checkpoint-9{suffix}").exists())
                self.assertTrue((self.output / f"checkpoint-100{suffix}").is_dir())
                self.assertTrue((self.output / f"checkpoint-notes{suffix}").is_dir())
                self.assertTrue((self.output / f"checkpoint-200{suffix}").is_file())

    def test_temporary_cleanup_leaves_unrelated_directories_alone(self):
        for name in ("checkpoint-10-tmp", "checkpoint-20-rolling-tmp", "checkpoint-notes-tmp"):
            (self.output / name).mkdir()

        self.manager.cleanup_temp_checkpoints()

        self.assertEqual([path.name for path in self.output.iterdir()], ["checkpoint-notes-tmp"])
