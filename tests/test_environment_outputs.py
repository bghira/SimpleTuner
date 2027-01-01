import errno
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from simpletuner.helpers.training.local_metrics import MANIFEST_FILENAME, METRICS_FILENAME
from simpletuner.helpers.utils.checkpoint_manager import CheckpointManager
from simpletuner.simpletuner_sdk.server.services.environment_outputs import (
    WebUIStateStore,
    move_environment_outputs,
    validate_output_dir,
)


class EnvironmentOutputsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "output"
        self.source = self.root / "source"
        self.source.mkdir(parents=True)
        self.target = self.root / "new" / "destination"
        self.outputs = {"source": str(self.source), "target": str(self.target)}
        self.enterContext(
            patch.object(WebUIStateStore, "get_defaults_bundle", return_value={"resolved": {"output_dir": str(self.root)}})
        )

    def test_duplicate_paths_are_moved_once_and_checkpoint_collisions_remain_discoverable(self):
        self.outputs.update({"shared": str(self.source), "missing": str(self.root / "missing"), "unset": None})
        for path, label in [(self.source, "old"), (self.target, "new")]:
            (path / "checkpoint-100").mkdir(parents=True)
            (path / "checkpoint-100" / "weights").write_text(label)
            (path / "model.safetensors").write_text(label)
        (self.target / "model-merged-2.safetensors").write_text("earlier")
        with move_environment_outputs(self.outputs, str(self.target), other_outputs=[str(self.root)]) as moved:
            self.assertEqual(len(moved), 2)
        self.assertEqual(list(self.source.iterdir()), [])
        self.assertEqual((self.target / "checkpoint-100" / "weights").read_text(), "new")
        self.assertEqual((self.target / "checkpoint-100-merged-2" / "weights").read_text(), "old")
        self.assertEqual((self.target / "model.safetensors").read_text(), "new")
        self.assertEqual((self.target / "model-merged-2.safetensors").read_text(), "earlier")
        self.assertEqual((self.target / "model-merged-3.safetensors").read_text(), "old")
        self.assertEqual([c["step"] for c in CheckpointManager(str(self.target)).list_checkpoints()], [100, 100])

    def test_metrics_files_and_indexed_media_are_reserved_for_the_metrics_merge(self):
        (self.source / MANIFEST_FILENAME).write_text('{"record_count": 1}')
        (self.source / METRICS_FILENAME).write_text('{"step": 1}\n')
        (self.source / "validation_images").mkdir()
        (self.source / "checkpoint-1").mkdir()
        with move_environment_outputs(self.outputs, str(self.target)) as moved:
            self.assertEqual(len(moved), 1)
        self.assertEqual(list(self.target.iterdir()), [self.target / "checkpoint-1"])
        self.assertEqual({p.name for p in self.source.iterdir()}, {MANIFEST_FILENAME, METRICS_FILENAME, "validation_images"})

    def test_failure_after_moves_restores_outputs_and_removes_created_directories(self):
        (self.source / "checkpoint-1").mkdir()
        (self.source / "model.safetensors").write_text("old")
        with self.assertRaisesRegex(RuntimeError, "save failed"):
            with move_environment_outputs(self.outputs, str(self.target)) as moved:
                self.assertEqual(len(moved), 2)
                raise RuntimeError("save failed")
        self.assertFalse(self.target.parent.exists())
        self.assertTrue((self.source / "checkpoint-1").exists())
        self.assertEqual((self.source / "model.safetensors").read_text(), "old")

    def test_incomplete_checkpoint_or_link_rolls_back_preceding_moves(self):
        (self.source / "checkpoint-1").mkdir()
        (self.source / "checkpoint-2-tmp").mkdir()
        with self.assertRaisesRegex(ValueError, "incomplete checkpoint"):
            with move_environment_outputs(self.outputs, str(self.target)):
                self.fail("Should reject incomplete checkpoint")
        self.assertTrue((self.source / "checkpoint-1").is_dir())
        self.assertFalse(self.target.parent.exists())
        (self.source / "a-link").symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            with move_environment_outputs(self.outputs, str(self.target)):
                self.fail("Should reject symbolic links")

    def test_checkpoint_with_nested_symbolic_link_cannot_be_relocated(self):
        checkpoint = self.source / "checkpoint-2"
        checkpoint.mkdir()
        (checkpoint / "weights").symlink_to("../weights")
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            with move_environment_outputs(self.outputs, str(self.target)):
                self.fail("Should reject nested symbolic links")
        self.assertTrue((checkpoint / "weights").is_symlink())

    def test_cross_device_move_leaves_source_intact(self):
        (self.source / "checkpoint-1").mkdir()
        with patch.object(Path, "rename", side_effect=OSError(errno.EXDEV, "cross-device link")):
            with self.assertRaisesRegex(ValueError, "across filesystems"):
                with move_environment_outputs(self.outputs, str(self.target)):
                    self.fail("Should reject a cross-device move")
        self.assertTrue((self.source / "checkpoint-1").is_dir())
        self.assertFalse(self.target.parent.exists())

    def test_only_selected_distinct_non_shared_directories_can_be_consolidated(self):
        for other in (self.source, self.target, self.source / "child"):
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "unselected"):
                with move_environment_outputs(self.outputs, str(self.target), other_outputs=[str(other)]):
                    self.fail("Should reject shared directories")
        with self.assertRaisesRegex(ValueError, "selected environments"):
            with move_environment_outputs(self.outputs, str(self.root / "random")):
                self.fail("Should reject an arbitrary destination")
        self.outputs["nested"] = str(self.source / "child")
        with self.assertRaisesRegex(ValueError, "Nested"):
            with move_environment_outputs(self.outputs, str(self.target)):
                self.fail("Should reject nested directories")

    def test_new_environment_relative_output_is_scoped_to_the_project_output_directory(self):
        with chdir(self.root.parent):
            self.assertEqual(validate_output_dir("./output/source"), self.source)
            with self.assertRaises(ValueError):
                validate_output_dir("./output/../other")

    def test_output_root_escape_and_aliases_are_rejected(self):
        (self.root / "alias").symlink_to(self.source)
        (self.root / "escape").symlink_to(self.root.parent)
        for invalid in (
            "",
            "s3://bucket/name",
            str(self.root),
            str(self.root.parent),
            str(self.root / "alias" / "child"),
            str(self.root / "escape" / "outside"),
            str(self.source / ".." / "other"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_output_dir(invalid)
