import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simpletuner.helpers.training.runtime_config import RuntimeConfigController
from simpletuner.helpers.training.runtime_config.registry import Interval


def trainer():
    config = SimpleNamespace(model_family="sdxl", checkpoint_step_interval=100, validation_steps=50)
    validation = SimpleNamespace(config=config, validation_prompt_metadata={"validation_prompts": ["blue"]})
    return SimpleNamespace(config=config, validation=validation)


def request(**changes):
    return dict(request_id="sample", expected_revision=0, changes=changes)


class RuntimeImportTests(unittest.TestCase):
    def test_worker_relay_does_not_load_torch(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import simpletuner.helpers.training.runtime_config.relay; assert 'torch' not in sys.modules",
            ],
            env=dict(os.environ, SIMPLETUNER_SKIP_TORCH="1"),
            check=True,
        )


class RuntimeConfigTests(unittest.TestCase):
    def setUp(self):
        self.trainer = trainer()
        self.controller = RuntimeConfigController(self.trainer)

    def test_interval_metadata_matches_startup_fields(self):
        from simpletuner.simpletuner_sdk.server.services.field_registry import ValidationRuleType, field_registry

        settings = self.controller.snapshot()["settings"]
        self.assertEqual(
            set(settings),
            {
                "checkpoint_step_interval",
                "checkpoint_epoch_interval",
                "validation_step_interval",
                "validation_epoch_interval",
            },
        )
        for key, description in settings.items():
            field = field_registry.get_field(key)
            self.assertEqual(description["type"], field.parser_type.value)
            minimum = next(rule.value for rule in field.validation_rules if rule.rule_type == ValidationRuleType.MIN)
            self.assertEqual(description["constraint"], f">= {minimum}")
            aliases = [f"--{description['alias']}"] if description["alias"] else []
            self.assertEqual(aliases, field.aliases or [])
            for value in (minimum - 1, float(minimum), True):
                self.assertEqual(self.controller.execute(request(**{key: value}), 1)["status"], "rejected")
            self.assertEqual(
                self.controller.execute(dict(request(**{key: minimum}), dry_run=True), 1)["status"], "validated"
            )

    def test_aliases_and_readback_at_step_boundary(self):
        channel = self.controller.channel = Mock()
        channel.receive.return_value = request(
            checkpointing_steps=3, validation_step_interval=5, checkpoint_epoch_interval=2
        )
        self.controller.apply_pending(11)
        result, snapshot = channel.complete.call_args.args
        self.assertEqual((result["status"], result["global_step"], snapshot["revision"]), ("applied", 11, 1))
        self.assertEqual(self.trainer.validation.config.validation_steps, 5)
        self.assertEqual(self.trainer.config.checkpoint_step_interval, 3)
        self.assertEqual(snapshot["settings"]["checkpoint_epoch_interval"]["value"], 2)
        self.assertEqual(self.controller.execute(channel.receive.return_value, 12)["status"], "rejected")

    def test_reject_without_partial_writes(self):
        for changes in (
            {"model_type": "full"},
            {"validation_steps": True},
            {"validation_steps": -1},
            {"validation_steps": 1.2},
            {"validation_steps": 0},
            {"checkpointing_steps": 3},
        ):
            with self.subTest(changes=changes):
                result = self.controller.execute(request(checkpoint_step_interval=2, **changes), 1)
                self.assertEqual(result["status"], "rejected")
                self.assertEqual(self.trainer.config.checkpoint_step_interval, 100)
                self.assertEqual(self.controller.revision, 0)

    def test_dry_run_and_disabled_validation(self):
        change = request(validation_epoch_interval=3)
        self.assertEqual(self.controller.execute(dict(change, dry_run=True), 4)["status"], "validated")
        self.assertEqual(self.controller.revision, 0)
        self.assertFalse(hasattr(self.trainer.config, "validation_epoch_interval"))
        self.trainer.validation = None
        self.assertNotIn("validation_epoch_interval", self.controller.snapshot()["settings"])
        self.assertEqual(self.controller.execute(change, 5)["status"], "rejected")

    def test_apply_failure_rolls_back_including_failing_handler(self):
        original = Interval.apply
        before = vars(self.trainer.config).copy()

        def failing(handler, target, change):
            original(handler, target, change)
            if change.name == "validation_step_interval":
                raise RuntimeError("failure after write")

        with (
            patch.object(Interval, "apply", failing),
            self.assertLogs("simpletuner.helpers.training.runtime_config.controller", level="ERROR"),
        ):
            result = self.controller.execute(request(checkpoint_step_interval=2, validation_steps=4), 10)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(vars(self.trainer.config), before)
        self.assertEqual(self.controller.revision, 0)

    def test_resume_and_legacy_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            self.controller.restore(directory)
            self.controller.execute(request(checkpoint_step_interval=3, validation_steps=4), 5)
            self.controller.save(directory)
            restored = RuntimeConfigController(trainer())
            restored.restore(directory)
            self.assertEqual(restored.snapshot(), self.controller.snapshot())
            path = Path(directory) / "runtime_config.json"
            self.assertEqual(
                json.loads(path.read_text())["overrides"], {"checkpoint_step_interval": 3, "validation_step_interval": 4}
            )
            path.write_text('{"schema_version": 2}')
            with self.assertRaises(ValueError):
                restored.restore(directory)
