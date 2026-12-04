import curses
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from simpletuner.configure import SimpleTunerNCurses
from simpletuner.simpletuner_sdk.server.services.field_service import FieldService
from simpletuner.worker_agent import WorkerAgent


class FieldServiceResumeCheckpointTests(unittest.TestCase):

    def test_resume_from_checkpoint_preserves_configured_value_before_loading_choices(self):
        service = FieldService()
        fields, _sections = service.build_template_tab(
            "basic", {"resume_from_checkpoint": "checkpoint-200"}, raw_config={"resume_from_checkpoint": "checkpoint-200"}
        )

        resume = next(field for field in fields if field["name"] == "resume_from_checkpoint")
        choices = {option["value"]: option["label"] for option in resume["options"]}

        self.assertEqual(set(choices), {"", "latest", "checkpoint-200"})
        self.assertEqual(choices["checkpoint-200"], "Current: checkpoint-200")

    def test_ncurses_config_discovers_checkpoints_in_current_output_directory(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        prior_output = directory / "prior-output"
        (prior_output / "checkpoint-1").mkdir(parents=True)
        config = directory / "config.json"
        config.write_text(json.dumps({"--output_dir": str(prior_output), "resume_from_checkpoint": "checkpoint-10"}))
        wizard = SimpleTunerNCurses(config_path=str(config))
        self.assertTrue(wizard.state.load_from_file(config))

        current_output = directory / "new-output"
        (current_output / "checkpoint-10").mkdir(parents=True)
        (current_output / "checkpoint-200").mkdir()
        (current_output / "checkpoint-20-tmp").mkdir()
        wizard.state.set_value("output_dir", str(current_output))

        def choose_checkpoint(_screen, _prompt, labels, selected):
            checkpoint_labels = [label for label in labels if label.startswith("checkpoint-")]
            self.assertEqual(checkpoint_labels, ["checkpoint-200 (step 200)", "checkpoint-10 (step 10)"])
            self.assertEqual(labels[selected], "checkpoint-10 (step 10)")
            return labels.index("checkpoint-200 (step 200)")

        with patch.object(wizard, "show_options", side_effect=choose_checkpoint), patch.object(wizard, "show_message"):
            wizard.edit_field(Mock(), "basic", "resume_from_checkpoint")
        self.assertEqual(wizard.state.get_value("resume_from_checkpoint"), "checkpoint-200")

    def test_long_checkpoint_menu_follows_selected_option(self):
        screen = Mock()
        screen.getmaxyx.return_value = (24, 80)
        screen.getch.side_effect = [curses.KEY_DOWN, ord("\n")]
        options = [f"checkpoint-{step}" for step in range(50, 0, -1)]
        selected = SimpleTunerNCurses().show_options(screen, "Resume from checkpoint", options, default=48)

        self.assertEqual(selected, 49)
        highlighted = [args[2] for args, _ in screen.addstr.call_args_list if len(args) == 4 and args[3] == curses.A_REVERSE]
        self.assertEqual(highlighted, ["49. checkpoint-2", "50. checkpoint-1"])

    def test_worker_reads_names_without_walking_checkpoint_contents(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        output_dir = directory / "training"
        checkpoint = output_dir / "checkpoint-3"
        checkpoint.mkdir(parents=True)
        (checkpoint / "adapter.safetensors").touch()
        config = directory / "config.json"
        config.write_text(json.dumps({"--output_dir": str(output_dir)}))

        with (
            patch("os.walk", side_effect=AssertionError("Checkpoint scan")),
            patch.object(Path, "stat", side_effect=AssertionError("Checkpoint metadata")),
            patch(
                "simpletuner.simpletuner_sdk.server.services.checkpoints_service.CheckpointsService.build_checkpoint_preview",
                side_effect=AssertionError("Checkpoint preview"),
            ),
        ):
            self.assertEqual(
                WorkerAgent._read_job_checkpoints(config, names_only=True),
                [{"name": "checkpoint-3", "step": 3}],
            )


if __name__ == "__main__":
    unittest.main()
