import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from simpletuner.cli import create_parser
from simpletuner.configure import MenuNavigator, SimpleTunerNCurses
from simpletuner.simpletuner_sdk.server.services.dataset_plan import DatasetPlanStore


class ConfigureDatasetPlanTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        cwd = Path.cwd()
        os.chdir(temp.name)
        self.addCleanup(os.chdir, cwd)
        self.screen = Mock()
        self.screen.getmaxyx.return_value = (24, 80)

    def test_config_alias_creates_explicit_destination_with_dataset_reference(self):
        Path("config").mkdir()
        Path("config/config.json").write_text('{"unrelated_default_file": true}')
        parsed = create_parser().parse_args(["config", "experiment/model.json"])

        def run(wizard):
            with (
                patch.object(MenuNavigator, "show_menu", side_effect=[0, 0, 2, 3, -2, 2]),
                patch.object(wizard, "show_options", return_value=0),
                patch.object(
                    wizard,
                    "get_input",
                    side_effect=["experiment/plan.json", "images", "./training/images"],
                ),
                patch.object(wizard, "show_message"),
            ):
                wizard.edit_dataset_plan(self.screen)
            self.assertEqual(wizard.state.get_value("data_backend_config"), "experiment/plan.json")
            with (
                patch.object(wizard, "get_input", side_effect=lambda _s, _p, default: default),
                patch.object(wizard, "show_message"),
            ):
                wizard._save_config(None, wizard.state.to_serializable())

        with patch.object(SimpleTunerNCurses, "run", autospec=True, side_effect=run):
            self.assertEqual(parsed.func(parsed), 0)

        output = json.loads(Path("experiment/model.json").read_text())
        self.assertNotIn("unrelated_default_file", output)
        self.assertEqual(output["data_backend_config"], "experiment/plan.json")
        (dataset,) = json.loads(Path(output["data_backend_config"]).read_text())
        self.assertEqual(dataset["id"], "images")
        self.assertEqual(dataset["instance_data_dir"], "./training/images")

    def test_standalone_entry_point_honors_explicit_destination(self):
        from simpletuner.configure import main

        with (
            patch("sys.argv", ["simpletuner-configure", "new/model.json"]),
            patch("simpletuner.configure.run_configurator", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)
        run.assert_called_once_with("new/model.json")

    def test_existing_plan_edit_preserves_unknown_values_and_relative_references(self):
        Path("run").mkdir()
        model_path = Path("run/model.json")
        model_path.write_text(json.dumps({"--data_backend_config": "plans/media.json", "custom_option": {"name": "x"}}))
        store = DatasetPlanStore("plans/media.json")
        store.save(
            [
                {
                    "id": "web",
                    "type": "webshart",
                    "dataset_type": "image",
                    "webshart": {"source": "hub://owner/data", "columns": {"width": "w", "private_option": [1, 2]}},
                    "custom_backend_option": {"enabled": True},
                },
                {"id": "removed", "type": "local", "dataset_type": "image", "instance_data_dir": "./old"},
            ]
        )
        wizard = SimpleTunerNCurses(str(model_path))

        def choose(_self, title, items, *_args, **_kwargs):
            key = next(choices)
            return next(idx for idx, (label, _) in enumerate(items) if label.startswith(key))

        choices = iter(["web (", "image column", "Back", "removed (", "Remove dataset", "Save dataset plan"])
        with (
            patch.object(MenuNavigator, "show_menu", autospec=True, side_effect=choose),
            patch.object(wizard, "show_options", side_effect=[0, 1]),
            patch.object(wizard, "get_input", return_value="frames"),
            patch.object(wizard, "show_message"),
        ):
            wizard.edit_dataset_plan(self.screen)

        self.assertEqual(wizard.state.get_value("data_backend_config"), "plans/media.json")
        self.assertEqual(wizard.state.to_serializable()["custom_option"], {"name": "x"})
        (dataset,), _, _ = store.load()
        self.assertEqual(dataset["webshart"]["columns"], {"image": "frames", "width": "w", "private_option": [1, 2]})
        self.assertEqual(dataset["custom_backend_option"], {"enabled": True})
        self.assertFalse(Path("run/plans/media.json").exists())

    def test_resolution_and_batch_size_lists_are_edited_and_saved_together(self):
        from simpletuner.simpletuner_sdk.server.data.dataset_blueprints import find_blueprint

        wizard = SimpleTunerNCurses("run/model.json")
        store = DatasetPlanStore("plans/media.json")
        dataset = {"id": "images", "type": "webshart", "dataset_type": "image", "source": "owner/data"}
        fields = {field.id: field for field in find_blueprint("webshart", "image").fields}
        with (
            patch.object(wizard, "show_options", return_value=0),
            patch.object(wizard, "get_input", side_effect=["512, 1024", "[8, 2]", "[8]", "4"]),
        ):
            wizard._edit_dataset_field(self.screen, dataset, fields["resolution"])
            wizard._edit_dataset_field(self.screen, dataset, fields["train_batch_size"])
            wizard._save_dataset_plan(store, [dataset])
            wizard._edit_dataset_field(self.screen, dataset, fields["train_batch_size"])
            with self.assertRaisesRegex(ValueError, "same length"):
                wizard._save_dataset_plan(store, [dataset])
            (saved,), _, _ = store.load()
            self.assertEqual(saved["resolution"], [512, 1024])
            self.assertEqual(saved["train_batch_size"], [8, 2])
            wizard._edit_dataset_field(self.screen, dataset, fields["train_batch_size"])
            self.assertEqual(dataset["train_batch_size"], 4)

    def test_failed_validation_preserves_saved_plan(self):
        store = DatasetPlanStore("plans/media.json")
        saved = [{"id": "images", "type": "local", "dataset_type": "image", "instance_data_dir": "./images"}]
        store.save(saved)
        wizard = SimpleTunerNCurses("run/model.json")
        with self.assertRaisesRegex(ValueError, "ids must be unique"):
            wizard._save_dataset_plan(store, saved * 2)
        self.assertEqual(store.load()[0], saved)
        self.assertIsNone(wizard.state.get_value("data_backend_config"))
