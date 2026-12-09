import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simpletuner.cli.common import _candidate_config_paths
from simpletuner.cli.examples import copy_example, find_referenced_files
from simpletuner.cli.train import get_examples_dir, list_examples, setup_environment_from_example
from simpletuner.helpers.configuration.examples import discover_examples


class ExampleCatalogTests(unittest.TestCase):
    def test_environment_resolution_keeps_dots_in_nested_recipe_names(self):
        from simpletuner.helpers.configuration.json_file import _candidate_json_paths

        name = "anima/base-v1.0/default/anyflow-stage1.peft-lora"
        expected = get_examples_dir() / name / "config.json"
        self.assertIn(expected, _candidate_config_paths(f"examples/{name}", "json", None))
        with patch.dict("os.environ", {}, clear=True):
            self.assertIn(expected, _candidate_json_paths(f"examples/{name}"))

    def test_discovery_uses_relative_names_and_excludes_shared_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("flux/kontext/24g/peft-lora", "flux/kontext/24g/lycoris-lokr", "_shared/ignored", ".local/ignored"):
                bundle = root / name
                bundle.mkdir(parents=True)
                (bundle / "config.json").write_text("{}")
            (root / "flux/kontext/24g/peft-lora/config.env").write_text("")
            (root / "prompts.json").write_text("{}")
            (root / "empty-family").mkdir()
            with patch("simpletuner.cli.train.get_examples_dir", return_value=root):
                self.assertEqual(list_examples(), ["flux/kontext/24g/lycoris-lokr", "flux/kontext/24g/peft-lora"])
                env = setup_environment_from_example("flux/kontext/24g/peft-lora")
            self.assertEqual(env["CONFIG_BACKEND"], "json")
            self.assertEqual(env["ENV"], "examples/flux/kontext/24g/peft-lora")
            self.assertEqual(env["CONFIG_PATH"], str(root / "flux/kontext/24g/peft-lora/config"))

    def test_bundled_catalog_layout_and_shared_assets(self):
        root = get_examples_dir()
        catalog = discover_examples(root)
        self.assertGreater(len(catalog), 100)
        for name, path in catalog.items():
            with self.subTest(example=name):
                family, flavour, vram, recipe = name.split("/")
                config = json.loads(path.read_text())
                self.assertEqual(config.get("model_family", config.get("--model_family")), family)
                self.assertEqual(config.get("model_flavour", config.get("--model_flavour")) or "default", flavour)
                self.assertRegex(vram, r"^(default|(?:\d+x)?\d+g)$")
                for reference in find_referenced_files(path):
                    if reference.startswith("_shared/"):
                        self.assertTrue((root / reference).is_file(), reference)

    def test_ideogram_46_examples_use_native_weights_and_separate_caches(self):
        root = get_examples_dir()
        catalog = {name: path for name, path in discover_examples(root).items() if name.startswith("ideogram/")}
        default_name = "ideogram/4.6/default/peft-lora"
        self.assertEqual(
            set(catalog),
            {
                default_name,
                "ideogram/4.6/48g/image.peft-lora",
                "ideogram/4.6/80g/image.peft-lora",
                "ideogram/4.6-fp8/24g/image.peft-lora",
                "ideogram/4.6-fp8/32g/image.peft-lora",
            },
        )
        for name, path in catalog.items():
            with self.subTest(example=name):
                config = json.loads(path.read_text())
                self.assertEqual(config["lora_format"], "comfyui")
                self.assertEqual(config["base_model_precision"], "no_change")
                self.assertEqual(config["mixed_precision"], "bf16")
                self.assertTrue(config["ideogram_validation"])
                self.assertNotIn("validation_negative_prompt", config)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(copy_example(default_name, directory))
            bundle = Path(directory) / default_name
            config = json.loads((bundle / "config.json").read_text())
            dataset, text_cache = json.loads((bundle / config["data_backend_config"]).read_text())
            self.assertTrue(dataset["cache_dir_vae"].startswith("cache/vae/ideogram46/"))
            self.assertEqual(text_cache["cache_dir"], "cache/text/ideogram46")

    def test_copy_nested_example_keeps_shared_and_local_assets(self):
        name = "flux3_image/klein/24g/peft-lora"
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(copy_example(name, directory))
            bundle = Path(directory) / name
            config = json.loads((bundle / "config.json").read_text())
            self.assertEqual(config["data_backend_config"], "dataloader.json")
            self.assertEqual(config["user_prompt_library"], "flux3_image-prompts.json")
            self.assertTrue((bundle / config["data_backend_config"]).is_file())
            self.assertTrue((bundle / config["user_prompt_library"]).is_file())
            self.assertFalse(copy_example(name, directory))

    def test_copy_rejects_paths_outside_the_catalog(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(copy_example("../configuration", directory))
            with self.assertRaises(ValueError):
                setup_environment_from_example("../configuration")
