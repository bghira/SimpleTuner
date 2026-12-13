import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simpletuner.cli.examples import copy_example, find_referenced_files

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "simpletuner" / "examples"


class BooguImageExampleTests(unittest.TestCase):
    def _load_example(self, name: str) -> dict:
        with (EXAMPLES_DIR / name / "config.json").open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def test_peft_lora_example_uses_boogu_base(self):
        config = self._load_example("boogu_image/v0.1-base/default/peft-lora")

        self.assertEqual(config["model_family"], "boogu_image")
        self.assertEqual(config["model_flavour"], "v0.1-base")
        self.assertEqual(config["model_type"], "lora")
        self.assertEqual(config["lora_type"], "standard")
        self.assertEqual(config["base_model_precision"], "no_change")

    def test_lycoris_lokr_example_uses_boogu_base(self):
        config = self._load_example("boogu_image/v0.1-base/default/lycoris-lokr")
        with (EXAMPLES_DIR / "boogu_image/v0.1-base/default/lycoris-lokr" / "lycoris_config.json").open(
            "r",
            encoding="utf-8",
        ) as handle:
            lycoris_config = json.load(handle)

        self.assertEqual(config["model_family"], "boogu_image")
        self.assertEqual(config["model_flavour"], "v0.1-base")
        self.assertEqual(config["model_type"], "lora")
        self.assertEqual(config["lora_type"], "lycoris")
        self.assertEqual(config["base_model_precision"], "no_change")
        self.assertEqual(
            config["lycoris_config"], "config/examples/boogu_image/v0.1-base/default/lycoris-lokr/lycoris_config.json"
        )
        self.assertEqual(lycoris_config["algo"], "lokr")
        self.assertEqual(lycoris_config["apply_preset"]["target_module"], ["Attention"])
        self.assertEqual(lycoris_config["apply_preset"]["exclude_name"], ["ref_image_*"])

    def test_copy_example_preserves_boogu_lycoris_config(self):
        config_path = EXAMPLES_DIR / "boogu_image/v0.1-base/default/lycoris-lokr" / "config.json"
        self.assertIn(
            "boogu_image/v0.1-base/default/lycoris-lokr/lycoris_config.json",
            find_referenced_files(config_path),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("simpletuner.cli.examples.get_examples_dir", return_value=EXAMPLES_DIR):
                self.assertTrue(copy_example("boogu_image/v0.1-base/default/lycoris-lokr", tmpdir))

            copied_dir = Path(tmpdir) / "boogu_image/v0.1-base/default/lycoris-lokr"
            with (copied_dir / "config.json").open("r", encoding="utf-8") as handle:
                copied_config = json.load(handle)
            with (copied_dir / "lycoris_config.json").open("r", encoding="utf-8") as handle:
                copied_lycoris = json.load(handle)

            self.assertEqual(copied_config["lycoris_config"], "lycoris_config.json")
            self.assertEqual(copied_lycoris["apply_preset"]["target_module"], ["Attention"])
            self.assertEqual(copied_lycoris["apply_preset"]["exclude_name"], ["ref_image_*"])


class ExampleCopyTests(unittest.TestCase):
    def test_copy_example_preserves_flux3_image_prompt_library(self):
        config_path = EXAMPLES_DIR / "flux3_image/klein-base/default/peft-lora" / "config.json"
        self.assertIn("_shared/flux3_image-prompts.json", find_referenced_files(config_path))

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("simpletuner.cli.examples.get_examples_dir", return_value=EXAMPLES_DIR):
                self.assertTrue(copy_example("flux3_image/klein-base/default/peft-lora", tmpdir))

            copied_dir = Path(tmpdir) / "flux3_image/klein-base/default/peft-lora"
            with (copied_dir / "config.json").open("r", encoding="utf-8") as handle:
                copied_config = json.load(handle)
            with (copied_dir / "flux3_image-prompts.json").open("r", encoding="utf-8") as handle:
                copied_prompts = json.load(handle)

            self.assertEqual(copied_config["user_prompt_library"], "flux3_image-prompts.json")
            self.assertEqual(copied_prompts, json.loads((EXAMPLES_DIR / "_shared/flux3_image-prompts.json").read_text()))


if __name__ == "__main__":
    unittest.main()
