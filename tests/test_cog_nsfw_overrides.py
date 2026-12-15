import importlib
import json
import os
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def build_cog_dependency_stubs():
    loader_module = types.ModuleType("simpletuner.helpers.configuration.loader")
    loader_module.load_config = lambda *_, **__: {}

    trainer_module = types.ModuleType("simpletuner.helpers.training.trainer")
    trainer_module.run_trainer_job = lambda config: dict(config)

    return {
        "simpletuner.helpers.configuration.loader": loader_module,
        "simpletuner.helpers.training.trainer": trainer_module,
    }


class TestCogNsfwOverrides(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env_patcher = patch.dict(os.environ, {"SIMPLETUNER_SKIP_TORCH": "1"})
        module_patcher = patch.dict(sys.modules, build_cog_dependency_stubs())
        env_patcher.start()
        cls.addClassCleanup(env_patcher.stop)
        module_patcher.start()
        cls.addClassCleanup(module_patcher.stop)

        sys.modules.pop("simpletuner.cog", None)
        cls.cog = importlib.import_module("simpletuner.cog")

    def test_force_nsfw_check_replaces_user_values(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            runner = self.cog.SimpleTunerCogRunner(
                dataset_root=root / "datasets",
                output_root=root / "output",
                config_root=root / "config",
            )
            config = {
                "enable_nsfw_check": False,
                "--nsfw_check_models": "example/bypass",
                "nsfw_check_min_votes": 1,
                "--nsfw_check_backend_types": "aws",
                "nsfw_check_sample_types": "video",
            }

            runner._force_nsfw_check(config)

        self.assertNotIn("enable_nsfw_check", config)
        self.assertNotIn("nsfw_check_min_votes", config)
        self.assertEqual(config["--enable_nsfw_check"], True)
        self.assertEqual(config["--nsfw_check_min_votes"], 2)
        self.assertEqual(config["--nsfw_check_backend_types"], "all")
        self.assertEqual(config["--nsfw_check_sample_types"], "image,conditioning")
        self.assertIn("Falconsai/nsfw_image_detection:threshold=0.5", config["--nsfw_check_models"])
        self.assertIn("AdamCodd/vit-base-nsfw-detector:threshold=0.5", config["--nsfw_check_models"])
        self.assertIn("hoangtrung1801/nsfw-vit-model:threshold=0.5", config["--nsfw_check_models"])
        self.assertNotIn("Marqo/", config["--nsfw_check_models"])

    def test_model_specs_prefer_baked_classifier_dirs(self):
        with TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "hf_falconsai"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "model.safetensors").write_text("", encoding="utf-8")

            with patch.dict("os.environ", {"NSFW_CLASSIFIER_MODEL_DIR": temp_dir}):
                specs = self.cog.build_cog_nsfw_model_specs_csv()

        self.assertIn(f"{model_dir}:threshold=0.5", specs)
        self.assertIn("AdamCodd/vit-base-nsfw-detector:threshold=0.5", specs)
        self.assertIn("hoangtrung1801/nsfw-vit-model:threshold=0.5", specs)

    def test_training_drops_orchestrator_agent_settings_from_json_and_overrides(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            runner = self.cog.SimpleTunerCogRunner(
                dataset_root=root / "datasets", output_root=root / "output", config_root=root
            )
            base = {"agent_config": {"enabled": True}, "--model_type": "lora"}
            path = root / "input.json"
            path.write_text(json.dumps(base), encoding="utf-8")
            for source in ({"base_config_path": path}, {"base_config_dict": base}):
                with self.subTest(source=next(iter(source))):
                    result = runner.run(
                        **source,
                        dataloader_config_dict=[],
                        config_overrides={"--agent_config": {"enabled": True}},
                    )
                    training = result["training_result"]
                    self.assertNotIn("agent_config", training)
                    self.assertNotIn("--agent_config", training)
                    self.assertEqual(training["--model_type"], "lora")

    def test_hub_login_is_restored_between_predictions_even_on_failure(self):
        keys = ("HUGGINGFACEHUB_API_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_TOKEN", "HF_API_TOKEN")
        with TemporaryDirectory() as temp_dir, patch.dict(os.environ):
            for key in keys:
                os.environ.pop(key, None)
            os.environ["HF_TOKEN"] = "original"
            runner = self.cog.SimpleTunerCogRunner(dataset_root=temp_dir, output_root=temp_dir, config_root=temp_dir)
            args = {"base_config_dict": {"--model_type": "lora"}, "dataloader_config_dict": []}

            def load_model(config):
                self.assertNotIn("fixture-download", repr(config))
                self.assertEqual({os.getenv(key) for key in keys}, {"fixture-download"})
                raise OSError("model load failed")

            with patch.object(self.cog, "run_trainer_job", load_model), self.assertRaisesRegex(OSError, "model load failed"):
                runner.run(**args, hf_token="fixture-download")
            with patch.object(self.cog, "run_trainer_job", lambda config: [os.getenv(key) for key in keys]):
                self.assertEqual(runner.run(**args)["training_result"], [None, None, "original", None])

    def test_run_applies_nsfw_overrides_after_user_config(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            runner = self.cog.SimpleTunerCogRunner(
                dataset_root=root / "datasets",
                output_root=root / "output",
                config_root=root / "config",
            )

            result = runner.run(
                base_config_dict={"--model_type": "lora", "--enable_nsfw_check": False},
                dataloader_config_dict=[
                    {
                        "id": "remote",
                        "type": "aws",
                        "dataset_type": "image",
                        "aws_data_prefix": "s3://bucket/images",
                    }
                ],
                config_overrides={"--nsfw_check_min_votes": 1},
                job_id="test-job",
            )

        training_config = result["training_result"]
        self.assertEqual(training_config["--enable_nsfw_check"], True)
        self.assertEqual(training_config["--nsfw_check_min_votes"], 2)
        self.assertEqual(training_config["--nsfw_check_backend_types"], "all")
        self.assertEqual(training_config["--nsfw_check_sample_types"], "image,conditioning")


if __name__ == "__main__":
    unittest.main()
