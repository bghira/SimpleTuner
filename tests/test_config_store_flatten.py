import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simpletuner.simpletuner_sdk.server.services.config_store import ConfigStore, config_revision
from simpletuner.simpletuner_sdk.server.services.configs_service import ConfigServiceError, ConfigsService


class ConfigStoreSaveBehaviourTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.config_root = Path(self._tmpdir.name)

    def _read_json(self, path: Path):
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def test_environment_file_checks_use_saved_references_not_similar_filenames(self):
        store = ConfigStore(config_dir=self.config_root)
        directory = self.config_root / "demo"
        directory.mkdir()
        plan = directory / "multidatabackend.json"
        plan.with_suffix(".json.bak").write_text("[]")
        (directory / "config.json").write_text(
            json.dumps(
                {
                    "--data_backend_config": "config/demo/multidatabackend.json",
                    "--lora_type": "lycoris",
                    "--lycoris_config": "demo/adapter.json",
                }
            )
        )
        (directory / "adapter.json").write_text("{}")
        store._metadata_file_path(directory / "config.json").write_text(json.dumps({"lora_type": "standard"}))

        def listing(**kwargs):
            return next(row for row in store.list_configs(**kwargs) if row["name"] == "demo")

        self.assertNotIn("file_checks", listing())
        checks = listing(include_file_status=True)["file_checks"]
        self.assertEqual(checks["dataloader"]["state"], "missing")
        self.assertEqual(checks["lycoris"]["state"], "linked")
        plan.write_text("[]")
        checks = listing(include_file_status=True)["file_checks"]
        self.assertEqual(checks["dataloader"]["file"], str(plan))

    def test_environment_listing_uses_the_same_folder_as_loading(self):
        store = ConfigStore(config_dir=self.config_root)
        folder = self.config_root / "default"
        folder.mkdir()
        saved = {"data_backend_config": "default/plan.json"}
        (folder / "config.json").write_text(json.dumps(saved))
        (self.config_root / "default.json").write_text("{}")
        listing = [item for item in store.list_configs(include_file_status=True) if item["name"] == "default"]
        self.assertEqual(len(listing), 1)
        self.assertEqual(listing[0]["data_backend_config"], store.load_config("default")[0]["data_backend_config"])

    def test_environment_file_checks_distinguish_unset_and_external_references(self):
        store = ConfigStore(config_dir=self.config_root)
        for path, state in (("", "unlinked"), ("https://example.org/plan.json", "unchecked"), ("../plan.json", "unchecked")):
            with self.subTest(path=path):
                (self.config_root / "flat.json").write_text(
                    json.dumps(
                        {
                            "config": {"dataloader_config": path, "lycoris_config": "unused.json"},
                            "_metadata": {"name": "flat"},
                        }
                    )
                )
                listing = store.list_configs(include_file_status=True)
                checks = next(item for item in listing if item["name"] == "flat")["file_checks"]
                self.assertEqual(checks["dataloader"]["state"], state)
                self.assertNotIn("lycoris", checks)

    def test_save_config_strips_metadata_wrapper(self) -> None:
        store = ConfigStore(config_dir=self.config_root)

        payload = {
            "_metadata": {"name": "example", "description": "Example config"},
            "config": {
                "--model_family": "flux",
                "--model_type": "lora",
                "--output_dir": "output/example",
            },
        }

        store.save_config("example-env", payload, overwrite=False)

        config_path = store._get_config_path("example-env")
        self.assertTrue(config_path.exists())

        saved = self._read_json(config_path)
        self.assertIsInstance(saved, dict)
        self.assertNotIn("_metadata", saved)
        self.assertNotIn("config", saved)
        self.assertEqual(saved["--model_family"], "flux")
        self.assertEqual(saved["--model_type"], "lora")
        self.assertEqual(saved["--output_dir"], "output/example")

    def test_z_image_config_and_metadata_agree(self):
        store = ConfigStore(config_dir=self.config_root)
        for name, key, family in (("flat", "--model_family", "z-image"), ("folder", "model_family", "z_image")):
            with self.subTest(name=name):
                if name == "folder":
                    (self.config_root / name).mkdir()
                path = store._get_config_path(name)
                saved = {key: family, "model_flavour": "turbo-ostris-v2"}
                path.write_text(json.dumps(saved))
                sidecar = {
                    "name": name,
                    "created_at": "",
                    "modified_at": "",
                    "model_family": "z-image",
                    "model_flavour": None,
                }
                store._metadata_file_path(path).write_text(json.dumps(sidecar))

                config, metadata = store.load_config(name)
                self.assertEqual(store.validate_config(saved).warnings, [])
                self.assertEqual(config[key], "z_image")
                self.assertEqual(config_revision(config), config_revision(saved))
                listed = next(row for row in store.list_configs() if row["name"] == name)
                for row in (listed, metadata.model_dump()):
                    self.assertEqual(row["model_family"], "z_image")
                    self.assertEqual(row["model_flavour"], "turbo-ostris-v2")
                self.assertEqual(self._read_json(path), saved)
                self.assertEqual(self._read_json(store._metadata_file_path(path)), sidecar)

                store.save_config(name, {**saved, key: "z-image"}, metadata, overwrite=True)
                self.assertEqual(self._read_json(path)[key], "z_image")
                self.assertEqual(self._read_json(store._metadata_file_path(path))["model_family"], "z_image")

    def test_worker_defaults_follow_local_environments_and_stay_out_of_exports(self):
        store = ConfigStore(config_dir=self.config_root)
        for name in ("default", "flat", "folder"):
            with self.subTest(name=name):
                if name == "folder":
                    (self.config_root / name).mkdir()
                store.save_trainer_config(name, {"--model_family": "flux"}, overwrite=True)
                self.assertFalse(store.load_config(name)[1].allow_mixed_gpu_models)
                store.save_worker_defaults(name, ["b", "a"], allow_mixed_gpu_models=True)
                store.save_trainer_config(name, {"--model_family": "flux"}, overwrite=True)
                config, metadata = store.load_config(name)
                self.assertNotIn("default_worker_ids", config)
                self.assertEqual(metadata.default_worker_ids, ["b", "a"])
                self.assertTrue(metadata.allow_mixed_gpu_models)
                self.assertNotIn("allow_mixed_gpu_models", config)
                self.assertEqual(store.copy_config(name, name + "-copy").default_worker_ids, ["b", "a"])
                self.assertEqual(store.rename_config(name + "-copy", name + "-new").default_worker_ids, ["b", "a"])
                self.assertEqual(store.load_config(name + "-new")[1].default_worker_ids, ["b", "a"])
                self.assertNotIn("default_worker_ids", store.export_config(name)["_metadata"])
                self.assertNotIn("allow_mixed_gpu_models", store.export_config(name)["_metadata"])
                self.assertTrue(store.load_config(name + "-new")[1].allow_mixed_gpu_models)
                store.save_worker_defaults(name, [])
                self.assertEqual(store.load_config(name)[1].default_worker_ids, [])

    def test_worker_dataset_copy_preserves_flat_environment_until_enabled(self):
        service = ConfigsService()
        store = ConfigStore(config_dir=self.config_root)
        original = {"data_backend_config": "old-datasets.json"}
        datasets = [{"id": "worker-images", "type": "local", "dataset_type": "image"}]
        store.save_config("flat", original)
        with patch.object(ConfigsService, "_get_store", return_value=store):
            previous = service.get_config("flat")["config"]
            pulled = service.save_worker_dataloader_copy("flat", datasets)
            self.assertFalse(pulled["enabled"])
            self.assertEqual(service.get_config("flat")["config"], previous)
            with self.assertRaises(ConfigServiceError) as existing:
                service.save_worker_dataloader_copy("flat", [])
            self.assertEqual(existing.exception.status_code, 409)
            self.assertEqual(json.loads((self.config_root / pulled["path"]).read_text()), datasets)
            enabled = service.save_worker_dataloader_copy("flat")
            self.assertTrue(enabled["enabled"])
            result = service.get_config("flat")
            self.assertEqual(result["metadata"]["worker_dataloader_copy"], enabled)
            self.assertEqual(result["config"]["data_backend_config"], pulled["path"])
        self.assertTrue((self.config_root / "flat.json").is_file())

    def test_dataloader_save_preserves_list_payload(self) -> None:
        store = ConfigStore(config_dir=self.config_root / "dataloaders", config_type="dataloader")

        datasets = [{"id": "primary", "type": "local", "dataset_type": "image", "instance_data_dir": "data"}]

        store.save_config("example-env", datasets, overwrite=False)

        config_path = store._get_config_path("example-env")
        self.assertTrue(config_path.exists())

        saved = self._read_json(config_path)
        self.assertIsInstance(saved, list)
        self.assertEqual(saved, datasets)


if __name__ == "__main__":
    unittest.main()
