import unittest

from simpletuner.helpers.data_backend.config import ImageBackendConfig
from simpletuner.simpletuner_sdk.server.data.dataset_blueprints import find_blueprint, get_blueprint_lookup


class TestMemoryDatasetBlueprints(unittest.TestCase):
    def test_memory_blueprints_only_cover_cache_dataset_types(self):
        lookup = get_blueprint_lookup()

        memory_types = {dataset_type for backend_type, dataset_type in lookup if backend_type == "memory"}
        self.assertEqual(memory_types, {"text_embeds", "image_embeds"})

    def test_memory_blueprint_exposes_tmpfs_settings(self):
        for dataset_type in ("text_embeds", "image_embeds"):
            blueprint = find_blueprint("memory", dataset_type)

            self.assertIsNotNone(blueprint)
            self.assertEqual(blueprint.defaults["type"], "memory")
            fields = {field.id: field for field in blueprint.fields}
            self.assertIn("cache_dir", fields)
            self.assertIn("memory_filesystem_path", fields)
            self.assertIn("memory_filesystem_size", fields)
            self.assertIn("memory_filesystem_sudo", fields)
            self.assertFalse(fields["memory_filesystem_sudo"].defaultValue)


class TestTrainBatchSizeBlueprints(unittest.TestCase):
    def test_train_batch_size_only_applies_to_independently_sampled_datasets(self):
        lookup = get_blueprint_lookup()
        supported_types = {"image", "video", "audio", "caption"}

        for (_backend_type, dataset_type), blueprint in lookup.items():
            fields = {field.id for field in blueprint.fields}
            self.assertEqual(
                "train_batch_size" in fields,
                dataset_type in supported_types,
                f"Unexpected train_batch_size eligibility for {blueprint.backendType}/{dataset_type}",
            )

    def test_local_caption_blueprint_exposes_train_batch_size(self):
        blueprint = find_blueprint("local", "caption")

        self.assertIsNotNone(blueprint)
        self.assertIn("train_batch_size", {field.id for field in blueprint.fields})


class TestRemoteCacheBlueprints(unittest.TestCase):
    def test_dataset_cache_field_reaches_the_backend_that_reads_it(self):
        args = {"resolution": 1.0, "resolution_type": "area", "caption_strategy": "filename", "model_family": "flux"}
        for backend_type, attribute in (("huggingface", "huggingface_cache_dir"), ("webshart", "webshart_cache_dir")):
            with self.subTest(backend=backend_type):
                blueprint = find_blueprint(backend_type, "image")
                (field,) = [field for field in blueprint.fields if field.label == "dataset cache"]
                backend = {"id": "remote", "type": backend_type, "dataset_type": "image"}
                *parents, key = field.id.split(".")
                target = backend
                for parent in parents:
                    target = target.setdefault(parent, {})
                target[key] = "cache/remote"

                config = ImageBackendConfig.from_dict(backend, args)

                self.assertEqual(getattr(config, attribute), "cache/remote")


class TestAudioDatasetBlueprints(unittest.TestCase):
    def test_local_audio_blueprint_exposes_data_transforms(self):
        blueprint = find_blueprint("local", "audio")

        self.assertIsNotNone(blueprint)
        fields = {field.id: field for field in blueprint.fields}
        self.assertIn("data_transforms", fields)
        self.assertEqual(fields["data_transforms"].type, "textarea")
        self.assertIn("identity_transfer", fields["data_transforms"].placeholder)


class TestMediaDatasetBlueprints(unittest.TestCase):
    def test_media_fields_match_runtime_settings(self):
        args = {
            "resolution": 1.0,
            "resolution_type": "area",
            "caption_strategy": "filename",
            "model_family": "flux",
            "compress_disk_cache": True,
        }
        for backend, media, column in (
            ("local", "image", None),
            ("csv", "video", None),
            ("aws", "image", None),
            ("webshart", "image", None),
            ("huggingface", "audio", "audio_column"),
            ("huggingface", "video", "video_column"),
        ):
            with self.subTest(backend=backend, media=media):
                blueprint = find_blueprint(backend, media)
                fields = {
                    field.id: field for field in blueprint.fields if not field.datasetTypes or media in field.datasetTypes
                }
                self.assertIn("disable_validation", fields)
                self.assertIn("compress_cache", fields)
                self.assertIsNone(fields["compress_cache"].defaultValue)
                dataset = {"id": "media", "type": backend, "dataset_type": media, "disable_validation": True}
                if column:
                    self.assertIn(column, fields)
                    dataset[column] = "custom_column"
                inherited = ImageBackendConfig.from_dict(dataset, args)
                explicit = ImageBackendConfig.from_dict({**dataset, "compress_cache": False}, args)
                self.assertTrue(inherited.compress_cache)
                self.assertFalse(explicit.compress_cache)
                self.assertTrue(explicit.disable_validation)
                if column:
                    self.assertEqual(getattr(explicit, column), "custom_column")


if __name__ == "__main__":
    unittest.main()
