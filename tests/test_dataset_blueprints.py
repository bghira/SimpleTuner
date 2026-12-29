import unittest
from dataclasses import fields

from simpletuner.helpers.data_backend.config import ImageBackendConfig
from simpletuner.simpletuner_sdk.server.data.dataset_blueprints import find_blueprint, get_blueprint_lookup


class TestWebshartEditor(unittest.TestCase):
    def test_all_webshart_fields_have_a_renderer(self):
        # Identity, connection tests, lists and media overrides have specialised controls.
        custom = {
            "id",
            "type",
            "dataset_type",
            "source",
            "metadata",
            "filter_func.max_white_fraction",
            "filter_func.max_black_fraction",
            "resolution",
            "resolution_type",
            "pixel_size",
            "train_batch_size",
            "disable_validation",
            "compress_cache",
        }
        blueprint = find_blueprint("webshart", "image")
        self.assertEqual({field.id for field in blueprint.fields if not field.editorGroup}, custom)
        groups = {field.id: field for field in blueprint.fields}
        for key in ("webshart.buffer_size", "webshart.max_file_size", "webshart_optimize_captions"):
            self.assertEqual(groups[key].shardFormat, "tar")
        self.assertEqual(groups["webshart.parallel_downloads"].defaultValue, 4)

    def test_webshart_runtime_coverage(self):
        blueprint = find_blueprint("webshart", "image")
        rendered = {field.id.removeprefix("webshart.") for field in blueprint.fields if field.editorGroup}
        runtime = {
            field.name.removeprefix("webshart_")
            for field in fields(ImageBackendConfig)
            if field.name.startswith("webshart_")
        }
        # Source and metadata have connection controls, caption keys accept a list.
        # Hub credentials are managed separately and should not appear as ordinary text fields.
        specialised = {"source", "metadata", "caption_key", "hf_token", "optimize_captions"}
        self.assertFalse(runtime - rendered - specialised)

    def test_editor_keys_reach_the_runtime(self):
        settings = dict(
            subfolder="train",
            buffer_size=112,
            max_file_size=98765,
            parallel_downloads=7,
            shard_cache_gb=0,
            optimize_captions=False,
        )
        row = dict(id="photos", type="webshart", dataset_type="image", source="org/photos", webshart=settings)
        config = ImageBackendConfig.from_dict(row, {})
        for name, expected in settings.items():
            self.assertEqual(getattr(config, "webshart_" + name), expected)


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
        supported_types = {"image", "video", "audio", "caption", "text", "decision"}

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
    def test_image_pixel_size_is_shared_across_image_backends(self):
        for (backend, kind), blueprint in get_blueprint_lookup().items():
            if kind != "image":
                continue
            with self.subTest(backend=backend):
                size = next(field for field in blueprint.fields if field.id == "pixel_size")
                self.assertEqual(size.datasetTypes, ["image"])
                self.assertEqual((size.min, size.step, size.defaultValue), (1, 1, None))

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
