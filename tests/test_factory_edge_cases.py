#!/usr/bin/env python
"""
Edge cases and error condition tests for factory.py.

This test suite covers:
1. Edge cases and boundary conditions
2. Error handling scenarios
3. Configuration validation
4. DeepFloyd model special cases
5. Memory and performance edge cases
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simpletuner.helpers.data_backend.dataset_types import DatasetType


class TestFactoryEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions for factory.py."""

    def test_relationships_validate_enabled_targets_without_opening_datasets(self):
        from simpletuner.helpers.data_backend.config.relationships import resolve_dataset_relationships

        video = {"id": "video", "dataset_type": "video", "conditioning_data": "reference", "s2v_datasets": ["audio"]}
        reference = {"id": "reference", "dataset_type": "conditioning"}
        audio = {"id": "audio", "dataset_type": "audio"}
        resolve = resolve_dataset_relationships
        self.assertEqual(resolve([video, reference, audio]), ({"video": ["reference"]}, {"video": ["audio"]}))
        for target in (reference, audio):
            with self.subTest(dataset=target["id"]), patch.dict(target, disabled=True):
                with self.assertRaisesRegex(ValueError, f"{target['id']}.*enabled"):
                    resolve([video, reference, audio])
        for field in ("source_dataset_id", "metadata_clone_source_id"):
            with self.subTest(field=field), patch.dict(reference, {field: "missing"}):
                with self.assertRaisesRegex(ValueError, f"{field}.*missing"):
                    resolve([video, reference, audio])

    def test_embedded_audio_discovery_keeps_the_video_source_connection_settings(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        factory = FactoryRegistry.__new__(FactoryRegistry)
        factory.args = SimpleNamespace(output_dir="output", model_family="wan_s2v")
        factory.model = self.model
        factory._requires_s2v_datasets = lambda: True
        for type_, options in (
            ("aws", {"aws_session_token": "temporary-session", "aws_data_prefix": ["a/", "b/"]}),
            ("huggingface", {"split": "validation", "data_files": ["part.parquet"], "huggingface": {"revision": "main"}}),
        ):
            with self.subTest(backend=type_):
                video = {"id": "video", "type": type_, "dataset_type": "video", **options}
                _, audio = factory._inject_s2v_audio_configs([video])
                self.assertEqual({key: audio[key] for key in options}, options)
                self.assertEqual(audio["source_dataset_id"], video["id"])

    def setUp(self):
        """Set up test fixtures."""
        self.accelerator = MagicMock()
        self.accelerator.is_main_process = True
        self.accelerator.is_local_main_process = True
        self.accelerator.num_processes = 1
        self.accelerator.process_index = 0
        self.accelerator.device = "cuda"
        self.accelerator.main_process_first.return_value.__enter__ = MagicMock()
        self.accelerator.main_process_first.return_value.__exit__ = MagicMock()
        self.accelerator.wait_for_everyone = MagicMock()

        self.model = MagicMock()
        self.model.requires_conditioning_latents.return_value = False
        self.model.requires_conditioning_dataset.return_value = False
        self.model.requires_conditioning_image_embeds.return_value = False
        self.model.get_vae.return_value = MagicMock()
        self.model.get_pipeline.return_value = MagicMock()
        self.model.AUTOENCODER_CLASS = "AutoencoderKL"

        self.text_encoders = [MagicMock(), MagicMock()]
        self.tokenizers = [MagicMock(), MagicMock()]

        self.args = MagicMock()
        self._setup_args()

        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.temp_dir)
        self.args.output_dir = self.temp_dir
        from simpletuner.helpers.training.state_tracker import StateTracker

        self.enterContext(patch.object(StateTracker, "args", self.args))
        self.enterContext(patch.object(StateTracker, "accelerator", self.accelerator))

    def _setup_args(self):
        """Set up args with default values."""
        self.args.model_type = "sdxl"
        self.args.model_family = "sdxl"
        self.args.resolution = 1024
        self.args.resolution_type = "area"
        self.args.minimum_image_size = 0.5
        self.args.maximum_image_size = 2.0
        self.args.target_downsample_size = 1.25
        self.args.caption_dropout_probability = 0.1
        self.args.cache_dir_text = "/tmp/text_cache"
        self.args.cache_dir_vae = "/tmp/vae_cache"
        self.args.cache_dir = "/tmp/cache"
        self.args.compress_disk_cache = True
        self.args.delete_problematic_images = False
        self.args.delete_unwanted_images = False
        self.args.metadata_update_interval = 60
        self.args.train_batch_size = 1
        self.args.aws_max_pool_connections = 128
        self.args.vae_cache_scan_behaviour = "ignore"
        self.args.vae_cache_ondemand = False
        self.args.vae_cache_disable = False
        self.args.skip_file_discovery = ""
        self.args.gradient_accumulation_steps = 1
        self.args.caption_strategy = "filename"
        self.args.prepend_instance_prompt = False
        self.args.instance_prompt = None
        self.args.only_instance_prompt = False
        self.args.debug_aspect_buckets = False
        self.args.vae_batch_size = 4
        self.args.write_batch_size = 64
        self.args.read_batch_size = 64
        self.args.max_workers = 4
        self.args.image_processing_batch_size = 8
        self.args.max_train_steps = 0
        self.args.override_dataset_config = False
        self.args.cache_file_suffix = None
        self.args.eval_dataset_id = None
        self.args.controlnet = False

    def _create_temp_config(self, config_data: List[Dict[str, Any]]) -> str:
        """Create a temporary config file for testing."""
        config_path = os.path.join(self.temp_dir, "test_config.json")
        with open(config_path, "w") as f:
            json.dump(config_data, f, indent=2)
        return config_path

    def test_resolution_list_expands_before_templates_and_pixel_area_conversion(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                "id": "clips",
                "type": "local",
                "dataset_type": "video",
                "instance_data_dir": self.temp_dir,
                "resolution": [768, "512", 768.0, 512],
                "train_batch_size": [2, 4, 2, 4],
                "resolution_type": "pixel_area",
                "cache_dir_vae": "{output_dir}/vae/{id}/r{resolution}",
                "text_embeds": "text",
                "image_embeds": "latents",
                "video": {"num_frames": 17},
            },
            {"id": "text", "dataset_type": "text_embeds", "type": "local", "cache_dir": "text"},
            {"id": "latents", "dataset_type": "image_embeds", "type": "local", "cache_dir": "store"},
        ]
        factory = FactoryRegistry(self.args, self.accelerator, self.text_encoders, self.tokenizers, self.model)
        self.args.data_backend_config = self._create_temp_config(config)
        loaded = factory.load_configuration()
        self.assertEqual([entry["id"] for entry in loaded], ["clips-768", "clips-512", "text", "latents"])
        self.assertEqual(loaded[2:], config[1:])
        self.assertEqual([entry["train_batch_size"] for entry in loaded[:2]], [2, 4])
        self.assertEqual(factory._declared_data_backends, 2)
        for entry, size in zip(loaded, (768, "512")):
            self.assertEqual(entry["resolution"], size)
            self.assertEqual(entry["cache_dir_vae"], f"{self.temp_dir}/vae/clips-{size}/r{size}")
            self.assertEqual((entry["image_embeds"], entry["text_embeds"]), ("latents", "text"))
            factory._handle_resolution_conversion(entry)
            self.assertEqual(entry["resolution"], int(size) ** 2 / 1_000_000)

    def test_in_memory_plan_expands_before_configuring_providers(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        factory = FactoryRegistry(self.args, self.accelerator, self.text_encoders, self.tokenizers, self.model)
        datasets = [{"id": "images", "type": "local", "resolution": [0.5, 1.0], "cache_dir_vae": "vae"}]
        with patch.object(factory, "_inject_i2v_conditioning_configs", side_effect=RuntimeError("stop")) as prepare:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                factory.configure(datasets)
        self.assertEqual([entry["cache_dir_vae"] for entry in prepare.call_args.args[0]], ["vae/0.5", "vae/1.0"])

    def test_duplicate_enabled_ids_rejected_before_opening_artifact_providers(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        for use_file in (True, False):
            with self.subTest(use_file=use_file):
                config = [
                    {"id": "shared", "type": "local", "dataset_type": "image", "conditioning_data": "ref"},
                    {"id": "ref", "type": "local", "dataset_type": "conditioning"},
                    {"id": "shared", "type": "aws", "dataset_type": "text_embeds"},
                ]
                self.args.data_backend_config = self._create_temp_config(config)
                factory = FactoryRegistry(
                    args=self.args,
                    accelerator=self.accelerator,
                    text_encoders=self.text_encoders,
                    tokenizers=self.tokenizers,
                    model=self.model,
                )
                with patch.object(factory, "configure_text_embed_backends") as configure_artifacts:
                    with self.assertRaisesRegex(ValueError, "Duplicate id: 'shared'"):
                        factory.configure(None if use_file else config)
                    configure_artifacts.assert_not_called()

    def test_invalid_explicit_dataset_links_fail_before_artifact_open(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        for use_file in (True, False):
            for field, role in (("conditioning_data", "conditioning"), ("s2v_datasets", "audio")):
                for target in (
                    [],
                    [{"id": "target", "dataset_type": role, "type": "local", "disabled": True}],
                    [{"id": "target", "dataset_type": "image", "type": "local"}],
                ):
                    with self.subTest(use_file=use_file, field=field, target=target):
                        config = [
                            {"id": "videos", "dataset_type": "video", "type": "local", field: "target"},
                            *target,
                        ]
                        self.args.data_backend_config = self._create_temp_config(config)
                        factory = FactoryRegistry(
                            self.args, self.accelerator, self.text_encoders, self.tokenizers, self.model
                        )
                        with patch.object(factory, "configure_text_embed_backends") as configure_artifacts:
                            with self.assertRaisesRegex(ValueError, f"{field} references 'target'.*enabled {role}"):
                                factory.configure(None if use_file else config)
                            configure_artifacts.assert_not_called()

    def test_held_out_dataset_receives_its_conditioning_and_audio_bindings(self):
        from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime
        from simpletuner.helpers.data_backend.factory import FactoryRegistry
        from simpletuner.helpers.training.state_tracker import StateTracker

        config = [
            {"id": "training", "dataset_type": "image"},
            {"id": "held-out", "dataset_type": "eval", "conditioning_data": "reference", "s2v_datasets": ["audio"]},
            {"id": "reference", "dataset_type": "conditioning"},
            {"id": "audio", "dataset_type": "audio"},
        ]
        factory = FactoryRegistry(self.args, self.accelerator, self.text_encoders, self.tokenizers, self.model)
        factory.text_embed_backends["text"] = {}
        self.model.requires_s2v_datasets.return_value = False

        def register(backend, *_):
            dataset = DatasetRuntime(backend["id"], None, None, backend)
            StateTracker.register_dataset(dataset)
            factory.datasets[dataset.id] = dataset

        with (
            patch.object(StateTracker, "datasets", {}),
            patch.object(StateTracker, "_pending_dataset_configs", {}),
            patch.object(factory, "_configure_single_data_backend", side_effect=register),
        ):
            factory.configure_data_backends(config)
            held_out = StateTracker.get_dataset("held-out")
            self.assertEqual(held_out.conditioning_datasets, (StateTracker.get_dataset("reference"),))
            self.assertEqual(held_out.audio_datasets, (StateTracker.get_dataset("audio"),))
            self.assertFalse(StateTracker.get_dataset("training").audio_datasets)

    def test_sort_prepares_all_shared_conditioning_sources_before_the_target(self):
        from simpletuner.helpers.data_backend.factory import sort_dataset_configs_by_dependencies

        sources = [
            {"id": "first", "dataset_type": "image", "conditioning_data": "target"},
            {"id": "second", "dataset_type": "image", "conditioning_data": ["target"]},
        ]
        for explicit_source in (None, "first"):
            with self.subTest(explicit_source=explicit_source):
                target = {"id": "target", "dataset_type": "conditioning", "source_dataset_id": explicit_source}
                generated = {"id": "derived", "metadata_clone_source_id": "target"}
                ordered = sort_dataset_configs_by_dependencies([generated, target, *sources])
                self.assertEqual([item["id"] for item in ordered], ["first", "second", "target", "derived"])

    def test_sort_diagnoses_a_cycle_in_a_later_inbound_dependency(self):
        from simpletuner.helpers.data_backend.factory import sort_dataset_configs_by_dependencies

        configs = [
            {"id": "target"},
            {"id": "first", "conditioning_data": "target"},
            {"id": "second", "source_dataset_id": "target", "conditioning_data": "target"},
        ]
        with self.assertRaisesRegex(ValueError, "Circular dependency"):
            sort_dataset_configs_by_dependencies(configs)

    def test_audio_dataset_materializes_audio_only_for_capable_model(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        self.model.supports_audio_only_training.return_value = True
        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        initialized = {
            "dataset_type": "audio",
            "config": {"dataset_type": "audio", "audio": {}},
        }

        enabled = factory._materialize_audio_only_mode({"dataset_type": "audio"}, initialized)

        self.assertTrue(enabled)
        self.assertTrue(initialized["config"]["audio"]["audio_only"])

    def test_audio_dataset_does_not_materialize_audio_only_for_incapable_model(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        self.model.supports_audio_only_training.return_value = False
        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        initialized = {
            "dataset_type": "audio",
            "config": {"dataset_type": "audio", "audio": {}},
        }

        enabled = factory._materialize_audio_only_mode({"dataset_type": "audio"}, initialized)

        self.assertFalse(enabled)
        self.assertNotIn("audio_only", initialized["config"]["audio"])

    def test_config_file_not_found(self):
        """Test behavior when config file doesn't exist."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        self.args.data_backend_config = "/non/existent/file.json"

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        with self.assertRaises(FileNotFoundError):
            factory.load_configuration()

    def test_empty_config_file(self):
        """Test behavior with empty configuration."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = []
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        with self.assertRaises(ValueError) as context:
            factory.load_configuration()

        self.assertIn("at least one data backend", str(context.exception))

    def test_malformed_json_config(self):
        """Test behavior with malformed JSON."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config_path = os.path.join(self.temp_dir, "malformed.json")
        with open(config_path, "w") as f:
            f.write("{ invalid json content")

        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        with self.assertRaises(json.JSONDecodeError):
            factory.load_configuration()

    @patch("simpletuner.helpers.data_backend.factory.FactoryRegistry._validate_dataset_paths")
    def test_missing_required_fields(self, mock_validate_paths):
        """Test behavior when required fields are missing."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                # Missing 'id' field
                "type": "local",
                "instance_data_dir": "/tmp/images",
            }
        ]
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        loaded_config = factory.load_configuration()

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker:
            mock_state_tracker.get_data_backends.return_value = {}
            mock_state_tracker.clear_data_backends.return_value = None

            with self.assertRaises(ValueError) as context:
                factory.configure_data_backends(loaded_config)

            self.assertIn("unique 'id' field", str(context.exception))

    @patch("simpletuner.helpers.data_backend.factory.FactoryRegistry._validate_dataset_paths")
    def test_duplicate_backend_ids(self, mock_validate_paths):
        """Test behavior with duplicate backend IDs."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {"id": "duplicate_id", "type": "local", "instance_data_dir": "/tmp/images1", "cache_dir_vae": "/tmp/vae1"},
            {
                "id": "duplicate_id",  # Same ID
                "type": "local",
                "instance_data_dir": "/tmp/images2",
                "cache_dir_vae": "/tmp/vae2",
            },
            {
                "id": "text_embeds",
                "dataset_type": "text_embeds",
                "type": "local",
                "default": True,
                "cache_dir": "/tmp/text_cache",
            },
        ]
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        with self.assertRaisesRegex(ValueError, "Duplicate id: 'duplicate_id'"):
            factory.load_configuration()
        mock_validate_paths.assert_not_called()

    def test_dataset_vae_cache_modes_use_dataset_ondemand_mode(self):
        from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime
        from simpletuner.helpers.data_backend.factory import FactoryRegistry, init_backend_config

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        modes = [
            ({"vae_cache_ondemand": True}, False, (), False),
            ({"vae_cache_disable": True}, True, (), False),
            ({"vae_cache_ondemand": True}, False, ("vae_cache_disable",), False),
            ({}, False, (), True),
        ]

        for backend_mode, expected_disable, missing_config_keys, lazy_recrop in modes:
            with self.subTest(backend_mode=backend_mode, missing_config_keys=missing_config_keys, lazy_recrop=lazy_recrop):
                backend = {
                    "id": "dataset-ondemand-cache",
                    "type": "local",
                    "dataset_type": "image",
                    "instance_data_dir": self.temp_dir,
                    "cache_dir_vae": os.path.join(self.temp_dir, "vae"),
                    **backend_mode,
                }
                init_backend = init_backend_config(backend, self.args, self.accelerator)
                for key in missing_config_keys:
                    init_backend["config"].pop(key)
                init_backend.update(
                    {
                        "data_backend": MagicMock(id=backend["id"], type="local"),
                        "metadata_backend": MagicMock(recrops_lazily=lazy_recrop),
                        "instance_data_dir": self.temp_dir,
                    }
                )
                init_backend["dataset_runtime"] = DatasetRuntime(
                    backend["id"], init_backend["data_backend"], init_backend["metadata_backend"], init_backend["config"]
                )
                image_embed_backend = {"data_backend": MagicMock(type="local")}

                with (
                    patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker,
                    patch("simpletuner.helpers.data_backend.factory.move_text_encoders"),
                    patch("simpletuner.helpers.data_backend.factory.VAECache", autospec=True) as mock_vae_cache,
                ):
                    mock_state_tracker.get_vae.return_value = MagicMock()
                    mock_state_tracker.get_webhook_handler.return_value = None

                    mock_vae_instance = MagicMock()
                    mock_vae_instance.vae_cache_ondemand = True
                    mock_vae_instance.needs_legacy_cache_inventory.return_value = False
                    mock_vae_instance.set_webhook_handler.return_value = None
                    mock_vae_instance.build_vae_cache_filename_map.return_value = None
                    mock_vae_cache.return_value = mock_vae_instance

                    factory._configure_vae_cache(
                        backend,
                        init_backend,
                        image_embed_backend,
                        vae_cache_dir_paths=[],
                        text_embed_cache_dir_paths=[],
                        conditioning_type=None,
                    )

                kwargs = mock_vae_cache.call_args.kwargs
                self.assertFalse(self.args.vae_cache_ondemand)
                self.assertFalse(self.args.vae_cache_disable)
                self.assertEqual(expected_disable, kwargs["vae_cache_disable"])
                self.assertTrue(kwargs["vae_cache_ondemand"])
                self.assertEqual(expected_disable, init_backend["config"]["vae_cache_disable"])
                self.assertTrue(init_backend["config"]["vae_cache_ondemand"])
                mock_vae_instance.discover_all_files.assert_not_called()
                mock_vae_instance.build_vae_cache_filename_map.assert_not_called()
                init_backend["data_backend"].source_files.read.assert_not_called()

    def test_ondemand_text_embed_backend_skips_dataset_precomputation(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        factory = FactoryRegistry.__new__(FactoryRegistry)
        factory._uses_text_embeddings_cache = lambda: True
        cache = MagicMock(text_cache_ondemand=True)
        init_backend = {
            "id": "image-dataset",
            "config": {},
            "text_embed_cache": cache,
        }

        with patch("simpletuner.helpers.data_backend.factory.StateTracker.set_data_backend_config") as set_config:
            factory._process_text_embeddings({}, init_backend, None)

        cache.compute_embeddings_for_prompts.assert_not_called()
        self.assertTrue(init_backend["config"]["hash_filenames"])
        set_config.assert_called_once_with("image-dataset", init_backend["config"])

    def test_cli_text_preparation_uses_the_published_view_before_or_after_binding_conditioning(self):
        from io import BytesIO

        from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime
        from simpletuner.helpers.data_backend.factory import FactoryRegistry
        from simpletuner.helpers.metadata.backends.base import MetadataBackend
        from simpletuner.helpers.models.common import TextEmbedCacheKey

        class Provider(MetadataBackend):
            pass

        for image_context, random_captions in ((False, False), (True, False), (False, True)):
            with self.subTest(image_context=image_context, random_captions=random_captions):
                deferred = image_context or random_captions
                factory = FactoryRegistry.__new__(FactoryRegistry)
                factory._uses_text_embeddings_cache = lambda: True
                factory.args = SimpleNamespace(
                    skip_file_discovery="",
                    conditioning_multidataset_sampling="random" if random_captions else "combined",
                )
                factory.accelerator = SimpleNamespace(device="cpu", num_processes=4)
                factory.model = SimpleNamespace(
                    requires_text_embed_image_context=lambda: image_context,
                    text_embed_cache_key=lambda: (
                        TextEmbedCacheKey.CAPTION if random_captions else TextEmbedCacheKey.DATASET_AND_FILENAME
                    ),
                )
                factory.text_encoders = []
                factory._deferred_text_embed_datasets = []
                refs = [f"{index}.png" for index in range(16)]
                published = json.dumps({"aspect_ratio_bucket_indices": {"square": refs}}).encode()
                metadata = object.__new__(Provider)
                metadata.cache_file = "membership.json"
                metadata.instance_data_dir = None
                metadata.read_only = True
                backend = MagicMock(
                    id="images",
                    read=MagicMock(side_effect=AssertionError("full bucket index read")),
                    open_read_stream=MagicMock(side_effect=lambda _: BytesIO(published)),
                )
                metadata.data_backend = backend
                metadata.get_metadata_by_filepath = MagicMock(return_value={})
                config = {
                    "caption_strategy": "instanceprompt",
                    "instance_prompt": "caption",
                    "conditioning_data": ["input-a", "input-b"] if random_captions else (["reference"] if deferred else []),
                }
                runtime = DatasetRuntime("images", backend, metadata, config)
                if random_captions:
                    runtime.conditioning_datasets = tuple(
                        SimpleNamespace(
                            id=dataset_id,
                            config={"conditioning_type": "reference_strict"},
                            conditioning_ref=lambda path, dataset_id=dataset_id: f"{dataset_id}/{path}",
                            resolve_caption=lambda path: path.split("/", 1)[0],
                        )
                        for dataset_id in config["conditioning_data"]
                    )
                prepared = []
                cache = SimpleNamespace(
                    text_cache_ondemand=False,
                    read_batch_size=2,
                    text_encoder_batch_size=2,
                    precompute_embeddings=lambda records, **kwargs: prepared.extend(records),
                )
                runtime.text_embed_cache = cache
                bundle = {
                    "id": "images",
                    "instance_data_dir": None,
                    "config": dict(config),
                    "dataset_runtime": runtime,
                    "text_embed_cache": cache,
                }
                with (
                    patch("simpletuner.helpers.data_backend.factory.move_text_encoders"),
                    patch("simpletuner.helpers.data_backend.factory.StateTracker.set_data_backend_config"),
                    patch.object(backend.source_files, "read", side_effect=AssertionError("source inventory")),
                ):
                    for rank in range(4):
                        factory.accelerator.process_index = rank
                        metadata.aspect_ratio_bucket_indices = {"square": [refs[0], refs[0]]}
                        factory._process_text_embeddings(config, bundle, None)
                        if deferred:
                            self.assertEqual(factory._deferred_text_embed_datasets, [runtime])
                            factory._process_deferred_text_embeddings()
                if random_captions:
                    self.assertCountEqual(
                        [record["prompt"] for record in prepared],
                        ["input-a"] * len(refs) + ["input-b"] * len(refs),
                    )
                else:
                    self.assertCountEqual([record["key"] for record in prepared], [f"images:{ref}" for ref in refs])

    def test_text_embed_disable_config_implies_ondemand_without_mutating_global_args(self):
        from simpletuner.helpers.data_backend.factory import init_backend_config

        self.args.text_cache_ondemand = False
        self.args.text_cache_disable = False
        backend = {
            "id": "text-disabled-cache",
            "type": "local",
            "dataset_type": "text_embeds",
            "text_cache_disable": True,
        }

        result = init_backend_config(backend, self.args, self.accelerator)

        self.assertTrue(result["config"]["text_cache_disable"])
        self.assertTrue(result["config"]["text_cache_ondemand"])
        self.assertFalse(self.args.text_cache_disable)
        self.assertFalse(self.args.text_cache_ondemand)

    def test_local_root_in_config_matches_the_configured_root(self):
        from simpletuner.helpers.data_backend.config import ImageBackendConfig
        from simpletuner.helpers.data_backend.factory import init_backend_config

        backend = {"id": "edit", "type": "local", "instance_data_dir": " /data/edit/ "}
        self.assertEqual(ImageBackendConfig.from_dict(backend, self.args).instance_data_dir, "/data/edit")
        result = init_backend_config(backend, self.args, self.accelerator)
        self.assertEqual(result["config"]["instance_data_dir"], "/data/edit")

    def test_config_versioning_compares_normalised_vae_cache_settings(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry, init_backend_config
        from simpletuner.helpers.training.state_tracker import StateTracker

        self.enterContext(patch.object(StateTracker, "set_data_backend_config"))
        factory = FactoryRegistry.__new__(FactoryRegistry)
        factory.args = self.args
        self.args.override_dataset_config = False
        user = {"id": "train", "type": "local", "instance_data_dir": "/data", "vae_cache_disable": True}
        saved = init_backend_config(dict(user, vae_cache_ondemand=False), self.args, self.accelerator)["config"]
        self.assertTrue(saved["vae_cache_ondemand"])
        for current, flagged in (
            (dict(user, vae_cache_ondemand=False), False),
            ({**user, "vae_cache_disable": False}, True),
        ):
            with self.subTest(current=current):
                result = init_backend_config(dict(current), self.args, self.accelerator)
                result["metadata_backend"] = MagicMock(config=deepcopy(saved))
                result["metadata_backend"].__len__.return_value = 1
                with patch("simpletuner.helpers.data_backend.factory.logger") as logger:
                    factory._handle_config_versioning(dict(current), result)
                self.assertEqual(logger.error.called, flagged)

        self.args.override_dataset_config = True
        before = init_backend_config({**user, "vae_cache_disable": False}, self.args, self.accelerator)["config"]
        result = init_backend_config(dict(user, vae_cache_ondemand=False), self.args, self.accelerator)
        result["metadata_backend"] = MagicMock(config=deepcopy(before))
        result["metadata_backend"].__len__.return_value = 1
        factory._handle_config_versioning(dict(user, vae_cache_ondemand=False), result)
        self.assertTrue(result["metadata_backend"].config["vae_cache_ondemand"])
        self.args.override_dataset_config = False

    def test_webshart_path_filter_reaches_metadata_config(self):
        from simpletuner.helpers.data_backend.factory import init_backend_config
        from simpletuner.helpers.data_backend.filters import build_dataset_filter

        backend = {
            "id": "paired-edits",
            "type": "webshart",
            "source": "source",
            "caption_strategy": "webshart",
            "filter_func": {"path_include": ["000000000001.jpg"], "path_match": "contains"},
        }
        result = init_backend_config(backend, self.args, self.accelerator)
        dataset_filter = build_dataset_filter(result["config"])
        self.assertIsNotNone(dataset_filter)
        self.assertTrue(dataset_filter.matches_path("part.parquet/000000000001.jpg"))
        self.assertFalse(dataset_filter.matches_path("part.parquet/000000000002.jpg"))
        self.assertIsNot(result["config"]["filter_func"], backend["filter_func"])

    def test_webshart_caption_settings_survive_config_versioning(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry, init_backend_config

        backend = {
            "id": "webshart-long-captions",
            "type": "webshart",
            "source": "source",
            "pixel_size": 1,
            "caption_strategy": "webshart",
            "webshart": {"caption_key": "long_caption", "optimize_captions": False},
        }
        result = init_backend_config(backend, self.args, self.accelerator)
        self.assertEqual(result["config"]["webshart"], backend["webshart"])
        self.assertEqual(result["config"]["pixel_size"], 1)
        result["metadata_backend"] = MagicMock(config=deepcopy(result["config"]))
        result["metadata_backend"].__len__.return_value = 1
        factory = FactoryRegistry.__new__(FactoryRegistry)
        factory.args = self.args
        self.args.override_dataset_config = False
        reloaded = deepcopy(backend)
        factory._handle_config_versioning(reloaded, result)
        self.assertEqual(reloaded["webshart"]["caption_key"], "long_caption")
        self.assertFalse(reloaded["webshart"]["optimize_captions"])

    def test_webshart_cache_tuning_survives_config_versioning_without_override(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry, init_backend_config

        backend = dict(id="photos", type="webshart", source="photos", webshart=dict(cache_dir="new", shard_cache_gb=104))
        result = init_backend_config(backend, self.args, self.accelerator)
        previous = deepcopy(result["config"])
        previous.update(instance_data_dir="old", webshart=dict(cache_dir="old", shard_cache_gb=48, parallel_downloads=2))
        result["metadata_backend"] = MagicMock(config=previous)
        result["metadata_backend"].__len__.return_value = 1
        factory = FactoryRegistry.__new__(FactoryRegistry)
        factory.args = self.args
        self.args.override_dataset_config = False
        factory._handle_config_versioning(backend, result)
        self.assertEqual(backend["webshart"], {"cache_dir": "new", "shard_cache_gb": 104})
        for config in (result["config"], result["metadata_backend"].config):
            self.assertEqual(config["webshart"], backend["webshart"])
            self.assertEqual(config["instance_data_dir"], "new")

    def test_webshart_parquet_settings_survive_config_versioning(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry, init_backend_config

        backend = {
            "id": "webshart-parquet",
            "type": "webshart",
            "source": "source",
            "caption_strategy": "webshart",
            "aws_access_key_id": "example-access",
            "aws_secret_access_key": "example-secret",
            "aws_session_token": "example-session",
            "webshart": {"format": "parquet", "manifest": "combined/dataset.json", "columns": {"captions": "text"}},
        }
        result = init_backend_config(backend, self.args, self.accelerator)
        self.assertEqual(result["config"]["webshart"], backend["webshart"])
        result["metadata_backend"] = MagicMock(config=deepcopy(result["config"]))
        result["metadata_backend"].__len__.return_value = 1
        factory = FactoryRegistry.__new__(FactoryRegistry)
        factory.args = self.args
        self.args.override_dataset_config = False
        reloaded = deepcopy(backend)
        factory._handle_config_versioning(reloaded, result)
        self.assertEqual(reloaded["webshart"], backend["webshart"])
        for key in ("aws_access_key_id", "aws_secret_access_key", "aws_session_token"):
            self.assertNotIn(key, result["config"])
            self.assertEqual(reloaded[key], backend[key])

    def test_init_backend_config_uses_dataset_train_batch_size(self):
        from simpletuner.helpers.data_backend.factory import init_backend_config

        self.args.train_batch_size = 4
        backend = {
            "id": "image-custom-batch",
            "type": "local",
            "dataset_type": "image",
            "train_batch_size": 2,
            "instance_data_dir": self.temp_dir,
        }

        result = init_backend_config(backend, self.args, self.accelerator)

        self.assertEqual(result["config"]["train_batch_size"], 2)
        self.assertEqual(result["bucket_report"].constraints["train_batch_size"], 2)

    def test_init_backend_config_rejects_unsafe_dataset_train_batch_size_on_mps(self):
        from simpletuner.helpers.data_backend.factory import init_backend_config

        self.args.train_batch_size = 1
        training_dataset_types = (
            DatasetType.IMAGE,
            DatasetType.VIDEO,
            DatasetType.AUDIO,
            DatasetType.CONDITIONING,
            DatasetType.CAPTION,
            DatasetType.GROUNDING,
        )

        with patch(
            "simpletuner.helpers.configuration.platform_validation.torch.backends.mps.is_available", return_value=True
        ):
            for dataset_type in training_dataset_types:
                with self.subTest(dataset_type=dataset_type.value):
                    backend = {
                        "id": f"{dataset_type.value}-unsafe-batch",
                        "type": "local",
                        "dataset_type": dataset_type.value,
                        "train_batch_size": 17,
                        "instance_data_dir": self.temp_dir,
                    }

                    with self.assertRaisesRegex(ValueError, "Please reduce the batch size to 12 or lower"):
                        init_backend_config(backend, self.args, self.accelerator)

    def test_init_backend_config_allows_train_batch_size_at_mps_limit(self):
        from simpletuner.helpers.data_backend.factory import init_backend_config

        backend = {
            "id": "image-safe-mps-batch",
            "type": "local",
            "dataset_type": "image",
            "train_batch_size": 16,
            "instance_data_dir": self.temp_dir,
        }

        with patch(
            "simpletuner.helpers.configuration.platform_validation.torch.backends.mps.is_available", return_value=True
        ):
            result = init_backend_config(backend, self.args, self.accelerator)

        self.assertEqual(result["config"]["train_batch_size"], 16)

    def test_init_backend_config_allows_large_train_batch_size_without_mps(self):
        from simpletuner.helpers.data_backend.factory import init_backend_config

        backend = {
            "id": "image-non-mps-batch",
            "type": "local",
            "dataset_type": "image",
            "train_batch_size": 17,
            "instance_data_dir": self.temp_dir,
        }

        with patch(
            "simpletuner.helpers.configuration.platform_validation.torch.backends.mps.is_available", return_value=False
        ):
            result = init_backend_config(backend, self.args, self.accelerator)

        self.assertEqual(result["config"]["train_batch_size"], 17)

    def test_eval_backend_config_forces_train_batch_size_one(self):
        from simpletuner.helpers.data_backend.factory import init_backend_config

        self.args.train_batch_size = 4
        backend = {
            "id": "eval-custom-batch",
            "type": "local",
            "dataset_type": "eval",
            "train_batch_size": 17,
            "instance_data_dir": self.temp_dir,
        }

        with patch(
            "simpletuner.helpers.configuration.platform_validation.torch.backends.mps.is_available", return_value=True
        ):
            result = init_backend_config(backend, self.args, self.accelerator)

        self.assertEqual(result["config"]["train_batch_size"], 1)

    def _apply_cached_train_batch_size(self, backend, cached_train_batch_size):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry, init_backend_config

        init_backend = init_backend_config(backend, self.args, self.accelerator)
        effective_train_batch_size = init_backend["config"]["train_batch_size"]
        metadata_backend = MagicMock()
        metadata_backend.config = {"train_batch_size": cached_train_batch_size}
        metadata_backend.batch_size = effective_train_batch_size
        metadata_backend.__len__.return_value = 1
        init_backend["metadata_backend"] = metadata_backend
        init_backend["data_backend"] = MagicMock()

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        sampler = MagicMock(caption_strategy="filename")
        with (
            patch("simpletuner.helpers.data_backend.factory.StateTracker.set_data_backend_config") as set_config,
            patch("simpletuner.helpers.data_backend.factory.print_bucket_info"),
            patch("simpletuner.helpers.data_backend.factory.MultiAspectDataset"),
            patch("simpletuner.helpers.data_backend.factory.MultiAspectSampler", return_value=sampler) as sampler_cls,
            patch("simpletuner.helpers.data_backend.factory.torch.utils.data.DataLoader"),
        ):
            factory._handle_config_versioning(backend, init_backend)
            factory._bind_dataset_runtime(init_backend, None)
            factory._create_dataset_and_sampler(backend, init_backend, conditioning_type=None)

        set_config.assert_called_once()
        registered_id, setup_config = set_config.call_args.args
        self.assertEqual(registered_id, init_backend["id"])
        self.assertEqual(setup_config["train_batch_size"], effective_train_batch_size)
        self.assertIs(init_backend["config"], init_backend["dataset_runtime"].config)
        self.assertEqual(init_backend["config"]["train_batch_size"], effective_train_batch_size)
        self.assertEqual(metadata_backend.batch_size, effective_train_batch_size)
        self.assertEqual(metadata_backend.config["train_batch_size"], effective_train_batch_size)
        self.assertEqual(sampler_cls.call_args.kwargs["batch_size"], effective_train_batch_size)
        self.assertIs(init_backend["dataset_runtime"], sampler_cls.call_args.kwargs["dataset_runtime"])
        self.assertEqual(init_backend["dataset_runtime"].config["caption_strategy"], self.args.caption_strategy)
        return init_backend

    def test_registered_webshart_cache_reload_preserves_sampler_batch_size(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry, init_backend_config
        from simpletuner.helpers.metadata.backends.webshart import WebshartMetadataBackend
        from simpletuner.helpers.training.state_tracker import StateTracker

        self.args.train_batch_size = 8
        for dataset_batch_size in (None, 4):
            with self.subTest(dataset_batch_size=dataset_batch_size):
                backend = {
                    "id": "registered-webshart",
                    "type": "local",
                    "dataset_type": "image",
                    "instance_data_dir": self.temp_dir,
                }
                if dataset_batch_size is not None:
                    backend["train_batch_size"] = dataset_batch_size
                init_backend = init_backend_config(backend, self.args, self.accelerator)
                live_config = init_backend["config"]
                metadata = WebshartMetadataBackend.__new__(WebshartMetadataBackend)
                metadata.id = backend["id"]
                metadata.cache_file = "buckets.json"
                metadata.batch_size = live_config["train_batch_size"]
                metadata.data_backend = MagicMock()
                metadata.data_backend.read.return_value = json.dumps(
                    {"config": {"train_batch_size": 2}, "aspect_ratio_bucket_indices": {"1.0": ["sample.jpg"]}}
                )
                metadata.load_image_metadata = MagicMock()
                metadata._load_caption_cache = MagicMock()
                metadata._sync_image_files_with_buckets = MagicMock()
                init_backend["metadata_backend"] = metadata
                init_backend["data_backend"] = metadata.data_backend
                factory = FactoryRegistry(
                    args=self.args,
                    accelerator=self.accelerator,
                    text_encoders=self.text_encoders,
                    tokenizers=self.tokenizers,
                    model=self.model,
                )
                with (
                    patch.dict(StateTracker._pending_dataset_configs, {backend["id"]: live_config}, clear=True),
                    patch.object(StateTracker, "own_dataset_resource"),
                    patch.object(StateTracker, "register_dataset"),
                    patch("simpletuner.helpers.data_backend.factory.MultiAspectDataset"),
                    patch("simpletuner.helpers.data_backend.factory.MultiAspectSampler") as sampler,
                    patch("simpletuner.helpers.data_backend.factory.torch.utils.data.DataLoader"),
                ):
                    metadata.reload_cache()
                    self.assertIs(init_backend["config"], live_config)
                    factory._bind_dataset_runtime(init_backend, None)
                    factory._create_dataset_and_sampler(backend, init_backend, conditioning_type=None)
                self.assertIs(init_backend["config"], init_backend["dataset_runtime"].config)
                self.assertEqual(sampler.call_args.kwargs["batch_size"], dataset_batch_size or 8)

    def test_cached_batch_size_does_not_override_changed_global_default(self):
        self.args.train_batch_size = 4
        backend = {
            "id": "image-global-batch",
            "type": "local",
            "dataset_type": "image",
            "instance_data_dir": self.temp_dir,
        }

        result = self._apply_cached_train_batch_size(backend, cached_train_batch_size=2)

        self.assertNotIn("train_batch_size", backend)
        self.assertEqual(result["config"]["train_batch_size"], 4)

    def test_cached_batch_size_does_not_override_changed_dataset_value(self):
        self.args.train_batch_size = 8
        backend = {
            "id": "image-dataset-batch",
            "type": "local",
            "dataset_type": "image",
            "train_batch_size": 4,
            "instance_data_dir": self.temp_dir,
        }

        result = self._apply_cached_train_batch_size(backend, cached_train_batch_size=2)

        self.assertEqual(backend["train_batch_size"], 4)
        self.assertEqual(result["config"]["train_batch_size"], 4)

    def test_cached_runtime_config_does_not_override_live_values(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry, init_backend_config

        self.args.train_batch_size = 8
        backend = {
            "id": "image-runtime-config",
            "type": "local",
            "dataset_type": "image",
            "instance_data_dir": self.temp_dir,
            "train_batch_size": 4,
            "repeats": 2,
            "start_epoch": 3,
            "start_step": 12000,
            "end_epoch": 6,
            "end_step": 24000,
        }
        init_backend = init_backend_config(backend, self.args, self.accelerator)
        expected_runtime_config = {
            key: init_backend["config"][key]
            for key in ("train_batch_size", "repeats", "start_epoch", "start_step", "end_epoch", "end_step")
        }
        metadata_backend = MagicMock()
        metadata_backend.config = {
            "train_batch_size": 1,
            "repeats": 0,
            "start_epoch": 1,
            "start_step": 0,
            "end_epoch": None,
            "end_step": None,
        }
        metadata_backend.__len__.return_value = 1
        init_backend["metadata_backend"] = metadata_backend

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        with patch("simpletuner.helpers.data_backend.factory.StateTracker.set_data_backend_config"):
            factory._handle_config_versioning(backend, init_backend)

        self.assertEqual(
            {key: init_backend["config"][key] for key in expected_runtime_config},
            expected_runtime_config,
        )
        self.assertEqual(
            {key: metadata_backend.config[key] for key in expected_runtime_config},
            expected_runtime_config,
        )
        self.assertEqual(
            {key: backend[key] for key in expected_runtime_config},
            expected_runtime_config,
        )

    def test_cached_runtime_defaults_are_removed_when_absent_from_live_config(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry, init_backend_config

        backend = {
            "id": "image-runtime-defaults",
            "type": "local",
            "dataset_type": "image",
            "instance_data_dir": self.temp_dir,
        }
        init_backend = init_backend_config(backend, self.args, self.accelerator)
        metadata_backend = MagicMock()
        metadata_backend.config = {
            "repeats": 4,
            "end_epoch": 8,
            "end_step": 16000,
        }
        metadata_backend.__len__.return_value = 1
        init_backend["metadata_backend"] = metadata_backend

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        with patch("simpletuner.helpers.data_backend.factory.StateTracker.set_data_backend_config"):
            factory._handle_config_versioning(backend, init_backend)

        self.assertNotIn("repeats", init_backend["config"])
        self.assertIsNone(init_backend["config"]["end_epoch"])
        self.assertIsNone(init_backend["config"]["end_step"])
        self.assertNotIn("repeats", metadata_backend.config)
        self.assertIsNone(metadata_backend.config["end_epoch"])
        self.assertIsNone(metadata_backend.config["end_step"])

    def test_metadata_cache_reload_does_not_leave_stale_runtime_config_active(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry, init_backend_config

        backend = {
            "id": "image-runtime-reload",
            "type": "local",
            "dataset_type": "image",
            "instance_data_dir": self.temp_dir,
            "repeats": 3,
            "start_step": 12000,
        }
        init_backend = init_backend_config(backend, self.args, self.accelerator)
        init_backend["data_backend"] = MagicMock(id=backend["id"])
        init_backend["instance_data_dir"] = backend["instance_data_dir"]
        live_config = init_backend["config"].copy()
        observed_configs = []

        def set_config(data_backend_id, config):
            self.assertEqual(data_backend_id, backend["id"])
            observed_configs.append(config.copy())

        def create_metadata_backend(**kwargs):
            set_config(backend["id"], {**live_config, "repeats": 0, "start_step": 0})
            metadata_backend = MagicMock()
            metadata_backend.aspect_ratio_bucket_indices = {}
            return metadata_backend

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        with (
            patch(
                "simpletuner.helpers.data_backend.builders.base.JsonMetadataBackend",
                side_effect=create_metadata_backend,
            ),
            patch(
                "simpletuner.helpers.data_backend.factory.StateTracker.set_data_backend_config",
                side_effect=set_config,
            ),
        ):
            factory._configure_metadata_backend(backend, init_backend)

        self.assertEqual(observed_configs[-1], live_config)

    def test_inline_conditioning_auto_generation_for_image_dataset(self):
        """Inline conditioning blocks on image datasets should spawn auto-generated conditioning datasets."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                "id": "primary",
                "type": "huggingface",
                "dataset_type": "image",
                "cache_dir_vae": "/tmp/vae/primary",
                "conditioning": [
                    {
                        "type": "canny",
                        "conditioning_type": "controlnet",
                        "params": {},
                    }
                ],
            }
        ]

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        processed = factory.process_conditioning_datasets(deepcopy(config))

        self.assertEqual(len(processed), 2)
        primary = processed[0]
        self.assertNotIn("conditioning", primary)
        self.assertEqual(primary.get("conditioning_data"), ["primary_conditioning_canny"])

        generated = next(entry for entry in processed if entry["id"] == "primary_conditioning_canny")
        self.assertEqual(generated.get("dataset_type"), "conditioning")
        self.assertTrue(generated.get("auto_generated"))
        self.assertEqual(generated.get("source_dataset_id"), "primary")
        self.assertEqual(generated.get("metadata_clone_source_id"), "primary")
        conditioning_cfg = generated.get("conditioning_config") or {}
        self.assertEqual(conditioning_cfg.get("type"), "canny")
        self.assertEqual(conditioning_cfg.get("conditioning_type"), "controlnet")

    def test_i2v_video_without_conditioning_uses_first_frame_generator(self):
        """I2V video datasets should generate local first-frame conditioning when no conditioning is provided."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                "id": "h3_video",
                "type": "huggingface",
                "dataset_type": "video",
                "cache_dir_vae": "/tmp/vae/h3_video",
                "video": {
                    "is_i2v": True,
                    "num_frames": 39,
                },
            }
        ]

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        processed = factory.process_conditioning_datasets(deepcopy(config))

        self.assertEqual(len(processed), 2)
        primary = next(entry for entry in processed if entry["id"] == "h3_video")
        generated = next(entry for entry in processed if entry["id"] == "h3_video_conditioning_i2v_first_frame")
        self.assertNotIn("conditioning", primary)
        self.assertEqual(primary.get("conditioning_data"), ["h3_video_conditioning_i2v_first_frame"])
        self.assertEqual(generated.get("dataset_type"), "conditioning")
        self.assertTrue(generated.get("auto_generated"))
        self.assertEqual(generated.get("type"), "local")
        self.assertEqual(generated.get("metadata_backend"), "discovery")
        self.assertEqual(generated.get("source_dataset_id"), "h3_video")
        self.assertEqual(generated.get("metadata_clone_source_id"), "h3_video")
        self.assertNotIn("video", generated)
        conditioning_cfg = generated.get("conditioning_config") or {}
        self.assertEqual(conditioning_cfg.get("type"), "i2v_first_frame")
        self.assertEqual(conditioning_cfg.get("conditioning_type"), "reference_strict")

    def test_huggingface_metadata_paths_without_instance_data_dir(self):
        """Huggingface metadata backend should allow missing instance_data_dir."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        backend = {
            "id": "hf_video",
            "type": "huggingface",
            "dataset_type": "video",
            "metadata_backend": "huggingface",
            "huggingface": {},
        }
        init_backend = {
            "id": backend["id"],
            "config": backend.copy(),
            "instance_data_dir": "",
            "data_backend": MagicMock(),
            "bucket_report": MagicMock(),
        }

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        with patch("simpletuner.helpers.data_backend.builders.base.HuggingfaceMetadataBackend") as mock_backend:
            mock_backend_instance = MagicMock()
            mock_backend.return_value = mock_backend_instance

            factory._configure_metadata_backend(backend, init_backend)

        self.assertIs(init_backend["metadata_backend"], mock_backend_instance)
        metadata_file = mock_backend.call_args.kwargs.get("metadata_file")
        cache_file = mock_backend.call_args.kwargs.get("cache_file")
        self.assertIsInstance(metadata_file, str)
        self.assertIsInstance(cache_file, str)

    def test_multiple_default_text_embed_backends(self):
        """Test error when multiple text embed backends are marked as default."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                "id": "text_embeds1",
                "dataset_type": "text_embeds",
                "type": "local",
                "default": True,
                "cache_dir": "/tmp/text_cache1",
            },
            {
                "id": "text_embeds2",
                "dataset_type": "text_embeds",
                "type": "local",
                "default": True,  # Second default
                "cache_dir": "/tmp/text_cache2",
            },
        ]
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        loaded_config = factory.load_configuration()

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker:
            self._setup_state_tracker_mocks(mock_state_tracker)

            with self.assertRaises(ValueError) as context:
                factory.configure_text_embed_backends(loaded_config)

            self.assertIn("Only one text embed backend can be marked as default", str(context.exception))

    @patch("simpletuner.helpers.data_backend.factory.FactoryRegistry._validate_dataset_paths")
    def test_deepfloyd_model_warnings(self, mock_validate_paths):
        """Test DeepFloyd model specific warnings and handling."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        self.args.model_family = "deepfloyd"
        self.args.model_flavour = "i-medium-400m"
        self.args.model_type = "lora"

        config = [
            {
                "id": "deepfloyd_test",
                "type": "local",
                "instance_data_dir": "/tmp/images",
                "resolution_type": "area",
                "resolution": 0.3,  # > 0.25 megapixels
                "cache_dir_vae": "/tmp/vae",
            },
            {
                "id": "text_embeds",
                "dataset_type": "text_embeds",
                "type": "local",
                "default": True,
                "cache_dir": "/tmp/text_cache",
            },
        ]
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        loaded_config = factory.load_configuration()

        with patch("simpletuner.helpers.data_backend.factory.warning_log") as mock_warning:
            with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker:
                self._setup_comprehensive_mocks(mock_state_tracker)

                factory.configure_text_embed_backends(loaded_config)
                factory.configure_data_backends(loaded_config)

                self.assertTrue(any("DeepFloyd" in call.args[0] for call in mock_warning.call_args_list))

    @patch("simpletuner.helpers.data_backend.factory.FactoryRegistry._validate_dataset_paths")
    def test_pixel_area_resolution_conversion(self, mock_validate_paths):
        """Test pixel_area to area resolution type conversion."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                "id": "pixel_area_test",
                "type": "local",
                "instance_data_dir": "/tmp/images",
                "resolution_type": "pixel_area",
                "resolution": 1024,  # pixel edge length
                "maximum_image_size": 1536,
                "target_downsample_size": 1280,
                "minimum_image_size": 512,
                "cache_dir_vae": "/tmp/vae",
                "repeats": 100,  # High repeats to avoid validation failure with small/no dataset
            },
            {
                "id": "text_embeds",
                "dataset_type": "text_embeds",
                "type": "local",
                "default": True,
                "cache_dir": "/tmp/text_cache",
            },
        ]
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        loaded_config = factory.load_configuration()

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker:
            self._setup_comprehensive_mocks(mock_state_tracker)

            # Patch metadata backend to return non-zero length (avoid validation failure)
            with patch("simpletuner.helpers.data_backend.builders.base.JsonMetadataBackend") as mock_metadata:
                mock_metadata_instance = MagicMock()
                mock_metadata_instance.refresh_buckets.return_value = None
                mock_metadata_instance.split_buckets_between_processes.return_value = None
                mock_metadata_instance.save_cache.return_value = None
                mock_metadata_instance.__len__.return_value = 10  # Non-zero to pass validation
                mock_metadata_instance.aspect_ratio_bucket_indices = {"1.0": ["img1.jpg", "img2.jpg"]}
                mock_metadata_instance.config = {}
                mock_metadata_instance.resolution_type = "area"
                mock_metadata_instance.resolution = 1024
                mock_metadata.return_value = mock_metadata_instance

                factory.configure_text_embed_backends(loaded_config)
                factory.configure_data_backends(loaded_config)

                # Check that resolution_type was converted
                backend_config = loaded_config[0]
                self.assertEqual(backend_config["resolution_type"], "area")
                # Check that resolution was converted from pixel_area to area
                expected_resolution = (1024 * 1024) / (1000**2)  # Convert to megapixels
                self.assertAlmostEqual(backend_config["resolution"], expected_resolution, places=6)

    def test_csv_backend_invalid_config(self):
        """Test CSV backend with invalid configuration."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                "id": "invalid_csv",
                "type": "csv",
                # Missing required csv_file
                "csv_caption_column": "caption",
                "csv_cache_dir": "/tmp/csv_cache",
            },
            {
                "id": "text_embeds",
                "dataset_type": "text_embeds",
                "type": "local",
                "default": True,
                "cache_dir": "/tmp/text_cache",
            },
        ]
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        loaded_config = factory.load_configuration()

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker:
            self._setup_state_tracker_mocks(mock_state_tracker)

            # Should raise an error during CSV backend configuration
            with self.assertRaises((ValueError, KeyError)):
                factory.configure_data_backends(loaded_config)

    @patch("boto3.DEFAULT_SESSION", None)
    @patch.dict(
        os.environ,
        {
            "AWS_CONFIG_FILE": os.devnull,
            "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
            "AWS_EC2_METADATA_DISABLED": "true",
        },
        clear=True,
    )
    def test_aws_backend_without_host_or_dataset_credentials(self):
        from botocore.exceptions import NoCredentialsError

        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                "id": "invalid_aws",
                "type": "aws",
                "aws_bucket_name": "test-bucket",
                # Missing aws_access_key_id and aws_secret_access_key
                "cache_dir_vae": "/tmp/vae",
            },
            {
                "id": "text_embeds",
                "dataset_type": "text_embeds",
                "type": "local",
                "default": True,
                "cache_dir": "/tmp/text_cache",
            },
        ]
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        loaded_config = factory.load_configuration()

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker:
            self._setup_state_tracker_mocks(mock_state_tracker)

            with self.assertRaises(NoCredentialsError):
                factory.configure_data_backends(loaded_config)

    @patch("simpletuner.helpers.data_backend.factory.FactoryRegistry._validate_dataset_paths")
    def test_parquet_backend_missing_config(self, mock_validate_paths):
        """Test parquet metadata backend with missing parquet config."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                "id": "invalid_parquet",
                "type": "local",
                "instance_data_dir": "/tmp/images",
                "metadata_backend": "parquet",
                # Missing "parquet" configuration
                "cache_dir_vae": "/tmp/vae",
            },
            {
                "id": "text_embeds",
                "dataset_type": "text_embeds",
                "type": "local",
                "default": True,
                "cache_dir": "/tmp/text_cache",
            },
        ]
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        loaded_config = factory.load_configuration()

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker:
            self._setup_state_tracker_mocks(mock_state_tracker)

            with self.assertRaises(ValueError) as context:
                factory.configure_data_backends(loaded_config)

            self.assertIn("parquet", str(context.exception))

    def test_memory_tracking_functionality(self):
        """Test memory tracking and metrics functionality."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        with patch("tracemalloc.start", side_effect=AssertionError("factory enabled allocation tracing")):
            factory = FactoryRegistry(
                args=self.args,
                accelerator=self.accelerator,
                text_encoders=self.text_encoders,
                tokenizers=self.tokenizers,
                model=self.model,
            )

        # Test memory usage tracking
        initial_memory = factory._get_memory_usage()
        self.assertIsInstance(initial_memory, float)
        self.assertGreater(initial_memory, 0)

        # Test peak memory update
        factory._update_peak_memory()
        self.assertGreater(factory.metrics["memory_usage"]["peak"], 0)

        # Test performance logging
        factory._log_performance_metrics("test_stage", {"test_metric": 123})

        # Test metrics finalization
        factory._finalize_metrics()
        self.assertGreater(factory.metrics["initialization_time"], 0)

    def test_no_data_backends_error(self):
        """Test error when no data backends are found after configuration."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                "id": "text_embeds",
                "dataset_type": "text_embeds",
                "type": "local",
                "default": True,
                "cache_dir": "/tmp/text_cache",
            }
            # No image/video backends
        ]
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        loaded_config = factory.load_configuration()

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker:
            self._setup_state_tracker_mocks(mock_state_tracker)
            # Mock to return empty list for image/video backends
            mock_state_tracker.get_data_backends.return_value = {}

            factory.configure_text_embed_backends(loaded_config)

            with self.assertRaises(ValueError) as context:
                factory.configure_data_backends(loaded_config)

            self.assertIn("at least one data backend", str(context.exception))

    def _setup_state_tracker_mocks(self, mock_state_tracker):
        """Set up basic StateTracker mocks."""
        mock_state_tracker.get_args.return_value = self.args
        mock_state_tracker.get_accelerator.return_value = self.accelerator
        mock_state_tracker.get_webhook_handler.return_value = None
        mock_state_tracker.get_data_backends.return_value = {}
        mock_state_tracker.get_model_family.return_value = "sdxl"
        mock_state_tracker.get_data_backend_config.return_value = {}
        mock_state_tracker.clear_data_backends.return_value = None
        mock_state_tracker.register_data_backend.return_value = None
        mock_state_tracker.set_data_backend_config.return_value = None
        mock_state_tracker.set_default_text_embed_cache.return_value = None

        # Mock TextEmbeddingCache to prevent serializing MagicMock embeddings
        text_cache_patcher = patch("simpletuner.helpers.data_backend.factory.TextEmbeddingCache")
        mock_text_cache = text_cache_patcher.start()
        self.addCleanup(text_cache_patcher.stop)
        mock_cache_instance = MagicMock()
        mock_cache_instance.discover_all_files.return_value = None
        mock_cache_instance.compute_embeddings_for_prompts.return_value = None
        mock_cache_instance.set_webhook_handler.return_value = None
        mock_text_cache.return_value = mock_cache_instance

    def _setup_comprehensive_mocks(self, mock_state_tracker):
        """Set up comprehensive mocks for full configuration testing."""
        self._setup_state_tracker_mocks(mock_state_tracker)

        # Additional mocks for complete configuration
        mock_state_tracker.get_vae.return_value = MagicMock()
        mock_state_tracker.get_conditioning_mappings.return_value = []
        mock_state_tracker.delete_cache_files.return_value = None
        mock_state_tracker.load_aspect_resolution_map.return_value = None

        # Mock all the backend classes
        local_backend_patcher = patch("simpletuner.helpers.data_backend.builders.local.LocalDataBackend")
        mock_local = local_backend_patcher.start()
        self.addCleanup(local_backend_patcher.stop)
        mock_local.return_value.list_files.return_value = ["image1.jpg", "image2.jpg"]

        # Note: TextEmbeddingCache is already mocked in _setup_state_tracker_mocks

        # Use autospec to validate constructor parameters
        vae_cache_patcher = patch("simpletuner.helpers.data_backend.factory.VAECache", autospec=True)
        mock_vae_cache = vae_cache_patcher.start()
        self.addCleanup(vae_cache_patcher.stop)

        # Create a properly spec'd instance
        mock_vae_instance = MagicMock()
        mock_vae_instance.discover_all_files.return_value = None
        mock_vae_instance.discover_unprocessed_files.return_value = []
        mock_vae_instance.build_vae_cache_filename_map.return_value = None
        mock_vae_instance.set_webhook_handler.return_value = None
        mock_vae_cache.return_value = mock_vae_instance

        metadata_backend_patcher = patch("simpletuner.helpers.data_backend.builders.base.JsonMetadataBackend")
        mock_metadata = metadata_backend_patcher.start()
        self.addCleanup(metadata_backend_patcher.stop)
        mock_metadata_instance = MagicMock()
        mock_metadata_instance.refresh_buckets.return_value = None
        mock_metadata_instance.has_single_underfilled_bucket.return_value = False
        mock_metadata_instance.split_buckets_between_processes.return_value = None
        mock_metadata_instance.save_cache.return_value = None
        mock_metadata_instance.__len__.return_value = 10
        mock_metadata_instance.config = {}
        mock_metadata_instance.resolution_type = "area"
        mock_metadata_instance.resolution = 1024
        mock_metadata.return_value = mock_metadata_instance

        dataset_patcher = patch("simpletuner.helpers.data_backend.factory.MultiAspectDataset")
        dataset_patcher.start()
        self.addCleanup(dataset_patcher.stop)

        sampler_patcher = patch("simpletuner.helpers.data_backend.factory.MultiAspectSampler")
        mock_sampler = sampler_patcher.start()
        self.addCleanup(sampler_patcher.stop)
        mock_sampler_instance = MagicMock()
        mock_sampler_instance.caption_strategy = "filename"
        mock_sampler.return_value = mock_sampler_instance

    def test_empty_dataset_validation_training(self):
        """Test that training datasets with no usable samples raise an error."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        # Create a minimal backend config
        backend_config = {
            "id": "test_empty_training",
            "type": "local",
            "dataset_type": "image",
            "instance_data_dir": self.temp_dir,
            "resolution": 512,
            "resolution_type": "pixel",
        }

        with patch("simpletuner.helpers.training.state_tracker.StateTracker") as mock_state_tracker:
            mock_state_tracker.get_data_backends.return_value = {}
            mock_state_tracker.get_data_backend.return_value = None
            mock_state_tracker.set_data_backend_config.return_value = None
            mock_state_tracker.register_data_backend.return_value = None

            with patch("simpletuner.helpers.data_backend.factory.init_backend_config") as mock_init:
                # Mock metadata backend that returns 0 length (no usable samples)
                mock_metadata = MagicMock()
                mock_metadata.__len__.return_value = 0
                mock_metadata.aspect_ratio_bucket_indices = {"1.0": []}

                mock_init_backend = {
                    "id": "test_empty_training",
                    "config": backend_config.copy(),
                    "dataset_type": "image",
                    "instance_data_dir": self.temp_dir,
                    "metadata_backend": mock_metadata,
                    "bucket_report": MagicMock(),
                }
                mock_init_backend["bucket_report"].format_empty_dataset_message.return_value = "Test: No usable samples"
                mock_init.return_value = mock_init_backend

                factory = FactoryRegistry(
                    args=self.args,
                    accelerator=self.accelerator,
                    text_encoders=self.text_encoders,
                    tokenizers=self.tokenizers,
                    model=self.model,
                )

                # Should raise ValueError for empty training dataset
                with self.assertRaises(ValueError) as context:
                    factory._handle_config_versioning(backend_config, mock_init_backend)

                self.assertIn("Dataset produced no usable samples", str(context.exception))
                self.assertIn("batch_size", str(context.exception))
                self.assertIn("repeats", str(context.exception))

    def test_empty_dataset_validation_conditioning(self):
        """Test that conditioning datasets with no usable samples raise an error."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        # Create a minimal conditioning backend config
        backend_config = {
            "id": "test_empty_conditioning",
            "type": "local",
            "dataset_type": "conditioning",
            "conditioning_type": "reference_strict",
            "instance_data_dir": self.temp_dir,
            "resolution": 512,
            "resolution_type": "pixel",
        }

        with patch("simpletuner.helpers.training.state_tracker.StateTracker") as mock_state_tracker:
            mock_state_tracker.get_data_backends.return_value = {}
            mock_state_tracker.get_data_backend.return_value = None
            mock_state_tracker.set_data_backend_config.return_value = None
            mock_state_tracker.register_data_backend.return_value = None

            with patch("simpletuner.helpers.data_backend.factory.init_backend_config") as mock_init:
                # Mock metadata backend that returns 0 length (no usable samples)
                mock_metadata = MagicMock()
                mock_metadata.__len__.return_value = 0
                mock_metadata.aspect_ratio_bucket_indices = {}

                mock_init_backend = {
                    "id": "test_empty_conditioning",
                    "config": backend_config.copy(),
                    "dataset_type": "conditioning",
                    "instance_data_dir": self.temp_dir,
                    "metadata_backend": mock_metadata,
                    "bucket_report": MagicMock(),
                }
                mock_init_backend["bucket_report"].format_empty_dataset_message.return_value = "Test: No usable samples"
                mock_init.return_value = mock_init_backend

                factory = FactoryRegistry(
                    args=self.args,
                    accelerator=self.accelerator,
                    text_encoders=self.text_encoders,
                    tokenizers=self.tokenizers,
                    model=self.model,
                )

                # Should raise ValueError for empty conditioning dataset
                with self.assertRaises(ValueError) as context:
                    factory._handle_config_versioning(backend_config, mock_init_backend)

                self.assertIn("Dataset produced no usable samples", str(context.exception))
                self.assertIn("batch_size", str(context.exception))

    def test_early_validation_impossible_config(self):
        """Test that impossible configurations are caught early with specific guidance."""
        from simpletuner.helpers.metadata.backends.base import MetadataBackend
        from simpletuner.helpers.training.state_tracker import StateTracker

        # Create a mock backend with only the necessary attributes for split_buckets
        mock_backend = MagicMock(spec=MetadataBackend)
        mock_backend.id = "test_impossible"
        mock_backend.batch_size = 4
        mock_backend.repeats = 0
        mock_backend.bucket_report = None
        mock_backend.aspect_ratio_bucket_indices = {"1.0": ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"]}

        # Mock accelerator with 8 GPUs
        mock_accelerator = MagicMock()
        mock_accelerator.num_processes = 8
        mock_accelerator.process_index = 0
        mock_backend.accelerator = mock_accelerator

        # Mock StateTracker.get_args() to return args with allow_dataset_oversubscription=False
        with patch.object(StateTracker, "get_args") as mock_get_args:
            mock_args = MagicMock()
            mock_args.allow_dataset_oversubscription = False
            mock_get_args.return_value = mock_args

            # Mock StateTracker.get_data_backend_config to return empty config (no manual repeats)
            with patch.object(StateTracker, "get_data_backend_config", return_value={}):
                # Call the real split_buckets_between_processes method
                # This should raise ValueError with specific guidance
                # 4 images × (0+1) repeats = 4 samples
                # batch_size=4 × 8 GPUs × 1 grad_accum = 32 effective batch size
                # 4 samples < 32 effective batch size → should fail
                with self.assertRaises(ValueError) as context:
                    mock_backend.runtime_args = StateTracker.get_args()
                    mock_backend.active_dataset_config = StateTracker.get_data_backend_config(mock_backend.id)
                    MetadataBackend.split_buckets_between_processes(mock_backend, gradient_accumulation_steps=1)

        error_msg = str(context.exception)
        # Check that error message contains key information
        self.assertIn("Dataset configuration will produce zero usable batches", error_msg)
        self.assertIn("Total samples: 4", error_msg)
        self.assertIn("Repeats: 0", error_msg)
        self.assertIn("Batch size: 4", error_msg)
        self.assertIn("Number of GPUs: 8", error_msg)
        self.assertIn("Effective batch size: 32", error_msg)
        self.assertIn("Minimum repeats required:", error_msg)
        # Should suggest repeats=7 (4 images × 8 = 32 samples needed, so need repeats=7)
        self.assertIn("Increase repeats to at least 7", error_msg)

    def test_early_validation_sufficient_repeats(self):
        """Test that configuration works when repeats are sufficient."""
        from simpletuner.helpers.metadata.backends.base import MetadataBackend
        from simpletuner.helpers.training.state_tracker import StateTracker

        # Create a mock backend with sufficient repeats
        mock_backend = MagicMock(spec=MetadataBackend)
        mock_backend.id = "test_sufficient"
        mock_backend.batch_size = 1
        mock_backend.repeats = 1  # This should be sufficient
        mock_backend.bucket_report = None
        mock_backend.aspect_ratio_bucket_indices = {"1.0": ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"]}

        # Mock accelerator with 2 GPUs
        mock_accelerator = MagicMock()
        mock_accelerator.num_processes = 2
        mock_accelerator.process_index = 0
        mock_backend.accelerator = mock_accelerator

        # Mock StateTracker.get_args() to return args with allow_dataset_oversubscription=False
        with patch.object(StateTracker, "get_args") as mock_get_args:
            mock_args = MagicMock()
            mock_args.allow_dataset_oversubscription = False
            mock_get_args.return_value = mock_args

            # Mock StateTracker.get_data_backend_config to return empty config (no manual repeats)
            with patch.object(StateTracker, "get_data_backend_config", return_value={}):
                # 4 images with repeats=1
                # 4 images × (1+1) repeats = 8 samples
                # batch_size=1 × 2 GPUs × 1 grad_accum = 2 effective batch size
                # 8 samples >= 2 effective batch size → should succeed (not raise during validation)
                try:
                    mock_backend.runtime_args = StateTracker.get_args()
                    mock_backend.active_dataset_config = StateTracker.get_data_backend_config(mock_backend.id)
                    MetadataBackend.split_buckets_between_processes(mock_backend, gradient_accumulation_steps=1)
                except ValueError as e:
                    if "Dataset configuration will produce zero usable batches" in str(e):
                        self.fail(f"Should not raise ValueError with sufficient repeats: {e}")

    def test_eval_dataset_ignores_gradient_accumulation(self):
        """Eval datasets should not fail bucket validation due to gradient accumulation."""
        from simpletuner.helpers.metadata.backends.base import MetadataBackend
        from simpletuner.helpers.training.state_tracker import StateTracker

        mock_backend = MagicMock(spec=MetadataBackend)
        mock_backend.id = "test_eval_ga"
        mock_backend.batch_size = 1
        mock_backend.repeats = 0
        mock_backend.bucket_report = None
        mock_backend.dataset_type = DatasetType.EVAL
        mock_backend.aspect_ratio_bucket_indices = {"1.0": ["img1.jpg", "img2.jpg"]}

        mock_accelerator = MagicMock()
        mock_accelerator.num_processes = 1
        mock_accelerator.process_index = 0
        mock_backend.accelerator = mock_accelerator

        with (
            patch.object(StateTracker, "get_args") as mock_get_args,
            patch.object(StateTracker, "get_data_backend_config", return_value={}),
        ):
            mock_args = MagicMock()
            mock_args.allow_dataset_oversubscription = False
            mock_get_args.return_value = mock_args

            try:
                mock_backend.runtime_args = StateTracker.get_args()
                mock_backend.active_dataset_config = StateTracker.get_data_backend_config(mock_backend.id)
                MetadataBackend.split_buckets_between_processes(mock_backend, gradient_accumulation_steps=4)
            except ValueError as e:
                if "Dataset configuration will produce zero usable batches" in str(e):
                    self.fail(f"Eval dataset should not consider grad accumulation: {e}")

    def test_oversubscription_auto_adjustment(self):
        """Test that --allow_dataset_oversubscription automatically adjusts repeats."""
        from simpletuner.helpers.metadata.backends.base import MetadataBackend
        from simpletuner.helpers.training.state_tracker import StateTracker

        # Create a mock backend with insufficient images
        mock_backend = MagicMock(spec=MetadataBackend)
        mock_backend.id = "test_auto_adjust"
        mock_backend.batch_size = 4
        mock_backend.repeats = 0
        mock_backend.bucket_report = None
        mock_backend.aspect_ratio_bucket_indices = {"1.0": ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"]}

        # Mock accelerator with 8 GPUs
        mock_accelerator = MagicMock()
        mock_accelerator.num_processes = 8
        mock_accelerator.process_index = 0
        mock_backend.accelerator = mock_accelerator

        # Mock StateTracker to enable oversubscription and NO user-set repeats
        with patch.object(StateTracker, "get_args") as mock_get_args:
            mock_args = MagicMock()
            mock_args.allow_dataset_oversubscription = True
            mock_get_args.return_value = mock_args

            with patch.object(StateTracker, "get_data_backend_config") as mock_get_config:
                # Return config WITHOUT 'repeats' key (not user-set)
                mock_get_config.return_value = {"id": "test_auto_adjust"}

                # Should NOT raise, should auto-adjust repeats
                try:
                    mock_backend.runtime_args = StateTracker.get_args()
                    mock_backend.active_dataset_config = StateTracker.get_data_backend_config(mock_backend.id)
                    MetadataBackend.split_buckets_between_processes(mock_backend, gradient_accumulation_steps=1)
                    self.assertEqual(mock_backend.repeats, 0)
                    self.assertEqual(len(mock_backend.aspect_ratio_bucket_indices["1.0"]), 4)
                except ValueError as e:
                    self.fail(f"Should not raise with oversubscription enabled: {e}")

    def test_oversubscription_respects_manual_repeats(self):
        """Test that manual repeats settings are respected even with oversubscription enabled."""
        from simpletuner.helpers.metadata.backends.base import MetadataBackend
        from simpletuner.helpers.training.state_tracker import StateTracker

        # Create a mock backend with manually-set but insufficient repeats
        mock_backend = MagicMock(spec=MetadataBackend)
        mock_backend.id = "test_manual_repeats"
        mock_backend.batch_size = 4
        mock_backend.repeats = 2  # User set this, but it's not enough (needs 7)
        mock_backend.bucket_report = None
        mock_backend.aspect_ratio_bucket_indices = {"1.0": ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"]}

        mock_accelerator = MagicMock()
        mock_accelerator.num_processes = 8
        mock_accelerator.process_index = 0
        mock_backend.accelerator = mock_accelerator

        # Mock StateTracker with oversubscription enabled BUT user set repeats
        with patch.object(StateTracker, "get_args") as mock_get_args:
            mock_args = MagicMock()
            mock_args.allow_dataset_oversubscription = True
            mock_get_args.return_value = mock_args

            with patch.object(StateTracker, "get_data_backend_config") as mock_get_config:
                # Return config WITH 'repeats' key (user-set)
                mock_get_config.return_value = {"id": "test_manual_repeats", "repeats": 2}

                # Should raise because manual repeats are insufficient
                with self.assertRaises(ValueError) as context:
                    mock_backend.runtime_args = StateTracker.get_args()
                    mock_backend.active_dataset_config = StateTracker.get_data_backend_config(mock_backend.id)
                    MetadataBackend.split_buckets_between_processes(mock_backend, gradient_accumulation_steps=1)

                error_msg = str(context.exception)
                self.assertIn("Dataset configuration will produce zero usable batches", error_msg)
                self.assertIn("manually set repeats=2", error_msg)
                self.assertIn("will not override manual repeats", error_msg)

    def test_oversubscription_disabled_raises_error(self):
        """Test that error is raised when oversubscription is disabled."""
        from simpletuner.helpers.metadata.backends.base import MetadataBackend
        from simpletuner.helpers.training.state_tracker import StateTracker

        mock_backend = MagicMock(spec=MetadataBackend)
        mock_backend.id = "test_disabled"
        mock_backend.batch_size = 4
        mock_backend.repeats = 0
        mock_backend.bucket_report = None
        mock_backend.aspect_ratio_bucket_indices = {"1.0": ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"]}

        mock_accelerator = MagicMock()
        mock_accelerator.num_processes = 8
        mock_accelerator.process_index = 0
        mock_backend.accelerator = mock_accelerator

        # Mock StateTracker with oversubscription DISABLED
        with patch.object(StateTracker, "get_args") as mock_get_args:
            mock_args = MagicMock()
            mock_args.allow_dataset_oversubscription = False
            mock_get_args.return_value = mock_args

            with patch.object(StateTracker, "get_data_backend_config") as mock_get_config:
                mock_get_config.return_value = {"id": "test_disabled"}

                # Should raise error with suggestion to enable flag
                with self.assertRaises(ValueError) as context:
                    mock_backend.runtime_args = StateTracker.get_args()
                    mock_backend.active_dataset_config = StateTracker.get_data_backend_config(mock_backend.id)
                    MetadataBackend.split_buckets_between_processes(mock_backend, gradient_accumulation_steps=1)

                error_msg = str(context.exception)
                self.assertIn("Dataset configuration will produce zero usable batches", error_msg)
                self.assertIn("Enable --allow_dataset_oversubscription", error_msg)

    def test_bucket_split_padding_policy_matches_training_mode(self):
        """Factory padding covers epoch and explicit oversubscription policies."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        factory._handle_config_versioning = MagicMock()

        cases = (
            ("fixed_steps", 100, False, None, False),
            ("oversubscribed_fixed_steps", 100, True, None, True),
            ("epoch_driven", 0, False, None, True),
            ("separate_validation_dataset", 100, False, "train-held-out", False),
            ("held_out_by_name", 100, False, "train", None),
            ("held_out_by_list", 100, False, ["train"], None),
        )
        for name, max_train_steps, allow_oversubscription, eval_dataset_id, expected in cases:
            with self.subTest(name=name):
                factory.args.max_train_steps = max_train_steps
                factory.args.allow_dataset_oversubscription = allow_oversubscription
                factory.args.skip_file_discovery = "aspect"
                factory.args.eval_dataset_id = eval_dataset_id

                metadata_backend = MagicMock()
                init_backend = {
                    "id": "train",
                    "config": {},
                    "dataset_type": "image",
                    "metadata_backend": metadata_backend,
                }
                factory._handle_bucket_operations(
                    backend={"id": "train", "skip_file_discovery": "aspect"},
                    init_backend=init_backend,
                    conditioning_type=None,
                )

                if expected is None:
                    metadata_backend.split_buckets_between_processes.assert_not_called()
                    continue
                metadata_backend.split_buckets_between_processes.assert_called_once_with(
                    gradient_accumulation_steps=factory.args.gradient_accumulation_steps,
                    apply_padding=expected,
                )

    def test_all_ranks_reload_bucket_geometry_before_split(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry
        from simpletuner.helpers.multiaspect.image import MultiaspectImage
        from simpletuner.helpers.training.state_tracker import StateTracker

        self.accelerator.num_processes = 2
        self.args.skip_file_discovery = ""
        self.args.eval_dataset_id = None
        self.args.max_train_steps = 100
        self.args.allow_dataset_oversubscription = False
        self.args.output_dir = self.temp_dir
        self.args.aspect_bucket_alignment = 16
        self.args.aspect_bucket_rounding = 2
        resolution = 2.359296
        expected_size = (1264, 1872)
        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        factory._handle_config_versioning = MagicMock()

        def finish_discovery(failure):
            self.assertIsNone(failure)
            Path(self.temp_dir, f"aspect_resolution_map-{resolution}.json").write_text(json.dumps({"0.68": expected_size}))
            return []

        def check_geometry(**kwargs):
            target_size, _, aspect = MultiaspectImage.calculate_new_size_by_pixel_area(0.68, resolution, (680, 1000))
            self.assertEqual(aspect, 0.68)
            self.assertEqual(target_size, expected_size)

        for is_main_process in (True, False):
            with self.subTest(is_main_process=is_main_process):
                self.accelerator.is_main_process = is_main_process
                self.accelerator.is_local_main_process = is_main_process
                metadata_backend = MagicMock()
                metadata_backend.split_buckets_between_processes.side_effect = check_geometry
                init_backend = {
                    "id": "train",
                    "config": {"resolution": resolution},
                    "dataset_type": "image",
                    "metadata_backend": metadata_backend,
                }
                with (
                    patch.object(StateTracker, "args", self.args),
                    patch.object(StateTracker, "aspect_resolution_map", {resolution: {"0.68": (1264, 1856)}}),
                    patch(
                        "simpletuner.helpers.training.multi_process.gather_across_processes", side_effect=finish_discovery
                    ),
                ):
                    factory._handle_bucket_operations(
                        backend={"id": "train"},
                        init_backend=init_backend,
                        conditioning_type=None,
                    )
                metadata_backend.reload_cache.assert_called_once_with()
                metadata_backend.split_buckets_between_processes.assert_called_once()

    def test_bucket_discovery_failure_keeps_every_rank_out_of_reload(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        self.accelerator.num_processes = 2
        self.args.skip_file_discovery = ""
        for is_local_main in (True, False):
            with self.subTest(is_local_main=is_local_main):
                self.accelerator.is_local_main_process = is_local_main
                self.accelerator.process_index = int(not is_local_main)
                metadata = MagicMock()
                metadata.refresh_buckets.side_effect = FileNotFoundError("source moved")
                with patch(
                    "simpletuner.helpers.training.multi_process.gather_across_processes",
                    return_value=["rank 0: FileNotFoundError: source moved"],
                ) as gather:
                    with self.assertRaisesRegex(FileNotFoundError if is_local_main else RuntimeError, "source moved"):
                        factory._handle_bucket_operations(
                            {"id": "train"}, {"id": "train", "metadata_backend": metadata}, None
                        )
                    gather.assert_called_once_with("rank 0: FileNotFoundError: source moved" if is_local_main else None)
                metadata.reload_cache.assert_not_called()
                metadata.split_buckets_between_processes.assert_not_called()
                self.accelerator.wait_for_everyone.assert_not_called()

    def test_native_parquet_provider_failure_precedes_bucket_preparation(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        factory = FactoryRegistry(self.args, self.accelerator, self.text_encoders, self.tokenizers, self.model)
        self.accelerator.num_processes = 2
        backend = {
            "id": "capture",
            "type": "webshart",
            "webshart": {"format": "parquet", "sampling_policy": "global"},
            "preserve_data_backend_cache": True,
        }
        initial = {"id": "capture", "dataset_type": "image", "config": {"resolution": 128}}
        with (
            patch("simpletuner.helpers.data_backend.factory.init_backend_config", return_value=initial),
            patch.object(factory, "_configure_backend_by_type", side_effect=OSError("catalogue unavailable")),
            patch.object(factory, "_handle_bucket_operations") as prepare,
            patch("simpletuner.helpers.training.multi_process.gather_across_processes", return_value=[]) as gather,
        ):
            with self.assertRaisesRegex(OSError, "catalogue unavailable"):
                factory._configure_single_data_backend(backend, [backend], [], [], False)
            gather.assert_called_once_with("rank 0: OSError: catalogue unavailable")
            prepare.assert_not_called()

    def test_loading_another_resolution_preserves_the_first_geometry_map(self):
        from simpletuner.helpers.training.state_tracker import StateTracker

        with (
            patch.object(StateTracker, "aspect_resolution_map", {}),
            patch.object(
                StateTracker,
                "_load_from_disk",
                side_effect=[{"1.0": [512, 512]}, {"1.0": [1024, 1024]}, {"1.0": [528, 528]}],
            ),
        ):
            StateTracker.load_aspect_resolution_map(0.25)
            StateTracker.load_aspect_resolution_map(1.0)
            self.assertEqual(StateTracker.get_resolution_by_aspect(0.25, 1.0), [512, 512])
            StateTracker.load_aspect_resolution_map(0.25)
            self.assertEqual(StateTracker.get_resolution_by_aspect(0.25, 1.0), [528, 528])
            self.assertEqual(StateTracker.get_resolution_by_aspect(1.0, 1.0), [1024, 1024])

    @patch("simpletuner.helpers.data_backend.factory.DatasetDuplicator.copy_metadata")
    @patch("simpletuner.helpers.data_backend.factory.StateTracker")
    def test_metadata_clone_requires_explicit_source_marker(self, mock_state_tracker, mock_copy_metadata):
        from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        self.args.skip_file_discovery = "aspect"
        self.args.eval_dataset_id = None
        self.args.max_train_steps = 100
        self.args.allow_dataset_oversubscription = False
        metadata_backend = MagicMock()
        init_backend = {
            "id": "generated-audio",
            "config": {},
            "dataset_type": "audio",
            "metadata_backend": metadata_backend,
            "data_backend": MagicMock(),
        }
        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        factory._handle_config_versioning = MagicMock()

        factory._handle_bucket_operations(
            backend={"id": "generated-audio", "auto_generated": True, "skip_file_discovery": "aspect"},
            init_backend=init_backend,
            conditioning_type=None,
        )

        mock_copy_metadata.assert_not_called()

        source = DatasetRuntime("primary", None, None, {})
        mock_state_tracker.get_dataset.return_value = source
        factory._bind_dataset_runtime(init_backend, None)
        factory._handle_bucket_operations(
            backend={
                "id": "generated-conditioning",
                "auto_generated": True,
                "metadata_clone_source_id": "primary",
                "skip_file_discovery": "aspect",
            },
            init_backend=init_backend,
            conditioning_type=None,
        )

        mock_state_tracker.get_dataset.assert_called_once_with("primary")
        mock_copy_metadata.assert_called_once_with(source=source, target=init_backend["dataset_runtime"], generated=True)

    def test_image_embeds_backend_configuration(self):
        """Image embed configuration should not instantiate VAE cache directly."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        config = [
            {
                "id": "image_embeds_test",
                "dataset_type": "image_embeds",
                "type": "local",
                "instance_data_dir": self.temp_dir,
                "cache_dir": "/tmp/image_embeds_cache",
            }
        ]
        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        loaded_config = factory.load_configuration()

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker:
            self._setup_state_tracker_mocks(mock_state_tracker)
            mock_state_tracker.get_vae.return_value = MagicMock()

            with patch("simpletuner.helpers.data_backend.builders.local.LocalDataBackend") as mock_local:
                mock_local.return_value.list_files.return_value = []

                # Use autospec=True to validate constructor parameters
                with patch("simpletuner.helpers.data_backend.factory.VAECache", autospec=True) as mock_vae_cache:
                    mock_vae_instance = MagicMock()
                    mock_vae_instance.discover_all_files.return_value = None
                    mock_vae_cache.return_value = mock_vae_instance

                    # This should work without raising TypeError if parameters are correct
                    factory.configure_image_embed_backends(loaded_config)

                    # Image embed setup should not instantiate the cache; the owning dataset does.
                    mock_vae_cache.assert_not_called()

    def test_memory_image_embed_backend_uses_tmpfs_mount_as_cache_dir(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        backend = {
            "id": "memory-image-embeds",
            "dataset_type": "image_embeds",
            "type": "memory",
            "cache_dir": "/cache/vae",
        }
        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        memory_backend = MagicMock(type="memory", mount_path="/mnt/simpletuner-memory/vae")
        builder = MagicMock()
        builder.build.return_value = memory_backend

        with (
            patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker,
            patch("simpletuner.helpers.data_backend.factory.create_backend_builder", return_value=builder),
        ):
            self._setup_state_tracker_mocks(mock_state_tracker)
            factory.configure_image_embed_backends([backend])

        configured = factory.image_embed_backends[backend["id"]]
        self.assertIs(configured["data_backend"], memory_backend)
        self.assertEqual(configured["cache_dir"], memory_backend.mount_path)

    def test_resolution_variants_share_a_memory_store_with_separate_subdirectories(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry
        from simpletuner.helpers.data_backend.resolutions import expand_dataset_resolutions

        store = {"id": "latents", "dataset_type": "image_embeds", "type": "memory"}
        plan = expand_dataset_resolutions([{"id": "photos", "image_embeds": "latents", "resolution": [512, 768]}, store])
        factory = FactoryRegistry(self.args, self.accelerator, self.text_encoders, self.tokenizers, self.model)
        with (
            patch("simpletuner.helpers.data_backend.factory.StateTracker") as state,
            patch("simpletuner.helpers.data_backend.factory.create_backend_builder") as builder,
        ):
            self._setup_state_tracker_mocks(state)
            builder.return_value.build.return_value = MagicMock(type="memory", mount_path=self.temp_dir)
            factory.configure_image_embed_backends(plan)
        first, second = [factory._get_image_embed_backend(item, {}) for item in plan[:2]]
        self.assertIs(first["data_backend"], second["data_backend"])
        self.assertNotEqual(first["cache_dir"], second["cache_dir"])
        for item in (first, second):
            self.assertEqual(Path(item["cache_dir"]).parent, Path(self.temp_dir))

    def test_memory_text_embed_backend_uses_tmpfs_mount_as_cache_dir(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        backend = {
            "id": "memory-text-embeds",
            "dataset_type": "text_embeds",
            "type": "memory",
            "cache_dir": "/cache/text",
            "default": True,
        }
        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )
        factory._uses_text_embeddings_cache = lambda: True
        memory_backend = MagicMock(type="memory", mount_path="/mnt/simpletuner-memory/text")
        builder = MagicMock()
        builder.build.return_value = memory_backend

        with (
            patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state_tracker,
            patch("simpletuner.helpers.data_backend.factory.create_backend_builder", return_value=builder),
        ):
            self._setup_state_tracker_mocks(mock_state_tracker)
            factory.configure_text_embed_backends([backend])

        configured = factory.text_embed_backends[backend["id"]]
        self.assertIs(configured["data_backend"], memory_backend)
        self.assertEqual(configured["cache_dir"], memory_backend.mount_path)

    def test_qwen_edit_model_invalid_conditioning_type(self):
        """Test that Qwen edit models reject invalid conditioning_type values."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        # Set up args for Qwen edit model
        self.args.model_family = "qwen_image"
        self.args.model_flavour = "edit-v1"

        # Mock the model's edit check methods
        self.model.is_edit_v1_model = MagicMock(return_value=True)
        self.model.is_edit_v2_model = MagicMock(return_value=False)
        self.model.requires_conditioning_dataset.return_value = True

        # Create config with invalid conditioning_type
        config = [
            {
                "id": "test-images",
                "type": "local",
                "instance_data_dir": self.temp_dir,
                "dataset_type": "image",
                "conditioning_data": ["test-conditioning"],
            },
            {
                "id": "test-conditioning",
                "type": "local",
                "instance_data_dir": self.temp_dir,
                "dataset_type": "conditioning",
                "conditioning_type": "controlnet",  # Invalid for Qwen edit!
            },
            {
                "id": "test-text-embeds",
                "type": "local",
                "dataset_type": "text_embeds",
                "default": True,
            },
        ]

        config_path = self._create_temp_config(config)
        self.args.data_backend_config = config_path

        # Should raise ValueError about invalid conditioning_type
        with self.assertRaises(ValueError) as context:
            factory = FactoryRegistry(
                self.args,
                self.accelerator,
                self.text_encoders,
                self.tokenizers,
                self.model,
            )
            # Call the validation method directly
            factory._validate_edit_model_conditioning_type(config)

        error_msg = str(context.exception)
        self.assertIn("Invalid conditioning_type='controlnet'", error_msg)
        self.assertIn("reference_strict", error_msg)
        self.assertIn("reference_loose", error_msg)
        self.assertIn("dimension mismatches", error_msg)

    def test_qwen_edit_model_valid_conditioning_type(self):
        """Test that Qwen edit models accept valid conditioning_type values."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        # Set up args for Qwen edit model
        self.args.model_family = "qwen_image"
        self.args.model_flavour = "edit-v2"

        # Mock the model's edit check methods
        self.model.is_edit_v1_model = MagicMock(return_value=False)
        self.model.is_edit_v2_model = MagicMock(return_value=True)
        self.model.requires_conditioning_dataset.return_value = True

        # Test both valid conditioning_type values
        for conditioning_type in ["reference_strict", "reference_loose"]:
            config = [
                {
                    "id": "test-images",
                    "type": "local",
                    "instance_data_dir": self.temp_dir,
                    "dataset_type": "image",
                    "conditioning_data": ["test-conditioning"],
                },
                {
                    "id": "test-conditioning",
                    "type": "local",
                    "instance_data_dir": self.temp_dir,
                    "dataset_type": "conditioning",
                    "conditioning_type": conditioning_type,  # Valid!
                },
                {
                    "id": "test-text-embeds",
                    "type": "local",
                    "dataset_type": "text_embeds",
                    "default": True,
                },
            ]

            config_path = self._create_temp_config(config)
            self.args.data_backend_config = config_path

            # Should NOT raise with valid conditioning_type
            try:
                factory = FactoryRegistry(
                    self.args,
                    self.accelerator,
                    self.text_encoders,
                    self.tokenizers,
                    self.model,
                )
                # Just call the validation method directly since full setup is complex
                factory._validate_edit_model_conditioning_type(config)
            except ValueError as e:
                self.fail(f"Should not raise with conditioning_type='{conditioning_type}': {e}")

    def test_qwen_non_edit_model_allows_any_conditioning_type(self):
        """Test that non-edit Qwen models (e.g., v1.0) don't restrict conditioning_type."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        # Set up args for non-edit Qwen model
        self.args.model_family = "qwen_image"
        self.args.model_flavour = "v1.0"  # Not an edit model

        # Mock the model's edit check methods
        self.model.is_edit_v1_model = MagicMock(return_value=False)
        self.model.is_edit_v2_model = MagicMock(return_value=False)

        config = [
            {
                "id": "test-conditioning",
                "type": "local",
                "instance_data_dir": self.temp_dir,
                "dataset_type": "conditioning",
                "conditioning_type": "controlnet",  # Should be OK for non-edit models
            },
        ]

        # Should NOT raise for non-edit models
        try:
            factory = FactoryRegistry(
                self.args,
                self.accelerator,
                self.text_encoders,
                self.tokenizers,
                self.model,
            )
            factory._validate_edit_model_conditioning_type(config)
        except ValueError as e:
            self.fail(f"Non-edit Qwen model should allow any conditioning_type: {e}")


class TestMetadataBackendEmptyStringHandling(unittest.TestCase):
    """Test that empty string metadata_backend is treated like None and defaults appropriately."""

    def setUp(self):
        """Set up test fixtures."""
        self.accelerator = MagicMock()
        self.accelerator.is_main_process = True
        self.accelerator.is_local_main_process = True
        self.accelerator.device = "cuda"

        self.model = MagicMock()
        self.model.requires_conditioning_latents.return_value = False
        self.model.requires_conditioning_dataset.return_value = False

        self.text_encoders = [MagicMock(), MagicMock()]
        self.tokenizers = [MagicMock(), MagicMock()]

        self.args = MagicMock()
        self.args.model_type = "sdxl"
        self.args.model_family = "sdxl"
        self.args.resolution = 1024
        self.args.resolution_type = "area"
        self.args.minimum_image_size = 0.5
        self.args.maximum_image_size = 2.0
        self.args.target_downsample_size = 1.25
        self.args.caption_dropout_probability = 0.1
        self.args.cache_dir_text = "/tmp/text_cache"
        self.args.cache_dir_vae = "/tmp/vae_cache"
        self.args.cache_dir = "/tmp/cache"
        self.args.compress_disk_cache = True
        self.args.delete_problematic_images = False
        self.args.delete_unwanted_images = False
        self.args.metadata_update_interval = 60
        self.args.train_batch_size = 1
        self.args.aws_max_pool_connections = 128
        self.args.vae_cache_scan_behaviour = "ignore"
        self.args.vae_cache_ondemand = False
        self.args.skip_file_discovery = ""
        self.args.gradient_accumulation_steps = 1
        self.args.caption_strategy = "filename"
        self.args.prepend_instance_prompt = False
        self.args.instance_prompt = None
        self.args.only_instance_prompt = False
        self.args.debug_aspect_buckets = False
        self.args.vae_batch_size = 4
        self.args.write_batch_size = 64
        self.args.read_batch_size = 64
        self.args.max_workers = 4
        self.args.image_processing_batch_size = 8
        self.args.max_train_steps = 0
        self.args.override_dataset_config = False
        self.args.cache_file_suffix = None
        self.args.eval_dataset_id = None
        self.args.controlnet = False

    def test_empty_string_metadata_backend_defaults_to_discovery_for_local(self):
        """Empty string metadata_backend should default to 'discovery' for local backends."""
        from simpletuner.helpers.data_backend.factory import init_backend_config

        backend = {
            "id": "test_local",
            "type": "local",
            "instance_data_dir": "/tmp/images",
            "metadata_backend": "",  # Empty string
        }

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state:
            mock_state.get_args.return_value = self.args

            result = init_backend_config(backend, vars(self.args), self.accelerator)

            # The empty string should be treated as None, defaulting to "discovery"
            # The backend dict should remain with empty string, but behavior should use discovery
            # Check that no error was raised about invalid metadata_backend type
            self.assertIsNotNone(result)

    def test_empty_string_metadata_backend_defaults_to_huggingface_for_hf_backend(self):
        """Empty string metadata_backend should default to 'huggingface' for HuggingFace backends."""
        from simpletuner.helpers.data_backend.factory import init_backend_config

        backend = {
            "id": "test_hf",
            "type": "huggingface",
            "dataset_name": "test/dataset",
            "metadata_backend": "",  # Empty string
            "huggingface": {},
        }

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state:
            mock_state.get_args.return_value = self.args

            result = init_backend_config(backend, vars(self.args), self.accelerator)

            # Empty string should be treated as None, which triggers auto-set to "huggingface"
            self.assertEqual(backend["metadata_backend"], "huggingface")

    def test_check_huggingface_config_empty_string_defaults_to_huggingface(self):
        """check_huggingface_config should treat empty string as None and default to 'huggingface'."""
        from simpletuner.helpers.data_backend.factory import check_huggingface_config

        backend = {
            "id": "test_hf",
            "type": "huggingface",
            "dataset_name": "test/dataset",
            "metadata_backend": "",  # Empty string
        }

        # Should not raise - empty string should default to "huggingface"
        check_huggingface_config(backend)

    def test_none_metadata_backend_defaults_to_discovery_for_local(self):
        """None metadata_backend should default to 'discovery' for local backends (baseline)."""
        from simpletuner.helpers.data_backend.factory import init_backend_config

        backend = {
            "id": "test_local",
            "type": "local",
            "instance_data_dir": "/tmp/images",
            # metadata_backend not specified (None)
        }

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state:
            mock_state.get_args.return_value = self.args

            result = init_backend_config(backend, vars(self.args), self.accelerator)

            # Should work without error
            self.assertIsNotNone(result)

    def test_none_metadata_backend_defaults_to_huggingface_for_hf_backend(self):
        """None metadata_backend should default to 'huggingface' for HuggingFace backends (baseline)."""
        from simpletuner.helpers.data_backend.factory import init_backend_config

        backend = {
            "id": "test_hf",
            "type": "huggingface",
            "dataset_name": "test/dataset",
            # metadata_backend not specified (None)
            "huggingface": {},
        }

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state:
            mock_state.get_args.return_value = self.args

            result = init_backend_config(backend, vars(self.args), self.accelerator)

            # Should auto-set to "huggingface"
            self.assertEqual(backend["metadata_backend"], "huggingface")

    def test_conditioning_geometry_is_resolved_before_provider_construction(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        factory = FactoryRegistry.__new__(FactoryRegistry)
        factory.args = SimpleNamespace(
            resolution=512,
            resolution_type="pixel",
            minimum_image_size=256,
            maximum_image_size=None,
            target_downsample_size=None,
        )
        for source_first in (True, False):
            with self.subTest(source_first=source_first):
                source = {
                    "id": "images",
                    "type": "local",
                    "conditioning_data": ["references"],
                    "resolution": 1024,
                    "resolution_type": "pixel_area",
                    "minimum_image_size": 512,
                }
                references = {
                    "id": "references",
                    "type": "aws",
                    "dataset_type": "conditioning",
                    "resolution": 256,
                    "resolution_type": "pixel",
                }
                config = [source, references] if source_first else [references, source]
                factory._resolve_conditioning_geometry(config)
                self.assertEqual(references["resolution_type"], "area")
                self.assertEqual(references["resolution"], source["resolution"])
                self.assertEqual(references["minimum_image_size"], source["minimum_image_size"])
                self.assertEqual(references["resolution"], 1.048576)

    def test_shared_conditioning_geometry_is_validated_before_applying_assignments(self):
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        factory = FactoryRegistry.__new__(FactoryRegistry)
        factory.args = SimpleNamespace(resolution_type="pixel")
        for edges in ((128, 128), (128, 512), (512, 128)):
            with self.subTest(edges=edges):
                target = {"id": "mask", "dataset_type": "conditioning", "resolution": 256}
                sources = [
                    {"id": name, "conditioning_data": "mask", "resolution": edge}
                    for name, edge in zip(("first", "second"), edges, strict=True)
                ]
                if edges[0] == edges[1]:
                    factory._resolve_conditioning_geometry([*sources, target])
                    self.assertEqual(target["resolution"], 128)
                else:
                    with self.assertRaisesRegex(ValueError, "mask has conflicting geometry from first and second"):
                        factory._resolve_conditioning_geometry([*sources, target])
                    self.assertEqual(target["resolution"], 256)

    def test_configure_metadata_backend_empty_string_uses_discovery(self):
        """_configure_metadata_backend should treat empty string as 'discovery'."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        backend = {
            "id": "test_discovery",
            "type": "local",
            "metadata_backend": "",  # Empty string
        }
        init_backend = {
            "id": "test_discovery",
            "config": backend.copy(),
            "instance_data_dir": "/tmp/images",
            "data_backend": MagicMock(),
            "bucket_report": MagicMock(),
        }

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        with patch("simpletuner.helpers.data_backend.builders.base.JsonMetadataBackend") as mock_backend:
            mock_backend_instance = MagicMock()
            mock_backend.return_value = mock_backend_instance

            factory._configure_metadata_backend(backend, init_backend)

            # Should use DiscoveryMetadataBackend when metadata_backend is empty string
            mock_backend.assert_called_once()
            self.assertIs(init_backend["metadata_backend"], mock_backend_instance)

    def test_configure_metadata_backend_filesystem_alias_uses_discovery(self):
        """metadata_backend='filesystem' should remain compatible with older local configs."""
        from simpletuner.helpers.data_backend.factory import FactoryRegistry

        backend = {
            "id": "test_filesystem_alias",
            "type": "local",
            "metadata_backend": "filesystem",
        }
        init_backend = {
            "id": "test_filesystem_alias",
            "config": backend.copy(),
            "instance_data_dir": "/tmp/images",
            "data_backend": MagicMock(),
            "bucket_report": MagicMock(),
        }

        factory = FactoryRegistry(
            args=self.args,
            accelerator=self.accelerator,
            text_encoders=self.text_encoders,
            tokenizers=self.tokenizers,
            model=self.model,
        )

        with patch("simpletuner.helpers.data_backend.builders.base.JsonMetadataBackend") as mock_backend:
            mock_backend_instance = MagicMock()
            mock_backend.return_value = mock_backend_instance

            factory._configure_metadata_backend(backend, init_backend)

            mock_backend.assert_called_once()
            self.assertEqual(backend["metadata_backend"], "discovery")
            self.assertIs(init_backend["metadata_backend"], mock_backend_instance)

    def test_caption_strategy_parquet_validation_with_empty_metadata_backend(self):
        """caption_strategy=parquet with empty metadata_backend (defaults to discovery) should error."""
        from simpletuner.helpers.data_backend.factory import init_backend_config

        backend = {
            "id": "test_parquet_error",
            "type": "local",
            "instance_data_dir": "/tmp/images",
            "caption_strategy": "parquet",
            "metadata_backend": "",  # Empty string defaults to discovery
        }

        with patch("simpletuner.helpers.data_backend.factory.StateTracker") as mock_state:
            mock_state.get_args.return_value = self.args

            # Should raise because parquet caption_strategy requires parquet metadata_backend
            with self.assertRaises(ValueError) as context:
                init_backend_config(backend, vars(self.args), self.accelerator)

            self.assertIn("caption_strategy=parquet", str(context.exception))


class TestEvalDatasetVAECacheMetadata(TestFactoryEdgeCases):
    """Test that eval datasets have metadata populated when VAECache processes them."""

    def test_eval_metadata_populated_after_refresh_buckets(self):
        """After refresh_buckets, image_metadata must contain target_size for all images.

        The DiscoveryMetadataBackend populates image_metadata during
        compute_aspect_ratio_bucket_indices.  When the data_backend_config
        stored in StateTracker is missing resolution/resolution_type (e.g.
        because the caller mocked StateTracker), TrainingSample.__init__
        fails silently inside _process_for_bucket and metadata stays empty.
        This test uses the *real* StateTracker to verify that the metadata
        is populated for an eval dataset.
        """
        from PIL import Image

        from simpletuner.helpers.data_backend.local import LocalDataBackend
        from simpletuner.helpers.metadata.backends.discovery import DiscoveryMetadataBackend
        from simpletuner.helpers.training import image_file_extensions
        from simpletuner.helpers.training.state_tracker import StateTracker

        # Create a test image
        data_dir = os.path.join(self.temp_dir, "data")
        os.makedirs(data_dir, exist_ok=True)
        img = Image.new("RGB", (1024, 1024), color="red")
        img_path = os.path.join(data_dir, "test_eval_image.png")
        img.save(img_path)

        # Set up the real StateTracker
        self.args.output_dir = self.temp_dir
        self.args.aspect_bucket_worker_count = 1
        self.args.enable_multiprocessing = False
        self.args.ignore_missing_files = True
        self.args.allow_dataset_oversubscription = False
        StateTracker.set_args(self.args)

        # Must set the data backend config BEFORE creating the metadata backend
        backend_config = {
            "resolution": 1024,
            "resolution_type": "pixel",
            "crop": False,
            "crop_style": "random",
            "crop_aspect": "square",
            "dataset_type": "eval",
            "maximum_image_size": None,
            "target_downsample_size": None,
        }
        StateTracker.set_data_backend_config("eval-test", backend_config)

        # Model mock needs MAXIMUM_CANVAS_SIZE attribute
        model_mock = MagicMock()
        model_mock.MAXIMUM_CANVAS_SIZE = None
        StateTracker.set_model(model_mock)

        data_backend = LocalDataBackend(
            accelerator=self.accelerator,
            id="eval-test",
        )

        all_files = data_backend.list_files(
            instance_data_dir=data_dir,
            file_extensions=image_file_extensions,
        )
        data_backend.source_files.publish(all_files)

        metadata_backend = DiscoveryMetadataBackend(
            id="eval-test",
            instance_data_dir=data_dir,
            data_backend=data_backend,
            accelerator=self.accelerator,
            resolution=1024,
            resolution_type="pixel",
            batch_size=1,
            cache_file=os.path.join(data_dir, "aspect_ratio_bucket_indices"),
            metadata_file=os.path.join(data_dir, "aspect_ratio_bucket_metadata"),
            delete_problematic_images=False,
            delete_unwanted_images=False,
            metadata_update_interval=60,
            cache_file_suffix="eval-test",
        )

        metadata_backend.refresh_buckets()

        # Bucket indices must contain the image
        all_bucket_files = set()
        for bucket_files in metadata_backend.aspect_ratio_bucket_indices.values():
            all_bucket_files.update(str(f) for f in bucket_files)
        self.assertTrue(len(all_bucket_files) > 0, "No files in bucket indices after refresh")

        # image_metadata must contain target_size for every bucket file
        for filepath in all_bucket_files:
            meta = metadata_backend.get_metadata_by_filepath(filepath)
            self.assertIsNotNone(
                meta,
                f"get_metadata_by_filepath returned None for {filepath}",
            )
            self.assertIn(
                "target_size",
                meta,
                f"Metadata for {filepath} missing 'target_size'. Keys: {list(meta.keys())}",
            )

    def test_eval_metadata_survives_reload_cycle(self):
        """Metadata must survive the save/reload cycle that non-main processes use.

        In multi-GPU setups:
          1. Main process: refresh_buckets → saves image_metadata to JSON
          2. Non-main process: reload_cache (loads buckets only) → load_image_metadata (loads metadata)

        After step 2, get_metadata_by_filepath must return valid metadata
        for every file in the bucket indices.
        """
        from PIL import Image

        from simpletuner.helpers.data_backend.local import LocalDataBackend
        from simpletuner.helpers.metadata.backends.discovery import DiscoveryMetadataBackend
        from simpletuner.helpers.training import image_file_extensions
        from simpletuner.helpers.training.state_tracker import StateTracker

        data_dir = os.path.join(self.temp_dir, "data")
        os.makedirs(data_dir, exist_ok=True)
        img = Image.new("RGB", (1024, 1024), color="red")
        img_path = os.path.join(data_dir, "test_eval_image.png")
        img.save(img_path)

        self.args.output_dir = self.temp_dir
        self.args.aspect_bucket_worker_count = 1
        self.args.enable_multiprocessing = False
        self.args.ignore_missing_files = True
        self.args.allow_dataset_oversubscription = False
        StateTracker.set_args(self.args)

        backend_config = {
            "resolution": 1024,
            "resolution_type": "pixel",
            "crop": False,
            "crop_style": "random",
            "crop_aspect": "square",
            "dataset_type": "eval",
            "maximum_image_size": None,
            "target_downsample_size": None,
        }
        StateTracker.set_data_backend_config("eval-test", backend_config)

        model_mock = MagicMock()
        model_mock.MAXIMUM_CANVAS_SIZE = None
        StateTracker.set_model(model_mock)

        data_backend = LocalDataBackend(
            accelerator=self.accelerator,
            id="eval-test",
        )

        all_files = data_backend.list_files(
            instance_data_dir=data_dir,
            file_extensions=image_file_extensions,
        )
        data_backend.source_files.publish(all_files)

        # --- MAIN PROCESS: refresh_buckets writes metadata to disk ---
        main_metadata_backend = DiscoveryMetadataBackend(
            id="eval-test",
            instance_data_dir=data_dir,
            data_backend=data_backend,
            accelerator=self.accelerator,
            resolution=1024,
            resolution_type="pixel",
            batch_size=1,
            cache_file=os.path.join(data_dir, "aspect_ratio_bucket_indices"),
            metadata_file=os.path.join(data_dir, "aspect_ratio_bucket_metadata"),
            delete_problematic_images=False,
            delete_unwanted_images=False,
            metadata_update_interval=60,
            cache_file_suffix="eval-test",
        )
        main_metadata_backend.refresh_buckets()

        # Verify main process has metadata
        self.assertTrue(len(main_metadata_backend.image_metadata) > 0, "Main process has no image metadata")

        # --- NON-MAIN PROCESS: simulate reload_cache + load_image_metadata ---
        non_main_metadata_backend = DiscoveryMetadataBackend(
            id="eval-test",
            instance_data_dir=data_dir,
            data_backend=data_backend,
            accelerator=self.accelerator,
            resolution=1024,
            resolution_type="pixel",
            batch_size=1,
            cache_file=os.path.join(data_dir, "aspect_ratio_bucket_indices"),
            metadata_file=os.path.join(data_dir, "aspect_ratio_bucket_metadata"),
            delete_problematic_images=False,
            delete_unwanted_images=False,
            metadata_update_interval=60,
            cache_file_suffix="eval-test",
        )

        # reload_cache is called in __init__ already; verify bucket indices loaded
        self.assertTrue(
            len(non_main_metadata_backend.aspect_ratio_bucket_indices) > 0,
            "Non-main process has no bucket indices after reload_cache",
        )

        # At this point, image_metadata may or may not be loaded (depends on __init__ flow).
        # Simulate what _handle_error_scanning_and_metadata does for non-main processes:
        non_main_metadata_backend.load_image_metadata()

        # Now verify that get_metadata_by_filepath works for every bucket file
        all_bucket_files = set()
        for bucket_files in non_main_metadata_backend.aspect_ratio_bucket_indices.values():
            all_bucket_files.update(str(f) for f in bucket_files)
        self.assertTrue(len(all_bucket_files) > 0, "No files in bucket indices")

        for filepath in all_bucket_files:
            meta = non_main_metadata_backend.get_metadata_by_filepath(filepath)
            self.assertIsNotNone(
                meta,
                f"Non-main process: get_metadata_by_filepath returned None for {filepath}",
            )
            self.assertIn(
                "target_size",
                meta,
                f"Non-main process: metadata for {filepath} missing 'target_size'. Keys: {list(meta.keys())}",
            )

    def test_eval_dataset_statetracker_metadata_lookup(self):
        """StateTracker.get_metadata_by_filepath must find eval dataset metadata.

        StateTracker.get_metadata_by_filepath filters by dataset type using
        search_dataset_types which defaults to ["image", "video", "conditioning"].
        Eval datasets (type "eval") must be found when searching for metadata
        during VAE cache processing.
        """
        from multiprocessing.queues import Queue as ProcessQueue
        from threading import Event

        from PIL import Image

        from simpletuner.helpers.data_backend.local import LocalDataBackend
        from simpletuner.helpers.metadata.backends.discovery import DiscoveryMetadataBackend
        from simpletuner.helpers.training import image_file_extensions
        from simpletuner.helpers.training.state_tracker import StateTracker

        data_dir = os.path.join(self.temp_dir, "data")
        os.makedirs(data_dir, exist_ok=True)
        img = Image.new("RGB", (1024, 1024), color="red")
        img_path = os.path.join(data_dir, "test_eval_image.png")
        img.save(img_path)

        self.args.output_dir = self.temp_dir
        self.args.aspect_bucket_worker_count = 1
        self.args.enable_multiprocessing = False
        self.args.ignore_missing_files = True
        self.args.allow_dataset_oversubscription = False
        StateTracker.set_args(self.args)

        backend_config = {
            "resolution": 1024,
            "resolution_type": "pixel",
            "crop": False,
            "crop_style": "random",
            "crop_aspect": "square",
            "dataset_type": "eval",
            "maximum_image_size": None,
            "target_downsample_size": None,
        }
        StateTracker.set_data_backend_config("eval-test", backend_config)

        model_mock = MagicMock()
        model_mock.MAXIMUM_CANVAS_SIZE = None
        StateTracker.set_model(model_mock)

        data_backend = LocalDataBackend(
            accelerator=self.accelerator,
            id="eval-test",
        )

        all_files = data_backend.list_files(
            instance_data_dir=data_dir,
            file_extensions=image_file_extensions,
        )
        data_backend.source_files.publish(all_files)

        metadata_backend = DiscoveryMetadataBackend(
            id="eval-test",
            instance_data_dir=data_dir,
            data_backend=data_backend,
            accelerator=self.accelerator,
            resolution=1024,
            resolution_type="pixel",
            batch_size=1,
            cache_file=os.path.join(data_dir, "aspect_ratio_bucket_indices"),
            metadata_file=os.path.join(data_dir, "aspect_ratio_bucket_metadata"),
            delete_problematic_images=False,
            delete_unwanted_images=False,
            metadata_update_interval=60,
            cache_file_suffix="eval-test",
        )
        release_feeders = Event()
        original_feed = ProcessQueue._feed

        def feed_after_refresh(*args, **kwargs):
            release_feeders.wait()
            return original_feed(*args, **kwargs)

        try:
            with patch.object(ProcessQueue, "_feed", side_effect=feed_after_refresh):
                metadata_backend.refresh_buckets()
        finally:
            release_feeders.set()

        from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime

        StateTracker.register_dataset(DatasetRuntime("eval-test", data_backend, metadata_backend, backend_config))

        # Get a filepath from the bucket indices
        all_bucket_files = []
        for bucket_files in metadata_backend.aspect_ratio_bucket_indices.values():
            all_bucket_files.extend(str(f) for f in bucket_files)
        self.assertTrue(len(all_bucket_files) > 0)

        filepath = all_bucket_files[0]

        # Direct metadata_backend lookup should work (used by process_aspect_grouped_images)
        direct_meta = metadata_backend.get_metadata_by_filepath(filepath)
        self.assertIsNotNone(direct_meta, "Direct metadata_backend lookup returned None")
        self.assertIn("target_size", direct_meta)

        # StateTracker lookup with default search_dataset_types excludes eval
        # (intentional: training loops should not see eval data by default)
        st_meta_default = StateTracker.get_metadata_by_filepath(filepath, data_backend_id="eval-test")
        self.assertIsNone(
            st_meta_default,
            "Default search_dataset_types should NOT include eval datasets.",
        )

        # StateTracker lookup with eval explicitly included must work
        st_meta_eval = StateTracker.get_metadata_by_filepath(
            filepath,
            data_backend_id="eval-test",
            search_dataset_types=["image", "video", "conditioning", "eval"],
        )
        self.assertIsNotNone(
            st_meta_eval,
            "StateTracker.get_metadata_by_filepath with eval in search types "
            "returned None. VAE cache processing requires this to work.",
        )


if __name__ == "__main__":
    unittest.main()
