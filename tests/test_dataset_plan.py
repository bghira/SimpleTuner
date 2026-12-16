import sys
import types
import unittest

import torch

if not hasattr(torch, "cuda"):
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
if "torch.distributed" not in sys.modules:
    dist_stub = types.SimpleNamespace(
        is_available=lambda: False,
        is_initialized=lambda: False,
        get_rank=lambda: 0,
    )
    sys.modules["torch.distributed"] = dist_stub
    torch.distributed = dist_stub  # type: ignore[attr-defined]

try:
    from simpletuner.helpers.distillation.common import DistillationBase
    from simpletuner.helpers.distillation.registry import DistillationRegistry
    from simpletuner.simpletuner_sdk.server.services.dataset_plan import _is_immediately_available, compute_validations
except ImportError as exc:  # pragma: no cover - optional dependency guard
    compute_validations = None
    _is_immediately_available = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

if IMPORT_ERROR is None:

    class _CaptionOnlyDistiller(DistillationBase):
        """Stub distiller used to exercise dataset requirement validation."""

        def __init__(self, *args, **kwargs):
            pass

else:  # pragma: no cover - optional dependency guard

    class _CaptionOnlyDistiller:  # type: ignore[override]
        pass


class StrictI2VDatasetValidationTest(unittest.TestCase):
    """Verify dataset validation requirements for strict I2V flavours."""

    @classmethod
    def setUpClass(cls):
        if IMPORT_ERROR is not None:  # pragma: no cover - dependency guard
            raise unittest.SkipTest(f"compute_validations import failed: {IMPORT_ERROR}")
        # Ensure the model registry is populated so lookups succeed.
        import simpletuner.helpers.models.all  # noqa: F401

        cls._registry_snapshot = (
            DistillationRegistry._registry.copy(),
            DistillationRegistry._metadata.copy(),
            DistillationRegistry._requirement_profiles.copy(),
        )
        DistillationRegistry.register(
            "caption_generator",
            _CaptionOnlyDistiller,
            data_requirements=["caption"],
            is_data_generator=True,
        )

    @classmethod
    def tearDownClass(cls):
        if IMPORT_ERROR is not None:  # pragma: no cover
            return
        DistillationRegistry._registry = cls._registry_snapshot[0]
        DistillationRegistry._metadata = cls._registry_snapshot[1]
        DistillationRegistry._requirement_profiles = cls._registry_snapshot[2]

    def _base_datasets(self):
        return [
            {"id": "image-dataset", "dataset_type": "image", "type": "local"},
            {"id": "text-embeds", "dataset_type": "text_embeds", "type": "local", "default": True},
        ]

    def test_batch_sizes_must_match_the_authored_resolutions(self):
        datasets = self._base_datasets()
        datasets[0].update(instance_data_dir="images", resolution=[512, 768], train_batch_size=[8])
        datasets[1]["cache_dir"] = "cache/text"
        errors = [issue.message for issue in compute_validations(datasets) if issue.level == "error"]
        self.assertEqual(len(errors), 1)
        self.assertRegex(errors[0], "image-dataset.*train_batch_size.*resolution.*same length")
        datasets[0]["train_batch_size"] = [8, 4]
        self.assertFalse([issue for issue in compute_validations(datasets) if issue.level == "error"])

    def test_dataset_plan_rejects_disabled_audio_and_conditioning_targets(self):
        for field, role in (("conditioning_data", "conditioning"), ("s2v_datasets", "audio")):
            with self.subTest(field=field):
                configs = self._base_datasets() + [
                    {"id": "video", "dataset_type": "video", "type": "local", field: ["related"]},
                    {"id": "related", "dataset_type": role, "type": "local", "disable": True},
                ]
                issues = compute_validations(configs, blueprints=[])
                self.assertTrue(any(issue.level == "error" and issue.field == f"video.{field}" for issue in issues))
                configs[-1].pop("disable")
                self.assertFalse(
                    any(issue.field == f"video.{field}" for issue in compute_validations(configs, blueprints=[]))
                )

    def _collect_errors(self, validations):
        return [message.message for message in validations if message.level == "error"]

    def test_wan_i2v_requires_video_dataset(self):
        datasets = self._base_datasets()
        validations = compute_validations(
            datasets,
            blueprints=[],
            model_family="wan",
            model_flavour="i2v-14b-2.1",
        )
        errors = self._collect_errors(validations)
        self.assertTrue(any("video dataset" in msg for msg in errors))

    def test_wan_i2v_with_video_dataset_passes(self):
        datasets = self._base_datasets()
        datasets.append({"id": "video-dataset", "dataset_type": "video", "type": "local"})
        validations = compute_validations(
            datasets,
            blueprints=[],
            model_family="wan",
            model_flavour="i2v-14b-2.1",
        )
        errors = self._collect_errors(validations)
        self.assertFalse(any("video dataset" in msg for msg in errors))

    def test_non_strict_video_flavour_allows_image_dataset(self):
        datasets = self._base_datasets()
        validations = compute_validations(
            datasets,
            blueprints=[],
            model_family="wan",
            model_flavour="t2v-480p-1.3b-2.1",
        )
        errors = self._collect_errors(validations)
        self.assertFalse(any("video dataset" in msg for msg in errors))

    def test_caption_only_distiller_skips_image_requirement(self):
        datasets = [
            {"id": "captions", "dataset_type": "caption", "type": "local"},
            {"id": "text-embeds", "dataset_type": "text_embeds", "type": "local", "default": True},
        ]
        validations = compute_validations(
            datasets,
            blueprints=[],
            distillation_method="caption_generator",
        )
        errors = self._collect_errors(validations)
        self.assertFalse(any("image dataset" in msg for msg in errors))

    def test_caption_csv_backend_rejected(self):
        datasets = [
            {"id": "captions", "dataset_type": "caption", "type": "csv"},
            {"id": "text-embeds", "dataset_type": "text_embeds", "type": "local", "default": True},
        ]
        validations = compute_validations(
            datasets,
            blueprints=[],
            distillation_method="caption_generator",
        )
        errors = self._collect_errors(validations)
        self.assertTrue(any("Caption datasets cannot use CSV backends" in msg for msg in errors))

    def test_flow_dpo_requires_conditioning_dataset(self):
        datasets = self._base_datasets()
        validations = compute_validations(
            datasets,
            blueprints=[],
            distillation_method="flow_dpo",
        )
        errors = self._collect_errors(validations)
        self.assertTrue(any("flow dpo requires datasets" in msg for msg in errors))

    def test_flow_dpo_accepts_image_and_conditioning_datasets(self):
        datasets = self._base_datasets()
        datasets.append({"id": "rejected", "dataset_type": "conditioning", "type": "local"})
        validations = compute_validations(
            datasets,
            blueprints=[],
            distillation_method="flow_dpo",
        )
        errors = self._collect_errors(validations)
        self.assertFalse(any("flow dpo requires datasets" in msg for msg in errors))


class IsImmediatelyAvailableTest(unittest.TestCase):
    """Tests for the _is_immediately_available helper function."""

    @classmethod
    def setUpClass(cls):
        if IMPORT_ERROR is not None:  # pragma: no cover - dependency guard
            raise unittest.SkipTest(f"_is_immediately_available import failed: {IMPORT_ERROR}")

    def test_empty_dataset_is_immediately_available(self):
        """Dataset with no scheduling fields should be immediately available."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local"}
        self.assertTrue(_is_immediately_available(dataset))

    def test_start_epoch_none_is_immediate(self):
        """Explicit None for start_epoch should be immediate."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_epoch": None}
        self.assertTrue(_is_immediately_available(dataset))

    def test_start_step_none_is_immediate(self):
        """Explicit None for start_step should be immediate."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_step": None}
        self.assertTrue(_is_immediately_available(dataset))

    def test_start_epoch_1_is_immediate(self):
        """start_epoch=1 means available from epoch 1 (immediate)."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_epoch": 1}
        self.assertTrue(_is_immediately_available(dataset))

    def test_start_step_0_is_immediate(self):
        """start_step=0 means available from step 0 (immediate)."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_step": 0}
        self.assertTrue(_is_immediately_available(dataset))

    def test_start_epoch_greater_than_1_not_immediate(self):
        """start_epoch > 1 means delayed."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_epoch": 5}
        self.assertFalse(_is_immediately_available(dataset))

    def test_start_step_greater_than_1_not_immediate(self):
        """start_step > 1 means delayed."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_step": 100}
        self.assertFalse(_is_immediately_available(dataset))

    def test_both_immediate_values(self):
        """Both start_epoch=1 and start_step=0 should be immediate."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_epoch": 1, "start_step": 0}
        self.assertTrue(_is_immediately_available(dataset))

    def test_epoch_delayed_step_immediate(self):
        """If start_epoch > 1 even with start_step=0, not immediate."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_epoch": 3, "start_step": 0}
        self.assertFalse(_is_immediately_available(dataset))

    def test_epoch_immediate_step_delayed(self):
        """A start step later than the first optimizer step is delayed."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_epoch": 1, "start_step": 50}
        self.assertFalse(_is_immediately_available(dataset))

    def test_negative_start_epoch_is_immediate(self):
        """Negative start_epoch is treated as <= 1 (immediate)."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_epoch": -1}
        self.assertTrue(_is_immediately_available(dataset))

    def test_negative_start_step_is_immediate(self):
        """A negative start_step is clamped to zero."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_step": -10}
        self.assertTrue(_is_immediately_available(dataset))

    def test_float_start_epoch(self):
        """Float values for start_epoch should work."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_epoch": 2.5}
        self.assertFalse(_is_immediately_available(dataset))

    def test_float_start_step(self):
        """Float values for start_step should work."""
        dataset = {"id": "test", "dataset_type": "image", "type": "local", "start_step": 0.5}
        self.assertTrue(_is_immediately_available(dataset))


class DatasetSchedulingValidationTest(unittest.TestCase):
    """Tests for dataset scheduling validation in compute_validations."""

    @classmethod
    def setUpClass(cls):
        if IMPORT_ERROR is not None:  # pragma: no cover - dependency guard
            raise unittest.SkipTest(f"compute_validations import failed: {IMPORT_ERROR}")
        import simpletuner.helpers.models.all  # noqa: F401

    def _base_datasets(self):
        return [
            {"id": "text-embeds", "dataset_type": "text_embeds", "type": "local", "default": True},
        ]

    def _collect_errors(self, validations):
        return [message.message for message in validations if message.level == "error"]

    def _collect_by_field(self, validations, field):
        return [message for message in validations if message.field == field]

    def test_plan_reports_incompatible_caption_and_metadata_on_their_fields(self):
        for backend, stale in (("local", "webshart"), ("huggingface", "webshart"), ("webshart", "discovery")):
            with self.subTest(backend=backend):
                row = dict(id="photos", type=backend, dataset_type="image", caption_strategy=stale, metadata_backend=stale)
                errors = {v.field for v in compute_validations([row]) if v.level == "error"}
                self.assertTrue({"photos.caption_strategy", "photos.metadata_backend"} <= errors)
                row.update(caption_strategy="instanceprompt", metadata_backend=None)
                errors = {v.field for v in compute_validations([row]) if v.level == "error"}
                self.assertFalse({"photos.caption_strategy", "photos.metadata_backend"} & errors)

    def test_maximum_image_size_links_to_the_missing_target(self):
        row = dict(id="photo.v1", type="local", dataset_type="image", maximum_image_size=2048)
        self.assertIn("photo.v1.target_downsample_size", [issue.field for issue in compute_validations([row])])
        row["target_downsample_size"] = 1024
        self.assertNotIn("photo.v1.target_downsample_size", [issue.field for issue in compute_validations([row])])

    def test_webshart_plan_and_training_validate_the_same_sampling_policy(self):
        from simpletuner.helpers.data_backend.config.image import ImageBackendConfig

        for policy in (None, "", "global", "shard_local", "shard_locl", False):
            with self.subTest(policy=policy):
                dataset = dict(id="images", type="webshart", dataset_type="image", source="capture")
                dataset["webshart"] = {"sampling_policy": policy}
                errors = self._collect_by_field(compute_validations([dataset]), "images.webshart.sampling_policy")
                if policy in (False, "shard_locl"):
                    with self.assertRaises(ValueError) as failure:
                        ImageBackendConfig.from_dict(dataset, {})
                    self.assertEqual([(error.level, error.message) for error in errors], [("error", str(failure.exception))])
                else:
                    self.assertEqual(errors, [])
                    ImageBackendConfig.from_dict(dataset, {})

    def test_webshart_sampling_order_round_trips_and_validates(self):
        from simpletuner.helpers.data_backend.config.image import ImageBackendConfig

        settings = {"format": "parquet", "sampling_policy": "shard_local"}
        for order in ("sequential", "shuffled", "random"):
            with self.subTest(order=order):
                dataset = dict(id="images", type="webshart", dataset_type="image", source="capture")
                dataset["webshart"] = {**settings, "sampling_order": order}
                errors = self._collect_by_field(compute_validations([dataset]), "images.webshart.sampling_order")
                if order == "random":
                    with self.assertRaises(ValueError) as failure:
                        ImageBackendConfig.from_dict(dataset, {})
                    self.assertEqual([(error.level, error.message) for error in errors], [("error", str(failure.exception))])
                else:
                    self.assertEqual(errors, [])
                    config = ImageBackendConfig.from_dict(dataset, {}).to_dict()["config"]
                    self.assertEqual(config["webshart"]["sampling_order"], order)

    def test_webshart_window_width_validation_and_round_trip(self):
        from simpletuner.helpers.data_backend.config.image import ImageBackendConfig

        for width, policy, seed, valid in (
            (32, "shard_local", None, True),
            (1, "rank_shard_local", None, True),
            (1, "shard_local", 0, True),
            (4, "rank_shard_local", None, False),
            (4, "shard_local", 0, False),
            (1, "global", None, False),
            (0, "shard_local", None, False),
            (2.5, "shard_local", None, False),
            (True, "shard_local", None, False),
        ):
            with self.subTest(width=width, policy=policy, seed=seed):
                options = dict(sampling_policy=policy, window_shards=width, shuffle_seed=seed)
                dataset = dict(id="images", type="webshart", source="dataset", webshart=options)
                errors = self._collect_by_field(compute_validations([dataset]), "images.webshart.window_shards")
                if valid:
                    self.assertEqual(errors, [])
                    result = ImageBackendConfig.from_dict(dataset, {}).to_dict()
                    self.assertEqual(result["config"]["webshart"]["window_shards"], width)
                else:
                    with self.assertRaises(ValueError) as failure:
                        ImageBackendConfig.from_dict(dataset, {})
                    self.assertEqual([error.message for error in errors], [str(failure.exception)])

    def test_webshart_shuffle_seed_round_trips_and_validates(self):
        from simpletuner.helpers.data_backend.config.image import ImageBackendConfig

        for seed, fmt, policy, valid in (
            (0, "parquet", "shard_local", True),
            (42, "parquet", "shard_local", True),
            (False, "parquet", "shard_local", False),
            (-1, "parquet", "shard_local", False),
            (2**53, "parquet", "shard_local", False),
            (1, "tar", "shard_local", True),
            (1, "parquet", "global", False),
        ):
            with self.subTest(seed=seed, fmt=fmt, policy=policy):
                settings = dict(shuffle_seed=seed, format=fmt, sampling_policy=policy)
                dataset = dict(id="images", type="webshart", source="capture", webshart=settings)
                errors = self._collect_by_field(compute_validations([dataset]), "images.webshart.shuffle_seed")
                if valid:
                    self.assertEqual(errors, [])
                    self.assertEqual(
                        ImageBackendConfig.from_dict(dataset, {}).to_dict()["config"]["webshart"]["shuffle_seed"], seed
                    )
                else:
                    with self.assertRaises(ValueError) as failure:
                        ImageBackendConfig.from_dict(dataset, {})
                    self.assertEqual([error.message for error in errors], [str(failure.exception)])

    def test_immediate_dataset_passes_validation(self):
        """Single immediate dataset should pass scheduling validation."""
        datasets = self._base_datasets()
        datasets.append({"id": "image-dataset", "dataset_type": "image", "type": "local"})
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_all_delayed_datasets_fails_validation(self):
        """All datasets with delayed scheduling should fail validation."""
        datasets = self._base_datasets()
        datasets.append({"id": "delayed-1", "dataset_type": "image", "type": "local", "start_epoch": 5})
        datasets.append({"id": "delayed-2", "dataset_type": "image", "type": "local", "start_step": 100})
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 1)
        self.assertIn("at least one dataset must be available", scheduling_errors[0].message)

    def test_one_immediate_among_delayed_passes(self):
        """One immediate dataset among delayed ones should pass."""
        datasets = self._base_datasets()
        datasets.append({"id": "immediate", "dataset_type": "image", "type": "local"})
        datasets.append({"id": "delayed-1", "dataset_type": "image", "type": "local", "start_epoch": 5})
        datasets.append({"id": "delayed-2", "dataset_type": "video", "type": "local", "start_step": 100})
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_disabled_immediate_does_not_count(self):
        """Disabled immediate dataset should not satisfy the requirement."""
        datasets = self._base_datasets()
        datasets.append({"id": "immediate-disabled", "dataset_type": "image", "type": "local", "disabled": True})
        datasets.append({"id": "delayed", "dataset_type": "image", "type": "local", "start_epoch": 5})
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 1)

    def test_text_embeds_not_counted_for_scheduling(self):
        """text_embeds datasets should not be counted for scheduling validation."""
        datasets = [
            {"id": "text-embeds", "dataset_type": "text_embeds", "type": "local", "default": True},
            {"id": "delayed", "dataset_type": "image", "type": "local", "start_epoch": 5},
        ]
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 1)

    def test_image_embeds_not_counted_for_scheduling(self):
        """image_embeds datasets should not be counted for scheduling validation."""
        datasets = [
            {"id": "image-embeds", "dataset_type": "image_embeds", "type": "local"},
            {"id": "text-embeds", "dataset_type": "text_embeds", "type": "local", "default": True},
            {"id": "delayed", "dataset_type": "image", "type": "local", "start_epoch": 5},
        ]
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 1)

    def test_video_dataset_immediate_passes(self):
        """Video dataset that is immediate should pass."""
        datasets = self._base_datasets()
        datasets.append({"id": "video", "dataset_type": "video", "type": "local"})
        validations = compute_validations(datasets, blueprints=[], model_family="wan", model_flavour="t2v-480p-1.3b-2.1")
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_audio_dataset_immediate_passes(self):
        """Audio dataset that is immediate should pass."""
        datasets = self._base_datasets()
        datasets.append({"id": "audio", "dataset_type": "audio", "type": "local"})
        validations = compute_validations(datasets, blueprints=[], model_family="ace_step")
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_start_epoch_1_is_immediate(self):
        """start_epoch=1 should be treated as immediate."""
        datasets = self._base_datasets()
        datasets.append({"id": "image", "dataset_type": "image", "type": "local", "start_epoch": 1})
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_start_step_0_is_immediate(self):
        """start_step=0 should be treated as immediate."""
        datasets = self._base_datasets()
        datasets.append({"id": "image", "dataset_type": "image", "type": "local", "start_step": 0})
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_first_optimizer_step_is_available_with_normalized_config(self):
        for start_step in (1, "1"):
            with self.subTest(start_step=start_step):
                datasets = self._base_datasets()
                datasets.append(
                    {
                        "id": "image",
                        "dataset_type": "image",
                        "type": "local",
                        "start_epoch": "1",
                        "start_step": start_step,
                        "end_step": 1,
                    }
                )
                validations = compute_validations(datasets, blueprints=[])
                self.assertEqual(self._collect_by_field(validations, "scheduling"), [])

    def test_no_training_datasets_no_scheduling_error(self):
        """If there are no training datasets, scheduling validation should not trigger."""
        datasets = [
            {"id": "text-embeds", "dataset_type": "text_embeds", "type": "local", "default": True},
        ]
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)


class EndSchedulingValidationTest(unittest.TestCase):
    """Tests for end_epoch and end_step validation in compute_validations."""

    @classmethod
    def setUpClass(cls):
        if IMPORT_ERROR is not None:  # pragma: no cover - dependency guard
            raise unittest.SkipTest(f"compute_validations import failed: {IMPORT_ERROR}")
        import simpletuner.helpers.models.all  # noqa: F401

    def _base_datasets(self):
        return [
            {"id": "text-embeds", "dataset_type": "text_embeds", "type": "local", "default": True},
        ]

    def _collect_errors(self, validations):
        return [message.message for message in validations if message.level == "error"]

    def _collect_by_field_pattern(self, validations, pattern):
        return [message for message in validations if pattern in message.field]

    def test_valid_end_epoch_passes(self):
        """Dataset with end_epoch > start_epoch should pass."""
        datasets = self._base_datasets()
        datasets.append(
            {
                "id": "bounded",
                "dataset_type": "image",
                "type": "local",
                "start_epoch": 1,
                "end_epoch": 5,
            }
        )
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field_pattern(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_end_epoch_less_than_start_epoch_fails(self):
        """Dataset with end_epoch < start_epoch should fail validation."""
        datasets = self._base_datasets()
        datasets.append(
            {
                "id": "invalid",
                "dataset_type": "image",
                "type": "local",
                "start_epoch": 5,
                "end_epoch": 3,
            }
        )
        validations = compute_validations(datasets, blueprints=[])
        errors = self._collect_errors(validations)
        self.assertTrue(any("end_epoch" in msg and "start_epoch" in msg for msg in errors))

    def test_valid_end_step_passes(self):
        """Dataset with end_step > start_step should pass."""
        datasets = self._base_datasets()
        # Add an immediate dataset so the "at least one immediate" check passes
        datasets.append(
            {
                "id": "immediate",
                "dataset_type": "image",
                "type": "local",
            }
        )
        datasets.append(
            {
                "id": "bounded",
                "dataset_type": "image",
                "type": "local",
                "start_step": 100,
                "end_step": 300,
            }
        )
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field_pattern(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_end_step_less_than_start_step_fails(self):
        """Dataset with end_step < start_step should fail validation."""
        datasets = self._base_datasets()
        datasets.append(
            {
                "id": "invalid",
                "dataset_type": "image",
                "type": "local",
                "start_step": 300,
                "end_step": 100,
            }
        )
        validations = compute_validations(datasets, blueprints=[])
        errors = self._collect_errors(validations)
        self.assertTrue(any("end_step" in msg and "start_step" in msg for msg in errors))

    def test_end_epoch_only_passes(self):
        """Dataset with only end_epoch (no start_epoch) should pass."""
        datasets = self._base_datasets()
        datasets.append(
            {
                "id": "bounded",
                "dataset_type": "image",
                "type": "local",
                "end_epoch": 3,
            }
        )
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field_pattern(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_end_step_only_passes(self):
        """Dataset with only end_step (no start_step) should pass."""
        datasets = self._base_datasets()
        datasets.append(
            {
                "id": "bounded",
                "dataset_type": "image",
                "type": "local",
                "end_step": 300,
            }
        )
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field_pattern(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_mixed_start_epoch_end_step_passes(self):
        """Dataset with start_epoch and end_step should pass (independent parameters)."""
        datasets = self._base_datasets()
        # Add an immediate dataset so the "at least one immediate" check passes
        datasets.append(
            {
                "id": "immediate",
                "dataset_type": "image",
                "type": "local",
            }
        )
        datasets.append(
            {
                "id": "mixed",
                "dataset_type": "image",
                "type": "local",
                "start_epoch": 2,
                "end_step": 500,
            }
        )
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field_pattern(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)

    def test_curriculum_learning_multiple_datasets(self):
        """Multiple datasets with complementary scheduling should pass."""
        datasets = self._base_datasets()
        datasets.append(
            {
                "id": "lowres-512",
                "dataset_type": "image",
                "type": "local",
                "end_step": 300,  # Active from start, ends at step 300
            }
        )
        datasets.append(
            {
                "id": "highres-1024",
                "dataset_type": "image",
                "type": "local",
                "start_step": 300,  # Starts at step 300
            }
        )
        validations = compute_validations(datasets, blueprints=[])
        scheduling_errors = self._collect_by_field_pattern(validations, "scheduling")
        self.assertEqual(len(scheduling_errors), 0)


class AudioOnlyDatasetValidationTest(unittest.TestCase):
    """Tests for audio-only dataset validation in compute_validations."""

    @classmethod
    def setUpClass(cls):
        if IMPORT_ERROR is not None:  # pragma: no cover - dependency guard
            raise unittest.SkipTest(f"compute_validations import failed: {IMPORT_ERROR}")
        import simpletuner.helpers.models.all  # noqa: F401

    def _base_datasets(self):
        return [
            {"id": "text-embeds", "dataset_type": "text_embeds", "type": "local", "default": True},
        ]

    def _collect_errors(self, validations):
        return [message.message for message in validations if message.level == "error"]

    def test_ltxvideo2_implicit_audio_only_allows_audio_dataset(self):
        """LTX-2 with only audio datasets (no video/image) should implicitly be audio-only mode."""
        datasets = self._base_datasets()
        datasets.append({"id": "audio", "dataset_type": "audio", "type": "local"})
        validations = compute_validations(datasets, blueprints=[], model_family="ltxvideo2")
        errors = self._collect_errors(validations)
        # Should NOT require video/image when only audio datasets present
        self.assertFalse(any("image or video" in msg for msg in errors))

    def test_minimaxh3_implicit_audio_only_allows_audio_dataset(self):
        datasets = self._base_datasets()
        datasets.append({"id": "audio", "dataset_type": "audio", "type": "local"})

        validations = compute_validations(datasets, blueprints=[], model_family="minimaxh3")

        self.assertFalse(any("image or video" in msg for msg in self._collect_errors(validations)))

    def test_ltxvideo2_explicit_audio_only_allows_audio_dataset(self):
        """LTX-2 with explicit audio_only flag should not require video or image datasets."""
        datasets = self._base_datasets()
        datasets.append({"id": "audio", "dataset_type": "audio", "type": "local", "audio": {"audio_only": True}})
        validations = compute_validations(datasets, blueprints=[], model_family="ltxvideo2")
        errors = self._collect_errors(validations)
        self.assertFalse(any("image or video" in msg for msg in errors))

    def test_ltxvideo2_audio_with_video_passes(self):
        """LTX-2 with audio AND video datasets should pass (joint training)."""
        datasets = self._base_datasets()
        datasets.append({"id": "audio", "dataset_type": "audio", "type": "local"})
        datasets.append({"id": "video", "dataset_type": "video", "type": "local"})
        validations = compute_validations(datasets, blueprints=[], model_family="ltxvideo2")
        errors = self._collect_errors(validations)
        self.assertFalse(any("image or video" in msg for msg in errors))

    def test_non_audio_model_still_requires_images(self):
        """Non-audio models should still require image datasets even with audio_only flag."""
        datasets = self._base_datasets()
        datasets.append({"id": "audio", "dataset_type": "audio", "type": "local", "audio": {"audio_only": True}})
        # Using pixart which doesn't support audio-only
        validations = compute_validations(datasets, blueprints=[], model_family="pixart")
        errors = self._collect_errors(validations)
        self.assertTrue(any("image dataset" in msg for msg in errors))


if __name__ == "__main__":
    unittest.main()
