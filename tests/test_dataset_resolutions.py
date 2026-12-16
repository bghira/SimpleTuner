import unittest

from simpletuner.helpers.data_backend.resolutions import expand_dataset_resolutions


class DatasetResolutionsTest(unittest.TestCase):
    def test_batch_sizes_pair_by_position_before_deduplication(self):
        dataset = {"id": "art", "resolution": [1.0, "1", 0.5], "train_batch_size": [2, "2", 8]}
        entries = expand_dataset_resolutions([dataset])
        self.assertEqual([(d["id"], d["train_batch_size"]) for d in entries], [("art-1.0", 2), ("art-0.5", 8)])
        self.assertEqual(dataset["train_batch_size"], [2, "2", 8])
        self.assertEqual(expand_dataset_resolutions(entries), entries)

    def test_single_and_shared_batch_sizes(self):
        for resolutions, batch in (([512], [4]), ([512, 768], 4)):
            with self.subTest(resolutions=resolutions):
                entries = expand_dataset_resolutions([{"id": "art", "resolution": resolutions, "train_batch_size": batch}])
                self.assertEqual([item["train_batch_size"] for item in entries], [4] * len(resolutions))

    def test_batch_size_lists_require_matching_resolution_lists(self):
        for resolution, batches in (
            (None, [2]),
            (512, [2]),
            ([512], []),
            ([512, 768], [2]),
            ([512], [2, 4]),
            ([512, 512], [2]),
        ):
            with (
                self.subTest(resolution=resolution, batches=batches),
                self.assertRaisesRegex(ValueError, "id=art.*train_batch_size.*resolution"),
            ):
                expand_dataset_resolutions([{"id": "art", "resolution": resolution, "train_batch_size": batches}])

    def test_invalid_or_conflicting_batch_sizes_are_rejected_even_on_duplicate_resolutions(self):
        for value in (None, False, 0, -1, 2.5, "03", "", [2], 4):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "id=art.*train_batch_size"):
                expand_dataset_resolutions([{"id": "art", "resolution": [512, "512"], "train_batch_size": [2, value]}])

    def test_scalar_entries_and_shared_stores_are_unchanged(self):
        untouched = [
            {"id": "pixels", "resolution": 768, "cache_dir_vae": "cache", "cache_file_suffix": "fixed"},
            {"id": "string", "resolution": "1024"},
            {"id": "area", "resolution": 0.75},
            {"id": "default"},
            {"id": "disabled", "resolution": [], "train_batch_size": [2], "disabled": True},
            {"id": "text", "dataset_type": "text_embeds", "resolution": [512, 768]},
            {"id": "store", "dataset_type": "image_embeds", "resolution": [512, 768]},
        ]
        entries = expand_dataset_resolutions([*untouched, {"id": "single", "resolution": [512]}])
        self.assertEqual(entries[:-1], untouched)
        self.assertEqual(entries[-1], {"id": "single-512", "resolution": 512})
        self.assertEqual(expand_dataset_resolutions(entries), entries)

    def test_variants_inherit_independent_settings_and_share_text_inputs(self):
        dataset = {
            "id": "art",
            "resolution": [1.0, 0.5, "1", 0.5],
            "cache_dir_vae": "s3://models/latents/",
            "cache_dir_conditioning_image_embeds": "inputs",
            "conditioning": [{"type": "canny", "params": {"low_threshold": 80}}],
            "repeats": 2,
        }
        first, second = expand_dataset_resolutions([dataset])
        for item, size in ((first, 1.0), (second, 0.5)):
            self.assertEqual(
                item, {**dataset, "id": f"art-{size}", "resolution": size, "cache_dir_vae": f"s3://models/latents/{size}"}
            )
        first["conditioning"][0]["params"]["low_threshold"] = 100
        self.assertEqual(second["conditioning"], dataset["conditioning"])
        self.assertEqual(dataset["conditioning"][0]["params"]["low_threshold"], 80)

    def test_metadata_suffixes_are_unique_per_resolution(self):
        for suffix, expected in (
            ("fixed", ["fixed-128", "fixed-1280"]),
            ("r{resolution}-v1", ["r128-v1", "r1280-v1"]),
            ("", ["photos-128", "photos-1280"]),
            (None, ["photos-128", "photos-1280"]),
        ):
            with self.subTest(suffix=suffix):
                dataset = {"id": "photos", "resolution": [128, "1280"], "cache_file_suffix": suffix}
                entries = expand_dataset_resolutions([dataset])
                self.assertEqual([entry.get("cache_file_suffix", entry["id"]) for entry in entries], expected)

    def test_paired_geometry_uses_matching_resolution(self):
        source = {"id": "photos", "resolution": [512, 768], "conditioning_data": ["edges", "shared"]}
        target = {"id": "edges", "dataset_type": "conditioning", "resolution": ["768", 512], "source_dataset_id": "photos"}
        a, b, c, d = expand_dataset_resolutions([source, target])
        self.assertEqual(a["conditioning_data"], ["edges-512", "shared"])
        self.assertEqual(b["conditioning_data"], ["edges-768", "shared"])
        self.assertEqual((c["source_dataset_id"], d["source_dataset_id"]), ("photos-768", "photos-512"))

    def test_invalid_sizes_and_collisions_fail_before_opening_providers(self):
        for values in ([], [False], [512, []], [None], [0], [-1], ["../other"], [float("inf")]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "resolution"):
                expand_dataset_resolutions([{"id": "images", "resolution": values}])
        with self.assertRaisesRegex(ValueError, "Duplicate id: 'images-512'"):
            expand_dataset_resolutions([{"id": "images", "resolution": [512]}, {"id": "images-512"}])
