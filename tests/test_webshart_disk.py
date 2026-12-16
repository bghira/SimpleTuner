import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import webshart

from simpletuner.helpers.data_backend.config.image import ImageBackendConfig
from simpletuner.simpletuner_sdk.server.services import webshart_disk
from simpletuner.simpletuner_sdk.server.services.worker_disk import WorkerDiskEstimator


class WebshartDiskConfigTest(unittest.TestCase):
    def test_validation_and_serialization(self):
        dataset = dict(
            id="w", type="webshart", source="org/images", caption_strategy="webshart", metadata_backend="webshart"
        )
        options = dict(format="parquet", sampling_policy="shard_local", transform_cache_gb=0.25, materialize_index=True)
        result = ImageBackendConfig.from_dict(dict(dataset, webshart=options), {}).to_dict()["config"]["webshart"]
        self.assertEqual(result["transform_cache_gb"], 0.25)
        self.assertIs(result["materialize_index"], True)
        for field, value in (("transform_cache_gb", False), ("transform_cache_gb", -1), ("materialize_index", "true")):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                ImageBackendConfig.from_dict(dict(dataset, webshart={**options, field: value}), {})


@unittest.skipUnless(hasattr(webshart, "DiskInventory"), "Requires Webshart disk planning")
class WebshartDiskTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.block = dict(format="parquet", sampling_policy="shard_local", shard_cache_gb=1)
        self.catalogue = self.root / "webshart-parquet.json"
        self.doc = dict(
            format="webshart-parquet",
            version=1,
            source=dict(repo_id="team/images", revision="a" * 40),
            shards=[dict(path=f"train/{i}.parquet", size=1000000, num_rows=128) for i in range(40)],
        )
        self.catalogue.write_text(json.dumps(self.doc))
        self.dataset = dict(id="images", type="webshart", source="team/images", metadata=str(self.root), webshart=self.block)
        self.config = dict(
            model_family="hdit_plus",
            train_batch_size=8,
            num_processes=2,
            max_train_steps=100,
            data_backend_config=[
                self.dataset,
                dict(id="text", type="local", dataset_type="text_embeds", text_cache_encode_only=True),
            ],
        )

    def estimate(self):
        return WorkerDiskEstimator(self.config, self.root, self.root).estimate(model_gb=10, trainable_millions=1)

    def test_configured_index_and_cache_costs_before_buffer(self):
        self.block.update(shard_cache_dir="shards/{global_rank}", parallel_downloads=2)
        result = self.estimate()
        (plan,) = result["webshart_plans"]
        self.assertEqual(plan["samples"], 5120)
        self.assertEqual(result["webshart_bytes"], 2 * 1024**3)
        self.assertEqual(result["webshart_download_bytes"], 4000000)
        index = self.catalogue.stat().st_size + 5120 * 192 + 40 * 8192
        self.assertEqual(result["webshart_index_bytes"], index)
        self.assertEqual(result["subtotal_bytes"], result["model_disk_bytes"] + 2 * 1024**3 + 4000000 + index)
        self.assertEqual(result["total_bytes"], (result["subtotal_bytes"] * 115 + 99) // 100)
        self.assertFalse(result["cache_partial"])
        self.assertFalse(plan["current"]["indexed"])
        self.assertGreater(plan["full"]["index_bytes"], index)
        self.assertLess(plan["minimum"]["index_bytes"], index)
        self.block.update(materialize_index=True)
        self.assertEqual(self.estimate()["webshart_index_bytes"], plan["full"]["index_bytes"])

    def test_suggested_limits_reproduce_preview(self):
        self.block["repacked_cache_gb"] = 1
        (plan,) = self.estimate()["webshart_plans"]
        for mode in ("minimum", "full"):
            with self.subTest(mode=mode), patch.dict(self.block, plan[mode]["settings"]):
                (configured,) = self.estimate()["webshart_plans"]
                self.assertEqual(configured["current"]["peak_bytes"], plan[mode]["peak_bytes"])

    def test_resolution_variants_use_their_own_batch_sizes(self):
        self.dataset.update(resolution=[512, 768], train_batch_size=[8, 4])
        plans = self.estimate()["webshart_plans"]
        self.assertEqual([(p["id"], p["batch_size"]) for p in plans], [("images-512", 8), ("images-768", 4)])

    def test_progressive_datasets_share_shard_budget(self):
        self.block["shard_cache_dir"] = "shared/{rank_group:2}"
        self.block["metadata_cache_dir"] = "shared/catalogues"
        self.config["num_processes"] = 4
        self.config["data_backend_config"].append(dict(self.dataset, id="larger", resolution=512))
        estimate = self.estimate()
        self.assertEqual(len(estimate["webshart_plans"]), 2)
        self.assertEqual(estimate["webshart_bytes"], 2 * 1024**3)
        self.assertEqual(estimate["webshart_index_bytes"], self.catalogue.stat().st_size + 2 * (5120 * 192 + 40 * 8192))

    def test_sampling_constraints_and_independent_eviction(self):
        self.config["gradient_accumulation_steps"] = 8
        self.block["transform_cache_gb"] = 0.0001
        (plan,) = self.estimate()["webshart_plans"]
        self.assertEqual(plan["current"]["index_bytes"], self.catalogue.stat().st_size + 107375)
        self.assertEqual(plan["minimum"]["settings"]["window_shards"], 2)
        self.config["train_batch_size"] = 32
        (plan,) = self.estimate()["webshart_plans"]
        self.assertEqual(plan["minimum"]["settings"]["window_shards"], 8)
        for policy in ({"sampling_policy": "rank_shard_local"}, {"sampling_policy": "shard_local", "shuffle_seed": 18}):
            self.block.update(policy)
            (plan,) = self.estimate()["webshart_plans"]
            for mode in ("minimum", "full"):
                self.assertEqual(plan[mode]["settings"]["window_shards"], 1)
        self.assertNotIn("window_shards", self.block)
        self.assertIsNone(plan["full"]["settings"]["transform_cache_gb"])
        self.assertTrue(plan["full"]["settings"]["materialize_index"])

    def test_local_capture_and_text_cache_use_physical_rows(self):
        (self.root / "dataset.json").write_text(
            json.dumps(dict(format="parquet-image-capture", version=1, files_manifest="files.jsonl"))
        )
        (self.root / "files.jsonl").write_text(json.dumps(dict(key="a.parquet", num_rows=120, size_bytes=95000)))
        self.dataset.update(source=str(self.root), repeats=10)
        self.dataset.pop("metadata")
        self.block.update(manifest="dataset.json", shard_cache_gb=0)
        self.config["data_backend_config"][1]["text_cache_encode_only"] = False
        result = self.estimate()
        self.assertEqual(result["text_cache_prompts"], 120)
        (plan,) = result["webshart_plans"]
        self.assertTrue(plan["minimum"]["indexed"])
        self.assertEqual(plan["current"]["download_bytes"], 0)
        self.assertEqual(plan["full"]["settings"]["shard_cache_gb"], 0)

    def test_s3_capture_uses_a_single_cached_catalogue_without_downloading(self):
        (self.root / "dataset.json").write_text(
            json.dumps(dict(format="parquet-image-capture", version=1, files_manifest="files.jsonl"))
        )
        (self.root / "files.jsonl").write_text(json.dumps(dict(key="a.parquet", num_rows=123, size_bytes=5)))
        (self.root / "a.parquet").write_bytes(b"hello")
        webshart.ParquetDataset(str(self.root), manifest="dataset.json", catalogue_cache_dir=self.root)
        self.dataset.update(source="s3://bucket")
        self.dataset.pop("metadata")
        self.block.update(manifest="dataset.json", metadata_cache_dir=str(self.root))
        with patch.object(webshart_disk, "resolve_s3_options", side_effect=AssertionError("unexpected network lookup")):
            estimate = self.estimate()
        self.assertEqual(estimate["webshart_plans"][0]["samples"], 123)
        self.assertIn("cached catalogue", str(estimate["notes"]))

    def test_unreadable_or_mismatched_source_is_partial(self):
        self.dataset["metadata"] = str(self.root.parent)
        self.assertTrue(self.estimate()["cache_partial"])
        self.dataset.update(metadata=str(self.root), source="other/images")
        self.assertEqual(self.estimate()["webshart_plans"], [])
        self.assertEqual(self.estimate()["webshart_bytes"], 1024**3)

    def test_published_tar_companion_sizes(self):
        self.doc["format"] = "webshart-tar"
        self.block.update(format="tar")
        self.dataset["metadata"] = "hf://datasets/team/index@" + "a" * 40 + "/catalogue.json"
        for shard in self.doc["shards"]:
            shard.update(index_bytes=5000)
        payload = json.dumps(self.doc).encode()
        with patch.object(webshart_disk, "_hub_catalogue", return_value=payload):
            result = self.estimate()
        self.assertEqual(result["webshart_index_bytes"], len(payload) + 40 * 5000)
        self.assertNotIn("transform_cache_gb", result["webshart_plans"][0]["minimum"]["settings"])
