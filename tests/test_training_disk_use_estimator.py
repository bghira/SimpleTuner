import unittest

from simpletuner.helpers.disk_use_estimator import GB, DatasetSize, TrainingDiskUseEstimator


class TrainingDiskUseTest(unittest.TestCase):
    def setUp(self):
        self.config = {
            "model_family": "sdxl",
            "model_type": "lora",
            "max_train_steps": 100,
            "caption_dropout_probability": 0,
            "validation_disable_unconditional": True,
            "resolution": 512,
        }

    def test_sources_model_transfer_and_staged_resume_get_one_buffer_each(self):
        datasets = [
            {"type": "local", "repeats": 3},
            {"type": "huggingface"},
            {"type": "webshart", "webshart": {"shard_cache_gb": 1, "repacked_cache_gb": 0.5}},
        ]
        estimate = TrainingDiskUseEstimator(self.config, datasets).estimate(
            model_bytes=2 * GB,
            trainable_parameters=125_000_000,
            dataset_sizes={0: DatasetSize(3), 1: DatasetSize(4, GB), 2: DatasetSize(1)},
            transfer_bytes=2 * GB + 1,
            extra_bytes=17,
            container_bytes=16 * GB,
        )
        # One LoRA export. No scheduled checkpoint before step 100.
        model = 2 * GB + 250_000_000 + 8 * (64 * 64 * 4 + 77 * 2048 + 1280) * 2
        self.assertEqual(estimate["model_disk_bytes"], model)
        self.assertEqual(estimate["checkpoint_bytes"], GB)
        self.assertTrue(estimate["cache_partial"])
        self.assertIn("Webshart index", str(estimate["notes"]))
        for scenario, transfer in ((estimate, 0), (estimate["copy"], 2 * GB + 1)):
            subtotal = model + 16 * GB + GB + 1536 * 1024**2 + 17 + transfer
            self.assertEqual(scenario["transfer_bytes"], transfer)
            self.assertEqual(scenario["subtotal_bytes"], subtotal)
            for prefix, unbuffered in (("", subtotal), ("resume_", subtotal + GB)):
                total = (115 * unbuffered + 99) // 100
                self.assertEqual(scenario[prefix + "buffer_bytes"], total - unbuffered)
                self.assertEqual(scenario[prefix + "total_bytes"], total)
                self.assertEqual(scenario[prefix + "disk_gb"], (total + GB - 1) // GB)

    def test_shared_hub_source_counted_once_but_each_split_produces_caches(self):
        datasets = [
            {"type": "huggingface", "disabled": True},
            {"type": "huggingface", "split": "train"},
            {"type": "huggingface", "split": "test"},
            {"type": "huggingface", "streaming": True},
        ]
        sizes = {
            1: DatasetSize(10, GB, ("team/photos", "default")),
            2: DatasetSize(2, GB, ("team/photos", "default")),
            3: DatasetSize(4),
        }
        result = TrainingDiskUseEstimator(self.config, datasets).estimate(
            model_bytes=GB, trainable_parameters=1, dataset_sizes=sizes
        )
        self.assertEqual(result["dataset_bytes"], GB)
        self.assertEqual(result["vae_cache_samples"], 16)
        self.assertEqual(result["text_cache_prompts"], 16)
        self.assertFalse(result["cache_partial"])
        self.assertIsNone(result["copy"])

    def test_multi_resolution_hub_source_without_a_shared_key_is_measured_once(self):
        datasets = [{"id": "hub", "type": "huggingface", "resolution": [512, 1024], "train_batch_size": [8, 2]}]
        result = TrainingDiskUseEstimator(self.config, datasets).estimate(
            model_bytes=GB, trainable_parameters=1, dataset_sizes={0: DatasetSize(10, GB)}
        )
        self.assertEqual(result["dataset_bytes"], GB)
        self.assertEqual(result["vae_cache_samples"], 20)
        self.assertEqual(result["text_cache_prompts"], 10)

    def test_unknown_model_still_accounts_for_dataset_and_transfer(self):
        result = TrainingDiskUseEstimator({}, [{"type": "huggingface"}]).estimate(
            model_bytes=None, trainable_parameters=None, dataset_sizes={0: DatasetSize(None, 100)}, transfer_bytes=1
        )
        self.assertTrue(result["partial"])
        self.assertTrue(result["cache_partial"])
        self.assertEqual(result["total_bytes"], 115)
        self.assertEqual(result["copy"]["total_bytes"], 117)

    def test_negative_reservations_cannot_reduce_disk_estimate(self):
        for key in ("extra_bytes", "transfer_bytes"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                TrainingDiskUseEstimator({}, []).estimate(
                    model_bytes=GB, trainable_parameters=1, dataset_sizes={}, **{key: -1}
                )
