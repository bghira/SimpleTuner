import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from simpletuner.simpletuner_sdk.server.services import worker_dataset_copy, worker_disk
from simpletuner.simpletuner_sdk.server.services.worker_disk import GB, WorkerDiskEstimator


class WorkerDiskTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.config = {"data_backend_config": [], "max_train_steps": 1000, "checkpoint_step_interval": 100}

    def estimate(self, **kwargs):
        return WorkerDiskEstimator(self.config, self.root, self.root).estimate(
            model_gb=10, trainable_millions=1000, **kwargs
        )

    def test_peak_includes_inflight_checkpoint_before_pruning_and_separate_resume(self):
        self.config.update(checkpointing_rolling_steps=25, checkpoints_rolling_total_limit=2, use_ema=True)
        result = self.estimate(extra_gb=2)
        self.assertEqual((result["standard"], result["rolling"]), (5, 2))
        # BF16 weights, two moments and shift, FP32 EMA state and exported weights.
        self.assertEqual(result["checkpoint_bytes"], 16 * GB)
        self.assertEqual(result["output_peak_bytes"], 8 * 16 * GB)
        self.assertEqual(result["buffer_bytes"], 21 * GB)
        self.assertEqual(result["disk_gb"], 161)
        self.assertEqual(result["resume_disk_gb"], 180)

    def test_adapter_precision_and_coincident_steps(self):
        self.config.update(
            model_type="lora",
            adapter_model_precision="fp32",
            optimizer="torch-adamw",
            checkpointing_rolling_steps=50,
            checkpoints_rolling_total_limit=0,
            checkpoints_total_limit=0,
            publishing_config=[{"provider": "s3"}],
        )
        result = self.estimate()
        self.assertEqual((result["standard"], result["rolling"]), (10, 10))
        self.assertEqual(result["checkpoint_bytes"], 12 * GB)
        self.assertEqual(result["output_peak_bytes"], 244 * GB)
        self.config.update(adapter_model_precision="no_change", mixed_precision="fp16", use_ema=True)
        self.assertEqual(self.estimate()["ema_bytes"], 6 * GB)

    def test_only_epoch_saves_and_no_periodic_checkpoint(self):
        self.config.update(checkpoint_step_interval=0, num_train_epochs=6, checkpoint_epoch_interval=2)
        self.assertEqual(self.estimate()["standard"], 3)
        self.config.update(checkpoint_epoch_interval=0)
        self.assertEqual(self.estimate()["output_peak_bytes"], 10 * GB)

    def test_unknown_duration_does_not_invent_an_unlimited_retention_cap(self):
        self.config.update(max_train_steps=0, checkpoints_total_limit=0, checkpointing_rolling_steps=200)
        result = self.estimate()
        self.assertEqual(result["rolling"], 0)
        self.assertIn("Unlimited retention", str(result["notes"]))
        self.assertIsNone(result["standard"])
        self.assertTrue(result["partial"])

    def test_cached_model_metadata_only_and_legacy_step_interval(self):
        folder = self.root / "transformer"
        folder.mkdir()
        save_file({"attn.to_k.weight": np.zeros((20, 10)), "bias": np.zeros(10)}, folder / "model.safetensors")
        save_file({"attn.to_k.weight": np.zeros((20, 10), dtype=np.float16)}, folder / "model.fp16.safetensors")
        save_file({"vae": np.zeros(5)}, self.root / "other.safetensors")
        config = {
            "--pretrained_model_name_or_path": "team/test",
            "--model_family": "test",
            "--checkpointing_steps": 20,
            "--max_train_steps": 60,
        }
        model = SimpleNamespace(DEFAULT_LORA_TARGET=["to_k"], MODEL_SUBFOLDER="transformer")
        with (
            patch.object(worker_disk, "snapshot_download", return_value=self.root) as snapshot,
            patch.object(worker_disk.ModelRegistry, "get", return_value=model),
        ):
            full = WorkerDiskEstimator(config, self.root, self.root).estimate()
            snapshot.assert_called_once_with("team/test", revision="main", local_files_only=True)
            config.update(model_type="lora", lora_rank=2)
            adapter = WorkerDiskEstimator(config, self.root, self.root).estimate()
        self.assertEqual(full["trainable_parameters"], 210)
        self.assertEqual(adapter["trainable_parameters"], 60)
        self.assertEqual(adapter["standard"], 3)
        self.assertEqual(adapter["model_bytes"], sum(p.stat().st_size for p in self.root.rglob("*.safetensors")))

    def test_dataset_paths_are_not_staged_and_webshart_budget_is_separate(self):
        data = self.root / "data"
        data.mkdir()
        (data / "image").write_bytes(b"photo")
        (data / "link").symlink_to(self.root)
        loader = self.root / "datasets.json"
        loader.write_text(
            json.dumps(
                [
                    {"type": "local", "instance_data_dir": str(data)},
                    {"type": "local", "instance_data_dir": str(data)},
                    {"type": "local", "instance_data_dir": str(self.root.parent)},
                    {"type": "webshart", "webshart": {"shard_cache_gb": 0}},
                    {"type": "webshart", "webshart": {"repacked_cache_gb": 2}},
                    {"type": "webshart", "disabled": True},
                ]
            )
        )
        self.config["data_backend_config"] = str(loader)
        result = self.estimate(extra_gb=445)
        self.assertEqual(result["local_bytes"], 5)
        self.assertFalse(result["local_complete"])
        self.assertEqual(result["webshart_bytes"], 27 * 1024**3)
        self.assertIn("index", str(result["notes"]))
        self.assertEqual(result["extra_bytes"], 445 * GB)
        self.config["data_backend_config"] = json.loads(loader.read_text())[3:]
        self.assertEqual(result["buffer_bytes"], self.estimate(extra_gb=445)["buffer_bytes"])

    def test_preview_marks_slow_scans_partial_and_ignores_disabled_paths(self):
        self.config["data_backend_config"] = [
            {"instance_data_dir": str(self.root)},
            {"instance_data_dir": str(self.root.parent), "disabled": True},
        ]
        (self.root / "image").write_bytes(b"example")
        result = self.estimate()
        self.assertTrue(result["local_complete"])
        self.assertEqual(result["local_bytes"], 7)
        with patch.object(worker_dataset_copy.time, "monotonic", side_effect=[1, 3]):
            limited = self.estimate()
        self.assertFalse(limited["local_complete"])
        self.assertEqual(limited["disk_gb"], result["disk_gb"])

    def test_missing_model_and_worker_side_dataset_are_unknown(self):
        result = WorkerDiskEstimator({"data_backend_config": "remote.json"}, self.root, self.root).estimate()
        self.assertIsNone(result["model_bytes"])
        self.assertIsNone(result["trainable_parameters"])
        self.assertIn("on the worker", str(result["notes"]))
