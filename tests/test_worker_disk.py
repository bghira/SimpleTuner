import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, patch

import httpx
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

    def test_vast_reserves_the_largest_known_image_once_per_worker(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import (
            VAST_IMAGE_DISK_GB,
            VAST_LEGACY_IMAGE,
            VAST_WORKER_IMAGE,
        )

        self.assertEqual(VAST_IMAGE_DISK_GB[VAST_WORKER_IMAGE], 16)
        self.assertEqual(self.estimate()["container_bytes"], 0)
        with patch.dict(VAST_IMAGE_DISK_GB, {VAST_LEGACY_IMAGE: 12}):
            images = [VAST_LEGACY_IMAGE, VAST_WORKER_IMAGE, VAST_WORKER_IMAGE]
            estimate = self.estimate(vast_images=images)
            self.assertEqual(estimate["container_bytes"], 16 * GB)
            self.assertEqual(estimate["container_images"], sorted(set(images)))
            self.assertEqual(self.estimate(vast_images=[VAST_LEGACY_IMAGE])["container_bytes"], 12 * GB)

        unknown = self.estimate(vast_images=["unknown"])
        self.assertTrue(unknown["cache_partial"])
        self.assertIn("Unknown Vast image size", str(unknown["notes"]))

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

    def test_hdit_flat_transformer_and_manual_overrides(self):
        self.config.update(
            model_family="hdit_plus",
            pretrained_transformer_model_name_or_path=str(self.root),
            pretrained_transformer_subfolder="none",
        )
        seed = self.root / "model.safetensors"
        save_file({"layer.weight": np.zeros((4, 5))}, seed)
        estimator = WorkerDiskEstimator(self.config, self.root, self.root)
        result = estimator.estimate()
        self.assertEqual(result["model_bytes"], seed.stat().st_size)
        self.assertEqual(result["trainable_parameters"], 20)
        self.assertEqual(estimator.estimate(model_gb=2)["model_bytes"], 2 * GB)
        self.assertEqual(estimator.estimate(trainable_millions=4)["trainable_parameters"], 4_000_000)
        restricted = WorkerDiskEstimator(self.config, self.root, self.root / "datasets")
        self.assertIsNone(restricted.estimate()["model_bytes"])

    def test_hdit_hub_override_uses_flat_weights(self):
        api = self.mock_hub([("model.safetensors", GB), ("other/encoder.safetensors", GB)])
        api.parse_safetensors_file_metadata.return_value = SimpleNamespace(tensors={"w": SimpleNamespace(shape=[10, 5])})
        self.config.update(
            model_family="hdit_plus",
            pretrained_model_name_or_path="team/base",
            pretrained_transformer_model_name_or_path="team/seed",
            pretrained_transformer_subfolder="none",
        )
        result = WorkerDiskEstimator(self.config, self.root, self.root).estimate()
        api.parse_safetensors_file_metadata.assert_called_once_with(
            "team/seed", "model.safetensors", revision="commit", timeout=ANY
        )
        self.assertEqual(result["trainable_parameters"], 50)
        self.assertEqual(result["model_bytes"], GB)

    def test_hdit_incomplete_index_does_not_claim_a_partial_tensor_count(self):
        folder = self.root / "transformer"
        folder.mkdir()
        save_file({"w": np.zeros(10)}, folder / "one.safetensors")
        (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "one.safetensors", "b": "two.safetensors"}})
        )
        self.config.update(model_family="hdit_plus", pretrained_transformer_model_name_or_path=str(self.root))
        result = WorkerDiskEstimator(self.config, self.root, self.root).estimate()
        self.assertIsNone(result["trainable_parameters"])
        self.assertIsNone(result["model_bytes"])
        self.assertTrue(result["partial"])

    def test_hdit_worker_checkpoint_inventory(self):
        from fastapi import FastAPI

        from simpletuner.simpletuner_sdk.server.routes import datasets, training, workers
        from simpletuner.simpletuner_sdk.server.services import worker_checkpoint_service
        from simpletuner.simpletuner_sdk.server.services.cloud.storage import job_repository
        from simpletuner.worker_agent import WorkerAgent, WorkerConfig

        seed = self.root / "seed"
        folder = seed / "transformer"
        folder.mkdir(parents=True)
        for i in range(2):
            save_file({f"experts.{i}.weight": np.zeros((10, 20))}, folder / f"part{i}.safetensors")
        save_file({"other": np.zeros(10)}, seed / "unrelated.safetensors")
        self.config.update(
            model_family="hdit_plus",
            model_type="full",
            model_flavour="128px-edit-dca",
            pretrained_transformer_model_name_or_path=str(seed),
            pretrained_transformer_subfolder="transformer",
            use_ema=True,
        )
        rank = self.root / "node-0"
        rank.mkdir()
        (rank / "config.json").write_text(json.dumps({"--" + k: v for k, v in self.config.items()}))
        job = SimpleNamespace(
            job_id="test-job",
            started_at="start",
            provider="worker",
            metadata={"worker_id": "lead", "worker_ids": ["lead", "peer"], "config": self.config.copy()},
        )
        user = SimpleNamespace(id=42, has_permission=lambda _: False)
        store = self.enterContext(patch.object(training.training_service, "get_config_store")).return_value
        store.config_dir = self.root
        store.load_config.return_value = self.config, None
        self.enterContext(patch.object(datasets, "_dataset_browse_scope", return_value=(self.root / "datasets", False)))
        jobs = AsyncMock()
        jobs.get.return_value = jobs.get_checkpoint_source_job.return_value = job
        for module in (job_repository, worker_checkpoint_service):
            self.enterContext(patch.object(module, "get_job_repository", return_value=jobs))
        self.enterContext(patch.object(workers, "validate_worker_token", return_value=SimpleNamespace(worker_id="lead")))
        stream = workers.WorkerStream(None, model_inventory=True)
        self.enterContext(patch.dict(workers.worker_streams, {"lead": stream}))
        agent = WorkerAgent(WorkerConfig("http://test", "token", "lead"))
        self.enterContext(patch.object(agent, "_job_directory", return_value=rank))
        app = FastAPI()
        app.include_router(workers.router)
        inputs = training.WorkerDiskInputs(environment="edit")

        async def scenario():
            request = asyncio.create_task(training.estimate_worker_disk(inputs, user))
            event = await asyncio.wait_for(stream.get(), timeout=2)
            jobs.get_checkpoint_source_job.assert_awaited_once_with("edit", 42)
            self.assertEqual(event["type"], "job_checkpoints")
            self.assertNotIn(str(seed), json.dumps(event))
            client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
            with patch("simpletuner.worker_agent.httpx.AsyncClient", return_value=client):
                await agent._send_job_checkpoints(event)
            agent._job_directory.assert_called_once_with(job.job_id, 0)
            result = await request
            self.assertEqual(result["model_bytes"], sum(p.stat().st_size for p in folder.iterdir()))
            self.assertEqual(result["trainable_parameters"], 400)
            self.assertEqual(result["checkpoint_bytes"], 400 * 16)
            self.assertGreater(result["output_peak_bytes"], result["checkpoint_bytes"])
            self.assertNotIn(str(seed), json.dumps(result))
            stream.model_inventory = False
            legacy = await training.estimate_worker_disk(inputs, user)
            self.assertIsNone(legacy["model_bytes"])
            self.assertIn("Update the lead worker", str(legacy["notes"]))
            self.config["pretrained_transformer_model_name_or_path"] = str(self.root / "new-seed")
            changed = await training.estimate_worker_disk(inputs, user)
            self.assertIsNone(changed["trainable_parameters"])
            self.assertNotIn("Update the lead worker", str(changed["notes"]))
            self.assertTrue(stream.empty())

        asyncio.run(scenario())

    def test_uncached_cosmos_lokr_reads_managed_preset_and_only_transformer_headers(self):
        settings = {
            "algo": "lokr",
            "linear_dim": 10000,
            "factor": 4,
            "full_matrix": True,
            "apply_preset": {"target_module": ["Attention"], "module_algo_map": {"Attention": {"factor": 25}}},
        }
        (self.root / "lycoris_config.json").write_text(json.dumps(settings))
        config = {
            "model_family": "cosmos",
            "model_flavour": "2b",
            "model_type": "lora",
            "lora_type": "lycoris",
            "lycoris_config": "lycoris_config.json",
            "max_train_steps": 100,
            "data_backend_config": [],
        }
        repo = "nvidia/Cosmos-Predict2-2B-Text2Image"
        transformer = "transformer/diffusion_pytorch_model.safetensors"
        weights = [
            ("text_encoder/model-00001-of-00002.safetensors", 4998369496),
            ("text_encoder/model-00002-of-00002.safetensors", 4731237808),
            (transformer, 3912877104),
            ("vae/diffusion_pytorch_model.safetensors", 507591892),
            ("transformer/config.json", 512),
        ]
        projections = {
            f"transformer_blocks.{layer}.attn{attention}.{target}.weight": SimpleNamespace(
                shape=[2048, 1024 if attention == 2 and target in ("to_k", "to_v") else 2048]
            )
            for layer in range(28)
            for attention in (1, 2)
            for target in ("to_k", "to_q", "to_v", "to_out.0")
        }
        projections["transformer_blocks.0.ff.net.2.weight"] = SimpleNamespace(shape=[2048, 8192])
        api = self.mock_hub(weights)
        api.parse_safetensors_file_metadata.return_value = SimpleNamespace(tensors=projections)
        from simpletuner.simpletuner_sdk.server.routes import datasets
        from simpletuner.simpletuner_sdk.server.services.cloud import credential_resolver

        with (
            patch.object(credential_resolver, "get_credential_resolver") as resolver,
            patch.object(datasets, "_dataset_browse_scope", return_value=(self.root, False)),
        ):
            login = resolver.return_value.get_worker_hf_token = AsyncMock(return_value="personal")
            store = SimpleNamespace(config_dir=self.root)
            result = asyncio.run(worker_disk.estimate_disk(config, store, {}, SimpleNamespace(id=42)))
            login.assert_awaited_once_with(42)
        worker_disk.HfApi.assert_called_once_with(token="personal")
        api.model_info.assert_called_once_with(repo, revision="main", files_metadata=True, timeout=3)
        api.parse_safetensors_file_metadata.assert_called_once_with(repo, transformer, revision="commit", timeout=ANY)
        self.assertEqual(result["mode"], "LyCORIS LoKr")
        self.assertEqual(result["model_bytes"], 14150076300)
        self.assertEqual(result["trainable_parameters"], 3268608)
        self.assertEqual(result["checkpoint_bytes"], 26148864)
        self.assertEqual(result["output_peak_bytes"], 6537216)
        self.assertEqual(result["disk_gb"], 17)
        self.assertFalse(result["partial"])
        self.assertIn("step 100", str(result["notes"]))
        self.assertNotIn("personal", json.dumps(result))

    def test_vast_launch_compares_each_allocation_against_copy_and_resume_estimates(self):
        from simpletuner.simpletuner_sdk.server.services.cloud import worker_costs

        def worker(name, requested=None, label=None, provider="vast"):
            return SimpleNamespace(
                worker_id=name,
                name=name,
                provider=provider,
                vast_rental={"filters": {"disk_gb": requested}},
                labels={"vast_disk_gb": label} if label else {},
            )

        hosts = [
            worker("live", requested=100),
            worker("equal", requested=30),
            worker("pool", label="50"),
            worker("unknown"),
            worker("other", provider="worker"),
        ]
        hosts[0].user_id = 7
        hosts[0].vast_rental.update(volume_id=12, volume_data=True)
        estimate = dict(
            disk_gb=30, resume_disk_gb=40, copy=dict(disk_gb=50, resume_disk_gb=60), partial=False, cache_partial=True
        )
        with (
            patch.object(worker_disk, "estimate_disk", return_value=estimate),
            patch.object(worker_costs, "worker_costs", return_value={"live": SimpleNamespace(disk_gb=25.5)}) as costs,
        ):
            disk = asyncio.run(worker_disk.estimate_launch_disk({}, None, hosts, SimpleNamespace(id=7)))
        costs.assert_awaited_once_with(hosts[:-1], 7)
        self.assertEqual(len(disk["warnings"]), 1)
        self.assertIn("live has 25.5 GB allocated. Estimated disk use is at least 30 GB", disk["warnings"][0])
        self.assertEqual(len(disk["resume_warnings"]), 2)
        self.assertEqual(len(disk["copy"]["warnings"]), 2)
        self.assertEqual(len(disk["copy"]["resume_warnings"]), 3)
        self.assertIn("pool has 50 GB requested", disk["copy"]["resume_warnings"][-1])
        self.assertIsNone(disk["allocations"][-1]["gb"])
        self.assertEqual([a["volume_id"] for a in disk["allocations"]], [12, None, None, None])

    def test_marketplace_includes_container_before_rounding_cosmos_estimate(self):
        from simpletuner.simpletuner_sdk.server.routes import datasets, training
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_client import VAST_WORKER_IMAGE

        with (
            patch.object(training.training_service, "get_config_store") as store,
            patch.object(datasets, "_dataset_browse_scope", return_value=(self.root, False)),
        ):
            store.return_value.get_active_config.return_value = "cosmos2"
            store.return_value.config_dir = self.root
            store.return_value.load_config.return_value = (
                dict(model_family="cosmos", model_type="lora", max_train_steps=100, data_backend_config=[]),
                None,
            )
            inputs = training.WorkerDiskInputs(provider="vast", model_gb=14.1500763, trainable_millions=3.268608)
            estimate = asyncio.run(training.estimate_worker_disk(inputs, SimpleNamespace(id=42)))

        self.assertEqual(estimate["environment"], "cosmos2")
        self.assertEqual(estimate["container_images"], [VAST_WORKER_IMAGE])
        self.assertEqual(estimate["container_bytes"], 16 * GB)
        self.assertEqual(estimate["disk_gb"], 35)

    def test_marketplace_does_not_substitute_the_active_config_for_a_missing_environment(self):
        from fastapi import HTTPException

        from simpletuner.simpletuner_sdk.server.routes import training

        with patch.object(training.training_service, "get_config_store") as store:
            store.return_value.load_config.side_effect = FileNotFoundError
            inputs = training.WorkerDiskInputs(provider="vast", environment="deleted-config")
            with self.assertRaises(HTTPException) as error:
                asyncio.run(training.estimate_worker_disk(inputs, SimpleNamespace(id=42)))
            self.assertEqual(error.exception.status_code, 404)
            store.return_value.load_config.assert_called_once_with("deleted-config")
            store.return_value.get_active_config.assert_not_called()

    def test_marketplace_requires_environment_names_instead_of_paths(self):
        from pydantic import ValidationError

        from simpletuner.simpletuner_sdk.server.routes.training import WorkerDiskInputs

        for name in ("", " ", "..", "../other", "/other", "other.json"):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                WorkerDiskInputs(environment=name)

    def mock_hub(self, weights):
        self.enterContext(patch.object(worker_disk.constants, "HF_HUB_OFFLINE", False))
        self.enterContext(
            patch.object(worker_disk, "snapshot_download", side_effect=worker_disk.LocalEntryNotFoundError("Not cached"))
        )
        api = self.enterContext(patch.object(worker_disk, "HfApi")).return_value
        api.model_info.return_value = SimpleNamespace(
            sha="commit", siblings=[SimpleNamespace(rfilename=name, size=size) for name, size in weights]
        )
        return api

    def test_encoder_only_cache_uses_hub_components_and_skips_merged_duplicate(self):
        folder = self.root / "text_encoder"
        folder.mkdir()
        save_file({"encoder": np.zeros(10)}, folder / "model.safetensors")
        api = self.mock_hub(
            [("text_encoder/model.safetensors", GB), ("unet/model.safetensors", GB), ("all.safetensors", 2 * GB)]
        )
        worker_disk.snapshot_download.side_effect = None
        worker_disk.snapshot_download.return_value = self.root
        api.parse_safetensors_file_metadata.return_value = SimpleNamespace(
            tensors={"block.weight": SimpleNamespace(shape=[10, 20])}
        )
        self.config.update(model_family="sdxl", pretrained_model_name_or_path="team/repo")
        result = WorkerDiskEstimator(self.config, self.root, self.root).estimate()
        self.assertEqual(result["model_bytes"], 2 * GB)
        self.assertEqual(result["trainable_parameters"], 200)

    def test_hub_shards_and_manual_size_override(self):
        api = self.mock_hub([("unet/a.safetensors", 120), ("unet/b.safetensors", 120)])
        api.parse_safetensors_file_metadata.side_effect = [
            SimpleNamespace(tensors={f"block.{i}.to_k.weight": SimpleNamespace(shape=[20, 10])}) for i in range(2)
        ]
        self.config.update(model_family="sdxl", pretrained_model_name_or_path="team/repo", model_type="lora", lora_rank=2)
        result = WorkerDiskEstimator(self.config, self.root, self.root).estimate(model_gb=2)
        worker_disk.HfApi.assert_called_once_with(token=False)
        self.assertEqual(result["trainable_parameters"], 120)
        self.assertEqual(result["model_bytes"], 2 * GB)

    def test_gated_or_timed_out_headers_preserve_file_budget_without_partial_tensor_counts(self):
        api = self.mock_hub([("unet/a.safetensors", GB), ("unet/b.safetensors", GB)])
        self.config.update(model_family="sdxl", pretrained_model_name_or_path="team/repo", model_type="lora")
        for error in (
            worker_disk.GatedRepoError(
                "Restricted", response=httpx.Response(403, request=httpx.Request("GET", "https://example.test"))
            ),
            TimeoutError(),
        ):
            api.parse_safetensors_file_metadata.side_effect = [
                SimpleNamespace(tensors={"to_k.weight": SimpleNamespace(shape=[20, 10])}),
                error,
            ]
            result = WorkerDiskEstimator(self.config, self.root, self.root).estimate()
            self.assertTrue(result["partial"])
            self.assertIsNone(result["trainable_parameters"])
            self.assertIsNone(result["output_peak_bytes"])
            self.assertEqual(result["model_bytes"], 2 * GB)
            self.assertEqual(result["disk_gb"], 3)

    def test_offline_and_manual_estimates_skip_the_hub(self):
        self.config.update(model_family="cosmos", model_flavour="2b")
        self.mock_hub([])
        self.estimate()
        worker_disk.snapshot_download.assert_not_called()
        with patch.object(worker_disk.constants, "HF_HUB_OFFLINE", True):
            self.assertTrue(WorkerDiskEstimator(self.config, self.root, self.root).estimate()["partial"])
        worker_disk.HfApi.assert_not_called()

    def test_cosmos_hub_download_preparation_and_local_embedding_budget(self):
        dataset = {
            "type": "huggingface",
            "dataset_name": "team/photos",
            "huggingface": {"dataset_config": "photos", "split": "train"},
            "resolution": 512,
            "caption_strategy": "instanceprompt",
            "instance_prompt": "a photo",
            "repeats": 10,
        }
        self.config.update(
            model_family="cosmos",
            validation_prompt="day",
            validation_negative_prompt="night",
            validation_disable_unconditional=True,
            data_backend_config=[dataset, {"id": "text", "type": "local", "dataset_type": "text_embeds"}],
        )
        data = {
            "size": {
                "configs": [{"config": "photos", "num_bytes_original_files": 2838062, "num_bytes_memory": 2839934}],
                "splits": [
                    {"config": "photos", "split": "test", "num_rows": 100},
                    {"config": "photos", "split": "train", "num_rows": 26},
                ],
            }
        }
        with (
            patch.object(worker_disk.constants, "HF_HUB_OFFLINE", False),
            patch.object(worker_disk.constants, "ENDPOINT", "https://huggingface.co"),
            patch.object(
                httpx,
                "get",
                return_value=httpx.Response(200, json=data, request=httpx.Request("GET", "https://example.test")),
            ) as get,
        ):
            result = self.estimate()
            get.assert_called_once_with(
                "https://datasets-server.huggingface.co/size", params={"dataset": "team/photos"}, timeout=ANY
            )
            self.assertEqual(result["dataset_bytes"], 5677996)
            self.assertEqual(result["vae_cache_samples"], 26)
            self.assertEqual(result["vae_cache_bytes"], 26 * 64 * 64 * 16 * 2)
            self.assertEqual(result["text_cache_prompts"], 1)
            self.assertEqual(result["text_cache_extra"], 3)
            self.assertEqual(result["text_cache_bytes"], 4 * 512 * 1024 * 2)
            self.assertFalse(result["cache_partial"])
            dataset["huggingface"]["streaming"] = True
            streaming = self.estimate()
            self.assertEqual(streaming["dataset_bytes"], 0)
            self.assertEqual(streaming["vae_cache_bytes"], result["vae_cache_bytes"])
            for estimate in (result, streaming):
                subtotal = sum(
                    estimate[key]
                    for key in ("model_bytes", "output_peak_bytes", "dataset_bytes", "vae_cache_bytes", "text_cache_bytes")
                )
                self.assertEqual(estimate["buffer_bytes"], (subtotal * 15 + 99) // 100)
                self.assertEqual(estimate["disk_gb"], (subtotal + estimate["buffer_bytes"] + GB - 1) // GB)
            get.side_effect = httpx.ReadTimeout("slow")
            dataset["huggingface"]["streaming"] = False
            partial = self.estimate()
            self.assertTrue(partial["cache_partial"])
            self.assertEqual(partial["text_cache_bytes"], result["text_cache_bytes"])
            self.assertEqual(partial["model_bytes"], result["model_bytes"])

    def test_local_cache_counts_media_and_budgets_copy_separately(self):
        photos = self.root / "photos"
        photos.mkdir()
        (photos / "one.png").write_bytes(b"photo")
        (photos / "one.txt").write_text("caption")
        (photos / "two.jpg").write_bytes(b"photo")
        dataset = {
            "type": "local",
            "instance_data_dir": str(photos),
            "resolution": 1,
            "resolution_type": "area",
            "vae_cache_ondemand": True,
        }
        self.config.update(
            model_family="sdxl",
            data_backend_config=[dataset],
            vae_dtype="fp32",
            caption_dropout_probability=0,
            validation_disable_unconditional=True,
        )
        result = self.estimate()
        self.assertEqual(result["vae_cache_bytes"], 2 * 125 * 125 * 4 * 4)
        self.assertEqual(result["text_cache_bytes"], 2 * (77 * 2048 + 1280) * 2)
        self.assertEqual(result["copy"]["bytes"], 17)
        self.assertEqual(result["dataset_bytes"], 0)
        self.assertGreater(result["copy"]["buffer_bytes"], result["buffer_bytes"])
        self.config.update(vae_cache_disable=True, text_cache_disable=True)
        disabled = self.estimate()
        self.assertEqual(disabled["text_cache_bytes"] + disabled["vae_cache_bytes"], 0)
        self.assertLess(disabled["buffer_bytes"], result["buffer_bytes"])

    def test_remote_and_memory_cache_destinations_do_not_charge_worker_disk(self):
        self.config.update(
            model_family="flux",
            data_backend_config=[
                {"type": "local", "instance_data_dir": "worker-only", "image_embeds": "r2", "text_embeds": "ram"},
                {"id": "r2", "dataset_type": "image_embeds", "type": "aws"},
                {"id": "ram", "dataset_type": "text_embeds", "type": "memory", "default": True},
                {"type": "huggingface", "dataset_name": "team/unused", "disabled": True},
            ],
        )
        with patch.object(httpx, "get") as get:
            result = self.estimate()
            get.assert_not_called()
        self.assertEqual(result["text_cache_bytes"] + result["vae_cache_bytes"] + result["dataset_bytes"], 0)
        self.assertFalse(result["cache_partial"])

    def test_missing_webshart_disk_inventory_warns_once_per_estimate(self):
        self.config["data_backend_config"] = [
            {"id": name, "type": "webshart", "source": f"team/{name}", "webshart": {"shard_cache_gb": size}}
            for name, size in (("photos", 1), ("drawings", 2))
        ]
        with patch.dict("sys.modules", webshart=SimpleNamespace()):
            for _ in range(2):
                result = self.estimate()
                self.assertEqual(sum("DiskInventory" in note for note in result["notes"]), 1)
                self.assertTrue(result["cache_partial"])
                self.assertEqual(result["webshart_bytes"], 3 * 1024**3)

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
