"""Tests for remote worker training job execution."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import unittest
import uuid
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import httpx

from simpletuner.worker_agent import WorkerAgent, WorkerConfig
from simpletuner.worker_protocol import GPU_CIRCUIT_BREAKER_ENABLED_ENV, GPU_SLOWDOWN_POLLS_ENV, WORKER_LOG_TAIL_SIZE


class WorkerAgentJobStartTestCase(unittest.IsolatedAsyncioTestCase):
    """Test worker job configuration handoff to the training process."""

    def test_worker_dataset_copy_preserves_s3_connection_without_authentication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            dataloader = root / "datasets.json"
            aws_config = root / "aws-config"
            aws_credentials = root / "aws-credentials"
            aws_credentials.write_text(
                "[default]\naws_access_key_id = profile-access\naws_secret_access_key = profile-secret\n"
            )
            config.write_text(json.dumps({"data_backend_config": str(dataloader)}))
            datasets = [
                {
                    "id": "remote",
                    "type": "webshart",
                    "source": "s3://images/prefix",
                    "aws_access_key_id": "private-access",
                    "aws_secret_access_key": "private-secret",
                },
                {"id": "other", "type": "webshart", "source": "org/dataset"},
            ]
            dataloader.write_text(json.dumps(datasets))
            with patch.dict(
                "os.environ",
                {
                    "AWS_CONFIG_FILE": str(aws_config),
                    "AWS_SHARED_CREDENTIALS_FILE": str(aws_credentials),
                    "AWS_ENDPOINT_URL_S3": "https://storage.example",
                    "AWS_DEFAULT_REGION": "us-east-2",
                },
                clear=True,
            ):
                exported = WorkerAgent._read_dataset_config(config)

            self.assertEqual(
                exported,
                [
                    {
                        "id": "remote",
                        "type": "webshart",
                        "source": "s3://images/prefix",
                        "aws_endpoint_url": "https://storage.example",
                        "aws_region_name": "us-east-2",
                    },
                    datasets[1],
                ],
            )
            self.assertEqual(json.loads(dataloader.read_text()), datasets)

    async def test_browse_completed_job_uses_rank_zero_config_and_skips_temporary_files(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        job_id = "completed-group"
        job_dir = root / f"simpletuner_job_{job_id}"
        output_dir = root / "worker-output"
        checkpoint = output_dir / "checkpoint-100"
        shard = checkpoint / "shards"
        shard.mkdir(parents=True)
        (shard / "state.bin").write_bytes(b"shard")
        (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
        (checkpoint / "outside").symlink_to(root)
        (output_dir / "checkpoint-200-tmp").mkdir()
        (output_dir / "checkpoint-300").symlink_to(checkpoint, target_is_directory=True)
        (job_dir / "node-0").mkdir(parents=True)
        (job_dir / "node-0" / "config.json").write_text(json.dumps({"--output_dir": str(output_dir)}))
        (job_dir / "config.json").write_text(json.dumps({"output_dir": str(root / "wrong-output")}))
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example.com", "test-token", "lead"))
        response = Mock(status_code=200)
        client = AsyncMock()
        client.__aenter__.return_value.post.return_value = response
        with (
            patch.object(agent, "_job_directory", side_effect=lambda job, rank: root / f"simpletuner_job_{job}/node-{rank}"),
            patch("simpletuner.worker_agent.httpx.AsyncClient", return_value=client),
        ):
            await agent._send_job_checkpoints({"job_id": job_id, "request_id": "request", "distributed": True})

        post = client.__aenter__.return_value.post
        self.assertTrue(post.call_args.args[0].endswith(f"/api/workers/job/{job_id}/checkpoints"))
        self.assertEqual(post.call_args.kwargs["headers"], {"X-Worker-Token": "test-token"})
        [result] = post.call_args.kwargs["json"]["checkpoints"]
        self.assertEqual(result["path"], str(checkpoint.resolve()))
        self.assertEqual(result["step"], 100)
        self.assertEqual(result["size_bytes"], 12)
        self.assertEqual(result["files"], ["adapter_model.safetensors", "shards/state.bin"])
        self.assertEqual(result["file_count"], 2)

    async def test_checkpoint_gallery_reads_completed_rank_zero_and_rejects_external_asset(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        rank_zero = root / "node-0"
        rank_zero.mkdir()
        output_dir = root / "output"
        assets = output_dir / "checkpoint-100" / "assets"
        assets.mkdir(parents=True)
        for index in range(6):
            (assets / f"{index}.png").write_bytes(b"image")
        (root / "external.png").write_bytes(b"private")
        (assets / "external.png").symlink_to(root / "external.png")
        (rank_zero / "config.json").write_text(json.dumps({"--output_dir": str(output_dir)}))
        (root / "config.json").write_text(json.dumps({"--output_dir": str(root / "wrong-output")}))
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example.com", "test-token", "lead"))
        client = AsyncMock()
        post = client.__aenter__.return_value.post
        post.return_value = Mock(status_code=200)
        event = {
            "job_id": "completed-group",
            "request_id": "request",
            "distributed": True,
            "checkpoint_name": "checkpoint-100",
        }
        with (
            patch.object(agent, "_job_directory", side_effect=lambda job, rank: root / f"node-{rank}"),
            patch("simpletuner.worker_agent.httpx.AsyncClient", return_value=client),
        ):
            await agent._send_checkpoint_gallery({**event, "offset": 4, "limit": 4, "images_only": False})
            self.assertTrue(post.call_args.args[0].endswith("/job/completed-group/checkpoint-gallery"))
            page = post.call_args.kwargs["json"]["page"]
            self.assertEqual([asset["name"] for asset in page["assets"]], ["4.png", "5.png"])
            self.assertIsNone(page["next_offset"])
            await agent._send_checkpoint_gallery({**event, "name": "5.png", "offset": 0})
            self.assertEqual(post.call_args.kwargs["json"]["chunk"]["data"], "aW1hZ2U=")
            await agent._send_checkpoint_gallery({**event, "name": "external.png", "offset": 0})
            self.assertIsNone(post.call_args.kwargs["json"]["chunk"])

    def test_checkpoint_listing_validates_full_model_component_weights(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        config = root / "config.json"
        config.write_text(json.dumps({"output_dir": str(root)}))
        for step, weight_file, has_state in (
            (100, "transformer/diffusion_pytorch_model.safetensors", True),
            (200, "unet/diffusion_pytorch_model.safetensors", True),
            (300, "transformer_ema/diffusion_pytorch_model.safetensors", True),
            (400, "transformer/diffusion_pytorch_model.safetensors", False),
            (500, "adapter_model.safetensors", True),
        ):
            checkpoint = root / f"checkpoint-{step}"
            weights = checkpoint / weight_file
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"model")
            if has_state:
                (checkpoint / "training_state.json").write_text(json.dumps({"global_step": step}))

        result = {item["step"]: item["validation"] for item in WorkerAgent._read_job_checkpoints(config)}

        self.assertEqual(result[100], {"valid": True, "error": None})
        self.assertEqual(result[200], {"valid": True, "error": None})
        self.assertFalse(result[300]["valid"])
        self.assertIn("missing model or adapter weight files", result[300]["error"])
        self.assertFalse(result[400]["valid"])
        self.assertIn("training_state.json", result[400]["error"])
        self.assertEqual(result[500], {"valid": True, "error": None})

    def test_worker_config_has_no_kubeflow_runtime_fields(self) -> None:
        """Verify Kubernetes integration does not change Worker configuration."""
        self.assertNotIn("provider", WorkerConfig.__dataclass_fields__)
        self.assertNotIn("bound_job_id", WorkerConfig.__dataclass_fields__)

    async def test_start_job_uses_json_config_path(self) -> None:
        """Verify the training process receives the dispatched JSON config."""
        job_id = f"test-{uuid.uuid4().hex}"
        config = {
            "hf_dataset_token_names": ["transfer"],
            "model_family": "sdxl",
            "data_backend_config": "/worker/config/dataloader.json",
            "output_dir": "/worker/output",
        }
        event = {
            "type": "job_submit",
            "job_id": job_id,
            "provider": "kubeflow",
            "config": config,
            "dataset_token_env": {"SIMPLETUNER_HF_TOKEN_TRANSFER": "test-seat", "PATH": "invalid"},
            "dataloader": None,
            "upload_endpoint": "/api/cloud/storage",
            "upload_token": "test-upload-token",
        }
        agent = WorkerAgent(
            WorkerConfig(
                orchestrator_url="https://orchestrator.example.com",
                worker_token="test-token",
                name="test-worker",
                persistent=True,
            )
        )
        job_dir = Path(f"/tmp/simpletuner_job_{job_id}")
        process = AsyncMock()

        def close_background_coroutine(coroutine):
            """Close the mocked monitor coroutine to avoid leaking it.

            Args:
                coroutine: Monitor coroutine created by the worker.

            Returns:
                A mock task placeholder.
            """
            coroutine.close()
            return Mock()

        try:
            with (
                patch.object(agent, "_report_job_status", new=AsyncMock()) as report_status,
                patch(
                    "simpletuner.worker_agent.asyncio.create_subprocess_exec",
                    new_callable=AsyncMock,
                    return_value=process,
                ) as create_process,
                patch("simpletuner.worker_agent.asyncio.create_task", side_effect=close_background_coroutine),
            ):
                await agent._start_job(event)

            config_path = job_dir / "config.json"
            launched = create_process.call_args.kwargs["env"]
            self.assertEqual(launched["SIMPLETUNER_HF_TOKEN_TRANSFER"], "test-seat")
            self.assertNotEqual(launched["PATH"], "invalid")
            self.assertNotIn("test-seat", config_path.read_text())
            self.assertNotIn("dataset_token_env", agent.current_job)
            from simpletuner.train import _build_signal_consumer

            signal_file = create_process.call_args.kwargs["env"]["SIMPLETUNER_ACCELERATE_SIGNAL_FILE"]
            checkpoint = _build_signal_consumer(signal_file, "manual_checkpoint")
            validation = _build_signal_consumer(signal_file, "manual_validation")

            def packet(job, action):
                return "data: " + json.dumps({"type": "job_manual_action", "job_id": job, "action": action})

            with patch.object(agent, "_is_process_running", return_value=True):
                await agent._handle_sse_line(packet("finished-job", "checkpoint"))
                self.assertFalse(checkpoint())
                await agent._handle_sse_line(packet(job_id, "validation"))
                await agent._handle_sse_line(packet(job_id, "validation"))
                self.assertFalse(checkpoint())
                self.assertTrue(validation())
                self.assertTrue(validation())
                self.assertFalse(validation())
            self.assertEqual(json.loads(config_path.read_text(encoding="utf-8")), config)

            command = create_process.await_args.args
            process_env = create_process.await_args.kwargs["env"]
            self.assertEqual(command, (sys.executable, "-m", "simpletuner.train"))
            self.assertEqual(process_env["CONFIG_PATH"], str(config_path))
            self.assertEqual(process_env["SIMPLETUNER_JOB_ID"], job_id)
            self.assertEqual(
                process_env["SIMPLETUNER_WORKER_STATUS_URL"],
                f"https://orchestrator.example.com/api/workers/job/{job_id}/status",
            )
            self.assertEqual(process_env["SIMPLETUNER_CONFIG_BACKEND"], "json")
            self.assertEqual(process_env["SIMPLETUNER_UPLOAD_TOKEN"], "test-upload-token")
            report_status.assert_awaited_once_with("starting")
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    def test_snapshot_keeps_worker_paths_and_rejects_invalid_managed_json(self):
        from simpletuner.simpletuner_sdk.server.services.worker_config import resolve_worker_config_snapshot

        root = Path(self.enterContext(TemporaryDirectory()))
        managed = root / "configs"
        managed.mkdir()
        external = root / "external.json"
        external.write_text('{"private":true}')
        (managed / "link.json").symlink_to(external)
        config = {"lora_type": "lycoris", "lycoris_config": "link.json", "user_prompt_library": "/worker/prompts.json"}
        self.assertEqual(resolve_worker_config_snapshot(config, managed), (config, None))
        config["lycoris_config"] = str(managed / "adapter.json")
        for value in ("[]", "invalid"):
            (managed / "adapter.json").write_text(value)
            with self.assertRaisesRegex(ValueError, "lycoris_config"):
                resolve_worker_config_snapshot(config, managed)

    def test_worker_snapshot_reads_lycoris_config_only_when_selected(self):
        from simpletuner.simpletuner_sdk.server.services.worker_config import resolve_worker_config_snapshot

        root = Path(self.enterContext(TemporaryDirectory()))
        missing = str(root / "lycoris_config.json")
        for selection in ({}, {"--lora_type": "standard"}):
            snapshot, _ = resolve_worker_config_snapshot({**selection, "--lycoris_config": missing}, root)
            self.assertNotIn("lycoris_config", snapshot)
        with self.assertRaisesRegex(ValueError, "Missing managed lycoris_config file"):
            resolve_worker_config_snapshot({"lora_type": "lycoris", "lycoris_config": missing}, root)

    async def test_start_job_materializes_dataloader_json(self) -> None:
        """Verify dispatched dataset content becomes the active config path."""
        for provider in ("kubeflow", "worker"):
            with self.subTest(provider=provider):
                await self._check_dataset_snapshot(provider)

    async def _check_dataset_snapshot(self, provider: str) -> None:
        job_id = f"test-{uuid.uuid4().hex}"
        event = {
            "type": "job_submit",
            "job_id": job_id,
            "provider": provider,
            "config": {"model_family": "sdxl", "--data_backend_config": "superseded.json"},
            "dataloader": [{"id": "dataset", "type": "local"}],
            "upload_endpoint": "/api/cloud/storage",
        }
        from simpletuner.simpletuner_sdk.server.services.worker_config import resolve_worker_config_snapshot

        root = Path(self.enterContext(TemporaryDirectory()))
        adapter = root / "adapter.json"
        adapter.write_text('{"algo":"lokr"}')
        (root / "ds.json").write_text('{"zero_optimization":{"stage":2}}')
        source = {
            "--lora_type": "lycoris",
            "--lycoris_config": str(adapter),
            "user_prompt_library": {"a": "Hello"},
            "deepspeed_config": "ds.json",
        }
        snapshot, _ = resolve_worker_config_snapshot(source, root)
        event["config"].update(snapshot)
        adapter.write_text('{"algo":"changed"}')
        self.assertEqual(source["--lycoris_config"], str(adapter))
        agent = WorkerAgent(
            WorkerConfig(
                orchestrator_url="https://orchestrator.example.com",
                worker_token="test-token",
                name="test-worker",
                persistent=True,
            )
        )
        job_dir = Path(f"/tmp/simpletuner_job_{job_id}")

        def close_background_coroutine(coroutine):
            """Close a mocked monitor coroutine.

            Args:
                coroutine: Monitor coroutine created by the Worker.

            Returns:
                Mock task placeholder.
            """
            coroutine.close()
            return Mock()

        try:
            with (
                patch.object(agent, "_report_job_status", new=AsyncMock()),
                patch("simpletuner.worker_agent.subprocess.Popen"),
                patch(
                    "simpletuner.worker_agent.asyncio.create_subprocess_exec",
                    new_callable=AsyncMock,
                    return_value=AsyncMock(),
                ),
                patch("simpletuner.worker_agent.asyncio.create_task", side_effect=close_background_coroutine),
            ):
                await agent._start_job(event)

            dataloader_path = job_dir / "dataloader.json"
            written_config = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(dataloader_path.read_text(encoding="utf-8")), event["dataloader"])
            self.assertEqual(written_config["data_backend_config"], str(dataloader_path))
            self.assertEqual(snapshot["lycoris_config"], {"algo": "lokr"})
            self.assertEqual(written_config["lora_type"], "lycoris")
            for key in ("lycoris_config", "user_prompt_library", "deepspeed_config"):
                path = Path(written_config[key])
                self.assertEqual(path.parent, job_dir)
                self.assertEqual(json.loads(path.read_text()), snapshot[key])
            self.assertEqual(agent._read_dataset_config(agent._job_config_path), event["dataloader"])
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    async def test_replay_filters_worker_controls_after_input_verification(self):
        from simpletuner.helpers.configuration.json_file import normalize_args

        root = Path(self.enterContext(TemporaryDirectory()))
        config = {
            "model_family": "sdxl",
            "output_dir": str(root / "output"),
            "vast_image_tag": "example",
            "--delete_stopped": True,
        }
        original = {"dataloader": [{"id": "images"}]}
        WorkerAgent._prepare_replay_inputs(original, config.copy(), root)
        event = {
            "job_id": "retry",
            "provider": "worker",
            "config": config,
            "dataloader": original["dataloader"],
            "replay_input": original["launch_input"],
            "replay_output_nonce": "1" * 32,
            "upload_endpoint": "/upload",
        }
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example.com", "token", "worker"))
        with (
            patch.object(agent, "_job_directory", return_value=root),
            patch.object(agent, "_report_job_status", new=AsyncMock()),
            patch("simpletuner.worker_agent.subprocess.Popen"),
            patch("simpletuner.worker_agent.asyncio.create_task", side_effect=lambda coro: coro.close()),
        ):
            await agent._start_job(event)

        args = normalize_args(json.loads(agent._job_config_path.read_text()))
        self.assertIn("--model_family=sdxl", args)
        self.assertNotIn("--vast_image_tag=example", args)
        self.assertNotIn("--delete_stopped", args)
        self.assertEqual(config["vast_image_tag"], "example")

    async def test_download_token_only_reaches_the_training_environment(self):
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example.com", "token", "worker"))
        job_id = f"test-{uuid.uuid4().hex}"
        job_dir = Path(f"/tmp/simpletuner_job_{job_id}")
        self.addCleanup(shutil.rmtree, job_dir, ignore_errors=True)
        event = {
            "job_id": job_id,
            "provider": "worker",
            "hf_token": "fixture-download",
            "output_credentials": {
                "SIMPLETUNER_OUTPUT_ACCESS_KEY": "fixture-key",
                "SIMPLETUNER_OUTPUT_SECRET_KEY": "fixture-secret",
            },
            "config": {"model_family": "cosmos2"},
            "upload_endpoint": "/upload",
        }
        with (
            patch.dict(os.environ, {"HF_TOKEN": "worker-default"}),
            patch.object(agent, "_report_job_status", new=AsyncMock()),
            patch("simpletuner.worker_agent.subprocess.Popen") as popen,
            patch("simpletuner.worker_agent.asyncio.create_task", side_effect=lambda coro: coro.close()),
            patch("simpletuner.worker_agent.logger") as logs,
        ):
            await agent._handle_sse_line("data: " + json.dumps({"type": "job_submit", **event}))
            self.assertEqual(os.environ["HF_TOKEN"], "worker-default")
        self.assertEqual(popen.call_args.kwargs["env"]["HF_TOKEN"], "fixture-download")
        self.assertEqual(popen.call_args.kwargs["env"]["SIMPLETUNER_OUTPUT_ACCESS_KEY"], "fixture-key")
        self.assertEqual(popen.call_args.kwargs["env"]["SIMPLETUNER_OUTPUT_SECRET_KEY"], "fixture-secret")
        for destination in (popen.call_args.args, agent.current_job, (job_dir / "config.json").read_text(), logs.mock_calls):
            self.assertNotIn("fixture-secret", repr(destination))
        self.assertNotIn("fixture-download", repr(popen.call_args.args))
        self.assertNotIn("fixture-download", repr(agent.current_job))
        self.assertNotIn("fixture-download", (job_dir / "config.json").read_text())
        self.assertNotIn("fixture-download", repr(logs.mock_calls))

    async def test_worker_gpu_ids_limit_visibility_and_single_node_processes(self):
        for ids in ([1], [2, 0]):
            with self.subTest(ids=ids):
                agent = WorkerAgent(WorkerConfig("https://orchestrator.example.com", "token", "worker"))
                job_id = f"test-{uuid.uuid4().hex}"
                self.addCleanup(shutil.rmtree, Path(f"/tmp/simpletuner_job_{job_id}"), ignore_errors=True)
                event = {"job_id": job_id, "gpu_ids": ids, "config": {"--num_processes": 8}, "upload_endpoint": "/upload"}
                with (
                    patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-first,GPU-second,GPU-third"}),
                    patch.object(agent, "_report_job_status", new=AsyncMock()),
                    patch("simpletuner.worker_agent.subprocess.Popen") as popen,
                    patch("simpletuner.worker_agent.asyncio.create_task", side_effect=lambda coro: coro.close()),
                ):
                    await agent._start_job(event)
                env = popen.call_args.kwargs["env"]
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-second" if len(ids) == 1 else "GPU-third,GPU-first")
                self.assertEqual("--standalone" in popen.call_args.args[0], len(ids) > 1)
                config = json.loads(Path(env["CONFIG_PATH"]).read_text())
                self.assertEqual(config["num_processes"], len(ids))
                self.assertNotIn("--num_processes", config)

    async def test_worker_launch_isolates_rank_local_inductor_cache(self):
        from simpletuner.train import _configure_rank_local_inductor_cache

        root = Path(self.enterContext(TemporaryDirectory()))
        cache = root / "inductor"
        key = Path("ab") / "kernel.main.so"
        stale = cache / "rank-0" / key
        stale.parent.mkdir(parents=True)
        stale.touch()
        setting = "SIMPLETUNER_RANK_LOCAL_INDUCTOR_CACHE_ROOT"
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example.com", "token", "worker", persistent=True))
        self.addCleanup(agent._release_inputs)
        event = {"job_id": "training", "provider": "worker", "config": {}, "gpu_ids": [0, 1]}
        with (
            patch.dict(os.environ, {setting: str(cache)}),
            patch.object(agent, "_job_directory", return_value=root / "job"),
            patch.object(agent, "_report_job_status", new=AsyncMock()),
            patch("simpletuner.worker_agent.subprocess.Popen") as launch,
            patch("simpletuner.worker_agent.asyncio.create_task", side_effect=lambda coro: coro.close()),
        ):
            launch.return_value.stdout = None
            launch.return_value.wait.return_value = 1
            await agent._start_job(event)
            env = launch.call_args.kwargs["env"]
            launch_root = Path(env[setting])
            with patch.dict(os.environ, {setting: env[setting], "LOCAL_RANK": "0"}):
                _configure_rank_local_inductor_cache()
                rank_cache = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"])
                self.assertFalse((rank_cache / key).exists())
                self.assertTrue(rank_cache.is_dir())
                self.assertEqual(rank_cache, launch_root / "rank-0")
                self.assertEqual(launch_root.parent, cache)
            self.assertEqual(os.environ[setting], str(cache))
            await agent._monitor_training(root / "job")
            self.assertFalse(launch_root.exists())
            self.assertEqual(stale.read_bytes(), b"")

    async def test_group_dispatch_launches_assigned_machine_rank(self):
        job_id = f"test-{uuid.uuid4().hex}"
        job_dir = Path(f"/tmp/simpletuner_job_{job_id}")
        self.addCleanup(shutil.rmtree, job_dir, ignore_errors=True)
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example.com", "token", "worker", persistent=True))
        event = {
            "type": "job_submit",
            "job_id": job_id,
            "provider": "worker",
            "config": {"num_processes": 1},
            "gpu_circuit_breaker_enabled": False,
            "gpu_slowdown_polls": 4,
            "upload_endpoint": "/api/cloud/storage",
            "distributed": {"nnodes": 2, "nproc_per_node": 8, "node_rank": 1, "master_addr": "leader", "master_port": 29501},
        }
        with (
            patch.object(agent, "_report_job_status", new=AsyncMock()),
            patch("simpletuner.worker_agent.subprocess.Popen") as popen,
            patch("simpletuner.worker_agent.asyncio.create_task", side_effect=lambda coro: coro.close()),
        ):
            await agent._start_job(event)
        self.assertEqual(
            popen.call_args.args[0],
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nnodes=2",
                "--nproc-per-node=8",
                "--node-rank=1",
                "--master-addr=leader",
                "--master-port=29501",
                "--module",
                "simpletuner.train",
            ],
        )
        env = popen.call_args.kwargs["env"]
        self.assertEqual(env[GPU_CIRCUIT_BREAKER_ENABLED_ENV], "0")
        self.assertEqual(env[GPU_SLOWDOWN_POLLS_ENV], "4")
        config = json.loads(Path(env["CONFIG_PATH"]).read_text())
        self.assertEqual((config["num_machines"], config["num_processes"]), (2, 16))

    async def test_nccl_check_reports_timeout_and_releases_ephemeral_worker(self):
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example.com", "token", "worker"))
        agent.current_job = {"group_check": True, "job_id": "check"}
        process = Mock()
        process.returncode = None
        process.communicate = AsyncMock(side_effect=[TimeoutError(), (b"", None)])
        agent.training_process = process
        with (
            patch.object(agent, "_report_job_status", new_callable=AsyncMock) as report,
            patch.object(agent, "_send_heartbeat", new_callable=AsyncMock) as heartbeat,
        ):
            await agent._monitor_training(Path("."))
        self.assertIsNone(agent.current_job)
        self.assertFalse(agent.shutdown_requested)
        self.assertIn("Timed out", report.await_args.kwargs["error"])
        process.terminate.assert_called_once()
        heartbeat.assert_awaited_once()

    async def test_start_legacy_job_preserves_yaml_dataloader(self) -> None:
        """Verify ordinary Workers retain their existing YAML launch contract."""
        job_id = f"test-{uuid.uuid4().hex}"
        event = {
            "type": "job_submit",
            "job_id": job_id,
            "config": {"model_family": "sdxl"},
            "dataloader": [{"id": "dataset", "type": "local"}],
            "upload_endpoint": "/api/cloud/storage",
        }
        agent = WorkerAgent(
            WorkerConfig(
                orchestrator_url="https://orchestrator.example.com",
                worker_token="test-token",
                name="test-worker",
                persistent=True,
            )
        )
        job_dir = Path(f"/tmp/simpletuner_job_{job_id}")

        def close_background_coroutine(coroutine):
            """Close the mocked monitor coroutine to avoid leaking it.

            Args:
                coroutine: Monitor coroutine created by the Worker.

            Returns:
                A mock task placeholder.
            """
            coroutine.close()
            return Mock()

        try:
            with (
                patch.object(agent, "_report_job_status", new=AsyncMock()),
                patch("simpletuner.worker_agent.subprocess.Popen", return_value=Mock()) as popen,
                patch("simpletuner.worker_agent.asyncio.create_task", side_effect=close_background_coroutine),
            ):
                await agent._start_job(event)

            self.assertTrue((job_dir / "dataloader.yaml").exists())
            self.assertFalse((job_dir / "dataloader.json").exists())
            self.assertEqual(
                json.loads((job_dir / "config.json").read_text(encoding="utf-8")),
                event["config"],
            )
            self.assertEqual(popen.call_args.args[0], [sys.executable, "-m", "simpletuner.train"])
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    async def test_ephemeral_worker_exits_after_training_when_queue_is_empty(self) -> None:
        """Verify an ordinary ephemeral Worker keeps the legacy process path."""
        agent = WorkerAgent(
            WorkerConfig(
                orchestrator_url="https://orchestrator.example.com",
                worker_token="test-token",
                name="test-worker",
            )
        )
        process = Mock()
        process.stdout = None
        process.wait.return_value = 0
        agent.training_process = process
        agent.current_job = {"job_id": "job-1"}

        with (
            patch.object(agent, "_report_job_status", new=AsyncMock()) as report_status,
            patch.object(agent, "_check_queue", new=AsyncMock(return_value=False)) as check_queue,
        ):
            await agent._monitor_training(Path("/tmp"))

        self.assertTrue(agent.shutdown_requested)
        check_queue.assert_awaited_once_with()
        self.assertEqual(report_status.await_args_list[0].args, ("training",))
        self.assertEqual(report_status.await_args_list[1].args, ("completed",))

    async def test_worker_reports_bounded_output_even_after_process_exit(self) -> None:
        agent = WorkerAgent(
            WorkerConfig(
                orchestrator_url="https://orchestrator.example.com",
                worker_token="test-token",
                name="test-worker",
                persistent=True,
            )
        )
        agent.current_job = {"job_id": "job-1"}
        log_line = "x" * 1000
        output = (log_line + "\n") * 60 + "last training line\n"
        with subprocess.Popen(
            [sys.executable, "-c", "print('last training line')"],
            stdout=subprocess.PIPE,
            text=True,
        ) as process:
            # A completed process can still have unread output in its pipe.
            process.wait(timeout=5)
            agent.training_process = process
            agent._log_tail = output[: -len("last training line\n")][-WORKER_LOG_TAIL_SIZE:]
            with patch("simpletuner.worker_agent.httpx.AsyncClient") as client:
                post = client.return_value.__aenter__.return_value.post
                post.return_value = Mock()
                await agent._monitor_training(Path("/tmp"))

            self.assertEqual(post.await_args.kwargs["json"]["status"], "completed")
            self.assertEqual(post.await_args.kwargs["json"]["log_tail"], output[-WORKER_LOG_TAIL_SIZE:])

    async def test_registration_reports_process_code_without_enabling_verified_updates(self):
        from simpletuner import __version__
        from simpletuner.code_version import CodeVersion

        for code, reported_version, reported_revision in (
            (CodeVersion(__version__, source=False), __version__, None),
            (CodeVersion(__version__, source=True, revision="a" * 40, source_dirty=False), __version__, "a" * 40),
            (CodeVersion(__version__, source=True, revision="a" * 40, source_dirty=True), None, None),
        ):
            with (
                self.subTest(code=code),
                patch("simpletuner.worker_agent.worker_checkout", return_value=(None, None)),
                patch("simpletuner.worker_agent.get_code_version", return_value=code) as identify,
                patch("simpletuner.worker_agent.detect_gpu_info", return_value={}),
                patch("simpletuner.worker_agent.httpx.AsyncClient") as client,
            ):
                agent = WorkerAgent(WorkerConfig("https://orchestrator.example", "test-token", "node"))
                post = client.return_value.__aenter__.return_value.post
                post.return_value = Mock()
                post.return_value.json.return_value = {"worker_id": "node"}
                for _ in range(2):
                    await agent._register()
                    report = post.await_args.kwargs["json"]
                    self.assertEqual(report["package_version"], reported_version)
                    self.assertEqual(report["code_revision"], reported_revision)
                    self.assertIsNone(report["revision"])
                    self.assertFalse(report["update_enabled"])
                identify.assert_called_once()

    async def test_reconnect_preserves_training_log_capture_and_completion(self) -> None:
        agent = WorkerAgent(
            WorkerConfig(
                orchestrator_url="https://orchestrator.example.com",
                worker_token="test-token",
                name="test-worker",
                persistent=True,
            )
        )
        agent.current_job = {"job_id": "job-1"}
        agent.training_process = Mock(stdout=StringIO("training output after reconnect\n"))
        agent.training_process.wait.return_value = 0
        response = Mock()
        response.json.return_value = {
            "worker_id": "worker-1",
            "resume_job": {"job_id": "job-1", "status": "running"},
        }

        async def post_request(url, *, json, **kwargs):
            if json.get("status") == "training":
                await agent._register()
            return response

        with (
            patch("simpletuner.worker_agent.detect_gpu_info", return_value={}),
            patch("simpletuner.worker_agent.httpx.AsyncClient") as client,
        ):
            post = client.return_value.__aenter__.return_value.post
            post.side_effect = post_request
            await agent._monitor_training(Path("/tmp"))

        final_update = post.await_args.kwargs["json"]
        self.assertEqual(final_update.get("status"), "completed")
        self.assertEqual(final_update.get("log_tail"), "training output after reconnect\n")
        self.assertIsNone(agent.current_job)

    async def test_single_worker_keeps_its_result_until_acknowledged(self):
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example", "token", "node", persistent=True))
        request = httpx.Request("POST", "https://orchestrator.example")
        for exit_code, status in ((0, "completed"), (1, "failed")):
            with self.subTest(status=status):
                job = agent.current_job = {"job_id": "run", "attempt": 2}
                agent.training_process = Mock(stdout=StringIO("last message"))
                agent.training_process.wait.return_value = exit_code
                agent._log_tail = ""

                async def reconnect(_delay):
                    self.assertIs(agent.current_job, job)
                    await agent._register()

                unavailable = httpx.Response(503, request=request)
                with (
                    patch.object(agent.transport, "register", return_value={"worker_id": "node"}) as register,
                    patch.object(agent.transport, "report_job_status") as report,
                    patch("simpletuner.worker_agent.detect_gpu_info", return_value={}),
                    patch("simpletuner.worker_agent.asyncio.sleep", side_effect=reconnect),
                ):
                    report.side_effect = [
                        None,
                        httpx.ReadTimeout("lost response"),
                        httpx.HTTPStatusError("offline", request=request, response=unavailable),
                        None,
                    ]
                    await agent._monitor_training(Path.cwd())
                self.assertEqual(register.await_count, 2)
                self.assertEqual(register.await_args.kwargs["current_job_id"], "run")
                self.assertEqual(report.await_count, 4)
                self.assertEqual(report.await_args_list[1:], [report.await_args] * 3)
                result = report.await_args.args[1]
                self.assertEqual((result["status"], result["attempt"], result["log_tail"]), (status, 2, "last message"))
                self.assertIsNone(agent.current_job)

    async def test_terminal_report_stops_on_rejection_or_shutdown(self):
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example", "token", "node"))
        agent.current_job = {"job_id": "run"}
        request = httpx.Request("POST", "https://orchestrator.example")
        conflict = httpx.HTTPStatusError("stale", request=request, response=httpx.Response(409, request=request))
        with (
            patch.object(agent.transport, "report_job_status") as report,
            patch("simpletuner.worker_agent.asyncio.sleep") as wait,
        ):
            report.side_effect = [conflict, httpx.ReadTimeout("offline"), httpx.ReadTimeout("offline")]
            await agent._report_job_status("completed")
            await agent._report_job_status("running")
            agent.shutdown_requested = True
            await agent._report_job_status("cancelled")
            wait.assert_not_awaited()

    async def test_heartbeat_reports_system_metrics_while_idle(self) -> None:
        agent = WorkerAgent(
            WorkerConfig(orchestrator_url="https://orchestrator.example.com", worker_token="test-token", name="test-worker")
        )
        sample = {"system/cpu_percent": 15.0, "system/gpu/0/temperature_celsius": 45.0}
        with (
            patch.object(agent._system_metrics, "sample", return_value=sample),
            patch("simpletuner.worker_agent.httpx.AsyncClient") as client,
        ):
            await agent._send_heartbeat()
            post = client.return_value.__aenter__.return_value.post
            self.assertEqual(post.await_args.kwargs["json"]["system_metrics"], sample)
            self.assertEqual(post.await_args.kwargs["json"]["status"], "idle")

    async def test_shutdown_reports_only_the_active_job_cancellation(self) -> None:
        agent = WorkerAgent(WorkerConfig("https://orchestrator.example.com", "test-token", "test-worker"))
        agent.worker_id = "worker-1"
        agent.current_job = {"job_id": "job-1"}
        await agent._handle_sse_line('data: {"type": "shutdown"}')

        with (
            patch("simpletuner.worker_agent.asyncio.get_event_loop"),
            patch("simpletuner.worker_agent.httpx.AsyncClient") as client,
        ):
            post = client.return_value.__aenter__.return_value.post
            post.return_value = Mock()
            await agent.run()

        post.assert_awaited_once_with(
            "https://orchestrator.example.com/api/workers/job/job-1/status",
            headers={"X-Worker-Token": "test-token"},
            json={"status": "cancelled", "error": None},
            timeout=10,
        )
        self.assertIsNone(agent.current_job)

    async def test_process_monitor_distinguishes_cancellation_from_unexpected_termination(self):
        for cancelled in (True, False):
            with self.subTest(cancelled=cancelled):
                agent = WorkerAgent(WorkerConfig("https://orchestrator.example.com", "token", "worker", persistent=True))
                agent.current_job = {"job_id": "job-1"}
                started = asyncio.Event()
                reports = []

                async def report(status, error=None):
                    reports.append((status, error))
                    if status == "training":
                        started.set()
                    elif status == "cancelled":
                        # Let the monitor observe the exit while the cancellation acknowledgement is in flight.
                        await asyncio.wait_for(monitor, timeout=5)

                with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as process:
                    agent.training_process = process
                    with patch.object(agent, "_report_job_status", side_effect=report):
                        monitor = asyncio.create_task(agent._monitor_training(Path(".")))
                        try:
                            await asyncio.wait_for(started.wait(), timeout=5)
                            if cancelled:
                                await agent._handle_sse_line('data: {"type":"job_cancel","job_id":"job-1"}')
                            else:
                                process.terminate()
                            await asyncio.wait_for(monitor, timeout=5)
                        finally:
                            if process.poll() is None:
                                process.kill()

                expected = (
                    ("cancelled", None) if cancelled else ("failed", f"Training exited with code {process.returncode}")
                )
                self.assertEqual(reports, [("training", None), expected])
                self.assertIsNone(agent.current_job)

    async def test_stop_current_job_awaits_async_subprocess(self) -> None:
        """Verify Kubeflow cancellation awaits the asyncio subprocess API."""
        agent = WorkerAgent(
            WorkerConfig(
                orchestrator_url="https://orchestrator.example.com",
                worker_token="test-token",
                name="test-worker",
            )
        )
        process = Mock()
        process.returncode = None
        process.wait = AsyncMock(return_value=0)
        agent.training_process = process
        agent.current_job = {"job_id": "job-1"}

        with patch.object(agent, "_report_job_status", new=AsyncMock()) as report_status:
            with patch.object(agent, "_is_async_process", return_value=True):
                await agent._stop_current_job()

        process.terminate.assert_called_once_with()
        process.wait.assert_awaited_once_with()
        report_status.assert_awaited_once_with("cancelled")
        self.assertIsNone(agent.training_process)
        self.assertIsNone(agent.current_job)


if __name__ == "__main__":
    unittest.main()
