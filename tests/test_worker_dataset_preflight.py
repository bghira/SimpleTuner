"""Dataset preflight uses the saved launch bundle and returns scoped host checks."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from simpletuner.simpletuner_sdk.server.routes import workers
from simpletuner.simpletuner_sdk.server.routes.datasets import test_worker_datasets
from simpletuner.simpletuner_sdk.server.services import worker_dataset_preflight as service
from simpletuner.simpletuner_sdk.server.services.config_store import ConfigStore
from simpletuner.worker_agent import WorkerAgent, WorkerConfig
from simpletuner.worker_dataset_preflight import Check, DatasetProbeResult, ProbeTopology, probe_datasets


class DatasetPreflightProbeTests(unittest.TestCase):
    def test_resolution_list_checks_each_effective_latent_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "768").touch()
            config = {
                "id": "images",
                "instance_data_dir": directory,
                "cache_dir_vae": directory,
                "resolution": [512, 768, 512],
            }
            result = probe_datasets({}, [config])
            self.assertEqual([item.id for item in result.datasets], ["images-512", "images-768"])
            self.assertEqual(
                [item.caches[0].check for item in result.datasets], [Check.CACHE_PARENT_ACCESSIBLE, Check.CACHE_DENIED]
            )

    def test_worker_local_dataset_checks_input_and_cache_without_creating_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "dataset"
            data_dir.mkdir()
            cache = root / "would-create" / "latent-cache"
            dataloader = root / "dataloader.json"
            dataloader.write_text(
                json.dumps(
                    [
                        {"id": "readable", "type": "local", "instance_data_dir": str(data_dir), "cache_dir_vae": str(cache)},
                        {"id": "missing", "type": "local", "instance_data_dir": str(root / "missing")},
                        {"id": "disabled", "type": "local", "disabled": True},
                    ]
                ),
                encoding="utf-8",
            )
            result = probe_datasets({"--data_backend_config": str(dataloader), "output_dir": str(root)}, None)
            self.assertEqual(result.source, "worker")
            self.assertIsNone(result.error)
            self.assertEqual(
                [item.input for item in result.datasets], [Check.ACCESSIBLE, Check.DIRECTORY_UNAVAILABLE, Check.DISABLED]
            )
            self.assertEqual(result.datasets[0].caches[0].check, Check.CACHE_PARENT_ACCESSIBLE)
            self.assertFalse(cache.parent.exists())
            self.assertNotIn(str(root), result.model_dump_json())

    def test_managed_templates_check_every_gpu_on_the_selected_node(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = root / "flux" / "photos" / "group-1" / "rank-2-local-0-world-4"
            expected.mkdir(parents=True)
            (root / "latent-2").touch()
            topology = ProbeTopology(node_rank=1, nnodes=2, nproc_per_node=2)
            dataset = {
                "id": "photos",
                "type": "local",
                "instance_data_dir": [
                    "{output_dir}/{model_family}/{id}/group-{rank_group:2}/"
                    "rank-{global_rank}-local-{env:LOCAL_RANK}-world-{env:WORLD_SIZE}"
                ],
                "cache_dir_vae": "{output_dir}/latent-{env:RANK}",
            }
            config = {"--output_dir": str(root), "--model_family": " FLUX "}

            result = probe_datasets(config, [dataset], topology)
            self.assertEqual(result.datasets[0].input, Check.DIRECTORY_UNAVAILABLE)
            self.assertEqual(result.datasets[0].caches[0].check, Check.CACHE_DENIED)
            expected.with_name("rank-3-local-1-world-4").mkdir()
            result = probe_datasets(config, [dataset], topology)
            self.assertEqual(result.datasets[0].input, Check.ACCESSIBLE)
            self.assertFalse((root / "latent-3").exists())
            self.assertNotIn(str(root), result.model_dump_json())
            self.assertIn("{global_rank}", dataset["instance_data_dir"][0])

    def test_worker_local_rank_path_and_default_text_embed_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            datasets = [{"id": "embeddings", "type": "local", "dataset_type": "text_embeds"}]
            for rank in (2, 3):
                (root / f"data-{rank}.json").write_text(json.dumps(datasets), encoding="utf-8")
            config = {"--data_backend_config": str(root / "data-{env:RANK}.json")}
            topology = ProbeTopology(node_rank=1, nnodes=2, nproc_per_node=2)

            with patch("simpletuner.worker_dataset_preflight._cache_access", return_value=Check.CACHE_ACCESSIBLE) as check:
                result = probe_datasets(config, None, topology)
            self.assertIsNone(result.error)
            self.assertEqual(result.source, "worker")
            self.assertEqual(result.datasets[0].input, Check.NO_INPUT)
            self.assertEqual(result.datasets[0].caches[0].check, Check.CACHE_ACCESSIBLE)
            self.assertEqual(check.call_count, 2)
            check.assert_called_with("cache", remote=False)

    def test_remote_failures_use_fixed_messages(self):
        from simpletuner.simpletuner_sdk.server.services.dataset_connection_service import (
            DatasetConnectionError,
            DatasetConnectionService,
        )

        config = {"vae_cache_disable": True, "hf_dataset_token_names": ["reading"]}
        dataset = {"id": "hub", "type": "huggingface", "huggingface": {"dataset_name": "account/repo"}}
        with patch.object(
            DatasetConnectionService, "test_connection", side_effect=DatasetConnectionError("credential fixture")
        ) as check:
            result = probe_datasets(config, [dataset])
        self.assertEqual(result.datasets[0].input, Check.REMOTE_DENIED)
        self.assertNotIn("credential fixture", result.model_dump_json())
        self.assertEqual(check.call_args.args[0]["dataset_name"], "account/repo")
        self.assertEqual(check.call_args.kwargs, {"metadata_only": True, "token_names": ("reading",)})

    @patch("simpletuner.helpers.data_backend.csv_url_list.requests.get")
    def test_remote_csv_preflight_reads_only_a_bounded_prefix(self, get):
        response = get.return_value.__enter__.return_value
        response.raw.read.return_value = b"url,caption\nfixture.png,a caption\n"
        config = {"vae_cache_disable": True}
        dataset = {
            "id": "csv",
            "type": "csv",
            "csv_file": "https://example.invalid/data.csv?token=fixture",
            "csv_url_column": "url",
        }
        result = probe_datasets(config, [dataset])
        self.assertEqual(result.datasets[0].input, Check.REMOTE_ACCESSIBLE)
        self.assertTrue(get.call_args.kwargs["stream"])
        response.raw.read.assert_called_once_with(65536, decode_content=True)
        self.assertNotIn("fixture", result.model_dump_json())

    @patch("huggingface_hub.HfApi")
    def test_hub_preflight_checks_declared_revision_config_and_split(self, api):
        hub = api.return_value
        hub.dataset_info.return_value = SimpleNamespace(
            gated="auto",
            card_data={"dataset_info": [{"config_name": "training", "splits": [{"name": "train"}]}]},
        )
        dataset = {
            "id": "hub",
            "type": "huggingface",
            "huggingface": {
                "dataset_name": "account/repo",
                "dataset_config": "training",
                "revision": "branch",
                "split": "test",
            },
        }
        config = {"vae_cache_disable": True}
        result = probe_datasets(config, [dataset])
        self.assertEqual(result.datasets[0].input, Check.SPLIT_NOT_FOUND)
        hub.dataset_info.assert_called_with("account/repo", revision="branch", expand=["cardData", "gated"], timeout=10)
        hub.auth_check.assert_called_once_with("account/repo", repo_type="dataset")

        dataset["huggingface"]["split"] = "train"
        result = probe_datasets(config, [dataset])
        self.assertEqual(result.datasets[0].input, Check.HUB_SPLIT_DECLARED)
        self.assertEqual(result.datasets[0].input.status, "ok")

        hub.dataset_info.return_value = SimpleNamespace(gated=False, card_data=None)
        result = probe_datasets(config, [dataset])
        self.assertEqual(result.datasets[0].input, Check.HUB_METADATA_ONLY)
        self.assertEqual(result.datasets[0].input.status, "unavailable")


class DatasetPreflightDispatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config_dir = self.root / "saved"
        self.config_dir.mkdir()
        self.dataset_dir = self.root / "images"
        self.dataset_dir.mkdir()
        self.dataloader = [{"id": "photos", "type": "local", "instance_data_dir": str(self.dataset_dir)}]
        (self.config_dir / "dataloader.json").write_text(json.dumps(self.dataloader), encoding="utf-8")
        (self.config_dir / "configured.json").write_text(
            json.dumps({"--data_backend_config": "dataloader.json", "--vae_cache_disable": True, "--model_name": "ignored"}),
            encoding="utf-8",
        )
        self.store = ConfigStore(config_dir=self.config_dir)
        self.user = SimpleNamespace(id=5, is_active=True, has_permission=lambda p: p in {"job.submit", "config.view"})
        self.hosts = [
            SimpleNamespace(worker_id="first", name="First", gpu_ids=[0, 2], multinode_gpus=2),
            SimpleNamespace(worker_id="second", name="Second", gpu_ids=None, multinode_gpus=4),
        ]
        self.launch = self.enterContext(patch.object(service, "launch_inventory", AsyncMock(return_value=self.hosts)))
        self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.services.training_service.get_config_store", return_value=self.store)
        )

    async def test_volume_preflight_checks_only_the_selected_workers_managed_caches(self):
        from simpletuner.simpletuner_sdk.server.services.cloud.vast_volume import VAST_DATA

        host = self.hosts[0]
        host.provider, host.user_id = "vast", self.user.id
        host.vast_rental = {"volume_id": 12, "volume_data": True}
        request = service.DatasetPreflightRequest(environment="configured", worker_ids=["first", "second"])
        with patch.object(service, "_check_host") as check:
            await service.preflight_worker_datasets(request, self.user)
        config, rows = check.await_args_list[0].args[2:4]
        self.assertTrue(Path(config["cache_dir"]).is_relative_to(VAST_DATA))
        self.assertNotIn("cache_dir_vae", rows[0])
        self.assertEqual(rows[1]["dataset_type"], "text_embeds")
        self.assertTrue(Path(rows[1]["cache_dir"]).is_relative_to(VAST_DATA))
        self.assertEqual(check.await_args_list[1].args[3], self.dataloader)

    async def test_dispatch_runs_agent_subprocess_and_preserves_ranks(self):
        first = workers.WorkerStream(1, dataset_preflight=True)
        second = workers.WorkerStream(1, dataset_preflight=False)
        agent = WorkerAgent(WorkerConfig(orchestrator_url="http://localhost:8001", worker_token="fixture", name="First"))
        with patch.dict(workers.worker_streams, first=first, second=second, clear=True):
            task = asyncio.create_task(
                test_worker_datasets(
                    service.DatasetPreflightRequest(environment="configured", worker_ids=["second", "first"]), self.user
                )
            )
            command = await asyncio.wait_for(first.get(), 2)
            self.assertEqual(command["type"], "dataset_preflight")
            self.assertEqual(command["dataloader"], self.dataloader)
            self.assertEqual(command["topology"], {"node_rank": 1, "nnodes": 2, "nproc_per_node": 2})
            self.assertNotIn("model_name", command["config"])
            initial = service.DatasetPreflightReply(
                request_id=command["request_id"], result=DatasetProbeResult(source="managed")
            )
            with patch.object(workers, "validate_worker_token", AsyncMock(return_value=self.hosts[1])):
                with self.assertRaises(HTTPException) as denied:
                    await workers.worker_dataset_preflight_result(initial, "incorrect-worker")
            self.assertEqual(denied.exception.status_code, 409)
            invalid_source = initial.model_copy(update={"result": DatasetProbeResult(source="worker")})
            with self.assertRaises(HTTPException) as wrong_source:
                service.accept_dataset_preflight_reply("first", invalid_source)
            self.assertEqual(wrong_source.exception.status_code, 422)

            async def send(kind, request_id, *, result):
                self.assertEqual(kind, "dataset-preflight")
                token_owner = self.hosts[0]
                with patch.object(workers, "validate_worker_token", AsyncMock(return_value=token_owner)):
                    await workers.worker_dataset_preflight_result(
                        service.DatasetPreflightReply(request_id=request_id, result=result), "worker-token"
                    )

            with patch.object(agent, "_send_probe_result", side_effect=send):
                await agent._handle_sse_line("data: " + json.dumps(command))
                await agent._dataset_preflight_task
            result = await task
        self.assertEqual(
            [(host["rank"], host["worker_id"], host["status"]) for host in result["hosts"]],
            [(0, "second", "unavailable"), (1, "first", "ok")],
        )
        self.assertEqual(result["hosts"][1]["datasets"][0]["input"]["status"], "ok")
        self.assertNotIn(str(self.dataset_dir), json.dumps(result))

    async def test_non_cuda_hosts_check_independent_paths_and_report_rank_templates_unavailable(self):
        for worker in self.hosts:
            worker.multinode_gpus = 0
            worker.gpu_ids = None
        dataloader = [
            {"id": "plain", "type": "local", "instance_data_dir": "{env:PREFLIGHT_TEST_ROOT}/images"},
            {"id": "by-rank", "type": "local", "instance_data_dir": "{env:PREFLIGHT_TEST_ROOT}/{global_rank}"},
            {
                "id": "split-cache",
                "type": "local",
                "instance_data_dir": "{env:PREFLIGHT_TEST_ROOT}/images",
                "cache_dir_vae": "{env:PREFLIGHT_TEST_ROOT}/cache/{rank_group:2}/{env:WORLD_SIZE}",
                "vae_cache_disable": False,
            },
        ]
        (self.config_dir / "dataloader.json").write_text(json.dumps(dataloader), encoding="utf-8")
        (self.config_dir / "configured.json").write_text(
            json.dumps({"data_backend_config": "dataloader.json"}), encoding="utf-8"
        )
        streams = {worker.worker_id: workers.WorkerStream(1, dataset_preflight=True) for worker in self.hosts}
        agent = WorkerAgent(WorkerConfig(orchestrator_url="http://localhost:8001", worker_token="fixture", name="Probe"))

        with patch.dict(workers.worker_streams, streams, clear=True):
            task = asyncio.create_task(
                test_worker_datasets(
                    service.DatasetPreflightRequest(environment="configured", worker_ids=["first", "second"]), self.user
                )
            )
            for worker, root in zip(self.hosts, (self.root, self.root / "missing"), strict=True):
                command = await asyncio.wait_for(streams[worker.worker_id].get(), 2)
                self.assertEqual(command["topology"]["nproc_per_node"], 0)

                async def send(kind, request_id, *, result):
                    service.accept_dataset_preflight_reply(
                        worker.worker_id, service.DatasetPreflightReply(request_id=request_id, result=result)
                    )

                with patch.dict("os.environ", {"PREFLIGHT_TEST_ROOT": str(root)}):
                    with patch.object(agent, "_send_probe_result", side_effect=send):
                        await agent._run_dataset_preflight(command)
            result = await task
        first, second = result["hosts"]
        self.assertEqual([host["status"] for host in result["hosts"]], ["unavailable", "error"])
        self.assertEqual(first["datasets"][0]["input"], Check.ACCESSIBLE.describe())
        self.assertEqual(second["datasets"][0]["input"], Check.DIRECTORY_UNAVAILABLE.describe())
        for host in (first, second):
            self.assertEqual(host["datasets"][1]["input"], Check.RANK_UNAVAILABLE.describe())
            self.assertEqual(host["datasets"][2]["caches"][0]["status"], "unavailable")
        self.assertEqual(first["datasets"][2]["input"], Check.ACCESSIBLE.describe())

    async def test_worker_ownership_and_disconnect_are_enforced(self):
        with self.assertRaises(HTTPException) as denied:
            await test_worker_datasets(
                service.DatasetPreflightRequest(environment="configured", worker_ids=["other"]), self.user
            )
        self.assertEqual(denied.exception.status_code, 404)
        self.launch.assert_awaited_with(self.user, include_offline=True)

        stream = workers.WorkerStream(1, dataset_preflight=True)
        command_body = service.DatasetPreflightRequest(environment="configured", worker_ids=["first"])
        with patch.dict(workers.worker_streams, first=stream, clear=True):
            request = asyncio.create_task(test_worker_datasets(command_body, self.user))
            command = await asyncio.wait_for(stream.get(), 2)
            self.assertEqual(command["topology"], {"node_rank": 0, "nnodes": 1, "nproc_per_node": 2})
            service.disconnect_dataset_preflight("first", stream)
            response = await asyncio.wait_for(request, 1)
        self.assertIn("disconnected", response["hosts"][0]["message"])
