import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import FastAPI

from simpletuner.checkpoint_storage import (
    HubCheckpointStore,
    LocalCheckpointStore,
    S3CheckpointStore,
    restore_worker_checkpoint,
)
from simpletuner.helpers.publishing.providers.s3 import S3PublishingProvider
from simpletuner.helpers.utils.checkpoint_manager import CHECKPOINT_MANIFEST_FILENAME, CheckpointManager
from simpletuner.simpletuner_sdk.server.middleware.remote_access import RemoteAccessGate
from simpletuner.simpletuner_sdk.server.routes import workers
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
from simpletuner.simpletuner_sdk.server.services.output_storage import StorageConflict
from simpletuner.simpletuner_sdk.server.services.worker_manager import WorkerManager
from simpletuner.simpletuner_sdk.server.services.worker_resume import prepare_worker_resume
from simpletuner.worker_agent import WorkerAgent, WorkerConfig


def save(root, step):
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    (path / "training_state.json").write_text(json.dumps({"global_step": step}))
    (path / "model.safetensors").write_bytes(b"weights")
    (path / "optimizer.bin").write_bytes(b"optimizer")
    manager = CheckpointManager(str(root))
    manager.write_manifest(str(path), {"model_family": "sdxl"})
    manager.write_guard(str(path))
    return path


class CheckpointStorageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.original = save(self.root / "source", 100)

    def check_roundtrip(self, store):
        store.write(self.original)
        self.assertEqual(store.select("latest"), "checkpoint-100")
        with self.assertRaises(ValueError):
            store.read("checkpoint-99", self.root / "missing")
        restored = store.read("latest", self.root / "fresh")
        self.assertEqual((restored / "optimizer.bin").read_bytes(), b"optimizer")
        self.assertEqual(
            (restored / "training_state.json").read_bytes(), (self.original / "training_state.json").read_bytes()
        )
        self.assertTrue((restored / ".guard").exists())

    def test_local_uses_numeric_steps_and_refuses_incomplete_or_unsafe_input(self):
        store = LocalCheckpointStore(self.root / "disk")
        save(store.root, 9)
        (save(store.root, 101) / ".guard").unlink()
        self.check_roundtrip(store)
        (store.root / "checkpoint-100" / CHECKPOINT_MANIFEST_FILENAME).write_text('{"files":["../secret"]}')
        with self.assertRaisesRegex(ValueError, "unsafe"):
            store.read("latest", self.root / "staging")
        self.assertFalse(list((self.root / "staging").iterdir()))

    def test_s3_manifest_committed_last_and_r2_restores_the_source_prefix(self):
        objects = {}
        with patch("boto3.session.Session") as session:
            client = session.return_value.client.return_value
            client.upload_file.side_effect = lambda path, bucket, key: objects.update({key: Path(path).read_bytes()})
            client.get_object.side_effect = lambda Bucket, Key: {"Body": io.BytesIO(objects[Key])}
            client.download_file.side_effect = lambda bucket, key, path: Path(path).write_bytes(objects[key])
            client.get_paginator.return_value.paginate.side_effect = lambda **kwargs: [
                {"Contents": [{"Key": key} for key in objects]}
            ]
            target = {
                "bucket": "models",
                "endpoint_url": "https://example.r2.cloudflarestorage.com",
                "base_path": "runs/one",
            }
            store = S3CheckpointStore(S3PublishingProvider(target))
            self.check_roundtrip(store)
            store.verify_remote("checkpoint-100")
            client.head_object.assert_any_call(Bucket="models", Key="runs/one/checkpoint-100/optimizer.bin")
            self.assertEqual(list(objects)[-1], "runs/one/checkpoint-100/" + CHECKPOINT_MANIFEST_FILENAME)
            event = {
                "checkpoint_source": {"kind": "s3", "prefix": "runs/one", "name": "latest"},
                "config": {"--publishing_config": [{**target, "base_path": "runs/two"}]},
            }
            credentials = {"SIMPLETUNER_OUTPUT_ACCESS_KEY": "example", "SIMPLETUNER_OUTPUT_SECRET_KEY": "secret"}
            path = restore_worker_checkpoint(event, credentials, None, self.root / "second")
            self.assertEqual(path.name, "checkpoint-100")
            self.assertEqual(event["config"]["--publishing_config"][0]["base_path"], "runs/two")

    def test_hub_restores_training_state_from_one_revision_and_one_job(self):
        files = {}
        with patch("huggingface_hub.HfApi") as api:
            client = api.return_value
            client.repo_info.return_value.sha = "pinned"
            client.create_commit.side_effect = lambda **kwargs: files.update(
                {op.path_in_repo: op.path_or_fileobj for op in kwargs["operations"]}
            )
            client.list_repo_files.side_effect = lambda *args, **kwargs: [
                *files,
                "simpletuner-checkpoints/different/checkpoint-900/checkpoint_manifest.json",
            ]
            client.hf_hub_download.side_effect = lambda **kwargs: files[kwargs["filename"]]
            self.check_roundtrip(HubCheckpointStore("team/model", "job", "test-token"))
            self.assertIn("simpletuner-checkpoints/job/checkpoint-100/optimizer.bin", files)
            self.assertTrue(all(call.kwargs["revision"] == "pinned" for call in client.hf_hub_download.call_args_list))


class WorkerResumeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        self.jobs = JobRepository(self.root / "jobs.db")
        self.target = {"kind": "return", "return_root": str(self.root)}
        self.metadata = {
            "config": {"resume_from_checkpoint": "latest"},
            "worker_id": "replacement",
            "output_destination": self.target,
        }

    async def add(self, name, day, *, owner=1, environment="sdxl", target=None, active=False):
        when = f"2026-01-{day:02d}T00:00:00+00:00"
        metadata = (
            self.metadata
            if active
            else {
                "worker_id": "old",
                "output_destination": target or self.target,
                "output_directory": str(self.root / name),
                "worker_output_archive": {"size": 20},
            }
        )
        job = UnifiedJob(
            job_id=name,
            job_type=JobType.LOCAL,
            provider="worker",
            status="running" if active else "completed",
            config_name=environment,
            user_id=owner,
            created_at=when,
            started_at=when,
            metadata=metadata,
        )
        await self.jobs.add(job)

    async def test_missing_named_checkpoint_and_unavailable_latest_block_resume(self):
        self.metadata["config"]["resume_from_checkpoint"] = "checkpoint-5"
        with self.assertRaises(StorageConflict):
            await prepare_worker_resume(self.jobs, self.metadata, 1, "sdxl", "replacement")
        await self.add("previous", 1)
        self.metadata["config"]["resume_from_checkpoint"] = "latest"
        with self.assertRaises(StorageConflict):
            await prepare_worker_resume(self.jobs, self.metadata, 1, "sdxl", "replacement")
        self.assertNotIn("checkpoint_source", self.metadata)

    async def test_managed_provider_uses_the_last_run_prefix_and_keeps_new_output_separate(self):
        target = {"kind": "s3", "endpoint": "https://r2.example", "path": "models/", "bucket": "owned"}
        await self.add("matching", 1, target=target)
        await self.add("different", 2, target={**target, "endpoint": "https://elsewhere.example"})
        self.metadata["output_destination"] = target
        inventory = self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.worker_resume.checkpoint_names",
                new_callable=AsyncMock,
                return_value=["checkpoint-20"],
            )
        )
        await prepare_worker_resume(self.jobs, self.metadata, 1, "sdxl", "replacement")
        inventory.assert_awaited_once()
        self.assertEqual(self.metadata["checkpoint_source"]["name"], "checkpoint-20")
        self.assertEqual(self.metadata["checkpoint_source"]["prefix"], "models/matching")
        hub = {"kind": "hub", "repo": "team/model"}
        await self.add("repo-run", 3, target=hub)
        self.metadata.update(config={"--resume_from_checkpoint": "checkpoint-20"}, output_destination=hub)
        await prepare_worker_resume(self.jobs, self.metadata, 1, "sdxl", "replacement")
        self.assertEqual(
            self.metadata["checkpoint_source"],
            {"kind": "hub", "repo": "team/model", "name": "checkpoint-20", "job_id": "repo-run"},
        )

    async def test_cloud_source_is_verified_before_submit_and_restored_independently_of_output(self):
        from cryptography.fernet import Fernet

        from simpletuner.simpletuner_sdk.server.services.output_storage import Destination, OutputStore, StorageSettings

        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.auth.credential_encryption._get_fernet",
                return_value=Fernet(Fernet.generate_key()),
            )
        )
        storage = OutputStore(self.root / "storage.db")
        hub = Destination(name="Hub", kind="hub", repo="team/source", hub_token="source-token")
        storage.save(1, StorageSettings(destinations=[hub]))
        await self.add("published", 1, target=hub.model_dump())
        original = save(self.root / "training", 20)
        prefix = "simpletuner-checkpoints/published/checkpoint-20/"
        files = {prefix + path.name: path for path in original.iterdir() if path.name != ".guard"}
        self.metadata["config"] = {"resume_from_checkpoint": "checkpoint-20"}
        worker = SimpleNamespace(
            user_id=1,
            worker_id="replacement",
            provider="worker",
            gpu_info={"checkpoint_storage": True, "independent_checkpoint_source": True},
        )

        async def prepare():
            await prepare_worker_resume(
                self.jobs, self.metadata, 1, "sdxl", worker.worker_id, source_id="published", workers=[worker]
            )

        with patch("huggingface_hub.HfApi") as api:
            client = api.return_value
            client.repo_info.return_value.sha = "revision"
            client.list_repo_files.side_effect = lambda *args, **kwargs: list(files)
            client.hf_hub_download.side_effect = lambda **kwargs: files[kwargs["filename"]]
            optimizer = files.pop(prefix + "optimizer.bin")
            with self.assertRaises(StorageConflict):
                await prepare()
            self.assertNotIn("checkpoint_source", self.metadata)
            files[prefix + "optimizer.bin"] = optimizer
            worker.user_id = 2
            with self.assertRaisesRegex(StorageConflict, "workers you own"):
                await prepare()
            worker.user_id = 1
            await prepare()
            self.assertNotIn("source-token", json.dumps(self.metadata))
            job = SimpleNamespace(provider="worker", user_id=1, job_id="next", metadata=self.metadata, upload_token=None)
            event = await WorkerManager._submit_event(job, [worker])
            restored = restore_worker_checkpoint(event, {}, None, self.root / "restored")
            self.assertEqual((restored / "optimizer.bin").read_bytes(), b"optimizer")
            self.assertNotIn("checkpoint_input", event)
            self.assertIsNone(event["hf_token"])

    async def test_directory_matches_only_on_the_same_worker(self):
        target = {"kind": "directory", "path": str(self.root)}
        await self.add("previous", 1, target=target)
        self.metadata.update(config={"--resume_from_checkpoint": "checkpoint-10"}, output_destination=target)
        with self.assertRaises(StorageConflict):
            await prepare_worker_resume(self.jobs, self.metadata, 1, "sdxl", "replacement")
        await prepare_worker_resume(self.jobs, self.metadata, 1, "sdxl", "old")
        self.assertEqual(self.metadata["checkpoint_source"]["path"], str(self.root / "previous"))

    async def test_assigned_worker_streams_only_the_matching_checkpoint_and_starts_with_it(self):
        await self.add("first", 1)
        save(self.root / "first", 500)
        await self.add("selected", 2)
        save(self.root / "selected", 10)
        save(self.root / "selected", 20)
        await self.add("unrelated", 3, environment="other")
        await self.add("private", 4, owner=2)
        await self.add("elsewhere", 5, target={"kind": "return", "return_root": str(self.root / "other")})
        await prepare_worker_resume(self.jobs, self.metadata, 1, "sdxl", "replacement")
        plan = self.metadata["checkpoint_source"]
        self.assertEqual(plan, {"kind": "return", "job_id": "selected", "name": "checkpoint-20"})
        await self.add("new", 6, active=True)
        app = FastAPI()
        app.include_router(workers.router)
        app.state.remote_access_auth_required = True
        app.add_middleware(RemoteAccessGate)
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository.get_job_repository",
                return_value=self.jobs,
            )
        )
        self.enterContext(
            patch.object(workers, "validate_worker_token", side_effect=lambda token: SimpleNamespace(worker_id=token))
        )
        host = "https://orchestrator.test"
        url = "/api/workers/job/new/resume-checkpoint"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=host) as client:
            denied = await client.get(url, headers={"X-Worker-Token": "old"})
            self.assertEqual(denied.status_code, 403)
            response = await client.get(url, headers={"X-Worker-Token": "replacement"})
            self.assertEqual(response.status_code, 200)
        agent = WorkerAgent(WorkerConfig(orchestrator_url=host, worker_token="replacement", name="new", persistent=True))
        job = await self.jobs.get("new")
        worker = SimpleNamespace(worker_id="replacement", user_id=1, provider="vast", gpu_info={})
        with self.assertRaisesRegex(StorageConflict, "Update all selected workers"):
            await WorkerManager._submit_event(job, [worker])
        worker.gpu_info["checkpoint_storage"] = True
        event = await WorkerManager._submit_event(job, [worker])
        self.assertEqual(event["checkpoint_source"], plan)
        self.addCleanup(agent._release_resume_directory)
        with (
            patch.object(agent, "_job_directory", return_value=self.root / "worker"),
            patch.object(agent, "_report_job_status", AsyncMock()),
            patch("httpx.stream") as stream,
            patch("simpletuner.worker_agent.subprocess.Popen") as launch,
            patch("asyncio.create_task", side_effect=lambda coro: coro.close()),
        ):
            stream.return_value.__enter__.return_value = response
            await agent._start_job(event)
            stream.assert_called_once_with("GET", host + url, headers={"X-Worker-Token": "replacement"}, timeout=60)
        env = launch.call_args.kwargs["env"]
        checkpoint = Path(env["SIMPLETUNER_REPLAY_LOCAL_CHECKPOINT"])
        self.assertEqual(checkpoint.name, "checkpoint-20")
        self.assertEqual((checkpoint / "optimizer.bin").read_bytes(), b"optimizer")
        self.assertEqual(json.loads(Path(env["CONFIG_PATH"]).read_text())["resume_from_checkpoint"], "checkpoint-20")
