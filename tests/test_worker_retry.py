import asyncio
import io
import json
import tempfile
import unittest
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from simpletuner.cli.jobs import _jobs_retry
from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.routes.cloud.jobs import retry_submitter, router
from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore
from simpletuner.simpletuner_sdk.server.services.worker_manager import WorkerManager
from simpletuner.simpletuner_sdk.server.services.worker_retry import retry_worker_job
from simpletuner.worker_agent import WorkerAgent

REVISION = "1" * 40
REPLAY_NONCE = "1" * 32
MANAGER = "simpletuner.simpletuner_sdk.server.services.worker_manager.get_worker_manager"
ROUTES = "simpletuner.simpletuner_sdk.server.routes.workers"


def actor(id=1, *, admin=False, can_submit=True):
    return SimpleNamespace(id=id, is_admin=admin, has_permission=lambda _: can_submit)


def launch_input(**kwargs):
    return {"config_sha256": "4" * 64, "dataset_sha256": "7" * 64, "checkpoint_kind": "none", **kwargs}


def parent():
    return UnifiedJob(
        job_id="old",
        job_type=JobType.LOCAL,
        provider="worker",
        status="running",
        config_name="changed-on-disk",
        created_at="2026-01-01",
        user_id=1,
        metadata={
            "config": {"output_dir": "output"},
            "dataloader": [{"id": "original"}],
            "target": "worker",
            "worker_id": "first",
            "worker_launch": {"workers": ["first"], "gpu_ids": [[0]]},
        },
    )


class TestWorkerRetry(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(BaseSQLiteStore, "_instances", {}))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = AsyncJobStore(Path(temp.name))
        await self.store._ensure_initialized()
        self.addAsyncCleanup(self.store.close)
        self.manager = SimpleNamespace(job_store=self.store, dispatch_pending_jobs=AsyncMock())
        self.original = parent()
        await self.store.add_job(self.original)
        await self.store._jobs.record_worker_launch_input("old", "first", launch_input())
        await self.store.update_job("old", {"status": "failed"})

    async def test_parallel_replays_are_atomic_and_preserve_original_owner(self):
        with patch(MANAGER, return_value=self.manager):
            results = await asyncio.gather(
                *(
                    retry_worker_job("old", actor(2, admin=True), idempotency_key="retry", require_revision=REVISION)
                    for _ in range(8)
                )
            )
            with self.assertRaisesRegex(Exception, "different retry request"):
                await retry_worker_job("old", actor(2, admin=True), idempotency_key="retry", require_revision="2" * 40)
        ids = {result["job_id"] for result in results}
        self.assertEqual(len(ids), 1)
        child = await self.store.get_job(ids.pop())
        self.assertEqual(child.user_id, 1)
        self.assertEqual(child.metadata["parent_job_id"], "old")
        self.assertEqual(child.metadata["target_worker_id"], "first")
        self.assertEqual(child.metadata["required_worker_revision"], REVISION)
        self.assertEqual(child.metadata["config"], self.original.metadata["config"])
        self.assertEqual(child.metadata["dataloader"], self.original.metadata["dataloader"])
        self.assertIsNone(child.output_url)
        self.assertNotIn("worker_id", child.metadata)
        self.manager.dispatch_pending_jobs.assert_awaited_once()

    async def test_acl_and_job_bound_agent(self):
        with patch(MANAGER, return_value=self.manager):
            for user in (actor(2), actor(can_submit=False)):
                with self.assertRaises(Exception) as error:
                    await retry_worker_job("old", user)
                self.assertEqual(error.exception.status_code, 403)
            with self.assertRaises(Exception) as error:
                await retry_worker_job("old", actor(9), agent_run_id="run", bound_job_id="other", require_revision=REVISION)
            self.assertEqual(error.exception.status_code, 403)
            with self.assertRaises(Exception) as error:
                await retry_worker_job("old", actor(9), agent_run_id="run", bound_job_id="old")
            self.assertEqual(error.exception.status_code, 422)
            result = await retry_worker_job(
                "old", actor(9), agent_run_id="run", bound_job_id="old", require_revision=REVISION
            )
            await self.store.update_job(result["job_id"], {"status": "failed"})
            with self.assertRaises(Exception) as error:
                await retry_worker_job(
                    result["job_id"],
                    actor(9),
                    agent_run_id="run-child",
                    bound_job_id=result["job_id"],
                    require_revision=REVISION,
                )
            self.assertEqual(error.exception.status_code, 409)

    async def test_string_false_hub_flag_does_not_block_replay(self):
        with patch(MANAGER, return_value=self.manager):
            await self.store.update_job("old", {"metadata": {"config": {"--push_to_hub": "true"}}})
            with self.assertRaisesRegex(HTTPException, "external destination"):
                await retry_worker_job("old", actor())
            await self.store.update_job("old", {"metadata": {"config": {"--push_to_hub": "false"}}})
            result = await retry_worker_job("old", actor())
        self.assertTrue(result["success"])

    async def test_partial_worker_evidence_is_a_conflict(self):
        with patch(MANAGER, return_value=self.manager):
            for evidence in ({"dataset_sha256": "1" * 64}, launch_input(checkpoint_kind="local")):
                with self.subTest(evidence=evidence):
                    with self.store._jobs.transaction() as db:
                        db.execute(
                            "UPDATE jobs SET metadata=json_set(metadata,'$.launch_inputs',json(?)) WHERE job_id='old'",
                            (json.dumps({"first": evidence}),),
                        )
                    with self.assertRaises(HTTPException) as error:
                        await retry_worker_job("old", actor())
                    self.assertEqual(error.exception.status_code, 409)

    async def test_old_record_and_unresolved_checkpoint_are_refused(self):
        with patch(MANAGER, return_value=self.manager):
            await self.store.update_job("old", {"metadata": {"launch_inputs": None}})
            with self.assertRaisesRegex(Exception, "verifiable worker launch record"):
                await retry_worker_job("old", actor())
            await self.store.update_job(
                "old", {"metadata": {"launch_inputs": {"first": launch_input(checkpoint_kind="unverifiable")}}}
            )
            with self.assertRaisesRegex(Exception, "checkpoint input is ambiguous"):
                await retry_worker_job("old", actor())

    async def test_group_replay_only_pushes_when_every_rank_has_revision(self):
        workers = [
            Worker(
                worker_id=worker_id,
                name=worker_id,
                worker_type=WorkerType.PERSISTENT,
                status=WorkerStatus.IDLE,
                token_hash="unused",
                user_id=1,
                gpu_ids=[0],
                distributed_address_override=worker_id,
                revision=revision,
                gpu_info={
                    "worker_replay_protocol": 1,
                    "accelerator": "cuda",
                    "name": "H100",
                    "count": 1,
                    "devices": [{"index": 0}],
                },
            )
            for worker_id, revision in [("first", REVISION), ("second", "2" * 40)]
        ]
        topo = {"nnodes": 2, "nproc_per_node": 1, "master_addr": "first", "master_port": 29500}
        launch = WorkerManager._launch_record(workers, topology=topo, gpu_ids=[[0], [0]])
        await self.store.update_job(
            "old",
            {
                "metadata": {
                    "worker_ids": ["first", "second"],
                    "worker_launch": launch,
                    "launch_inputs": {"second": launch_input()},
                }
            },
        )
        with patch(MANAGER, return_value=self.manager):
            result = await retry_worker_job("old", actor(), require_revision=REVISION)
        job = await self.store.get_job(result["job_id"])
        repo = SimpleNamespace(reserve_group=AsyncMock(return_value=True))
        manager = WorkerManager(repo, self.store, None)
        with (
            patch.object(manager, "_resolve_selected_workers", new=AsyncMock(return_value=workers)),
            patch.object(manager, "_submit_event", new=AsyncMock(return_value={"config": job.metadata["config"]})),
            patch(f"{ROUTES}.is_worker_connected", return_value=True),
            patch(f"{ROUTES}.push_group_commands", return_value=True) as push,
        ):
            await manager._dispatch_group(job)
            repo.reserve_group.assert_not_awaited()
            push.assert_not_called()
            workers[1].revision = REVISION
            workers[0].distributed_address_override = "replacement-address"
            workers[0].gpu_circuit_breaker_enabled = False
            workers[1].gpu_slowdown_polls = 3
            await manager._dispatch_group(job)
        repo.reserve_group.assert_awaited_once_with(["first", "second"], job.job_id)
        commands = push.call_args.args[0]
        self.assertEqual(list(commands), ["first", "second"])
        self.assertFalse(commands["first"]["gpu_circuit_breaker_enabled"])
        self.assertTrue(commands["second"]["gpu_circuit_breaker_enabled"])
        self.assertEqual(commands["first"]["gpu_slowdown_polls"], 1)
        self.assertEqual(commands["second"]["gpu_slowdown_polls"], 3)
        for rank, event in enumerate(commands.values()):
            self.assertEqual(event["expected_worker_revision"], REVISION)
            self.assertEqual(event["distributed"]["node_rank"], rank)
            self.assertEqual(event["distributed"]["master_addr"], "replacement-address")
            self.assertEqual(event["replay_input"], launch_input())
            self.assertEqual(event["replay_output_nonce"], job.metadata["replay_output_nonce"])


class TestWorkerRetryInputs(unittest.TestCase):
    def test_replay_keeps_concrete_input_and_isolates_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "run" / "checkpoint-20"
            checkpoint.mkdir(parents=True)
            dataloader = root / "dataset.json"
            dataloader.write_text('[{"id": "source"}]')
            snapshot = {
                "output_dir": str(checkpoint.parent),
                "resume_from_checkpoint": checkpoint.name,
                "data_backend_config": str(dataloader),
                "delete_invalid_checkpoints": True,
            }
            original = {}
            (root / "old").mkdir()
            WorkerAgent._prepare_replay_inputs(original, snapshot.copy(), root / "old")
            self.assertEqual(original["launch_input"]["checkpoint_kind"], "local")
            replay = {
                "job_id": "new",
                "replay_input": original["launch_input"],
                "replay_output_nonce": REPLAY_NONCE,
            }
            config = snapshot.copy()
            (root / "new").mkdir()
            result = WorkerAgent._prepare_replay_inputs(replay, config, root / "new")
            self.assertEqual(result, checkpoint.resolve())
            self.assertEqual(config["output_dir"], str(checkpoint.parent.with_name("run-retry-new").resolve()))
            self.assertFalse(config["delete_invalid_checkpoints"])
            self.assertEqual(Path(config["data_backend_config"]).read_bytes(), dataloader.read_bytes())
            dataloader.write_text('[{"id": "drift"}]')
            with self.assertRaisesRegex(ValueError, "input changed"):
                WorkerAgent._prepare_replay_inputs(replay, snapshot.copy(), root / "new")
            dataloader.write_text('[{"id": "source"}]')
            checkpoint.rmdir()
            with self.assertRaisesRegex(ValueError, "input changed"):
                WorkerAgent._prepare_replay_inputs(replay, snapshot.copy(), root / "new")

    def test_two_ranks_can_claim_shared_or_disjoint_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "shared" / "run-retry"
            ready = Barrier(2)

            def claim(rank):
                ready.wait(timeout=5)
                WorkerAgent._claim_replay_output(output, REPLAY_NONCE, rank)

            with ThreadPoolExecutor(max_workers=2) as executor:
                list(executor.map(claim, (0, 1)))
            WorkerAgent._claim_replay_output(output, REPLAY_NONCE, 2)
            WorkerAgent._claim_replay_output(root / "node-local" / "run-retry", REPLAY_NONCE, 1)
            with self.assertRaisesRegex(ValueError, "rank has already claimed"):
                WorkerAgent._claim_replay_output(output, REPLAY_NONCE, 1)

    def test_existing_output_must_have_this_replays_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "existing"
            existing.mkdir()
            (existing / "checkpoint-1").mkdir()
            claimed = root / "different-replay"
            WorkerAgent._claim_replay_output(claimed, "2" * 32, 0)
            symlink = root / "symlink-to-existing"
            symlink.symlink_to(claimed, target_is_directory=True)
            for path in (existing, claimed, symlink):
                with self.subTest(path=path.name):
                    with self.assertRaisesRegex(ValueError, "directory"):
                        WorkerAgent._claim_replay_output(path, REPLAY_NONCE, 1)
            self.assertTrue((existing / "checkpoint-1").is_dir())

    def test_cli_json_and_server_scope_contract(self):
        app = FastAPI()
        app.include_router(router, prefix="/api/cloud")
        app.dependency_overrides[retry_submitter] = actor

        @app.middleware("http")
        async def bind_run(request, call_next):
            request.scope["simpletuner_agent_run"] = {"id": "run", "job_id": "old"}
            return await call_next(request)

        response = {"success": True, "job_id": "new", "parent_job_id": "old", "status": "pending"}
        replay = "simpletuner.simpletuner_sdk.server.services.worker_retry.retry_worker_job"
        with patch(replay, new=AsyncMock(return_value=response)) as mock:
            client = TestClient(app)
            result = client.post("/api/cloud/jobs/old/retry", json={"require_revision": REVISION, "bound_job_id": "wrong"})
        self.assertEqual(result.json(), response)
        self.assertEqual(
            mock.await_args.kwargs,
            {
                "require_revision": REVISION,
                "idempotency_key": None,
                "agent_run_id": "run",
                "bound_job_id": "old",
            },
        )
        args = Namespace(job_id="old", require_revision=REVISION, idempotency_key="run", format="json")
        with (
            patch("simpletuner.cli.jobs.cloud_api_request", return_value=response) as api,
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(_jobs_retry(args), 0)
        api.assert_called_once_with(
            "POST",
            "/api/cloud/jobs/old/retry",
            {"require_revision": REVISION, "idempotency_key": "run"},
            raise_errors=True,
        )
        self.assertEqual(json.loads(out.getvalue()), response)
