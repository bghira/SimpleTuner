"""Integration tests for cloud job submission flow.

Tests the full lifecycle of cloud jobs including:
- Pre-submission checks
- Job submission
- Status updates via webhooks
- Job cancellation
- Concurrent access patterns
"""

import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
from simpletuner.simpletuner_sdk.server.services.cloud.base import CloudJobStatus, JobType, UnifiedJob


class TestJobSubmissionIntegration(unittest.IsolatedAsyncioTestCase):
    """Integration tests for the full job submission flow."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        # Reset all storage singletons for test isolation
        AsyncJobStore._instance = None
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore

        BaseSQLiteStore._instances.clear()

        self.temp_dir = tempfile.mkdtemp()
        self.config_dir = Path(self.temp_dir)
        self.store = AsyncJobStore(self.config_dir)
        await self.store._ensure_initialized()

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        import shutil

        await self.store.close()
        AsyncJobStore._instance = None
        # Clear BaseSQLiteStore singletons
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore

        BaseSQLiteStore._instances.clear()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    async def test_profile_pricing_survives_poll_and_import(self):
        from simpletuner.simpletuner_sdk.server.services.cloud import job_sync
        from simpletuner.simpletuner_sdk.server.services.cloud.replicate_client import ReplicateCogClient

        client = ReplicateCogClient()
        client._secrets = MagicMock()
        http = AsyncMock()
        client._get_http_client = AsyncMock(return_value=http)
        response = http.get.return_value = MagicMock()
        self.enterContext(patch.object(job_sync.ProviderFactory, "get_provider", return_value=client))
        await self.store.save_provider_config("replicate", {"hardware_info": {"gpu-h100": {"cost_per_second": 0.002}}})
        result = dict(
            id="priced",
            status="processing",
            created_at=datetime.now(timezone.utc).isoformat(),
            model="simpletuner/advanced-trainer-h100-x4",
            metrics={"predict_time": 100},
        )
        response.json.return_value = {
            "results": [result, {**result, "model": "unknown", "id": "other", "status": "succeeded"}]
        }
        self.assertEqual(await job_sync.sync_replicate_jobs(self.store), (2, 0))
        self.assertIsNone((await self.store.get_job("other")).cost_usd)
        job = await self.store.get_job("priced")
        self.assertEqual(job.hardware_type, "4x H100")
        self.assertAlmostEqual(job.cost_usd, 0.8)
        await self.store.update_job("priced", {"metadata": {"usd_per_second": 0.01}})
        response.json.return_value = {"id": "priced", "status": "succeeded", "metrics": {"predict_time": 200}}
        self.assertEqual(await job_sync.sync_active_job_statuses(self.store), 1)
        self.assertEqual((await self.store.get_job("priced")).cost_usd, 2)
        response.json.return_value = {"results": [{**result, "status": "succeeded", "metrics": {}}]}
        self.assertEqual(await job_sync.sync_replicate_jobs(self.store), (0, 1))
        self.assertEqual((await self.store.get_job("priced")).cost_usd, 2)

    async def test_imported_prediction_is_history_through_poll_and_resync(self):
        from simpletuner.simpletuner_sdk.server.services.agents.store import AgentStore
        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig, AgentTemplate
        from simpletuner.simpletuner_sdk.server.services.cloud import job_sync
        from simpletuner.simpletuner_sdk.server.services.cloud.replicate_client import ABORTED_REASON, ReplicateCogClient

        agents = AgentStore(self.store._db_path)
        agents.save_config(AgentConfig(enabled=True))
        agents.save_template(
            AgentTemplate(
                name="inspect", prompt="inspect", enabled=True, events=["job.queued", "job.failed", "job.cancelled"]
            )
        )
        prediction = {"id": "prediction", "status": "starting", "created_at": "2026-01-01T00:00:00Z", "model": "trainer"}
        client = ReplicateCogClient()
        client._secrets = MagicMock()
        http = AsyncMock()
        client._get_http_client = AsyncMock(return_value=http)
        http.get.return_value = MagicMock()
        self.enterContext(patch.object(job_sync.ProviderFactory, "get_provider", return_value=client))

        http.get.return_value.json.return_value = {"results": [prediction]}
        self.assertEqual(await job_sync.sync_replicate_jobs(self.store), (1, 0))
        self.assertEqual(await self.store._jobs.list_pending_by_priority(), [])
        self.assertIsNone(agents.next_run())

        prediction.update(status="aborted", started_at=None, completed_at="2026-01-01T00:14:59Z")
        http.get.return_value.json.return_value = prediction
        on_change = AsyncMock()
        self.assertEqual(await job_sync.sync_active_job_statuses(self.store, on_change), 1)
        on_change.assert_awaited_once_with("prediction", "cancelled")
        self.assertEqual(await client.get_job_logs("prediction"), ABORTED_REASON)

        # Older schedulers could record a start even after provider completion.
        await self.store.update_job("prediction", {"status": "running", "started_at": "2026-01-02T00:00:00Z"})
        http.get.return_value.json.return_value = {
            "results": [prediction, {**prediction, "id": "other", "status": "failed"}]
        }
        self.assertEqual(await job_sync.sync_replicate_jobs(self.store), (1, 1))
        job = await self.store.get_job("prediction")
        self.assertEqual(job.completed_at, prediction["completed_at"])
        self.assertEqual((job.status, job.error_message, job.attempt), ("cancelled", ABORTED_REASON, 1))
        self.assertIsNone(job.started_at)
        self.assertIsNone(job.duration_seconds)
        self.assertIsNone(agents.next_run())
        http.post.assert_not_awaited()

    async def test_downloading_replicate_predictions_does_not_fill_the_approval_queue(self) -> None:
        import httpx

        from simpletuner.simpletuner_sdk.server.routes import queue
        from simpletuner.simpletuner_sdk.server.routes.cloud import jobs
        from simpletuner.simpletuner_sdk.server.services.cloud import job_sync
        from simpletuner.simpletuner_sdk.server.services.cloud.queue import JobRepoQueueAdapter
        from simpletuner.simpletuner_sdk.server.services.cloud.replicate_client import ReplicateCogClient

        statuses = ("succeeded", "failed", "canceled", "processing", "starting")
        predictions = [
            {
                "id": f"replicate-{index:03d}",
                "status": statuses[index % len(statuses)],
                "created_at": "2026-01-02T00:00:00Z",
                "model": "fixture/trainer",
            }
            for index in range(100)
        ]

        def download(request: httpx.Request) -> httpx.Response:
            self.assertEqual((request.method, request.url.path), ("GET", "/v1/predictions"))
            return httpx.Response(200, json={"results": predictions})

        client = ReplicateCogClient()
        client._secrets = MagicMock()
        adapter = JobRepoQueueAdapter(self.store._jobs)
        async with httpx.AsyncClient(transport=httpx.MockTransport(download)) as http:
            with (
                patch.object(client, "_get_http_client", return_value=http),
                patch.object(job_sync.ProviderFactory, "get_provider", return_value=client),
                patch.object(jobs, "get_job_store", return_value=self.store),
                patch.object(queue, "QueueStore", return_value=adapter),
            ):
                await jobs.sync_jobs()

                history = await self.store.list_jobs(limit=100)
                self.assertEqual({job.job_id for job in history}, {prediction["id"] for prediction in predictions})
                self.assertTrue(all(job.metadata["imported"] and not job.requires_approval for job in history))
                approval_rows = await queue.list_queue(status_filter="blocked", limit=100, offset=0, user=None)
                self.assertEqual(approval_rows.entries, [])

                await self.store.add_job(
                    UnifiedJob(
                        job_id="local-awaiting-approval",
                        job_type=JobType.LOCAL,
                        provider="local",
                        config_name="fixture",
                        status="pending",
                        created_at="2026-01-01T00:00:00Z",
                        requires_approval=True,
                    )
                )
                await jobs.sync_jobs()
                approval_rows = await queue.list_queue(status_filter="blocked", limit=1, offset=0, user=None)
                self.assertEqual(
                    [(entry.job_id, entry.status) for entry in approval_rows.entries],
                    [("local-awaiting-approval", "blocked")],
                )

    async def test_replicate_history_repairs_output_only_from_an_authoritative_provider_url(self):
        from simpletuner.simpletuner_sdk.server.services.cloud import job_sync
        from simpletuner.simpletuner_sdk.server.services.cloud.replicate_client import ReplicateCogClient

        client = ReplicateCogClient()
        client._secrets = MagicMock()
        http = AsyncMock()
        result = MagicMock()
        http.get.return_value = result
        client._get_http_client = AsyncMock(return_value=http)
        self.enterContext(patch.object(job_sync.ProviderFactory, "get_provider", return_value=client))

        await self.store.add_job(
            UnifiedJob(
                job_id="training-run",
                job_type=JobType.CLOUD,
                provider="replicate",
                status="running",
                config_name="fixture",
                created_at="2026-01-01T00:00:00Z",
                output_url="https://huggingface.co/checkpoint",
                metadata={"prediction_id": "prediction"},
            )
        )
        result.json.return_value = {
            "id": "prediction",
            "status": "succeeded",
            "output": "https://huggingface.co/studio/checkpoint",
        }
        self.assertEqual(await job_sync.sync_active_job_statuses(self.store), 1)
        updated = await self.store.get_job("training-run")
        self.assertEqual(updated.output_url, "https://huggingface.co/studio/checkpoint")

        result.json.return_value = {
            "results": [{"id": "prediction", "status": "succeeded", "output": "https://huggingface.co/checkpoint"}]
        }
        self.assertEqual(await job_sync.sync_replicate_jobs(self.store), (0, 1))
        self.assertEqual((await self.store.get_job("training-run")).output_url, updated.output_url)

    async def test_managed_replicate_submission_posts_once_and_waits_for_provider(self):
        from simpletuner.helpers.publishing import hub_destination
        from simpletuner.simpletuner_sdk.server.services.cloud import background_tasks, circuit_breaker, job_submission
        from simpletuner.simpletuner_sdk.server.services.cloud.queue import JobRepoQueueAdapter, QueueScheduler
        from simpletuner.simpletuner_sdk.server.services.cloud.replicate_client import REPLICATE_API_BASE, ReplicateCogClient

        client = ReplicateCogClient()
        client.get_token_for_user = AsyncMock(return_value="fixture")
        client.get_effective_version = AsyncMock(return_value="trainer:revision")
        http = AsyncMock()
        response = MagicMock()
        response.json.return_value = {"id": "new-prediction", "status": "starting"}
        http.post.return_value = response
        client._get_http_client = AsyncMock(return_value=http)
        service = job_submission.JobSubmissionService(self.store)
        service._build_snapshot_metadata = AsyncMock(return_value={})
        scheduler = QueueScheduler(JobRepoQueueAdapter(self.store._jobs))
        dispatch = AsyncMock()
        scheduler.set_dispatch_callback(dispatch)
        with (
            patch.object(job_submission.ProviderFactory, "get_provider", return_value=client),
            patch.object(hub_destination, "HfApi") as api,
            patch.object(service, "_get_hf_token", return_value="fixture-hf-token"),
            patch.object(background_tasks, "get_queue_scheduler", return_value=scheduler),
            patch.object(circuit_breaker, "get_circuit_breaker", AsyncMock(return_value=AsyncMock())),
        ):
            config = {"--push_to_hub": True, "--hub_model_id": "studio/checkpoint"}
            result = await service.submit(job_submission.SubmissionContext(config=config, dataloader_config=[]))
            api.assert_not_called()
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.job_id, "new-prediction")
        self.assertEqual(await scheduler.process_queue(), (0, []))
        dispatch.assert_not_awaited()
        http.post.assert_awaited_once()
        self.assertEqual(http.post.await_args.args, (f"{REPLICATE_API_BASE}/predictions",))
        job = await self.store.get_job(result.job_id)
        self.assertEqual((job.status, job.attempt, job.started_at), ("queued", 1, None))
        self.assertEqual(job.metadata["prediction_id"], result.job_id)
        self.assertEqual(http.post.await_args.kwargs["json"]["input"]["hub_model_id"], "studio/checkpoint")
        self.assertEqual(job.output_url, "https://huggingface.co/studio/checkpoint")
        self.assertNotIn("imported", job.metadata)

    async def test_replicate_model_downloads_without_hub_publishing(self):
        from simpletuner.simpletuner_sdk.server.services import output_storage
        from simpletuner.simpletuner_sdk.server.services.cloud import circuit_breaker, job_submission
        from simpletuner.simpletuner_sdk.server.services.cloud.credential_resolver import ReplicateCredential
        from simpletuner.simpletuner_sdk.server.services.cloud.replicate_client import ReplicateCogClient

        resolver = AsyncMock()
        resolver.resolve_replicate_credential.return_value = ReplicateCredential("fixture-provider")
        client = ReplicateCogClient()
        client.get_effective_version = AsyncMock(return_value="version")
        client.get_token_for_user = AsyncMock(return_value="fixture-provider")
        http = AsyncMock()
        http.post.return_value = MagicMock()
        client._get_http_client = AsyncMock(return_value=http)
        service = job_submission.JobSubmissionService(self.store)
        service._build_snapshot_metadata = AsyncMock(return_value={})
        service._enqueue_job = AsyncMock()
        with (
            patch.object(job_submission.ProviderFactory, "get_provider", return_value=client),
            patch.object(job_submission, "get_credential_resolver", return_value=resolver),
            patch.object(circuit_breaker, "get_circuit_breaker", AsyncMock(return_value=AsyncMock())),
            patch.object(output_storage, "apply_output_default", return_value=None),
            patch.object(service, "_get_hf_token") as publishing_token,
        ):
            for owner, token in ((17, "fixture-download"), (18, None), (None, None)):
                with self.subTest(owner=owner):
                    resolver.get_worker_hf_token.reset_mock()
                    resolver.get_worker_hf_token.return_value = token
                    http.post.return_value.json.return_value = {"id": f"prediction-{owner}", "status": "starting"}
                    config = {"--model_family": "cosmos2image", "--model_flavour": "2b", "--push_to_hub": "false"}
                    result = await service.submit(job_submission.SubmissionContext(config, [], user_id=owner))
                    self.assertTrue(result.success, result.error)
                    inputs = http.post.await_args.kwargs["json"]["input"]
                    self.assertEqual(inputs.pop("hf_token", None), token)
                    self.assertNotIn("hub_model_id", inputs)
                    self.assertIs(json.loads(inputs["config_json"])["--push_to_hub"], False)
                    self.assertNotIn("fixture-download", repr(inputs))
                    self.assertNotIn("fixture-download", repr((await self.store.get_job(result.job_id)).metadata))
                    if owner is None:
                        resolver.get_worker_hf_token.assert_not_awaited()
                    else:
                        resolver.get_worker_hf_token.assert_awaited_once_with(owner)
            publishing_token.assert_not_called()

    async def test_named_credential_is_used_for_upload_submission_and_followups(self) -> None:
        import httpx

        from simpletuner.helpers.publishing import hub_destination
        from simpletuner.simpletuner_sdk.server.services.cloud import (
            circuit_breaker,
            cloud_upload_service,
            credential_resolver,
            job_logs,
            job_submission,
            job_sync,
        )
        from simpletuner.simpletuner_sdk.server.services.cloud.replicate_client import ReplicateCogClient

        archive = self.config_dir / "dataset.zip"
        archive.write_bytes(b"fixture archive")
        owner = 17
        token = "fixture-owner-token"
        hf_token = "fixture-publishing-token"
        resolver = AsyncMock()
        resolver.resolve_replicate_credential.return_value = credential_resolver.ReplicateCredential(token, "training")
        resolver.get_credential.return_value = token
        provider = ReplicateCogClient()
        calls = []

        def rep(request):
            self.assertEqual(request.headers["authorization"], f"Bearer {token}")
            method, path = request.method, request.url.path
            calls.append((method, path))
            if path == "/v1/files":
                return httpx.Response(201, json={"urls": {"get": "https://example.com/dataset"}})
            if path.endswith("/versions"):
                return httpx.Response(200, json={"results": [{"id": "version", "created_at": "2026-01-01T00:00:00Z"}]})
            if path == "/v1/predictions":
                inputs = json.loads(request.content)["input"]
                self.assertEqual(inputs["images"], "https://example.com/dataset")
                self.assertEqual(inputs["hf_token"], hf_token)
                self.assertEqual(inputs["hub_model_id"], "publisher/checkpoint")
                self.assertEqual(json.loads(inputs["config_json"])["--hub_model_id"], "publisher/checkpoint")
                return httpx.Response(201, json={"id": "owner-prediction", "status": "starting"})
            if path == "/v1/predictions/owner-prediction":
                return httpx.Response(200, json={"id": "owner-prediction", "status": "processing", "logs": "Running"})
            self.fail(f"Unexpected Replicate request {method} {path}")

        async def upload_only(service, *_args, **_kwargs):
            return await service._backend.upload_archive(str(archive))

        service = job_submission.JobSubmissionService(self.store)
        service._build_snapshot_metadata = AsyncMock(return_value={})
        service._enqueue_job = AsyncMock()
        config = {"push_to_hub": True, "hub_model_id": "checkpoint"}
        ctx = job_submission.SubmissionContext(config=config, dataloader_config=[], user_id=owner)
        async with httpx.AsyncClient(transport=httpx.MockTransport(rep)) as http:
            with (
                patch.object(job_submission.ProviderFactory, "get_provider", return_value=provider),
                patch.object(service, "_get_hf_token", return_value=hf_token),
                patch.object(hub_destination, "HfApi") as api,
                patch.object(provider, "_get_http_client", return_value=http),
                patch.object(credential_resolver, "get_credential_resolver", return_value=resolver),
                patch.object(job_submission, "get_credential_resolver", return_value=resolver),
                patch.object(cloud_upload_service.ReplicateUploadBackend, "_get_http_client", return_value=http),
                patch.object(cloud_upload_service.CloudUploadService, "has_local_data", return_value=True),
                patch.object(cloud_upload_service.CloudUploadService, "package_and_upload", new=upload_only),
                patch.object(circuit_breaker, "get_circuit_breaker", AsyncMock(return_value=AsyncMock())),
            ):
                api.return_value.whoami.return_value = {"name": "publisher"}
                result = await service.submit(ctx)
                resolver.get_worker_hf_token.assert_not_awaited()
                api.return_value.whoami.assert_called_once_with(token=hf_token)
                self.assertTrue(result.success, result.error)
                job = await self.store.get_job(result.job_id)
                self.assertEqual(job.user_id, owner)
                self.assertEqual(job.output_url, "https://huggingface.co/publisher/checkpoint")
                self.assertEqual(config["hub_model_id"], "checkpoint")
                self.assertNotIn(hf_token, str(job.metadata))
                self.assertEqual(job.metadata["replicate_credential_name"], "training")
                self.assertAlmostEqual(job.metadata["usd_per_second"], 0.001525)
                self.assertNotIn(token, str(job.metadata))
                self.assertEqual(await job_logs._fetch_cloud_logs(job), "Running")
                self.assertEqual(await job_sync.sync_active_job_statuses(self.store), 1)
                resolver.get_credential.assert_awaited_with("replicate", "training", owner)
                resolver.get_credential.return_value = None
                with self.assertRaisesRegex(RuntimeError, "no longer available"):
                    await credential_resolver.get_replicate_job_auth(job)
        self.assertEqual(
            calls,
            [
                ("POST", "/v1/files"),
                ("GET", "/v1/models/simpletuner/advanced-trainer-h100/versions"),
                ("POST", "/v1/predictions"),
                ("GET", "/v1/predictions/owner-prediction"),
                ("GET", "/v1/predictions/owner-prediction"),
            ],
        )

    async def test_full_job_lifecycle_success(self) -> None:
        """Test complete job lifecycle: pending -> uploading -> running -> completed."""
        # 1. Create job in pending state
        job_id = "lifecycle-test-001"
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.CLOUD,
            provider="replicate",
            status=CloudJobStatus.PENDING.value,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        await self.store.add_job(job)

        # Verify initial state
        retrieved = await self.store.get_job(job_id)
        self.assertEqual(retrieved.status, CloudJobStatus.PENDING.value)

        # 2. Transition to uploading
        await self.store.update_job(job_id, {"status": CloudJobStatus.UPLOADING.value})
        retrieved = await self.store.get_job(job_id)
        self.assertEqual(retrieved.status, CloudJobStatus.UPLOADING.value)

        # 3. Transition to queued (upload complete, waiting for provider)
        await self.store.update_job(job_id, {"status": CloudJobStatus.QUEUED.value})
        retrieved = await self.store.get_job(job_id)
        self.assertEqual(retrieved.status, CloudJobStatus.QUEUED.value)

        # 4. Transition to running
        started_at = datetime.now(timezone.utc).isoformat()
        await self.store.update_job(
            job_id,
            {
                "status": CloudJobStatus.RUNNING.value,
                "started_at": started_at,
            },
        )
        retrieved = await self.store.get_job(job_id)
        self.assertEqual(retrieved.status, CloudJobStatus.RUNNING.value)
        self.assertEqual(retrieved.started_at, started_at)

        # 5. Transition to completed
        completed_at = datetime.now(timezone.utc).isoformat()
        await self.store.update_job(
            job_id,
            {
                "status": CloudJobStatus.COMPLETED.value,
                "completed_at": completed_at,
                "cost_usd": 2.50,
                "output_url": "https://example.com/output.safetensors",
            },
        )
        retrieved = await self.store.get_job(job_id)
        self.assertEqual(retrieved.status, CloudJobStatus.COMPLETED.value)
        self.assertEqual(retrieved.completed_at, completed_at)
        self.assertEqual(retrieved.cost_usd, 2.50)
        self.assertEqual(retrieved.output_url, "https://example.com/output.safetensors")

    async def test_full_job_lifecycle_failure(self) -> None:
        """Test job lifecycle with failure: pending -> running -> failed."""
        job_id = "lifecycle-fail-001"
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.CLOUD,
            provider="replicate",
            status=CloudJobStatus.PENDING.value,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        await self.store.add_job(job)

        # Transition to running
        await self.store.update_job(
            job_id,
            {
                "status": CloudJobStatus.RUNNING.value,
                "started_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        # Simulate failure
        error_message = "CUDA out of memory"
        await self.store.update_job(
            job_id,
            {
                "status": CloudJobStatus.FAILED.value,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "error_message": error_message,
            },
        )

        retrieved = await self.store.get_job(job_id)
        self.assertEqual(retrieved.status, CloudJobStatus.FAILED.value)
        self.assertEqual(retrieved.error_message, error_message)

    async def test_job_cancellation_flow(self) -> None:
        """Test job cancellation at various stages."""
        # Test cancellation while pending
        job_id = "cancel-pending-001"
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.CLOUD,
            provider="replicate",
            status=CloudJobStatus.PENDING.value,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        await self.store.add_job(job)
        await self.store.update_job(job_id, {"status": CloudJobStatus.CANCELLED.value})

        retrieved = await self.store.get_job(job_id)
        self.assertEqual(retrieved.status, CloudJobStatus.CANCELLED.value)

        # Test cancellation while running
        job_id2 = "cancel-running-001"
        job2 = UnifiedJob(
            job_id=job_id2,
            job_type=JobType.CLOUD,
            provider="replicate",
            status=CloudJobStatus.RUNNING.value,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        await self.store.add_job(job2)
        await self.store.update_job(
            job_id2,
            {
                "status": CloudJobStatus.CANCELLED.value,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        retrieved = await self.store.get_job(job_id2)
        self.assertEqual(retrieved.status, CloudJobStatus.CANCELLED.value)

    async def test_webhook_status_update_flow(self) -> None:
        """Test that webhook status updates work correctly."""
        job_id = "webhook-test-001"
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.CLOUD,
            provider="replicate",
            status=CloudJobStatus.QUEUED.value,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        await self.store.add_job(job)

        # Simulate webhook updates
        webhook_events = [
            {"status": CloudJobStatus.RUNNING.value, "started_at": datetime.now(timezone.utc).isoformat()},
            {
                "status": CloudJobStatus.COMPLETED.value,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "cost_usd": 1.25,
            },
        ]

        for event in webhook_events:
            await self.store.update_job(job_id, event)

        retrieved = await self.store.get_job(job_id)
        self.assertEqual(retrieved.status, CloudJobStatus.COMPLETED.value)
        self.assertEqual(retrieved.cost_usd, 1.25)

    async def test_status_normalization_from_external(self) -> None:
        """Test that external status strings are normalized correctly."""
        # Test American vs British spelling
        self.assertEqual(CloudJobStatus.from_external("canceled"), CloudJobStatus.CANCELLED)
        self.assertEqual(CloudJobStatus.from_external("cancelled"), CloudJobStatus.CANCELLED)

        # Test Replicate-specific statuses
        self.assertEqual(CloudJobStatus.from_external("succeeded"), CloudJobStatus.COMPLETED)
        self.assertEqual(CloudJobStatus.from_external("processing"), CloudJobStatus.RUNNING)
        self.assertEqual(CloudJobStatus.from_external("starting"), CloudJobStatus.QUEUED)

    async def test_multiple_jobs_concurrent_submission(self) -> None:
        """Test submitting multiple jobs concurrently."""
        num_jobs = 10
        jobs = []

        # Create multiple jobs concurrently
        async def create_job(i: int) -> UnifiedJob:
            job = UnifiedJob(
                job_id=f"concurrent-{i:03d}",
                job_type=JobType.CLOUD,
                provider="replicate",
                status=CloudJobStatus.PENDING.value,
                config_name=f"config-{i}",
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            await self.store.add_job(job)
            return job

        jobs = await asyncio.gather(*[create_job(i) for i in range(num_jobs)])
        self.assertEqual(len(jobs), num_jobs)

        # Verify all jobs exist
        all_jobs = await self.store.list_jobs()
        self.assertEqual(len(all_jobs), num_jobs)

        # Verify each job can be retrieved
        for i in range(num_jobs):
            job = await self.store.get_job(f"concurrent-{i:03d}")
            self.assertIsNotNone(job)
            self.assertEqual(job.config_name, f"config-{i}")

    async def test_job_with_upload_token_flow(self) -> None:
        """Test job creation with upload token for secure uploads."""
        import secrets

        upload_token = secrets.token_urlsafe(32)
        job_id = "upload-token-test"

        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.CLOUD,
            provider="replicate",
            status=CloudJobStatus.UPLOADING.value,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
            upload_token=upload_token,
        )
        await self.store.add_job(job)

        # Should find by token while uploading
        found = await self.store.get_job_by_upload_token(upload_token)
        self.assertIsNotNone(found)
        self.assertEqual(found.job_id, job_id)

        # Complete the upload
        await self.store.update_job(job_id, {"status": CloudJobStatus.COMPLETED.value})

        # Should not find by token after completion
        not_found = await self.store.get_job_by_upload_token(upload_token)
        self.assertIsNone(not_found)


class TestConcurrentJobStoreAccess(unittest.IsolatedAsyncioTestCase):
    """Test concurrent access patterns on JobStore using AsyncJobStore."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        # Reset all storage singletons for test isolation
        AsyncJobStore._instance = None
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore

        BaseSQLiteStore._instances.clear()

        self.temp_dir = tempfile.mkdtemp()
        self.config_dir = Path(self.temp_dir)
        self.store = AsyncJobStore(self.config_dir)
        await self.store._ensure_initialized()

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        import shutil

        await self.store.close()
        AsyncJobStore._instance = None
        # Clear BaseSQLiteStore singletons
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore

        BaseSQLiteStore._instances.clear()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    async def test_concurrent_writes_same_job(self) -> None:
        """Test concurrent updates to the same job don't corrupt data."""
        job_id = "concurrent-write-test"
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.CLOUD,
            provider="replicate",
            status=CloudJobStatus.PENDING.value,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        await self.store.add_job(job)

        # Concurrent updates to different fields
        async def update_status():
            await self.store.update_job(job_id, {"status": CloudJobStatus.RUNNING.value})

        async def update_cost():
            await self.store.update_job(job_id, {"cost_usd": 1.50})

        async def update_error():
            await self.store.update_job(job_id, {"error_message": "test error"})

        # Run updates concurrently
        await asyncio.gather(
            update_status(),
            update_cost(),
            update_error(),
        )

        # Verify job is in consistent state
        retrieved = await self.store.get_job(job_id)
        self.assertIsNotNone(retrieved)
        # At least one update should have succeeded for each field
        self.assertIn(retrieved.status, [CloudJobStatus.PENDING.value, CloudJobStatus.RUNNING.value])

    async def test_concurrent_reads_during_writes(self) -> None:
        """Test that reads don't fail during concurrent writes."""
        job_id = "read-during-write"
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.CLOUD,
            provider="replicate",
            status=CloudJobStatus.PENDING.value,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        await self.store.add_job(job)

        results = []
        errors = []

        async def writer():
            for i in range(20):
                await self.store.update_job(job_id, {"cost_usd": float(i)})
                await asyncio.sleep(0.001)

        async def reader():
            for _ in range(50):
                try:
                    job = await self.store.get_job(job_id)
                    if job:
                        results.append(job.cost_usd)
                except Exception as e:
                    errors.append(str(e))
                await asyncio.sleep(0.001)

        # Run readers and writers concurrently
        await asyncio.gather(
            writer(),
            reader(),
            reader(),
            reader(),
        )

        # No errors should occur
        self.assertEqual(len(errors), 0, f"Errors occurred: {errors}")
        # Should have gotten results
        self.assertGreater(len(results), 0)

    async def test_concurrent_job_creation(self) -> None:
        """Test creating many jobs concurrently doesn't cause conflicts."""
        num_jobs = 50
        created_ids = []
        errors = []

        async def create_job(i: int):
            try:
                job = UnifiedJob(
                    job_id=f"batch-{i:04d}",
                    job_type=JobType.CLOUD,
                    provider="replicate",
                    status=CloudJobStatus.PENDING.value,
                    config_name=f"config-{i}",
                    created_at=datetime.now(timezone.utc).isoformat(),
                )
                await self.store.add_job(job)
                created_ids.append(job.job_id)
            except Exception as e:
                errors.append(str(e))

        await asyncio.gather(*[create_job(i) for i in range(num_jobs)])

        self.assertEqual(len(errors), 0, f"Errors: {errors}")
        self.assertEqual(len(created_ids), num_jobs)

        # Verify all jobs exist
        for job_id in created_ids:
            job = await self.store.get_job(job_id)
            self.assertIsNotNone(job, f"Job {job_id} not found")

    async def test_concurrent_list_during_modifications(self) -> None:
        """Test listing jobs while modifications are happening."""
        # Pre-create some jobs
        for i in range(10):
            job = UnifiedJob(
                job_id=f"list-test-{i:03d}",
                job_type=JobType.CLOUD,
                provider="replicate",
                status=CloudJobStatus.PENDING.value,
                config_name=f"config-{i}",
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            await self.store.add_job(job)

        list_results = []
        errors = []

        async def modifier():
            for i in range(10):
                await self.store.update_job(f"list-test-{i:03d}", {"status": CloudJobStatus.RUNNING.value})
                await asyncio.sleep(0.001)

        async def lister():
            for _ in range(20):
                try:
                    jobs = await self.store.list_jobs()
                    list_results.append(len(jobs))
                except Exception as e:
                    errors.append(str(e))
                await asyncio.sleep(0.001)

        await asyncio.gather(modifier(), lister(), lister())

        self.assertEqual(len(errors), 0, f"Errors: {errors}")
        # All lists should return the same count
        self.assertTrue(all(r == 10 for r in list_results))

    async def test_transaction_isolation(self) -> None:
        """Test that updates are atomic and don't interfere."""
        job_id = "isolation-test"
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.CLOUD,
            provider="replicate",
            status=CloudJobStatus.PENDING.value,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
            cost_usd=0.0,
        )
        await self.store.add_job(job)

        # Simulate race condition in incrementing cost
        increment_count = 100

        async def increment_cost():
            for _ in range(increment_count):
                # This is a read-modify-write which could cause lost updates
                # without proper isolation
                current = await self.store.get_job(job_id)
                if current:
                    new_cost = (current.cost_usd or 0.0) + 0.01
                    await self.store.update_job(job_id, {"cost_usd": new_cost})

        # Run concurrent incrementers
        await asyncio.gather(
            increment_cost(),
            increment_cost(),
        )

        # Due to race conditions, final cost might be less than expected
        # This test documents the behavior - in production you'd use
        # SQL UPDATE cost_usd = cost_usd + 0.01 for atomic increments
        final = await self.store.get_job(job_id)
        self.assertIsNotNone(final.cost_usd)
        # At minimum, some updates should have succeeded
        self.assertGreater(final.cost_usd, 0)


class TestAsyncJobStoreConsistency(unittest.IsolatedAsyncioTestCase):
    """Test AsyncJobStore for consistency under concurrent access."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        # Reset all storage singletons for test isolation
        from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore

        AsyncJobStore._instance = None
        BaseSQLiteStore._instances.clear()

        self.temp_dir = tempfile.mkdtemp()
        self.config_dir = Path(self.temp_dir)
        self.async_store = AsyncJobStore(self.config_dir)
        await self.async_store._ensure_initialized()

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        import shutil

        from simpletuner.simpletuner_sdk.server.services.cloud.async_job_store import AsyncJobStore
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore

        await self.async_store.close()
        AsyncJobStore._instance = None
        BaseSQLiteStore._instances.clear()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    async def test_async_store_basic_operations(self) -> None:
        """Test basic CRUD operations on AsyncJobStore."""
        job = UnifiedJob(
            job_id="async-test-001",
            job_type=JobType.CLOUD,
            provider="replicate",
            status=CloudJobStatus.PENDING.value,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        # Create
        await self.async_store.add_job(job)

        # Read
        retrieved = await self.async_store.get_job("async-test-001")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.config_name, "test-config")

        # Update
        await self.async_store.update_job("async-test-001", {"status": CloudJobStatus.RUNNING.value})
        retrieved = await self.async_store.get_job("async-test-001")
        self.assertEqual(retrieved.status, CloudJobStatus.RUNNING.value)

        # Delete
        success = await self.async_store.delete_job("async-test-001")
        self.assertTrue(success)
        self.assertIsNone(await self.async_store.get_job("async-test-001"))

    async def test_async_store_concurrent_writes(self) -> None:
        """Test concurrent writes to AsyncJobStore."""
        num_jobs = 20
        errors = []

        async def create_and_update(i: int):
            try:
                job = UnifiedJob(
                    job_id=f"async-concurrent-{i:03d}",
                    job_type=JobType.CLOUD,
                    provider="replicate",
                    status=CloudJobStatus.PENDING.value,
                    config_name=f"config-{i}",
                    created_at=datetime.now(timezone.utc).isoformat(),
                )
                await self.async_store.add_job(job)

                # Update the job multiple times
                for status in [CloudJobStatus.UPLOADING, CloudJobStatus.QUEUED, CloudJobStatus.RUNNING]:
                    await self.async_store.update_job(f"async-concurrent-{i:03d}", {"status": status.value})
            except Exception as e:
                errors.append(f"Job {i}: {e}")

        await asyncio.gather(*[create_and_update(i) for i in range(num_jobs)])

        self.assertEqual(len(errors), 0, f"Errors: {errors}")

        # Verify all jobs exist and are in expected state
        jobs = await self.async_store.list_jobs()
        self.assertEqual(len(jobs), num_jobs)


class TestQueueStoreIntegration(unittest.IsolatedAsyncioTestCase):
    """Integration tests for queue-based job scheduling."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        import os

        # Reset all storage singletons for test isolation
        AsyncJobStore._instance = None
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore

        BaseSQLiteStore._instances.clear()

        self.temp_dir = tempfile.mkdtemp()

        # Set SIMPLETUNER_CONFIG_DIR for proper test isolation
        self._previous_config_dir = os.environ.get("SIMPLETUNER_CONFIG_DIR")
        os.environ["SIMPLETUNER_CONFIG_DIR"] = self.temp_dir

        # Reset JobRepository singleton to pick up new config dir
        from simpletuner.simpletuner_sdk.server.services.cloud.storage import job_repository

        job_repository._job_repository = None

        from simpletuner.simpletuner_sdk.server.services.cloud.queue import (
            JobRepoQueueAdapter,
            QueuePriority,
            QueueStatus,
            get_queue_adapter,
        )
        from simpletuner.simpletuner_sdk.server.services.cloud.queue.scheduler import QueueScheduler

        self.queue_store = get_queue_adapter()
        self.scheduler = QueueScheduler(self.queue_store)
        self.QueuePriority = QueuePriority
        self.QueueStatus = QueueStatus

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        import os
        import shutil

        from simpletuner.simpletuner_sdk.server.services.cloud.storage import job_repository
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.base import BaseSQLiteStore

        job_repository._job_repository = None
        AsyncJobStore._instance = None
        BaseSQLiteStore._instances.clear()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

        # Restore config dir
        if self._previous_config_dir is not None:
            os.environ["SIMPLETUNER_CONFIG_DIR"] = self._previous_config_dir
        else:
            os.environ.pop("SIMPLETUNER_CONFIG_DIR", None)

    async def test_queue_fifo_ordering(self) -> None:
        """Test that jobs are dequeued in FIFO order within same priority."""
        # Add jobs with same priority
        for i in range(5):
            await self.queue_store.add_to_queue(
                job_id=f"fifo-{i:03d}",
                user_id=1,
                priority=self.QueuePriority.NORMAL,
            )
            await asyncio.sleep(0.01)  # Ensure different timestamps

        # Get next ready job using scheduler
        entry = await self.scheduler._get_next_ready()
        self.assertIsNotNone(entry)
        self.assertEqual(entry.job_id, "fifo-000")

    async def test_queue_priority_ordering(self) -> None:
        """Test that higher priority jobs are dequeued first."""
        # Add low priority first
        await self.queue_store.add_to_queue(
            job_id="low-priority",
            user_id=1,
            priority=self.QueuePriority.LOW,
        )

        # Add high priority second
        await self.queue_store.add_to_queue(
            job_id="high-priority",
            user_id=1,
            priority=self.QueuePriority.HIGH,
        )

        # High priority should come first
        entry = await self.scheduler._get_next_ready()
        self.assertEqual(entry.job_id, "high-priority")

    async def test_queue_fair_scheduling_per_user(self) -> None:
        """Test fair scheduling limits jobs per user."""
        from simpletuner.simpletuner_sdk.server.services.cloud.queue.scheduler import QueueScheduler

        # User 1 has one running job
        await self.queue_store.add_to_queue(job_id="user1-running", user_id=1)
        await self.queue_store.mark_running_by_job_id("user1-running")

        # User 1 has another pending job
        await self.queue_store.add_to_queue(job_id="user1-pending", user_id=1)

        # User 2 has a pending job
        await self.queue_store.add_to_queue(job_id="user2-pending", user_id=2)

        # With user_max_concurrent=1, next job should be user2's
        scheduler = QueueScheduler(self.queue_store, max_concurrent=10, user_max_concurrent=1)
        entry = await scheduler._get_next_ready()
        self.assertEqual(entry.job_id, "user2-pending")

    async def test_queue_concurrent_access(self) -> None:
        """Test concurrent queue operations don't corrupt state."""
        errors = []
        added_jobs = []

        async def add_job(i: int):
            try:
                entry = await self.queue_store.add_to_queue(
                    job_id=f"queue-concurrent-{i:03d}",
                    user_id=i % 3,  # Distribute across 3 users
                    priority=self.QueuePriority.NORMAL,
                )
                added_jobs.append(entry.job_id)
            except Exception as e:
                errors.append(str(e))

        await asyncio.gather(*[add_job(i) for i in range(30)])

        self.assertEqual(len(errors), 0, f"Errors: {errors}")
        self.assertEqual(len(added_jobs), 30)

        # Verify queue stats
        stats = await self.queue_store.get_queue_stats()
        # Jobs are stored with status 'queued', check queue_depth which counts pending+queued
        queue_depth = stats.get("queue_depth", 0)
        self.assertEqual(queue_depth, 30)


if __name__ == "__main__":
    unittest.main()
