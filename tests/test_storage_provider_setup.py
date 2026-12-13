import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
from botocore.awsrequest import AWSResponse
from cryptography.fernet import Fernet
from fastapi import FastAPI, HTTPException

from simpletuner.helpers.publishing.providers.s3 import S3PublishingProvider
from simpletuner.simpletuner_sdk.server.routes import storage_providers as routes
from simpletuner.simpletuner_sdk.server.services.cloud.auth.credential_encryption import (
    decrypt_credential,
    encrypt_credential,
)
from simpletuner.simpletuner_sdk.server.services.output_storage import OutputStore, StorageConflict
from simpletuner.simpletuner_sdk.server.services.worker_manager import WorkerManager


class StorageProviderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        OutputStore.reset_instance()
        self.addCleanup(OutputStore.reset_instance)
        self.store = OutputStore(self.root / "settings.db")
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.auth.credential_encryption._get_fernet",
                return_value=Fernet(Fernet.generate_key()),
            )
        )
        self.user = SimpleNamespace(id=7)
        self.account = "a" * 32
        self.body = routes.R2Target(
            account=self.account, bucket="results", jurisdiction="eu", revision=0, name="Training", path="models"
        )

    async def test_bucket_creation_scoped_key_and_worker_upload(self):
        requests = []

        def cloudflare(request):
            requests.append(request)
            result = {}
            if request.url.path.endswith("/buckets"):
                self.assertEqual((request.method, json.loads(request.content)), ("POST", {"name": "results"}))
                self.assertEqual(request.headers["cf-r2-jurisdiction"], "eu")
            elif request.url.path.endswith("/permission_groups"):
                result = [{"name": "Workers R2 Storage Bucket Item Write", "id": "object-write"}]
            elif request.url.path.endswith("/tokens"):
                (policy,) = json.loads(request.content)["policies"]
                self.assertEqual(
                    policy,
                    {
                        "effect": "allow",
                        "permission_groups": [{"id": "object-write"}],
                        "resources": {f"com.cloudflare.edge.r2.bucket.{self.account}_eu_results": "*"},
                    },
                )
                result = {"id": "bucket-token-id", "value": "issued-token-value"}
            else:
                self.assertEqual(request.url.path, f"/accounts/{self.account}/r2/buckets/results")
            return httpx.Response(200, json={"success": True, "result": result})

        async with httpx.AsyncClient(base_url="https://api.example", transport=httpx.MockTransport(cloudflare)) as client:
            connection = (client, self.account)
            self.assertEqual(await routes.create_bucket(self.body, connection), {"bucket": "results"})
            saved = await routes.save_r2_target(self.body, connection, self.user)
            with self.assertRaises(HTTPException) as conflict:
                await routes.save_r2_target(self.body, connection, self.user)
            self.assertEqual(conflict.exception.status_code, 409)
        self.assertEqual(len(requests), 4)
        self.assertNotIn("bucket-token-id", json.dumps(saved))
        settings = self.store.read(7)
        settings.worker = "Training"
        self.store.save(7, settings)
        job = SimpleNamespace(job_id="run", user_id=7, provider="worker", metadata={"config": {}}, upload_token=None)
        worker = SimpleNamespace(worker_id="worker", user_id=7, provider=None)
        event = await WorkerManager._submit_event(job, [worker])
        worker.user_id = 8
        with self.assertRaises(StorageConflict):
            await WorkerManager._submit_event(job, [worker])
        keys = event["output_credentials"]
        self.assertEqual(keys["SIMPLETUNER_OUTPUT_SECRET_KEY"], hashlib.sha256(b"issued-token-value").hexdigest())
        self.assertNotIn(keys["SIMPLETUNER_OUTPUT_SECRET_KEY"], json.dumps(job.metadata))
        self.assertNotIn("bucket-token-id", json.dumps(job.metadata))

        artifact = self.root / "adapter.bin"
        artifact.write_bytes(b"adapter weights")
        with patch.dict(os.environ, keys):
            publisher = S3PublishingProvider(event["config"]["--publishing_config"][0])
        uploads = []

        def accept_put(request, **kwargs):
            uploads.append(request)
            self.assertIn(b"Credential=bucket-token-id/", request.headers["Authorization"])
            self.assertIn("results/models/run/", request.url)
            self.assertEqual(httpx.URL(request.url).host, f"{self.account}.eu.r2.cloudflarestorage.com")
            return AWSResponse(request.url, 200, {"ETag": '"test"'}, Mock(stream=lambda *args: []))

        publisher._client.meta.events.register("before-send.s3.PutObject", accept_put)
        publisher.publish(artifact)
        self.assertEqual(len(uploads), 1)

    async def test_denied_issuance_never_saves_account_credentials_as_upload_keys(self):
        app = FastAPI()
        app.include_router(routes.router)
        app.dependency_overrides[routes.output_user] = lambda: self.user
        vault = AsyncMock()
        vault.get_provider_credential.return_value = encrypt_credential(json.dumps([self.account, "account-token"]))

        def handler(request):
            if request.url.path.endswith("/permission_groups"):
                return httpx.Response(403, json={"success": False})
            self.assertEqual(request.url.path, f"/accounts/{self.account}/r2/buckets/results")
            return httpx.Response(200, json={"success": True, "result": {"name": "results"}})

        with (
            patch.object(routes, "UserStore", return_value=vault),
            patch.object(
                routes,
                "api_client",
                return_value=httpx.AsyncClient(base_url="https://api.example", transport=httpx.MockTransport(handler)),
            ),
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as browser:
                response = await browser.post("/api/storage/r2/targets", json=self.body.model_dump())
        self.assertEqual(response.status_code, 403)
        self.assertNotIn("account-token", response.text)
        self.assertEqual(self.store.read(self.user.id).destinations, [])

    async def test_failed_target_save_revokes_issued_key(self):
        with (
            patch.object(routes, "provision_bucket_key", new_callable=AsyncMock, return_value=("issued-id", "secret")),
            patch.object(self.store, "save", side_effect=StorageConflict("Changed")),
            patch.object(routes, "api_request", new_callable=AsyncMock) as revoke,
        ):
            with self.assertRaises(HTTPException) as conflict:
                await routes.save_r2_target(self.body, ("client", self.account), self.user)
        self.assertEqual(conflict.exception.status_code, 409)
        revoke.assert_awaited_once_with("client", "DELETE", f"accounts/{self.account}/tokens/issued-id")

    async def test_personal_r2_connection_is_encrypted_and_owner_scoped(self):
        vault = AsyncMock()
        context = MagicMock()
        login = routes.R2Login(account=self.account, token="account-token")
        with (
            patch.object(routes, "UserStore", return_value=vault),
            patch.object(routes, "api_client", return_value=context) as client,
            patch.object(routes, "api_request", new_callable=AsyncMock),
        ):
            result = await routes.connect_r2(login, self.user)
            self.assertEqual(result, {"account": self.account})
            owner, provider, name, encrypted = vault.set_provider_credential.await_args.args
            self.assertEqual((owner, provider, name), (7, "cloudflare_r2", "account"))
            self.assertNotIn("account-token", encrypted)
            self.assertEqual(json.loads(decrypt_credential(encrypted)), [self.account, "account-token"])
            vault.get_provider_credential.return_value = encrypted
            async for _, account in routes.r2_account(None, self.user):
                self.assertEqual(account, self.account)
            client.assert_called_with("account-token")
            vault.get_provider_credential.return_value = None
            service = SimpleNamespace(config={"owner": 8, "remembered": True})
            request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(remote_access=service)))
            with self.assertRaises(HTTPException):
                async for _ in routes.r2_account(request, self.user):
                    self.fail("Borrowed another user's connection")

    async def test_remembered_tunnel_token_requires_the_signed_in_owner(self):
        service = MagicMock()
        service.config = {"owner": 7, "remembered": True}
        service.account_api.return_value.__aenter__.return_value = ("cloudflare", self.account)
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(remote_access=service)))
        with (
            patch.object(routes, "UserStore") as vault,
            patch.object(routes, "_remote_access_admin", new_callable=AsyncMock) as guard,
        ):
            vault.return_value.get_provider_credential = AsyncMock(return_value=None)
            async for connection in routes.r2_account(request, self.user):
                self.assertEqual(connection, ("cloudflare", self.account))
            guard.assert_awaited_once_with(request)
            guard.side_effect = HTTPException(403)
            with self.assertRaises(HTTPException):
                async for _ in routes.r2_account(request, self.user):
                    self.fail("Unauthenticated access to remembered provisioning token")
            service.account_api.assert_called_once_with()

    async def test_hub_catalog_uses_selected_account_and_creates_a_private_model(self):
        selection = routes.HubSelection(token="hub-user", namespace="team", repo="new-model")
        with patch.object(routes, "HfApi") as factory:
            api = factory.return_value
            api.whoami.return_value = {"name": "person", "orgs": [{"name": "team"}]}
            api.list_models.return_value = [SimpleNamespace(id="team/model")]
            self.assertEqual(
                await routes.hub_catalog("namespaces", selection, self.user), {"namespaces": ["person", "team"]}
            )
            self.assertEqual(
                await routes.hub_catalog("models", selection, self.user), {"repos": ["team/model"], "more": False}
            )
            self.assertEqual(await routes.hub_catalog("create", selection, self.user), {"repo": "team/new-model"})
            selection.namespace = "other"
            with self.assertRaises(HTTPException):
                await routes.hub_catalog("create", selection, self.user)
            api.create_repo.assert_called_once_with("team/new-model", repo_type="model", private=True)
            factory.assert_called_with(token="hub-user")
