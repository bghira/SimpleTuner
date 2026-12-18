import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cryptography.fernet import Fernet

from simpletuner.simpletuner_sdk.server.services.output_storage import (
    Destination,
    OutputStore,
    StorageConflict,
    StorageSettings,
    apply_output_default,
    prepare_worker_output,
    worker_delivery,
)


class StorageTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(
            patch(
                "simpletuner.simpletuner_sdk.server.services.cloud.auth.credential_encryption._get_fernet",
                return_value=Fernet(Fernet.generate_key()),
            )
        )
        OutputStore.reset_instance()
        self.store = OutputStore(Path(directory) / "settings.db")
        self.addCleanup(OutputStore.reset_instance)
        self.s3 = Destination(
            name="R2", kind="s3", bucket="weights", access_key="access-example", secret_key="secret-example"
        )
        self.policy = StorageSettings(destinations=[self.s3], cloud="@return", vast="R2", workers={"shared": "@environment"})

    def test_worker_disk_requires_explicit_self_managed_choice(self):
        worker = SimpleNamespace(worker_id="gpu", provider=None, user_id=1)
        config = {"output_dir": "runs", "return_worker_outputs": False}
        with self.assertRaises(StorageConflict):
            prepare_worker_output(config.copy(), 1, [worker], "job")
        disk = Destination(name="Disk", kind="directory", path="outputs")
        settings = StorageSettings(destinations=[disk])
        for choice, kind in [("@environment", "environment"), ("Disk", "directory")]:
            settings.workers = {"gpu": choice}
            settings = self.store.save(1, settings)
            worker.provider = None
            self.assertEqual(prepare_worker_output(config.copy(), 1, [worker], "job")["kind"], kind)
            worker.provider = "vast"
            with self.assertRaises(StorageConflict):
                prepare_worker_output(config.copy(), 1, [worker], "job")

    def test_worker_hub_credentials_required_and_encrypted(self):
        worker = SimpleNamespace(worker_id="gpu", provider="vast", user_id=1)
        hub = Destination(name="Hub", kind="hub", repo="team/model", checkpoints=True)
        settings = self.store.save(1, StorageSettings(destinations=[hub], vast="Hub"))
        with self.assertRaisesRegex(StorageConflict, "credentials"):
            prepare_worker_output({}, 1, [worker], "job")
        settings.destinations[0] = Destination(**hub.model_dump(), hub_token="write-example")
        self.store.save(1, self.store.save(1, settings))
        config = {}
        receipt = prepare_worker_output(config, 1, [worker], "job")
        self.assertTrue(config["--push_checkpoints_to_hub"])
        self.assertFalse(receipt["full_training_state"])
        edited = self.store.read(1)
        edited.destinations[0].full_training_state = True
        self.store.save(1, edited)
        receipt = prepare_worker_output({}, 1, [worker], "another")
        self.assertTrue(receipt["full_training_state"])
        self.assertNotIn("write-example", str((config, receipt)))
        with self.store.transaction() as conn:
            self.assertNotIn("write-example", str(tuple(conn.execute("SELECT * FROM output_settings").fetchone())))
        self.assertEqual(worker_delivery(1, receipt, [worker]), {"hf_token": "write-example"})

    def test_worker_return_uses_writable_configured_root(self):
        worker = SimpleNamespace(worker_id="gpu", provider="vast", user_id=1)
        self.store.save(1, StorageSettings(vast="@return"))
        with (
            tempfile.TemporaryDirectory() as root,
            patch("simpletuner.simpletuner_sdk.server.services.webui_state.WebUIStateStore") as state,
        ):
            state.return_value.get_defaults_bundle.return_value = {"resolved": {"output_dir": root}}
            config = {"output_dir": "model", "--return_worker_outputs": False}
            receipt = prepare_worker_output(config, 1, [worker], "job")
            self.assertEqual(Path(receipt["return_root"]), Path(root).resolve() / "model")
            self.assertEqual(config, {"--output_dir": "output/job", "--return_worker_outputs": True})
            (Path(root) / "file").touch()
            for bad in ("../outside", "file"):
                with self.assertRaises(StorageConflict):
                    prepare_worker_output({"output_dir": bad}, 1, [worker], "job")

    def test_inheritance(self):
        self.assertEqual(self.policy.resolve("local"), "")
        self.assertEqual(self.policy.resolve("worker", "self-managed"), "")
        self.assertEqual(self.policy.resolve("replicate"), "@return")
        self.assertEqual(self.policy.resolve("other"), "@return")
        self.assertEqual(self.policy.resolve("vast", "new"), "R2")
        self.assertEqual(self.policy.resolve("vast", "shared"), "@environment")

    def test_encrypted_write_only_keys(self):
        saved = self.store.save(1, self.policy)
        self.assertNotIn("secret-example", saved.model_dump_json())
        with self.store.transaction() as conn:
            row = conn.execute("select settings, credentials from output_settings").fetchone()
            for column in row:
                self.assertNotIn("access-example", column)
                self.assertNotIn("secret-example", column)
        settings = self.store.read(1)
        self.store.save(1, settings)
        self.assertEqual(self.store.keys(1, settings.destinations[0]), ["access-example", "secret-example"])
        self.assertEqual(self.store.read(2), StorageSettings())
        with self.assertRaises(ValueError):
            self.store.keys(2, settings.destinations[0])
        with self.assertRaises(StorageConflict):
            self.store.save(1, settings)
        changed = self.store.read(1)
        changed.destinations[0].endpoint = "https://other.example"
        with self.assertRaises(ValueError):
            self.store.save(1, changed)

    def test_invalid_choices(self):
        directory = Destination(name="Disk", kind="directory", path="outputs")
        for values in (
            {"cloud": "Disk"},
            {"replicate": "Disk"},
            {"local": "@return"},
            {"worker": "removed"},
            {"workers": {"gpu": "removed"}},
        ):
            with self.assertRaises(ValueError):
                StorageSettings(destinations=[directory], **values)

    def test_local_hub_and_explicit_publishing(self):
        hub = Destination(name="Hub", kind="hub", repo="team/model", checkpoints=True)
        disk = Destination(name="Disk", kind="directory", path="outputs")
        self.store.save(1, StorageSettings(destinations=[hub, disk], local="Disk", cloud="Hub"))
        config = {"output_dir": "old"}
        apply_output_default(config, 1, "local", "run")
        self.assertEqual(config, {"--output_dir": "outputs/run"})
        apply_output_default(config, 1, "replicate", "run")
        self.assertEqual(config, {"--hub_model_id": "team/model", "--push_to_hub": True, "--push_checkpoints_to_hub": True})
        for explicit in ({"--return_worker_outputs": True}, {"publishing_config": "other.json"}, {"push_to_hub": "true"}):
            self.assertIsNone(apply_output_default(explicit, 1, "local", "run"))
            self.assertNotIn("--output_dir", explicit)

    @patch("simpletuner.simpletuner_sdk.server.services.cloud.credential_resolver.CredentialResolver.get_worker_hf_token")
    def test_worker_credentials_are_separate_and_owner_scoped(self, hub_login):
        from simpletuner.simpletuner_sdk.server.services.worker_manager import WorkerManager

        hub_login.return_value = "hub-example"
        self.store.save(1, self.policy)
        worker = SimpleNamespace(worker_id="new", provider="vast", user_id=1)
        job = SimpleNamespace(
            job_id="run", provider="worker", metadata={"config": {"output_dir": "old"}}, user_id=1, upload_token=None
        )
        event = asyncio.run(WorkerManager._submit_event(job, [worker]))
        self.assertEqual(event["hf_token"], "hub-example")
        self.assertNotIn("hub-example", str(job.metadata))
        self.assertEqual(event["output_credentials"]["SIMPLETUNER_OUTPUT_ACCESS_KEY"], "access-example")
        self.assertNotIn("secret-example", str(job.metadata))
        self.assertEqual(event["config"]["--publishing_config"][0]["bucket"], "weights")
        self.assertEqual(event["config"]["--output_dir"], "output/run")
        worker.user_id = 2
        with self.assertRaises(StorageConflict):
            asyncio.run(WorkerManager._submit_event(job, [worker]))
        worker.provider = "other"
        job.metadata = {"config": {}}
        event = asyncio.run(WorkerManager._submit_event(job, [worker]))
        self.assertTrue(job.metadata["config"]["--return_worker_outputs"])
        self.assertNotIn("output_credentials", event)
        self.assertIsNone(event["hf_token"])
        hub_login.assert_awaited_once_with(1)

    def test_replicate_preview(self):
        from unittest.mock import AsyncMock

        from simpletuner.simpletuner_sdk.server.routes.cloud import settings

        self.policy.replicate = "R2"
        self.store.save(1, self.policy)
        with (
            patch("simpletuner.simpletuner_sdk.server.routes.cloud._shared.get_active_config", AsyncMock(return_value={})),
            patch.object(settings, "get_job_store") as store,
        ):
            store.return_value.get_provider_config = AsyncMock(return_value={"webhook_url": "https://example.test"})
            status = asyncio.run(settings.get_publishing_status_compat(SimpleNamespace(id=1)))
            self.assertEqual(status.output_destination, "s3://weights")
            self.assertFalse(status.local_upload_available)
            self.assertNotIn("secret-example", status.model_dump_json())

    def test_artifact_stages(self):
        from simpletuner.helpers.publishing.manager import PublishingManager

        provider = Mock(config={"managed_credentials": True, "required": True})
        manager = PublishingManager(None)
        manager.providers = [provider]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "validation_images").mkdir()
            for stage in ("checkpoint", "validation"):
                manager.publish(root, metadata={"artifact_stage": stage})
            provider.publish.assert_not_called()
            provider.config.update(checkpoints=True, validations=True)
            manager.publish(root, metadata={"artifact_stage": "validation"})
            self.assertEqual(provider.publish.call_args.args[0], root / "validation_images")
            provider.publish.side_effect = OSError
            with self.assertRaisesRegex(RuntimeError, "Required checkpoint"):
                manager.publish(root, metadata={"artifact_stage": "checkpoint"})
