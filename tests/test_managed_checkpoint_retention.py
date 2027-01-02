"""Retention on the managed S3 publishing path."""

import io
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from simpletuner.helpers.publishing.providers.s3 import S3PublishingProvider
from simpletuner.helpers.utils.checkpoint_manager import CHECKPOINT_MANIFEST_FILENAME, CheckpointManager
from simpletuner.worker_checkpoint import checkpoint_receipt_path, write_checkpoint_receipt


class ManagedCheckpointRetentionTests(unittest.TestCase):
    def setUp(self):
        # Test discovery can import helpers that disable warnings process-wide.
        self.addCleanup(logging.disable, logging.root.manager.disable)
        logging.disable(logging.NOTSET)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.signal = self.root / "triggers.json"
        self.signal.write_text("{}")
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "SIMPLETUNER_OUTPUT_ACCESS_KEY": "test",
                    "SIMPLETUNER_OUTPUT_SECRET_KEY": "test",
                    "SIMPLETUNER_ACCELERATE_SIGNAL_FILE": str(self.signal),
                },
            )
        )
        session = self.enterContext(patch("boto3.session.Session"))
        client = self.client = session.return_value.client.return_value
        self.objects = {}
        client.upload_file.side_effect = lambda file, bucket, key: self.objects.update({key: Path(file).read_bytes()})
        client.get_object.side_effect = lambda Bucket, Key: {"Body": io.BytesIO(self.objects[Key])}
        client.get_paginator.return_value.paginate.side_effect = lambda Bucket, Prefix: [
            {"Contents": [{"Key": key}]} for key in self.objects if key.startswith(Prefix)
        ]
        client.delete_object.side_effect = lambda Bucket, Key: self.objects.pop(Key)
        client.delete_objects.side_effect = self.delete_batch
        self.provider = S3PublishingProvider(
            {"bucket": "models", "base_path": "runs/job", "managed_credentials": True, "checkpoints": True}
        )

    def delete_batch(self, Bucket, Delete):
        self.assertLessEqual(len(Delete["Objects"]), 1000)
        for obj in Delete["Objects"]:
            key = obj["Key"]
            name = key.split("/")[2]
            self.assertNotIn(f"runs/job/{name}/{CHECKPOINT_MANIFEST_FILENAME}", self.objects)
            self.objects.pop(key)
        return {}

    def publish(self, name, limit=1, job="job", resume=None, use_tempdir=False):
        path = self.root / (name + "-tmp" if use_tempdir else name)
        path.mkdir()
        (path / "model.safetensors").write_bytes(b"weights")
        (path / "training_state.json").write_text(json.dumps({"global_step": int(name.split("-")[1])}))
        manager = CheckpointManager(str(self.root))
        manager.write_manifest(str(path))
        manager.write_guard(str(path))
        if use_tempdir:
            path = path.rename(self.root / name)
        return self.provider.publish(
            path,
            metadata={"artifact_stage": "checkpoint", "job_id": job, "checkpoint_limit": limit, "resume_checkpoint": resume},
        )

    def test_rotates_only_manifest_members_of_older_committed_saves_in_the_same_series(self):
        other = {
            "runs/job-x/checkpoint-1/checkpoint_manifest.json": b"other run",
            "runs/job/worker-checkpoints/request/checkpoint-2/checkpoint_manifest.json": b"handoff",
            "runs/job/validation_images/example.png": b"preview",
            "runs/job/checkpoint-4/model.safetensors": b"interrupted",
            "runs/job/checkpoint-5-tmp/checkpoint_manifest.json": b"temporary",
            "runs/job/checkpoint-6-custom/checkpoint_manifest.json": b"custom",
            "runs/job/checkpoint-9/extra.txt": b"separate artifact",
        }
        self.objects.update(other)
        self.publish("checkpoint-9")
        self.publish("checkpoint-10", limit=2)
        self.publish("checkpoint-250-rolling")
        self.publish("checkpoint-500-rolling")
        self.publish("checkpoint-100", limit=2)
        self.assertEqual(
            set(self.provider.checkpoint_names()),
            {"checkpoint-10", "checkpoint-100", "checkpoint-500-rolling", "checkpoint-5-tmp", "checkpoint-6-custom"},
        )
        self.assertEqual({key: self.objects[key] for key in other}, other)
        self.assertNotIn("runs/job/checkpoint-9/model.safetensors", self.objects)
        self.assertNotIn("runs/job/checkpoint-250-rolling/model.safetensors", self.objects)

    def test_manifest_written_before_the_trainer_renames_its_temporary_directory(self):
        for suffix in ("", "-rolling"):
            with self.subTest(suffix=suffix):
                self.publish("checkpoint-10" + suffix, use_tempdir=True)
                self.publish("checkpoint-20" + suffix, use_tempdir=True)
                self.assertNotIn("checkpoint-10" + suffix, self.provider.checkpoint_names())
                self.assertIn("checkpoint-20" + suffix, self.provider.checkpoint_names())

    def test_failed_upload_disabled_limits_and_wrong_job_do_not_delete(self):
        self.publish("checkpoint-1", limit=0)
        self.publish("checkpoint-2", limit=None)
        self.publish("checkpoint-3", job="other")
        self.client.upload_file.side_effect = OSError("interrupted")
        with self.assertRaises(OSError):
            self.publish("checkpoint-4")
        self.client.delete_object.assert_not_called()
        self.client.delete_objects.assert_not_called()

    def test_protects_resume_and_worker_handoffs_until_acknowledged(self):
        first, pending = uuid4().hex, uuid4().hex
        for step, request in ((10, first), (20, pending)):
            write_checkpoint_receipt(
                checkpoint_receipt_path(self.signal, request),
                {"uri": f"s3://models/runs/job/checkpoint-{step}", "step": step},
            )
        self.signal.write_text(json.dumps({"accepted_checkpoint": first, "durable_checkpoint": pending}))
        self.publish("checkpoint-10")
        self.publish("checkpoint-20")
        self.publish("checkpoint-30")
        self.publish("checkpoint-40", resume="checkpoint-30")
        self.assertEqual(len(list(self.provider.checkpoint_names())), 4)
        self.signal.write_text(json.dumps({"accepted_checkpoint": pending, "durable_checkpoint": pending}))
        self.publish("checkpoint-50")
        self.assertEqual(set(self.provider.checkpoint_names()), {"checkpoint-20", "checkpoint-50"})

    def test_warns_on_denied_delete_without_failing_the_new_save(self):
        self.publish("checkpoint-1")
        self.client.delete_object.side_effect = PermissionError("denied")
        with self.assertLogs("simpletuner.helpers.publishing.providers.s3", "WARNING") as log:
            result = self.publish("checkpoint-2")
        self.assertIn("denied", log.output[0])
        self.assertEqual(result.uri, "s3://models/runs/job/checkpoint-2")
        self.client.delete_objects.assert_not_called()

    def test_partial_delete_reports_failure_and_never_advertises_incomplete_save(self):
        self.publish("checkpoint-1")
        self.client.delete_objects.side_effect = None
        self.client.delete_objects.return_value = {"Errors": [{"Code": "AccessDenied"}]}
        with self.assertLogs("simpletuner.helpers.publishing.providers.s3", "WARNING") as log:
            self.publish("checkpoint-2")
        self.assertIn("Failed to remove 1 files", log.output[0])
        self.assertEqual(list(self.provider.checkpoint_names()), ["checkpoint-2"])

    def test_untrusted_manifest_cannot_expand_delete_scope(self):
        self.publish("checkpoint-1")
        self.objects["runs/job/checkpoint-1/checkpoint_manifest.json"] = json.dumps(
            {"checkpoint": "checkpoint-1", "files": ["../checkpoint-2/model.safetensors"]}
        ).encode()
        with self.assertLogs("simpletuner.helpers.publishing.providers.s3", "WARNING"):
            self.publish("checkpoint-2")
        self.client.delete_object.assert_not_called()
        self.client.delete_objects.assert_not_called()
