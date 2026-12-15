import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from simpletuner.model_cache import CacheAction, model_cache
from simpletuner.simpletuner_sdk.server.routes import output_storage as storage
from simpletuner.simpletuner_sdk.server.routes import workers
from simpletuner.worker_agent import WorkerAgent


class ModelCacheTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"HF_HUB_CACHE": str(self.root)}))
        self.target = {"model": "team/model", "revision": "a" * 40}
        self.repo = self.root / "models--team--model"
        self.blob = self.repo / "blobs" / ("d" * 40)
        self.blob.parent.mkdir(parents=True)
        self.blob.write_bytes(b"shared")
        for rev in ("a", "b"):
            snapshot = self.repo / "snapshots" / (rev * 40)
            snapshot.mkdir(parents=True)
            (snapshot / "file").symlink_to(self.blob)
        self.user = SimpleNamespace(id=1, is_admin=True)

    def test_remove_one_revision_preserves_shared_blobs(self):
        rows = model_cache(CacheAction())["revisions"]
        self.assertEqual([r["revision"] for r in rows], ["a" * 40, "b" * 40])
        plan = model_cache(CacheAction(action="preview", **self.target))
        self.assertEqual(plan["bytes"], 0)
        with self.assertRaises(ValueError):
            model_cache(CacheAction(action="delete", **self.target))
        self.assertEqual(len(model_cache(CacheAction())["revisions"]), 2)
        command = CacheAction(action="delete", confirmation=plan["confirmation"], **self.target)
        model_cache(command)
        self.assertTrue(self.blob.is_file())
        self.assertEqual(model_cache(CacheAction())["revisions"], rows[1:])
        with self.assertRaises(ValueError):
            model_cache(command)

    def test_bulk_preview_counts_shared_blob_once_and_keeps_unselected_models(self):
        other = self.root / "models--team--other" / "snapshots" / ("c" * 40)
        other.mkdir(parents=True)
        (other / "weights").write_bytes(b"keep")
        rows = model_cache(CacheAction())
        self.assertTrue(rows["supports_bulk"])
        targets = [self.target, {"model": "team/model", "revision": "b" * 40}]
        plan = model_cache(CacheAction(action="preview", targets=targets))
        self.assertEqual(plan["bytes"], len(b"shared"))
        with self.assertRaises(ValueError):
            model_cache(CacheAction(action="delete", confirmation=plan["confirmation"], **self.target))
        self.assertTrue(self.blob.exists())
        result = model_cache(CacheAction(action="delete", confirmation=plan["confirmation"], targets=targets[::-1]))
        self.assertTrue(result["deleted"])
        self.assertFalse(self.repo.exists())
        self.assertEqual((other / "weights").read_bytes(), b"keep")

    def test_bulk_removes_multiple_models_and_retains_unselected_revision(self):
        other = self.root / "models--team--other" / "snapshots" / ("c" * 40)
        other.mkdir(parents=True)
        (other / "weights").write_bytes(b"remove")
        targets = [self.target, {"model": "team/other", "revision": "c" * 40}]
        plan = model_cache(CacheAction(action="preview", targets=targets))
        self.assertEqual(plan["bytes"], len(b"remove"))
        model_cache(CacheAction(action="delete", confirmation=plan["confirmation"], targets=targets))
        self.assertFalse(other.exists())
        self.assertTrue(self.blob.is_file())
        self.assertEqual([r["revision"] for r in model_cache(CacheAction())["revisions"]], ["b" * 40])

    def test_remove_all_matches_across_more_than_ten_pages(self):
        targets = []
        for index in range(101):
            revision = f"{index:040x}"
            snapshot = self.repo / "snapshots" / revision
            snapshot.mkdir()
            (snapshot / "file").symlink_to(self.blob)
            targets.append({"model": "team/model", "revision": revision})
        plan = model_cache(CacheAction(action="preview", targets=targets))
        self.assertEqual(plan["bytes"], 0)
        model_cache(CacheAction(action="delete", confirmation=plan["confirmation"], targets=targets))
        self.assertEqual([row["revision"] for row in model_cache(CacheAction())["revisions"]], ["a" * 40, "b" * 40])
        self.assertTrue(self.blob.is_file())

    def test_bulk_rejects_changed_missing_duplicate_or_mismatched_targets(self):
        second = {"model": "team/model", "revision": "b" * 40}
        for invalid in (self.target, dict(second, model="team/other"), dict(second, revision="c" * 40)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                model_cache(CacheAction(action="preview", targets=[self.target, invalid]))
        with self.assertRaises(ValueError):
            model_cache(CacheAction(action="preview", targets=[]))
        with self.assertRaises(ValueError):
            model_cache(CacheAction(action="preview", targets=[second], **self.target))
        targets = [self.target, second]
        plan = model_cache(CacheAction(action="preview", targets=targets))
        (self.repo / "snapshots" / second["revision"] / "extra").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            model_cache(CacheAction(action="delete", targets=targets, confirmation=plan["confirmation"]))
        self.assertEqual(len(model_cache(CacheAction())["revisions"]), 2)

    def test_bulk_refuses_ambiguous_hash_in_dataset(self):
        other = self.root / "datasets--team--data" / "snapshots" / ("a" * 40)
        other.mkdir(parents=True)
        (other / "file").write_bytes(b"dataset")
        with self.assertRaises(ValueError):
            model_cache(CacheAction(action="preview", targets=[self.target, {"model": "team/model", "revision": "b" * 40}]))
        self.assertTrue(self.blob.exists())

    def test_refuse_changed_revision_or_dataset(self):
        plan = model_cache(CacheAction(action="preview", **self.target))
        (self.repo / "snapshots" / ("a" * 40) / "more").write_bytes(b"other")
        with self.assertRaises(ValueError):
            model_cache(CacheAction(action="delete", confirmation=plan["confirmation"], **self.target))
        self.repo.rename(self.root / "datasets--team--model")
        self.assertEqual(model_cache(CacheAction())["revisions"], [])
        with self.assertRaises(ValueError):
            model_cache(CacheAction(action="preview", **self.target))

    async def test_local_access_and_busy_check(self):
        with self.assertRaises(HTTPException) as error:
            await storage.manage_cache(CacheAction(), user=SimpleNamespace(is_admin=False))
        self.assertEqual(error.exception.status_code, 403)
        with patch("simpletuner.simpletuner_sdk.process_keeper.list_processes", return_value={"job": {"alive": True}}):
            with self.assertRaises(HTTPException) as busy:
                await storage.manage_cache(CacheAction(action="delete", **self.target), user=self.user)
            self.assertEqual(busy.exception.status_code, 409)

    async def test_worker_request_checks_identity_and_busy_status(self):
        worker = SimpleNamespace(user_id=1, current_job_id=None)
        repo = SimpleNamespace(get_worker=AsyncMock(return_value=worker))
        agent = SimpleNamespace(current_job=None, _dataset_preflight_task=None)
        agent._handle_model_cache = lambda event: WorkerAgent._handle_model_cache(agent, event)

        async def reply(kind, request_id, result):
            body = storage.CacheReply(request_id=request_id, result=result)
            with self.assertRaises(HTTPException):
                storage.accept_cache_reply("other", body)
            storage.accept_cache_reply("gpu", body)

        agent._send_probe_result = reply

        async def push(worker_id, event):
            if event["command"]["action"] == "list":
                self.assertNotIn("targets", event["command"])
            await WorkerAgent._handle_sse_line(agent, "data: " + json.dumps(event))
            return True

        with (
            patch.object(storage, "get_worker_repository", return_value=repo),
            patch.object(workers, "push_to_worker", push),
            patch.dict(workers.worker_streams, {"gpu": workers.WorkerStream(None, model_cache=True)}),
        ):
            rows = await storage.manage_cache(CacheAction(), "gpu", self.user)
            self.assertEqual(len(rows["revisions"]), 2)
            targets = [self.target, {"model": "team/model", "revision": "b" * 40}]
            preview = CacheAction(action="preview", targets=targets)
            plan = await storage.manage_cache(preview, "gpu", self.user)
            command = CacheAction(action="delete", confirmation=plan["confirmation"], targets=targets)
            agent.current_job = {"job_id": "active"}
            with self.assertRaises(HTTPException):
                await storage.manage_cache(command, "gpu", self.user)
            agent.current_job = None
            self.assertTrue((await storage.manage_cache(command, "gpu", self.user))["deleted"])
            self.assertFalse(self.repo.exists())
            worker.user_id = 2
            with self.assertRaises(HTTPException):
                await storage.manage_cache(CacheAction(), "gpu", self.user)
            self.assertFalse(storage._pending)
