import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simpletuner.helpers.training.local_metrics import LocalMetricsTracker, read_metric_records
from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
from simpletuner.simpletuner_sdk.server.services.configs_service import CONFIGS_SERVICE, ConfigServiceError
from simpletuner.simpletuner_sdk.server.services.environment_merge import merge_environments, preview_merge
from simpletuner.simpletuner_sdk.server.services.git_config_service import GIT_CONFIG_SERVICE, GitConfigError
from simpletuner.simpletuner_sdk.server.services.git_repo_service import GIT_REPO_SERVICE, GitRepoError
from simpletuner.simpletuner_sdk.server.services.webui_state import WebUIStateStore


class EnvironmentMergeTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.configs = root / "configs"
        self.outputs = root / "outputs"
        self.enterContext(patch.dict(os.environ, SIMPLETUNER_WEB_UI_CONFIG=str(root / "ui")))
        self.state = WebUIStateStore()
        defaults = self.state.load_defaults()
        defaults.configs_dir = str(self.configs)
        defaults.output_dir = str(self.outputs)
        defaults.active_config = "old"
        self.state.save_defaults(defaults)
        self.enterContext(patch.dict(JobRepository._instances, clear=True))
        self.jobs = JobRepository(root / "jobs.db")
        self.enterContext(
            patch("simpletuner.simpletuner_sdk.server.services.environment_merge.get_job_repository", return_value=self.jobs)
        )
        self.old = self.configs / "old" / "config.json"
        self.old.parent.mkdir(parents=True)
        self.new = self.configs / "new.json"
        self.write({"--seed": 1}, {"seed": 2})
        self.store = CONFIGS_SERVICE._get_store()
        self.names = ["old", "new"]

    def write(self, old, new):
        self.old.write_text(json.dumps(old))
        os.utime(self.old, (1600000000, 1600000000))
        self.new.write_text(json.dumps(new))

    def merge(self, choices=None, target="new", move=False, preview=None, versions=False):
        revision = (preview or preview_merge(self.names))["revision"]
        return merge_environments(self.names, target, revision, choices or {}, move, owner=1, merge_versions=versions)

    def test_each_saved_environment_becomes_a_version_without_git(self):
        self.enterContext(patch.dict(GIT_CONFIG_SERVICE._store_cache, model=self.store))
        for index, name in enumerate(["old", "new"], 1):
            metadata = {
                "name": name,
                "created_at": f"2025-01-0{index}T00:00:00Z",
                "modified_at": f"2025-01-0{4 - index}T00:00:00Z",
            }
            self.store._metadata_file_path(self.store._get_config_path(name)).write_text(json.dumps(metadata))
        self.names.reverse()
        preview = preview_merge(self.names)
        self.assertEqual(preview["version_order"], ["old", "new"])
        self.assertEqual(preview["target"], "old")
        with patch.dict(os.environ, PATH=""):
            self.merge(choices={"seed": {"value": 3}}, versions=True, preview=preview)
            history = GIT_CONFIG_SERVICE.history_for_config("new")
        self.assertEqual([row["environment"] for row in history], ["new", "old"])
        self.assertEqual(json.loads(self.new.read_text()), {"seed": 3})
        self.assertNotIn("merged_versions", self.store.export_config("new")["_metadata"])
        first = history[1]["commit"]
        self.assertIn("--seed", GIT_CONFIG_SERVICE.diff_for_config("new", commit=first)["diff"])
        with self.assertRaises(GitConfigError):
            GIT_CONFIG_SERVICE.restore_config("new", commit="merge:../other.json")
        GIT_CONFIG_SERVICE.restore_config("new", commit=first)
        self.assertEqual(self.store.load_config("new")[0], {"--seed": 1})
        self.assertFalse(self.old.exists())
        GIT_CONFIG_SERVICE.restore_config("new", commit=history[0]["commit"])
        self.assertEqual(self.store.load_config("new")[0], {"seed": 2})
        self.assertEqual(GIT_CONFIG_SERVICE.history_for_config("new"), history)

    def test_version_merge_is_opt_in(self):
        self.merge()
        metadata = self.store.load_config("new")[1]
        self.assertFalse(metadata.merged_versions)
        self.assertFalse(metadata.merged_git_history)

    def test_merged_git_history_is_paged_pinned_and_preserved_across_merges(self):
        self.enterContext(patch.dict(GIT_CONFIG_SERVICE._store_cache, model=self.store))
        git = GIT_REPO_SERVICE
        git.init_repo(self.configs.parent)
        git.stage_and_commit(self.configs, [self.old, self.new], "Both", include_untracked=True)
        first = git.get_head_commit(self.configs)["commit"]
        self.old.write_text('{"seed": 33}')
        git.stage_and_commit(self.configs, [self.old], "Update")
        self.merge(choices={"seed": {"source": "new"}}, versions=True)
        self.assertEqual(json.loads(self.new.read_text()), {"seed": 2})
        self.assertFalse(self.old.exists())
        self.assertNotIn("merged_git_history", self.store.export_config("new")["_metadata"])
        self.old.write_text('{"seed": 99}')
        git.stage_and_commit(self.configs, [self.old], "Reuse old name")
        source = "old/config.json"
        history = GIT_CONFIG_SERVICE.history_for_config("new")
        self.assertCountEqual([row["subject"] for row in history if "subject" in row], ["Both", "Both", "Update"])
        self.assertEqual(GIT_CONFIG_SERVICE.history_for_config("new", skip=1, limit=2), history[1:3])
        self.assertCountEqual([row.get("source") for row in history if row["commit"] == first], [None, source])
        with self.assertRaises(GitConfigError):
            GIT_CONFIG_SERVICE.restore_config("new", commit=first, source="../other.json")
        with self.assertRaises(GitRepoError):
            GIT_CONFIG_SERVICE.restore_config("new", commit=git.get_head_commit(self.configs)["commit"], source=source)
        self.assertIn("--seed", GIT_CONFIG_SERVICE.diff_for_config("new", commit=first, source=source)["diff"])
        GIT_CONFIG_SERVICE.restore_config("new", commit=first, source=source)
        self.assertEqual(json.loads(self.new.read_text()), {"--seed": 1})
        self.assertEqual(json.loads(self.old.read_text()), {"seed": 99})
        self.names = ["new", "default"]
        self.merge(target="default", versions=True)
        combined = GIT_CONFIG_SERVICE.history_for_config("default")
        self.assertCountEqual(
            [row["environment"] for row in combined if "environment" in row], ["old", "new", "new", "default"]
        )
        self.assertEqual(len(combined), 7)
        old = next(row for row in combined if row.get("environment") == "old")
        GIT_CONFIG_SERVICE.restore_config("default", commit=old["commit"])
        self.assertEqual(self.store.load_config("default")[0], {"seed": 33})
        self.assertEqual(set(self.store.load_config("default")[1].merged_git_history), {source, "new.json"})

    def test_same_settings_merge_once_and_preserve_references(self):
        output = self.outputs / "common"
        tracker = LocalMetricsTracker("common", str(output), "project")
        tracker.store_init_configuration({})
        tracker.log({"loss": 0.2}, step=2)
        tracker.finish()
        companion = self.old.parent / "multidatabackend.json"
        companion.write_text("[]")
        old = {"--data_backend_config": str(companion), "--output_dir": str(output)}
        self.write(old, {key[2:]: value for key, value in old.items()})
        preview = preview_merge(self.names)
        self.assertEqual(preview["differences"], [])
        self.assertEqual(self.merge(preview=preview), {"target": "new", "archived": ["old"], "moved": 0, "active": True})
        self.assertFalse(self.old.exists())
        self.assertEqual(companion.read_text(), "[]")
        self.assertEqual(self.state.load_defaults().active_config, "new")
        self.assertEqual(len(read_metric_records(output)), 1)
        (archive,) = (self.state.base_dir / "environment-merges").iterdir()
        self.assertEqual(json.loads((archive / "old/config.json").read_text()), old)
        self.assertTrue((archive / "new.json").exists())

    def test_defaults_and_typed_edits_are_independent_of_target(self):
        self.write(
            {"--seed": 1, "enabled": False, "extra": 0, "names": ["a"], "hub_token": "example"},
            {"seed": 2, "enabled": 0, "names": ["b"], "optional": None},
        )
        preview = preview_merge(self.names)
        self.assertEqual(preview["target"], "new")
        rows = {item["key"]: item for item in preview["differences"]}
        self.assertTrue(rows["hub_token"]["sensitive"])
        self.assertEqual(rows["optional"]["values"], {"new": None})
        self.assertIn("enabled", rows)
        self.merge({"enabled": {"source": "old"}, "names": {"value": ["c", "d"]}}, target="old", preview=preview)
        self.assertEqual(
            json.loads(self.old.read_text()), {"--seed": 2, "enabled": False, "names": ["c", "d"], "optional": None}
        )

    def test_rejects_stale_preview_invalid_names_and_unreviewed_changes(self):
        preview = preview_merge(self.names)
        self.new.write_text('{"seed":3}')
        with self.assertRaises(ConfigServiceError) as error:
            self.merge(preview=preview)
        self.assertEqual(error.exception.status_code, 409)
        for names in [["old", "old"], ["..", "new"], ["../old", "new"], ["old", "missing"]]:
            with self.subTest(names=names), self.assertRaises((ValueError, ConfigServiceError)):
                preview_merge(names)
        for choices in [
            {"injected": {"value": 1}},
            {"seed": {"source": "unknown"}},
            {"seed": {"source": "old", "value": 2}},
        ]:
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                self.merge(choices)
        self.assertTrue(self.old.is_file())
        self.assertEqual(json.loads(self.new.read_text()), {"seed": 3})

    def test_three_way_merge_can_select_an_explicitly_missing_value(self):
        self.names.append("third")
        third = self.configs / "third.json"
        third.write_text('{"resolution": 768}')
        self.merge({"seed": {"source": "third"}, "resolution": {"source": "third"}})
        self.assertEqual(json.loads(self.new.read_text()), {"resolution": 768})
        self.assertFalse(self.old.exists())
        self.assertFalse(third.exists())

    def test_default_must_survive_and_unrelated_active_environment_is_unchanged(self):
        self.names = ["default", "new"]
        self.assertEqual(preview_merge(self.names)["target"], "default")
        with self.assertRaises(ValueError):
            self.merge()
        self.assertFalse(self.merge(target="default")["active"])
        self.assertEqual(self.state.load_defaults().active_config, "old")

    def prepare_outputs(self):
        for step, name in enumerate(self.names, 1):
            output = self.outputs / name
            tracker = LocalMetricsTracker(name, str(output), "project")
            tracker.store_init_configuration({})
            tracker.log({"loss": step}, step=step)
            tracker.finish()
            (output / "checkpoint-1").mkdir()
            (output / "checkpoint-1" / "model").write_text(name)
        self.write(*[{"--output_dir": str(self.outputs / name)} for name in self.names])

    def test_merge_metrics_without_moving_checkpoints(self):
        self.prepare_outputs()
        self.assertEqual(self.merge()["moved"], 0)
        self.assertTrue((self.outputs / "old/checkpoint-1").is_dir())
        self.assertEqual(len(read_metric_records(self.outputs / "new")), 2)

    def test_full_merge_and_rollback_after_worker_failure(self):
        self.prepare_outputs()
        with patch.object(self.jobs, "merge_worker_metrics", side_effect=RuntimeError("database")):
            with self.assertRaisesRegex(RuntimeError, "database"):
                self.merge(move=True)
        self.assertEqual(self.state.load_defaults().active_config, "old")
        self.assertTrue(self.old.exists())
        self.assertTrue((self.outputs / "old/checkpoint-1").is_dir())
        self.assertEqual(len(read_metric_records(self.outputs / "new")), 1)
        self.assertEqual(self.merge(move=True)["moved"], 1)
        self.assertFalse((self.outputs / "old/checkpoint-1").exists())
        self.assertEqual((self.outputs / "new/checkpoint-1-merged-2/model").read_text(), "old")
        self.assertEqual(len(read_metric_records(self.outputs / "new")), 2)

    def test_moved_explicit_resume_follows_the_selected_checkpoint_on_collision(self):
        self.prepare_outputs()
        self.old.write_text(json.dumps({"output_dir": str(self.outputs / "old"), "resume_from_checkpoint": "checkpoint-1"}))
        self.merge({"resume_from_checkpoint": {"source": "old"}, "output_dir": {"source": "new"}}, move=True)
        saved = json.loads(self.new.read_text())
        self.assertEqual(saved["resume_from_checkpoint"], "checkpoint-1-merged-2")
        self.assertEqual((self.outputs / "new" / saved["resume_from_checkpoint"] / "model").read_text(), "old")

    def test_edit_during_output_move_aborts_merge_and_preserves_the_edit(self):
        self.prepare_outputs()
        original = self.jobs.check_environment_merge

        def edit_after_move(names):
            original(names)
            if not (self.outputs / "old/checkpoint-1").exists():
                self.old.write_text('{"seed": 67}')

        with patch.object(self.jobs, "check_environment_merge", side_effect=edit_after_move):
            with self.assertRaises(ConfigServiceError):
                self.merge(move=True)
        self.assertEqual(json.loads(self.old.read_text()), {"seed": 67})
        self.assertTrue((self.outputs / "old/checkpoint-1").exists())
        self.assertEqual(len(read_metric_records(self.outputs / "new")), 1)

    def test_refuse_custom_or_shared_destinations_for_local_history(self):
        self.prepare_outputs()
        with self.assertRaises(ValueError):
            self.merge({"output_dir": {"value": str(self.outputs / "third")}})
        (self.configs / "shared.json").write_text(self.new.read_text())
        with self.assertRaisesRegex(ValueError, "unselected"):
            self.merge()
        self.assertTrue(self.old.exists())
