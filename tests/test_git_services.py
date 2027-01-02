import asyncio
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from fastapi import FastAPI, HTTPException

from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import get_current_user
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.cloudflare_tunnel import CloudflareDenied
from simpletuner.simpletuner_sdk.server.services.config_store import ConfigStore
from simpletuner.simpletuner_sdk.server.services.git_config_service import (
    GIT_CONFIG_SERVICE,
    GitConfigError,
    SnapshotPreferences,
)
from simpletuner.simpletuner_sdk.server.services.git_repo_service import GIT_REPO_SERVICE, GitRepoError
from simpletuner.simpletuner_sdk.server.services.tab_service import TabService


class GitRepoServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config_store_instances = ConfigStore._instances.copy()
        ConfigStore._instances = {}

    def tearDown(self) -> None:
        ConfigStore._instances = self._config_store_instances

    def test_init_status_and_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir)
            target = config_dir / "config.json"
            target.write_text(json.dumps({"foo": "bar"}))

            status = GIT_REPO_SERVICE.init_repo(config_dir)
            self.assertTrue(status.repo_present)

            commit_result = GIT_REPO_SERVICE.stage_and_commit(config_dir, [target], "initial commit", include_untracked=True)
            self.assertIn("commit_message", commit_result)

            history = GIT_REPO_SERVICE.log(config_dir, target)
            self.assertGreaterEqual(len(history), 1)

    def test_restore_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir)
            file_path = config_dir / "config.json"
            file_path.write_text("one")
            GIT_REPO_SERVICE.init_repo(config_dir)
            GIT_REPO_SERVICE.stage_and_commit(config_dir, [file_path], "first", include_untracked=True)
            initial_commit = GIT_REPO_SERVICE.log(config_dir, file_path)[0]["commit"]

            file_path.write_text("two")
            GIT_REPO_SERVICE.restore_path(config_dir, file_path, commit=initial_commit)
            restored = file_path.read_text()
            self.assertEqual(restored, "one")

    def test_identity_status_and_setter(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir)
            config_file = config_dir / "config.json"
            config_file.write_text("{}")

            status = GIT_REPO_SERVICE.init_repo(config_dir)
            self.assertIn(status.identity_configured, [True, False])

            GIT_REPO_SERVICE.set_identity(config_dir, "Tester", "tester@example.com")
            status = GIT_REPO_SERVICE.discover_repo(config_dir)
            self.assertTrue(status.identity_configured)
            self.assertEqual(status.user_name, "Tester")
            self.assertEqual(status.user_email, "tester@example.com")


class GitConfigServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._config_store_instances = ConfigStore._instances.copy()
        ConfigStore._instances = {}
        GIT_CONFIG_SERVICE._store_cache = {}

    def tearDown(self) -> None:
        ConfigStore._instances = self._config_store_instances
        GIT_CONFIG_SERVICE._store_cache = {}

    async def test_snapshot_on_save_creates_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ConfigStore(config_dir=tmpdir, config_type="model")
            store.save_config("env1", {"param": 1}, overwrite=True, metadata=None)
            GIT_CONFIG_SERVICE._store_cache["model"] = store
            GIT_REPO_SERVICE.init_repo(store.config_dir)
            GIT_REPO_SERVICE.stage_and_commit(
                store.config_dir, [store._get_config_path("env1")], "base", include_untracked=True
            )  # noqa: SLF001

            # Modify config and snapshot
            store.save_config("env1", {"param": 2}, overwrite=True, metadata=None)
            prefs = SnapshotPreferences(
                auto_commit=True, require_clean=False, include_untracked=True, push_on_snapshot=False
            )
            snapshot = await GIT_CONFIG_SERVICE.snapshot_on_save("env1", "model", prefs, user_id=1, message="update")
            self.assertIsNotNone(snapshot)
            history = GIT_REPO_SERVICE.log(store.config_dir, store._get_config_path("env1"))  # noqa: SLF001
            self.assertGreaterEqual(len(history), 2)

    async def test_require_clean_blocks_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ConfigStore(config_dir=tmpdir, config_type="model")
            store.save_config("env1", {"param": 1}, overwrite=True, metadata=None)
            GIT_CONFIG_SERVICE._store_cache["model"] = store
            GIT_REPO_SERVICE.init_repo(store.config_dir)
            # Leave working tree dirty without committing
            prefs = SnapshotPreferences(
                auto_commit=False, require_clean=True, include_untracked=False, push_on_snapshot=False
            )
            status = GIT_REPO_SERVICE.discover_repo(store.config_dir)
            self.assertTrue(status.dirty_paths)
            with self.assertRaises(GitConfigError):
                await GIT_CONFIG_SERVICE.snapshot_on_save("env1", "model", prefs, user_id=1, message="noop")


class TabServiceGitGatingTests(unittest.TestCase):
    def test_git_tab_gating(self) -> None:
        dummy_templates = SimpleNamespace(TemplateResponse=lambda request, name, context: {"name": name, "context": context})
        with patch("simpletuner.simpletuner_sdk.server.services.tab_service.WebUIStateStore") as mock_store_cls:
            defaults = SimpleNamespace(git_mirror_enabled=False)
            mock_store = mock_store_cls.return_value
            mock_store.load_defaults.return_value = defaults
            service = TabService(dummy_templates)  # type: ignore[arg-type]

            tabs = service.get_all_tabs()
            self.assertFalse(any(tab["name"] == "git_mirror" for tab in tabs))
            with self.assertRaises(HTTPException):
                service.get_tab_config("git_mirror")

            defaults.git_mirror_enabled = True
            tabs = service.get_all_tabs()
            self.assertTrue(any(tab["name"] == "git_mirror" for tab in tabs))
            config = service.get_tab_config("git_mirror")
            self.assertIsNotNone(config)


class TabServiceCloudGatingTests(unittest.TestCase):
    def test_cloud_tab_enabled_when_setting_is_missing_or_null(self) -> None:
        dummy_templates = SimpleNamespace(TemplateResponse=lambda request, name, context: {"name": name, "context": context})
        with patch("simpletuner.simpletuner_sdk.server.services.tab_service.WebUIStateStore") as mock_store_cls:
            defaults = SimpleNamespace(cloud_tab_enabled=None)
            mock_store = mock_store_cls.return_value
            mock_store.load_defaults.return_value = defaults
            service = TabService(dummy_templates)  # type: ignore[arg-type]

            tabs = service.get_all_tabs()
            self.assertTrue(any(tab["name"] == "cloud" for tab in tabs))
            config = service.get_tab_config("cloud")
            self.assertIsNotNone(config)

    def test_cloud_tab_disabled_when_setting_is_false(self) -> None:
        dummy_templates = SimpleNamespace(TemplateResponse=lambda request, name, context: {"name": name, "context": context})
        with patch("simpletuner.simpletuner_sdk.server.services.tab_service.WebUIStateStore") as mock_store_cls:
            defaults = SimpleNamespace(cloud_tab_enabled=False)
            mock_store = mock_store_cls.return_value
            mock_store.load_defaults.return_value = defaults
            service = TabService(dummy_templates)  # type: ignore[arg-type]

            tabs = service.get_all_tabs()
            self.assertFalse(any(tab["name"] == "cloud" for tab in tabs))
            with self.assertRaises(HTTPException):
                service.get_tab_config("cloud")


class GitRepoServiceBranchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config_store_instances = ConfigStore._instances.copy()
        ConfigStore._instances = {}

    def tearDown(self) -> None:
        ConfigStore._instances = self._config_store_instances

    def test_switch_branch_blocked_when_dirty(self) -> None:
        from simpletuner.simpletuner_sdk.server.services.git_repo_service import GitRepoError

        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir)
            config_file = config_dir / "config.json"
            config_file.write_text("{}")

            GIT_REPO_SERVICE.init_repo(config_dir)
            GIT_REPO_SERVICE.stage_and_commit(config_dir, [config_file], "initial", include_untracked=True)

            # Dirty the tree
            config_file.write_text('{"dirty": true}')

            with self.assertRaises(GitRepoError) as ctx:
                GIT_REPO_SERVICE.create_or_switch_branch(config_dir, "new-branch", create=True)

            self.assertIn("uncommitted changes", ctx.exception.message.lower())

    def test_switch_branch_succeeds_when_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir)
            config_file = config_dir / "config.json"
            config_file.write_text("{}")

            GIT_REPO_SERVICE.init_repo(config_dir)
            GIT_REPO_SERVICE.stage_and_commit(config_dir, [config_file], "initial", include_untracked=True)

            status = GIT_REPO_SERVICE.create_or_switch_branch(config_dir, "new-branch", create=True)
            self.assertEqual(status.branch, "new-branch")

    def test_switch_branch_allowed_when_dirty_outside_config_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            config_dir = repo_root / "configs"
            config_dir.mkdir()
            config_file = config_dir / "config.json"
            config_file.write_text("{}")
            outside_file = repo_root / "outside.txt"
            outside_file.write_text("initial")

            GIT_REPO_SERVICE.init_repo(repo_root)
            GIT_REPO_SERVICE.stage_and_commit(repo_root, [config_file, outside_file], "initial", include_untracked=True)

            # Dirty a file outside config_dir
            outside_file.write_text("dirty")

            # Should succeed since only files outside config_dir are dirty
            status = GIT_REPO_SERVICE.create_or_switch_branch(config_dir, "new-branch", create=True)
            self.assertEqual(status.branch, "new-branch")


class GitRoutesTests(unittest.TestCase):
    """Router-level tests for git API endpoints."""

    def setUp(self) -> None:
        self._config_store_instances = ConfigStore._instances.copy()
        ConfigStore._instances = {}
        GIT_CONFIG_SERVICE._store_cache = {}

        # Create mock user for auth
        self.mock_user = MagicMock(spec=User)
        self.mock_user.id = 1
        self.mock_user.username = "testuser"
        self.mock_user.is_admin = True
        self.mock_user.has_permission = MagicMock(return_value=True)

    def tearDown(self) -> None:
        ConfigStore._instances = self._config_store_instances
        GIT_CONFIG_SERVICE._store_cache = {}

    def _create_app_with_auth(self):
        """Create FastAPI app with git router and auth override."""
        from simpletuner.simpletuner_sdk.server.routes.git import router

        app = FastAPI()
        app.include_router(router)

        # Override auth to return mock user
        async def mock_get_current_user():
            return self.mock_user

        app.dependency_overrides[get_current_user] = mock_get_current_user
        return app

    def test_merge_snapshots_only_selected_files_including_retired_sidecars(self):
        from fastapi.testclient import TestClient

        from simpletuner.simpletuner_sdk.server.routes.configs import router
        from simpletuner.simpletuner_sdk.server.services.webui_state import WebUIStateStore

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, SIMPLETUNER_WEB_UI_CONFIG=str(root / "ui")))
        self.enterContext(patch("simpletuner.simpletuner_sdk.server.services.environment_merge.get_job_repository"))
        state = WebUIStateStore()
        defaults = state.load_defaults()
        defaults.configs_dir = str(root / "configs")
        defaults.git_mirror_enabled = defaults.git_auto_commit = defaults.git_require_clean = True
        state.save_defaults(defaults)
        store = ConfigStore(config_dir=defaults.configs_dir)
        (store.config_dir / "folder").mkdir()
        names = ["kept", "-retired[1]", "folder"]
        for seed, name in enumerate(names):
            store.save_config(name, {"seed": seed})
        GIT_REPO_SERVICE.init_repo(root)
        GIT_REPO_SERVICE.stage_and_commit(root, list(store.config_dir.rglob("*.json")), "base", include_untracked=True)
        (root / "unrelated").write_text("unrelated")
        GIT_REPO_SERVICE._run_git(["add", "--", "unrelated"], cwd=root)

        app = self._create_app_with_auth()
        app.include_router(router)
        client = TestClient(app)
        url = "/api/configs/environments/merge"
        revision = client.post(url + "/preview", json={"names": names}).json()["revision"]
        payload = {
            "names": names,
            "revision": revision,
            "target": "kept",
            "choices": {"seed": {"source": "folder"}},
            "merge_versions": True,
        }
        response = client.post(url, json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["git_snapshot"]["commit_message"], "env:kept merge")
        versions = client.get("/api/git/history", params={"path": "kept"}).json()["commits"]
        self.assertCountEqual(
            [entry.get("source") for entry in versions if "environment" not in entry],
            [None, None, "-retired[1].json", "folder/config.json"],
        )
        changed = GIT_REPO_SERVICE._run_git(["diff", "--name-only", "HEAD~", "HEAD"], cwd=root)
        self.assertEqual(
            set(changed.stdout.splitlines()),
            {
                "configs/kept.json",
                "configs/kept.metadata.json",
                "configs/-retired[1].json",
                "configs/-retired[1].metadata.json",
                "configs/folder/config.json",
                "configs/folder/.metadata.json",
            },
        )
        self.assertEqual(GIT_REPO_SERVICE._run_git(["diff", "--cached", "--name-only"], cwd=root).stdout, "unrelated\n")

    def test_merge_preserves_success_response_when_git_snapshot_fails(self):
        from simpletuner.simpletuner_sdk.server.routes import configs

        self.enterContext(
            patch.object(configs, "_git_preferences", return_value=(True, SnapshotPreferences(auto_commit=True)))
        )
        self.enterContext(patch.object(configs, "merge_environments", return_value={"target": "kept"}))
        self.enterContext(patch.object(GIT_CONFIG_SERVICE, "snapshot_on_save", side_effect=GitRepoError("snapshot failed")))
        request = configs.MergeRequest(names=["kept", "old"], target="kept", revision="submitted")
        result = asyncio.run(configs.merge_saved_environments(request, self.mock_user))
        self.assertEqual(result, {"target": "kept", "git_error": "snapshot failed"})

    def _artifacts_client(self):
        from fastapi.testclient import TestClient

        from simpletuner.simpletuner_sdk.server.services import cloudflare_artifacts

        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.store = ConfigStore(config_dir=self.directory)
        GIT_CONFIG_SERVICE._store_cache["model"] = self.store
        GIT_REPO_SERVICE.init_repo(self.directory, branch="training")
        self.account = "a" * 32
        self.remote = f"https://{self.account}.artifacts.cloudflare.net/git/default/configs.git"
        self.payload = {"account": self.account, "namespace": "default", "repo": "configs"}
        self.credential = self.enterContext(
            patch.object(cloudflare_artifacts, "get_saved_account_credential", return_value=(self.account, "account-token"))
        )
        self.requests = []

        def handle(request):
            self.requests.append(request)
            self.assertEqual(request.headers["Authorization"], "Bearer account-token")
            result = {"remote": self.remote, "token": "create-token"}
            if request.url.path.endswith("/tokens"):
                result = {"plaintext": "git-token?expires=1234"}
            return httpx.Response(200, json={"success": True, "result": result})

        self.enterContext(
            patch.object(
                cloudflare_artifacts,
                "api_client",
                side_effect=lambda token: httpx.AsyncClient(
                    base_url="https://api.cloudflare.com/client/v4/",
                    transport=httpx.MockTransport(handle),
                    headers={"Authorization": f"Bearer {token}"},
                ),
            )
        )
        return TestClient(self._create_app_with_auth())

    def test_artifacts_requires_saved_matching_account_and_valid_names(self):
        client = self._artifacts_client()
        for key, value in (("repo", "../configs"), ("namespace", "a/b"), ("repo", "name?query")):
            self.assertEqual(client.post("/api/git/artifacts", json={**self.payload, key: value}).status_code, 422)
        for saved in (None, ("b" * 32, "other-token")):
            self.credential.return_value = saved
            response = client.post("/api/git/artifacts", json={**self.payload, "create": True})
            self.assertEqual(response.status_code, 409)
            self.assertIn("Cloud → Cloudflare", response.json()["detail"])
        self.assertIsNone(client.get("/api/git/status").json()["remote"])
        self.assertFalse(self.requests)

    def test_artifacts_rejects_unexpected_remote_and_preserves_existing_origin(self):
        client = self._artifacts_client()
        original = "https://example.com/original.git"
        GIT_REPO_SERVICE.set_remote(self.directory, original)
        self.remote = self.remote.replace(".net/", ".net.example.com/")
        self.assertEqual(client.post("/api/git/artifacts", json=self.payload).status_code, 502)
        self.assertEqual(client.get("/api/git/status").json()["remote"], original)
        with patch.object(GIT_REPO_SERVICE, "push") as push:
            self.assertEqual(client.post("/api/git/push", json={"allow_remote": True}).status_code, 200)
            push.assert_called_once_with(self.directory, None, None)
        self.assertEqual(len(self.requests), 1)

    def test_artifacts_create_sync_and_snapshot_use_ephemeral_scoped_headers(self):
        client = self._artifacts_client()
        response = client.post("/api/git/artifacts", json={**self.payload, "create": True})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotIn("token", response.text)
        self.assertEqual(response.json()["remote"], self.remote)
        base = f"/client/v4/accounts/{self.account}/artifacts/namespaces/default"
        self.assertEqual(self.requests[0].url.path, base + "/repos")
        self.assertEqual(json.loads(self.requests[0].content), {"name": "configs", "default_branch": "training"})
        self.assertEqual(client.get("/api/git/status").json()["artifacts"], self.payload)
        self.assertEqual(client.post("/api/git/push", json={}).status_code, 400)
        self.assertEqual(len(self.requests), 1)

        original_run = subprocess.run
        commands = []

        def run(cmd, **kwargs):
            if "push" in cmd or "pull" in cmd:
                commands.append(cmd)
                self.assertNotIn("token", str(cmd))
                self.assertEqual(cmd[-2:], [self.remote, "training"])
                self.assertEqual(kwargs["env"]["SIMPLETUNER_GIT_AUTH"], "Authorization: Bearer git-token?expires=1234")
                self.assertIn(f"--config-env=http.{self.remote}.extraHeader=SIMPLETUNER_GIT_AUTH", cmd)
                return subprocess.CompletedProcess(cmd, 0)
            return original_run(cmd, **kwargs)

        with patch.object(subprocess, "run", side_effect=run):
            for action in ("pull", "push"):
                response = client.post(f"/api/git/{action}", json={"allow_remote": True, "remote": "origin"})
                self.assertEqual(response.status_code, 200, response.text)
            self.store.save_config("env", {"seed": 1})
            response = client.post("/api/git/snapshot", json={"paths": ["env"], "push": True, "include_untracked": True})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertNotIn("push_error", response.json())
        self.assertEqual(len(commands), 3)
        self.assertEqual(len(self.requests), 4)
        for request, scope in zip(self.requests[1:], ("read", "write", "write")):
            self.assertEqual(request.url.path, base + "/tokens")
            self.assertEqual(json.loads(request.content), {"scope": scope, "repo": "configs", "ttl": 300})
        self.credential.assert_called_with(self.mock_user.id)
        self.assertNotIn("token", (self.directory / ".git/config").read_text())

    def test_artifacts_push_on_config_save_uses_saving_user(self):
        from fastapi.testclient import TestClient

        from simpletuner.simpletuner_sdk.server.routes import configs

        client = self._artifacts_client()
        self.assertEqual(client.post("/api/git/artifacts", json=self.payload).status_code, 200)
        self.store.save_config("env", {"seed": 1})
        app = self._create_app_with_auth()
        app.include_router(configs.router)
        prefs = SnapshotPreferences(auto_commit=True, include_untracked=True, push_on_snapshot=True)
        self.enterContext(patch.object(configs, "_git_preferences", return_value=(True, prefs)))
        self.enterContext(patch.object(configs.CONFIGS_SERVICE, "update_config", return_value={"name": "env"}))
        self.mock_user.id = 42
        with patch.object(GIT_REPO_SERVICE, "push") as push:
            response = TestClient(app).put("/api/configs/env", json={"name": "env", "config": {"seed": 1}})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["git_snapshot"]["commit_message"], "env:env update")
        self.credential.assert_awaited_with(42)
        self.assertEqual(push.call_args.args, (self.directory, self.remote, "training"))
        self.assertEqual(json.loads(self.requests[-1].content)["scope"], "write")

    def test_artifacts_denied_and_failed_git_requests_do_not_expose_tokens(self):
        client = self._artifacts_client()
        self.assertEqual(client.post("/api/git/artifacts", json=self.payload).status_code, 200)
        with patch(
            "simpletuner.simpletuner_sdk.server.services.cloudflare_artifacts.api_request",
            side_effect=CloudflareDenied("account-token"),
        ):
            response = client.post("/api/git/pull", json={"allow_remote": True})
        self.assertEqual(response.status_code, 403)
        self.assertNotIn("account-token", response.text)
        failure = subprocess.CalledProcessError(1, ["git"], stderr="git-token?expires=1234")
        original_run = subprocess.run

        def run(cmd, **kwargs):
            if "push" in cmd:
                raise failure
            return original_run(cmd, **kwargs)

        with patch.object(subprocess, "run", side_effect=run):
            response = client.post("/api/git/push", json={"allow_remote": True})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("git-token", response.text)

    def test_artifacts_disconnect_keeps_local_snapshot_and_blocks_push(self):
        client = self._artifacts_client()
        self.assertEqual(client.post("/api/git/artifacts", json=self.payload).status_code, 200)
        self.assertEqual(self.requests[0].method, "GET")
        self.assertTrue(self.requests[0].url.path.endswith("/repos/configs"))
        self.credential.return_value = None
        self.store.save_config("env", {"seed": 1})
        with patch.object(GIT_REPO_SERVICE, "push") as push:
            response = client.post("/api/git/snapshot", json={"paths": ["env"], "push": True, "include_untracked": True})
            self.assertIn("push_error", response.json())
            self.assertTrue(GIT_REPO_SERVICE.get_head_commit(self.directory)["commit"])
            self.assertEqual(client.post("/api/git/push", json={"allow_remote": True}).status_code, 409)
            push.assert_not_called()

    def test_git_status_endpoint(self) -> None:
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmpdir:
            store = ConfigStore(config_dir=tmpdir, config_type="model")
            GIT_CONFIG_SERVICE._store_cache["model"] = store

            app = self._create_app_with_auth()
            client = TestClient(app)

            response = client.get("/api/git/status")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn("git_available", data)
            self.assertIn("repo_present", data)

    def test_git_init_endpoint(self) -> None:
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmpdir:
            store = ConfigStore(config_dir=tmpdir, config_type="model")
            GIT_CONFIG_SERVICE._store_cache["model"] = store

            app = self._create_app_with_auth()
            client = TestClient(app)

            response = client.post("/api/git/init", json={})
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertTrue(data["repo_present"])

    def test_git_identity_endpoint(self) -> None:
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmpdir:
            store = ConfigStore(config_dir=tmpdir, config_type="model")
            GIT_CONFIG_SERVICE._store_cache["model"] = store
            GIT_REPO_SERVICE.init_repo(store.config_dir)

            app = self._create_app_with_auth()
            client = TestClient(app)

            response = client.post(
                "/api/git/identity",
                json={"name": "Test User", "email": "test@example.com"},
            )
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["user_name"], "Test User")
            self.assertEqual(data["user_email"], "test@example.com")
            self.assertTrue(data["identity_configured"])

    def test_git_branch_blocked_when_dirty(self) -> None:
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmpdir:
            store = ConfigStore(config_dir=tmpdir, config_type="model")
            GIT_CONFIG_SERVICE._store_cache["model"] = store

            config_file = Path(tmpdir) / "config.json"
            config_file.write_text("{}")
            GIT_REPO_SERVICE.init_repo(store.config_dir)
            GIT_REPO_SERVICE.stage_and_commit(store.config_dir, [config_file], "initial", include_untracked=True)

            # Dirty the tree
            config_file.write_text('{"dirty": true}')

            app = self._create_app_with_auth()
            client = TestClient(app)

            response = client.post("/api/git/branch", json={"name": "new-branch", "create": True})
            self.assertEqual(response.status_code, 409)
            self.assertIn("uncommitted", response.json()["detail"].lower())

    def test_git_push_requires_opt_in(self) -> None:
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmpdir:
            store = ConfigStore(config_dir=tmpdir, config_type="model")
            GIT_CONFIG_SERVICE._store_cache["model"] = store
            GIT_REPO_SERVICE.init_repo(store.config_dir)

            app = self._create_app_with_auth()
            client = TestClient(app)

            response = client.post("/api/git/push", json={"allow_remote": False})
            self.assertEqual(response.status_code, 400)
            self.assertIn("opt-in", response.json()["detail"].lower())


if __name__ == "__main__":
    unittest.main()
