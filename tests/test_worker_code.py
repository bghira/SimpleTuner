"""Running orchestrator identity and worker code comparisons."""

import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from simpletuner.code_version import CodeVersion, get_code_version
from simpletuner.simpletuner_sdk.server.services import worker_code


class WorkerCodeComparisonTestCase(unittest.TestCase):
    def test_release_order_uses_pep440(self):
        orchestrator = CodeVersion("5.10.0", source=False)
        compare = worker_code.compare_worker_code
        self.assertEqual(compare(None, "5.9", orchestrator).code_status, "outdated")
        self.assertEqual(compare(None, "5.10rc1", orchestrator).code_status, "outdated")
        self.assertEqual(compare(None, "5.10", orchestrator).code_status, "current")
        self.assertEqual(compare(None, "5.10.post1", orchestrator).code_status, "different")
        self.assertEqual(compare(None, "latest", orchestrator).code_status, "unknown")

    def test_equal_release_cannot_verify_source_identity(self):
        compare = worker_code.compare_worker_code
        self.assertEqual(compare(None, "5.10", CodeVersion("5.10.0", source=True)).code_status, "unknown")
        result = compare("a" * 40, "5.10", CodeVersion("5.10.0", source=False))
        self.assertEqual(result, worker_code.WorkerCode("unknown", "a" * 12, "5.10.0"))
        result = compare("a" * 40, "5.9", CodeVersion("5.10.0", source=False))
        self.assertEqual(result, worker_code.WorkerCode("outdated", "5.9", "5.10.0"))

    def test_unknown_revision_and_invalid_git_arguments(self):
        orchestrator = CodeVersion("5.0", source=True, git_root=Path("/git"), revision="a" * 40)
        with patch.object(worker_code, "run_local_git") as git:
            self.assertEqual(worker_code.compare_worker_code("--help", None, orchestrator).code_status, "unknown")
            git.assert_not_called()
            git.return_value = None
            self.assertEqual(worker_code.compare_worker_code("b" * 40, "4.0", orchestrator).code_status, "different")
            git.assert_called_once()


class OrchestratorGitTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "repository"
        self.root.mkdir()
        self.git(self.root, "init", "-q")
        package = self.root / "simpletuner"
        package.mkdir()
        (package / "__init__.py").write_text("version = 1\n")
        (self.root / "pyproject.toml").touch()
        self.git(self.root, "add", ".")
        self.commit(self.root, "Initial")
        self.first = self.git(self.root, "rev-parse", "HEAD")
        (self.root / "README.md").write_text("Second revision\n")
        self.git(self.root, "add", "README.md")
        self.commit(self.root, "Second")
        self.second = self.git(self.root, "rev-parse", "HEAD")
        get_code_version.cache_clear()
        self.addCleanup(get_code_version.cache_clear)

    def git(self, root, *args):
        config = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
        return subprocess.check_output(["git", "-C", str(root), *config, *args], text=True).strip()

    def commit(self, root, message):
        self.git(root, "commit", "-qm", message, "--allow-empty")

    def test_merge_with_worker_tree_respects_orchestrator_source_state(self):
        self.git(self.root, "checkout", "-q", "--detach", self.first)
        self.commit(self.root, "Local history")
        self.git(self.root, "merge", "--no-ff", "-qm", "Merge upstream", self.second)
        with patch("simpletuner._get_package_dir", return_value=self.root / "simpletuner"):
            code = get_code_version()
        self.assertNotEqual(self.second, code.revision)
        for dirty, expected in ((False, "current"), (True, "different"), (None, "unknown")):
            with self.subTest(dirty=dirty):
                result = worker_code.compare_worker_code(self.second, None, replace(code, source_dirty=dirty))
                self.assertEqual(result.code_status, expected)
                self.assertEqual(result.worker_code, self.second[:12])
                self.assertTrue(result.orchestrator_code.startswith(code.revision[:12]))

    def test_source_identity_in_linked_worktree_with_unrelated_edits(self):
        linked = self.root.parent / "linked"
        self.git(self.root, "worktree", "add", "-q", "--detach", str(linked), self.second)
        (linked / "local-notes.txt").touch()
        examples = linked / "simpletuner" / "examples"
        examples.mkdir()
        (examples / "local-dataset.json").touch()
        with patch("simpletuner._get_package_dir", return_value=linked / "simpletuner"):
            code = get_code_version()
            self.assertTrue(code.git_dirty)
            self.assertFalse(code.source_dirty)
            self.assertEqual(code.revision, self.second)
            self.assertEqual(worker_code.compare_worker_code(self.second, None, code).code_status, "current")

            (linked / "README.md").write_text("Third revision\n")
            self.git(linked, "add", "README.md")
            self.commit(linked, "Third")
            self.assertEqual(get_code_version().revision, self.second)
            ahead = self.git(linked, "rev-parse", "HEAD")
            self.assertEqual(worker_code.compare_worker_code(ahead, None, code).code_status, "different")
            with patch.object(worker_code, "run_local_git", wraps=worker_code.run_local_git) as git:
                for _ in range(2):
                    comparison = worker_code.compare_worker_code(self.first, None, code)
                    self.assertEqual(comparison, worker_code.WorkerCode("outdated", self.first[:12], self.second[:12]))
                self.assertEqual(git.call_count, 2)

    def test_equal_commit_does_not_hide_modified_package_code(self):
        (self.root / "simpletuner" / "__init__.py").write_text("version = 2\n")
        with patch("simpletuner._get_package_dir", return_value=self.root / "simpletuner"):
            code = get_code_version()
        self.assertTrue(code.source_dirty)
        self.assertEqual(worker_code.compare_worker_code(self.second, None, code).code_status, "different")

    def test_untracked_package_modules_affect_source_identity(self):
        (self.root / "simpletuner" / "local_code.py").touch()
        with patch("simpletuner._get_package_dir", return_value=self.root / "simpletuner"):
            self.assertTrue(get_code_version().source_dirty)
