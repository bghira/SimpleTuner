"""Check the package source, CUDA stack, and container command contract."""

import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DockerfileDependenciesTests(unittest.TestCase):
    def setUp(self):
        self.dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")

    def test_container_installs_the_build_context(self):
        self.assertIn("--mount=type=bind,target=/build/simpletuner,rw", self.dockerfile)
        self.assertIn("'.[cuda,jxl]'", self.dockerfile)
        self.assertNotIn("git clone", self.dockerfile)
        self.assertNotIn("SIMPLETUNER_BRANCH", self.dockerfile)
        self.assertNotIn("/lib/stubs", self.dockerfile)

    def test_release_variants_share_the_training_stack(self):
        self.assertIn("ARG IMAGE_VARIANT=standard", self.dockerfile)
        self.assertIn("nvidia/cuda:13.2.1-base-ubuntu24.04@sha256:", self.dockerfile)
        self.assertIn("cuda-toolkit[nvcc,cccl]==13.2.2", self.dockerfile)
        self.assertIn("FROM ${IMAGE_VARIANT}-base", self.dockerfile)
        self.assertEqual(self.dockerfile.count("'.[cuda,jxl]'"), 1)

    def test_pyproject_cuda_extra_selects_matching_torch_wheels(self):
        self.assertIn("nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:", self.dockerfile)
        self.assertIn("--torch-backend=cu132", self.dockerfile)
        self.assertIn("'torchcodec==0.17.0+cu132'", self.dockerfile)

    def test_default_command_is_server_and_init_forwards_signals(self):
        instructions = {
            instruction: json.loads(line.partition(" ")[2])
            for line in self.dockerfile.splitlines()
            if (instruction := line.partition(" ")[0]) in {"ENTRYPOINT", "CMD"}
        }
        self.assertEqual(instructions["ENTRYPOINT"][:3], ["/usr/bin/tini", "-g", "--"])
        self.assertEqual(instructions["CMD"], ["simpletuner", "server", "--host", "0.0.0.0", "--port", "8001"])


class ContainerEntrypointTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.authorized_keys = self.home / ".ssh" / "authorized_keys"
        # Exercise the entrypoint without modifying the host's SSH configuration.
        stubs = self.home / "stubs.bash"
        stubs.write_text(
            """\
mkdir() { echo "mkdir $*" >> "$HOME/startup"; }
ssh-keygen() { echo "ssh-keygen $*" >> "$HOME/startup"; }
function /usr/sbin/sshd() { echo "sshd $*" >> "$HOME/startup"; }
""",
            encoding="utf-8",
        )
        self.startup = self.home / "startup"
        self.env = {"HOME": str(self.home), "BASH_ENV": str(stubs), "PATH": f"{self.home}{os.pathsep}{os.defpath}"}
        command = self.home / "simpletuner"
        command.write_text('#!/bin/sh\nprintf "%s\\n" "$*"\n', encoding="utf-8")
        command.chmod(0o755)

    def run_entrypoint(self, *args, env=None):
        return subprocess.run(
            ["bash", str(PROJECT_ROOT / "docker-start.sh"), *args],
            env={**self.env, **(env or {})},
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    def test_command_exit_is_preserved(self):
        result = self.run_entrypoint("sh", "-c", "exit 42")
        self.assertEqual(result.returncode, 42)
        self.assertEqual(result.stderr, "")

    def test_credential_aliases_are_passed_only_to_the_child(self):
        input_with_quotes = 'test"example'
        result = self.run_entrypoint(
            "sh",
            "-c",
            'printf "%s\n" "$HF_TOKEN" "$WANDB_API_KEY"',
            env={"HUGGING_FACE_HUB_TOKEN": input_with_quotes, "WANDB_TOKEN": "test-wandb"},
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.splitlines(), [input_with_quotes, "test-wandb"])
        self.assertEqual(result.stderr, "")

    def test_standalone_worker_starts_key_only_ssh_and_preserves_mounted_keys(self):
        self.authorized_keys.parent.mkdir()
        self.authorized_keys.write_text("mounted-key\n")
        result = self.run_entrypoint("simpletuner", "worker", "--name", "Vast worker")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "worker --name Vast worker\n")
        self.assertEqual(self.authorized_keys.read_text(), "mounted-key\n")
        self.assertEqual(
            self.startup.read_text().splitlines(),
            [
                "mkdir -p /etc/ssh /run/sshd",
                "ssh-keygen -A",
                "sshd -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o PermitRootLogin=prohibit-password",
            ],
        )

    def test_public_key_aliases_and_precedence(self):
        for env, expected in (
            ({"PUBLIC_KEY": "runpod"}, "runpod"),
            ({"PUBLIC_KEY": "runpod", "SSH_PUBLIC_KEY": "vast"}, "vast"),
        ):
            with self.subTest(env=env):
                result = self.run_entrypoint("simpletuner", "server", env=env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.authorized_keys.read_text(), expected + "\n")
                self.assertEqual(self.authorized_keys.stat().st_mode & 0o777, 0o600)

    def test_disabled_ssh_skips_all_setup_even_with_a_key(self):
        for command in ("server", "worker"):
            with self.subTest(command=command):
                result = self.run_entrypoint(
                    "simpletuner", command, env={"SIMPLETUNER_DISABLE_SSH": "1", "SSH_PUBLIC_KEY": "test-key"}
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, command + "\n")
                self.assertFalse(self.startup.exists())
                self.assertFalse(self.authorized_keys.parent.exists())


if __name__ == "__main__":
    unittest.main()
