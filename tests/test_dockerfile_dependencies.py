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
    def run_entrypoint(self, *args, env=None):
        return subprocess.run(
            ["bash", str(PROJECT_ROOT / "docker-start.sh"), *args],
            env={"PATH": os.defpath, **(env or {})},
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

    def test_worker_command_does_not_launch_ssh_even_when_a_key_is_set(self):
        with TemporaryDirectory() as tmp:
            command = Path(tmp) / "simpletuner"
            command.write_text('#!/bin/sh\nprintf "%s\\n" "$*"\n', encoding="utf-8")
            command.chmod(0o755)
            result = self.run_entrypoint(
                "simpletuner",
                "worker",
                "--name",
                "Vast worker",
                env={"PATH": f"{tmp}{os.pathsep}{os.defpath}", "SSH_PUBLIC_KEY": "test-key"},
            )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "worker --name Vast worker\n")
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
