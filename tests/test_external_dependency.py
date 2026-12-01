import asyncio
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from simpletuner.simpletuner_sdk.server.services.external_dependency import ExternalDependencyInstaller, InstallError


class InstallerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.installer = ExternalDependencyInstaller("cloudflared", "https://example.org/repo", "https://example.org/key")

    async def test_brew_rechecks_after_concurrent_requests(self):
        installed = False

        async def install(*args):
            nonlocal installed
            self.assertEqual(args, ("/brew", "install", "cloudflared"))
            await asyncio.sleep(0)
            installed = True

        def which(name):
            return "/brew" if name == "brew" else ("/cloudflared" if installed else None)

        with (
            patch("platform.system", return_value="Darwin"),
            patch.object(self.installer, "_which", side_effect=which),
            patch.object(self.installer, "_run", side_effect=install) as run,
        ):
            await asyncio.gather(self.installer.install(), self.installer.install())
            self.assertEqual(run.await_count, 1)

    async def test_apt_uses_signed_repository_and_installs_verified_package(self):
        commands = []

        async def run(*args, cwd=None):
            commands.append(args)
            if "download" in args:
                folder = Path(cwd)
                self.assertIn("signed-by=", (folder / "vendor.list").read_text())
                self.assertEqual((folder / "archive.gpg").read_bytes(), b"test key")
                (folder / "cloudflared.deb").touch()

        reply = httpx.Response(200, content=b"test key", request=httpx.Request("GET", self.installer.signing_key))
        with (
            patch.object(self.installer, "_which", side_effect=lambda name: name),
            patch("os.geteuid", return_value=1000),
            patch.object(httpx.AsyncClient, "get", new=AsyncMock(return_value=reply)),
            patch.object(self.installer, "_run", side_effect=run),
        ):
            await self.installer._apt_install()
        self.assertIn("update", commands[0])
        self.assertEqual(commands[-1][:5], ("sudo", "-n", "apt-get", "install", "-y"))
        self.assertTrue(commands[-1][-1].endswith("cloudflared.deb"))

    async def test_unsupported_system_uses_manual_installation(self):
        with patch("platform.system", return_value="Windows"), patch.object(self.installer, "executable", return_value=None):
            self.assertIsNone(self.installer.manager())
            with self.assertRaises(InstallError):
                await self.installer.install()
