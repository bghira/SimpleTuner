"""Install known orchestrator dependencies through the host package manager."""

import asyncio
import os
import platform
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx


class InstallError(Exception):
    pass


class ExternalDependencyInstaller:
    def __init__(self, package, apt_repository, signing_key):
        self.package = package
        self.apt_repository = apt_repository
        self.signing_key = signing_key
        self.lock = asyncio.Lock()

    def executable(self):
        return self._which(self.package)

    @staticmethod
    def _which(program):
        path = os.get_exec_path()
        if platform.system() == "Darwin":
            path.extend(["/opt/homebrew/bin", "/usr/local/bin"])
        return shutil.which(program, path=os.pathsep.join(path))

    def manager(self):
        if platform.system() == "Darwin" and self._which("brew"):
            return "Homebrew"
        if platform.system() == "Linux" and Path("/etc/debian_version").is_file() and self._which("apt-get"):
            return "APT"
        return None

    async def _run(self, *args, cwd=None):
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        if await proc.wait():
            raise InstallError(
                "Package installation failed. Check package manager permissions or follow the manual instructions."
            )

    async def install(self):
        async with self.lock:
            if self.executable():
                return
            manager = self.manager()
            if manager == "Homebrew":
                await self._run(self._which("brew"), "install", self.package)
            elif manager == "APT":
                await self._apt_install()
            else:
                raise InstallError("Automatic installation is unavailable on this host.")
            if not self.executable():
                raise InstallError("Installation finished but the executable could not be found.")

    async def _apt_install(self):
        prefix = []
        if os.geteuid() != 0:
            sudo = self._which("sudo")
            if not sudo:
                raise InstallError("APT installation requires root or non-interactive sudo.")
            prefix = [sudo, "-n"]
        # Scope the signing key, repository and downloaded indexes to this installation.
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            key = directory / "archive.gpg"
            sources = directory / "vendor.list"
            lists = directory / "lists"
            lists.mkdir()
            async with httpx.AsyncClient(timeout=20) as client:
                try:
                    response = await client.get(self.signing_key)
                    response.raise_for_status()
                except httpx.HTTPError:
                    raise InstallError("Could not retrieve the package repository signing key.") from None
            key.write_bytes(response.content)
            sources.write_text(f"deb [signed-by={key}] {self.apt_repository} any main\n")
            directory.chmod(0o755)
            key.chmod(0o644)
            sources.chmod(0o644)
            apt = self._which("apt-get")
            scoped = [
                apt,
                "-o",
                f"Dir::Etc::sourcelist={sources}",
                "-o",
                "Dir::Etc::sourceparts=-",
                "-o",
                f"Dir::State::lists={lists}",
                "-o",
                "Dir::Cache::pkgcache=",
                "-o",
                "Dir::Cache::srcpkgcache=",
            ]
            await self._run(*scoped, "update", "--error-on=any")
            await self._run(*scoped, "download", self.package, cwd=folder)
            (package,) = directory.glob("*.deb")
            await self._run(*prefix, apt, "install", "-y", str(package))
