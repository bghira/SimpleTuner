"""Own the orchestrator's optional public endpoint and connector."""

import asyncio
import os
import secrets
import shutil
import socket
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
from filelock import FileLock, Timeout

from .cloud.auth.credential_encryption import decrypt_credential, encrypt_credential
from .cloud.auth.user_store import UserStore
from .cloudflare_tunnel import TunnelError, api_client, hostname_zone, normalize_hostname, provision
from .external_dependency import ExternalDependencyInstaller
from .webui_state import WebUIStateStore

PROVIDER = "cloudflare_tunnel"
PROBE_PATH = "/api/system/remote-access/probe"


async def connector_readiness(client, metrics):
    if not metrics:
        return "Stopped"
    try:
        response = await client.get(f"http://{metrics}/ready")
        return "Ready" if response.status_code == 200 else f"Not ready (HTTP {response.status_code})"
    except httpx.RequestError:
        return "Unreachable"


async def instance_probe(client, url, nonce):
    try:
        response = await client.get(url + PROBE_PATH)
        if response.status_code != 200:
            return f"HTTP {response.status_code}"
        if response.json() == {"instance": nonce}:
            return "Verified"
    except httpx.RequestError:
        return "Unreachable"
    except ValueError:
        pass
    return "Unexpected response"


class RemoteAccess:
    def __init__(self, app, store=None, vault=None):
        self.app = app
        self.store = store or WebUIStateStore()
        self._vault = vault
        self.config = self.store.load_remote_access()
        self.lock = asyncio.Lock()
        self.ownership = FileLock(self.store.base_dir / "remote_access.lock", thread_local=False)
        self.task = None
        self.cloudflared = ExternalDependencyInstaller(
            "cloudflared", "https://pkg.cloudflare.com/cloudflared", "https://pkg.cloudflare.com/cloudflare-main.gpg"
        )
        self.metrics_address = None
        self.phase = "disabled"
        self.detail = ""
        self.nonce = secrets.token_urlsafe(24)
        self.recovered_at = None

    @property
    def vault(self):
        if self._vault is None:
            self._vault = UserStore()
        return self._vault

    @property
    def advertised_url(self):
        if self.config.get("enabled") and self.phase == "connected":
            return "https://" + self.config["hostname"]
        return None

    def status(self):
        return {
            "enabled": bool(self.config.get("enabled")),
            "hostname": self.config.get("hostname", ""),
            "phase": self.phase,
            "detail": self.detail,
            "url": self.advertised_url,
            "installed": bool(self.cloudflared.executable()),
            "install_manager": self.cloudflared.manager(),
            "remembered": bool(self.config.get("remembered")),
        }

    def _claim(self):
        if not self.ownership.is_locked:
            try:
                self.ownership.acquire(timeout=0)
            except Timeout:
                raise TunnelError("Another orchestrator is managing this tunnel.") from None
            self.config = self.store.load_remote_access()

    def save(self, **fields):
        self.config.update(fields)
        self.store.save_remote_access(self.config)

    def observe_worker(self, worker_id, hostname):
        if not self.ownership.is_locked:
            return
        workers = set(self.config.get("workers", []))
        via_tunnel = self.config.get("hostname") == hostname
        if via_tunnel != (worker_id in workers):
            if via_tunnel:
                workers.add(worker_id)
            else:
                workers.discard(worker_id)
            self.save(workers=sorted(workers))

    def awaiting_reconnect(self, worker_id, grace_seconds):
        return (
            self.config.get("enabled", False)
            and worker_id in self.config.get("workers", [])
            and (self.phase != "connected" or time.monotonic() - self.recovered_at < grace_seconds)
        )

    async def _credential(self, name):
        encrypted = await self.vault.get_provider_credential(self.config["owner"], PROVIDER, name)
        return decrypt_credential(encrypted) if encrypted else None

    @asynccontextmanager
    async def account_api(self, token=None):
        config = self.config.copy()
        if not config.get("hostname"):
            raise TunnelError("Configure a hostname in Remote Access first.")
        token = token or await self._credential("api_token")
        if not token:
            raise TunnelError("Enter a Cloudflare API token or remember the provisioning token in Remote Access.")
        async with api_client(token) as client:
            account = config.get("account")
            if not account:
                # Installations configured before account IDs were recorded.
                account = (await hostname_zone(client, config["hostname"]))["account"]["id"]
            yield client, account

    async def _store_token(self, name, token):
        await self.vault.set_provider_credential(self.config["owner"], PROVIDER, name, encrypt_credential(token))

    async def configure(self, *, enabled, hostname, token, remember, user_id, zone=None):
        async with self.lock:
            self._claim()
            try:
                if not enabled:
                    await self._stop()
                    self.save(enabled=False)
                    self.app.state.remote_access_auth_required = False
                    return
                hostname = normalize_hostname(hostname)
                if zone and hostname != zone and not hostname.endswith("." + normalize_hostname(zone)):
                    raise TunnelError("Choose a hostname in the selected DNS zone.")
                origin = getattr(self.app.state, "remote_access_origin", None)
                if not origin:
                    raise TunnelError("Start the orchestrator with simpletuner server to publish its listener.")
                if not self.cloudflared.executable():
                    raise TunnelError("Install cloudflared on the orchestrator and try again.")
                if self.config.get("enabled") and self.task:
                    if self.config["hostname"] != hostname or token:
                        raise TunnelError("Disconnect the current tunnel before changing its configuration.")
                    return
                if not self.config.get("name"):
                    self.save(name="simpletuner-" + uuid4().hex, owner=user_id)
                if token or hostname != self.config.get("hostname") or origin != self.config.get("origin"):
                    token = token or await self._credential("api_token")
                    if not token:
                        raise TunnelError("Provide a Cloudflare provisioning token for this hostname.")
                    async with api_client(token) as client:
                        tunnel = await provision(client, hostname, self.config["name"], origin)
                    await self._store_token("connector", tunnel.connector_token)
                    if remember:
                        await self._store_token("api_token", token)
                    else:
                        await self.vault.delete_provider_credential(self.config["owner"], PROVIDER, "api_token")
                    self.save(
                        hostname=hostname,
                        origin=origin,
                        remembered=remember,
                        account=tunnel.account,
                        tunnel_id=tunnel.tunnel_id,
                    )
                if self.config.get("remembered") and not remember:
                    await self.vault.delete_provider_credential(self.config["owner"], PROVIDER, "api_token")
                    self.save(remembered=False)
                self.save(enabled=True)
                self.start()
            finally:
                if not self.config.get("enabled"):
                    self.ownership.release()

    def start(self):
        if not self.config.get("enabled"):
            return
        self.app.state.remote_access_auth_required = True
        try:
            self._claim()
        except TunnelError as error:
            self.phase, self.detail = "unavailable", str(error)
            return
        if self.config.get("origin") != getattr(self.app.state, "remote_access_origin", None):
            self.phase, self.detail = (
                "unavailable",
                "The server listener changed. Reconfigure the tunnel with a provisioning token.",
            )
            return
        self.phase, self.detail = "connecting", ""
        self.task = asyncio.create_task(self._supervise())

    async def _stop(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        self.phase, self.detail = "disabled", ""

    async def close(self):
        async with self.lock:
            await self._stop()
            self.ownership.release()

    async def _supervise(self):
        delay = 1
        while True:
            try:
                token = await self._credential("connector")
                if not token or not self.cloudflared.executable():
                    raise TunnelError("Install cloudflared and configure a connector token.")
                with TemporaryDirectory(prefix="simpletuner-connector-") as directory:
                    if self.config["origin"].startswith("https://"):
                        shutil.copyfile(os.environ["SIMPLETUNER_SSL_CERTFILE"], Path(directory) / "origin.pem")
                    await self._run_connector(token, directory)
                if self.recovered_at:
                    delay = 1
                    self.recovered_at = None
            except (TunnelError, ValueError, OSError) as error:
                self.detail = (
                    str(error)
                    if isinstance(error, TunnelError)
                    else "Unable to start the connector. Check the installation and credential vault."
                )
            self.phase = "retrying"
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)

    async def _run_connector(self, token, directory):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            metrics = f"127.0.0.1:{sock.getsockname()[1]}"
        env = {
            key: os.environ[key]
            for key in ("PATH", "HOME", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP", "SSL_CERT_FILE", "SSL_CERT_DIR")
            if key in os.environ
        }
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            str(Path(__file__).with_name("tunnel_connector.py")),
            self.cloudflared.executable(),
            "tunnel",
            "--no-autoupdate",
            "--metrics",
            metrics,
            "run",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=directory,
            env={**env, "TUNNEL_TOKEN": token},
            start_new_session=os.name == "posix",
        )
        self.metrics_address = metrics
        try:
            async with httpx.AsyncClient(timeout=4, trust_env=False) as client:
                while child.returncode is None:
                    if await self._probe(client, metrics):
                        if self.phase != "connected":
                            self.recovered_at = time.monotonic()
                        self.phase, self.detail = "connected", ""
                    else:
                        self.phase, self.detail = "connecting", "Waiting for connector readiness and the public hostname."
                    await asyncio.sleep(5)
        finally:
            self.metrics_address = None
            child.stdin.close()
            await child.wait()
        self.detail = f"Connector exited ({child.returncode}). Retrying."

    async def _probe(self, client, metrics):
        if await connector_readiness(client, metrics) != "Ready":
            return False
        return await instance_probe(client, "https://" + self.config["hostname"], self.nonce) == "Verified"
