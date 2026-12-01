"""Provision a remotely managed Cloudflare Tunnel and its public hostname."""

import asyncio
import re
from dataclasses import dataclass, field
from uuid import UUID

import httpx


class TunnelError(Exception):
    """An operator-facing error that never includes credentials or upstream bodies."""


class CloudflareDenied(TunnelError):
    """The token cannot access the requested Cloudflare resource."""


@dataclass(frozen=True)
class ProvisionedTunnel:
    account: str
    tunnel_id: str
    connector_token: str = field(repr=False)


def normalize_hostname(value: str) -> str:
    hostname = value.strip().rstrip(".").lower()
    label = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    if len(hostname) > 253 or not re.fullmatch(rf"(?:{label}\.)+(?=[a-z]){label}", hostname):
        raise TunnelError("Enter a fully qualified DNS hostname without a scheme, port or path.")
    return hostname


def api_client(token):
    return httpx.AsyncClient(
        base_url="https://api.cloudflare.com/client/v4/", headers={"Authorization": f"Bearer {token}"}, timeout=20
    )


async def api_request(client, method, path, **kwargs):
    try:
        response = await client.request(method, path, **kwargs)
        response.raise_for_status()
        payload = response.json()
        if not payload["success"]:
            raise ValueError
        return payload
    except (httpx.HTTPError, KeyError, ValueError) as error:
        status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else "invalid response"
        hint = "Check the token permissions and connection."
        if status == 403 and "cfd_tunnel" in path:
            hint = "Grant Cloudflare Tunnel Edit for the account that owns this zone."
        error_type = CloudflareDenied if status in (401, 403) else TunnelError
        raise error_type(f"Cloudflare {method} {path.split('/')[-1]} failed ({status}). {hint}") from None


async def inspect_token(client, selected_zone):
    zones = []
    page = 1
    while True:
        result = await api_request(client, "GET", "zones", params={"status": "active", "page": page, "per_page": 50})
        zones.extend(result["result"])
        if page >= result["result_info"]["total_pages"]:
            break
        page += 1
    names = sorted(zone["name"] for zone in zones)
    selected = selected_zone or (names[0] if len(names) == 1 else None)
    account = next((zone["account"]["id"] for zone in zones if zone["name"] == selected), None)
    capabilities = {}
    if account:

        async def check(path):
            try:
                async with client.stream("GET", f"accounts/{account}/{path}") as response:
                    if response.is_success:
                        return "available"
                    return "denied" if response.status_code in (401, 403) else "unavailable"
            except httpx.RequestError:
                return "unavailable"

        paths = {
            "R2 buckets": "r2/buckets",
            "Access applications": "access/apps",
            "mTLS certificates": "mtls_certificates",
            "Account subscriptions": "subscriptions",
            "Logpush jobs": "logpush/jobs",
        }
        capabilities = dict(zip(paths, await asyncio.gather(*(check(path) for path in paths.values()))))
    return {"zones": names, "selected": selected if account else None, "read_access": capabilities}


async def hostname_zone(client, hostname):
    labels = hostname.split(".")
    for index in range(len(labels) - 1):
        page = await api_request(client, "GET", "zones", params={"name": ".".join(labels[index:]), "status": "active"})
        if page["result"]:
            return page["result"][0]
    raise TunnelError("No active DNS zone for this hostname is visible to the token.")


async def provision(client: httpx.AsyncClient, hostname: str, name: str, origin: str) -> ProvisionedTunnel:
    async def call(method, path, **kwargs):
        return (await api_request(client, method, path, **kwargs))["result"]

    zone = await hostname_zone(client, hostname)
    tunnels = f"accounts/{zone['account']['id']}/cfd_tunnel"
    records = f"zones/{zone['id']}/dns_records"
    matches = await call("GET", tunnels, params={"name": name, "is_deleted": "false"})
    existing = await call("GET", records, params={"name": hostname})
    tunnel = next((item for item in matches if item["name"] == name), None)
    if existing and not (
        tunnel
        and len(existing) == 1
        and existing[0]["type"] == "CNAME"
        and existing[0]["content"].rstrip(".") == f"{tunnel['id']}.cfargotunnel.com"
        and existing[0]["proxied"]
    ):
        raise TunnelError("This hostname already has a DNS record. Choose an unused hostname.")
    if tunnel is None:
        tunnel = await call("POST", tunnels, json={"name": name, "config_src": "cloudflare"})
    tunnel_id = str(UUID(tunnel["id"]))
    path = f"{tunnels}/{tunnel_id}"
    ingress = {"hostname": hostname, "service": origin}
    if origin.startswith("https://"):
        ingress["originRequest"] = {"caPool": "origin.pem"}
    await call("PUT", f"{path}/configurations", json={"config": {"ingress": [ingress, {"service": "http_status:404"}]}})
    if not existing:
        await call(
            "POST",
            records,
            json={"type": "CNAME", "name": hostname, "content": f"{tunnel_id}.cfargotunnel.com", "proxied": True},
        )
    return ProvisionedTunnel(zone["account"]["id"], tunnel_id, await call("GET", f"{path}/token"))
