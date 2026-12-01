"""Read connector diagnostics without returning Cloudflare resource identifiers."""

import asyncio
import os
import re
import ssl

import httpx

from .cloudflare_tunnel import CloudflareDenied, TunnelError, api_request, hostname_zone
from .remote_access import connector_readiness, instance_probe


async def _origin_probe(service):
    origin = service.config["origin"]
    try:
        verify = (
            ssl.create_default_context(cafile=os.environ.get("SIMPLETUNER_SSL_CERTFILE"))
            if origin.startswith("https://")
            else True
        )
        async with httpx.AsyncClient(timeout=4, trust_env=False, verify=verify) as client:
            return await instance_probe(client, origin, service.nonce)
    except OSError:
        return "Cannot verify origin certificate"


async def connections(client, account, tunnel):
    payload = await api_request(client, "GET", f"accounts/{account}/cfd_tunnel/{tunnel}/connections")
    edges = set()
    versions = set()
    count = 0
    for connector in payload["result"]:
        for conn in connector.get("conns") or []:
            count += 1
            version = conn.get("client_version") or connector.get("version") or ""
            if re.fullmatch(r"\d{4}\.\d{1,2}\.\d{1,3}", version):
                versions.add(version)
            colo = (conn.get("colo_name") or "").upper()
            if re.fullmatch(r"[A-Z0-9]{3,7}", colo):
                edges.add(colo)
    if not count:
        return "Disconnected"
    parts = [f"{count} edge connection(s)"]
    if versions:
        parts.append("cloudflared " + ", ".join(sorted(versions)))
    if edges:
        parts.append(", ".join(sorted(edges)))
    return " · ".join(parts)


async def dns_route(client, hostname, tunnel):
    zone = await hostname_zone(client, hostname)
    records = (await api_request(client, "GET", f"zones/{zone['id']}/dns_records", params={"name": hostname}))["result"]
    if not records:
        return "DNS record missing"
    for record in records:
        if record["type"] == "CNAME" and record["content"].rstrip(".").lower() == f"{tunnel}.cfargotunnel.com":
            return "Proxied to this tunnel" if record["proxied"] else "Record is not proxied"
    return "DNS record points elsewhere"


async def logpush_jobs(client, account):
    jobs = (await api_request(client, "GET", f"accounts/{account}/logpush/jobs"))["result"]
    access_jobs = [j for j in jobs if j.get("dataset") == "access_requests"]
    return f"{sum(bool(j.get('enabled')) for j in access_jobs)} enabled Access request job(s)"


async def _read(check):
    try:
        return await check
    except CloudflareDenied:
        return "Permission denied"
    except TunnelError:
        return "Cloudflare API unavailable"


async def diagnose(service, token):
    config = service.config.copy()
    hostname = config.get("hostname")
    if not hostname:
        raise TunnelError("Configure a hostname in Remote Access first.")
    async with httpx.AsyncClient(timeout=4, trust_env=False) as client:
        ready, origin, public = await asyncio.gather(
            connector_readiness(client, service.metrics_address),
            _origin_probe(service),
            instance_probe(client, "https://" + hostname, service.nonce),
        )
    report = {"Local connector": ready, "Local origin": origin, "Public origin": public}
    try:
        async with service.account_api(token) as (client, account):
            tunnel = config.get("tunnel_id")
            discovery = "Tunnel missing"
            if not tunnel:
                try:
                    result = await api_request(
                        client,
                        "GET",
                        f"accounts/{account}/cfd_tunnel",
                        params={"name": config["name"], "is_deleted": "false"},
                    )
                    tunnel = next((t["id"] for t in result["result"] if t["name"] == config["name"]), None)
                except CloudflareDenied:
                    discovery = "Permission denied"
                except TunnelError:
                    discovery = "Cloudflare API unavailable"
            if tunnel:
                edge, dns, logs = await asyncio.gather(
                    _read(connections(client, account, tunnel)),
                    _read(dns_route(client, hostname, tunnel)),
                    _read(logpush_jobs(client, account)),
                )
            else:
                edge, dns = discovery, "Tunnel identity unavailable"
                logs = await _read(logpush_jobs(client, account))
            report.update({"Cloudflare connections": edge, "DNS route": dns, "Logpush": logs})
    except CloudflareDenied:
        report["Cloudflare account"] = "Permission denied"
    except TunnelError as error:
        report["Cloudflare account"] = str(error)
    return report
