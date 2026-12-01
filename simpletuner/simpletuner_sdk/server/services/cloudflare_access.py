"""Inspect public Access destinations and the two routes used by SimpleTuner."""

import asyncio
import re
from urllib.parse import urlsplit

import httpx

from .cloudflare_tunnel import CloudflareDenied, TunnelError, api_request


async def matching_applications(client, account, hostname):
    matches = []
    page = 1
    while True:
        data = await api_request(client, "GET", f"accounts/{account}/access/apps", params={"page": page, "per_page": 50})
        for app in data["result"]:
            if "destinations" in app and app["destinations"] is not None:
                uris = [d["uri"] for d in app["destinations"] if d.get("type") == "public" and d.get("uri")]
            elif app.get("type") in {"self_hosted", "ssh", "vnc", "rdp"}:
                uris = app.get("self_hosted_domains") or [app["domain"]]
            else:
                continue
            for uri in uris:
                pattern = urlsplit(uri if "://" in uri else "//" + uri).hostname
                if pattern and re.fullmatch(re.escape(pattern).replace(r"\*", "[^.]*"), hostname, flags=re.I):
                    matches.append({"application": app["name"], "destination": uri})
        info = data["result_info"]
        if page >= info["total_pages"]:
            return matches
        page += 1


async def route_check(client, path, expected_status, marker):
    try:
        async with client.stream("GET", path) as response:
            location = response.headers.get("location", "")
            if response.is_redirect and "/cdn-cgi/access/login/" in location:
                return "Cloudflare Access sign-in required"
            if response.status_code != expected_status:
                return f"Unexpected HTTP {response.status_code}"
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=4096):
                body.extend(chunk)
                if marker in body.lower():
                    return "Reached SimpleTuner"
                if len(body) >= 65536:
                    break
            return "Unexpected response"
    except httpx.RequestError:
        return "Connection failed"


async def check_access(service, token):
    hostname = service.config.get("hostname")
    if not hostname:
        raise TunnelError("Configure a hostname in Remote Access first.")
    async with httpx.AsyncClient(
        base_url=f"https://{hostname}", timeout=5, trust_env=False, follow_redirects=False
    ) as client:
        browser, worker = await asyncio.gather(
            route_check(client, "/web/trainer", 200, b"simpletuner training studio"),
            route_check(client, "/api/workers/stream?worker_id=connectivity-check", 422, b"x-worker-token"),
        )
    apps = []
    try:
        async with service.account_api(token) as (client, account):
            apps = await matching_applications(client, account, hostname)
        coverage = "Matching destinations" if apps else "No matching application"
    except CloudflareDenied:
        coverage = "Permission denied for Access application discovery"
    except TunnelError as error:
        coverage = str(error)
    return {"hostname": hostname, "coverage": coverage, "applications": apps, "browser": browser, "worker": worker}
