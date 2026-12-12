"""Manage Cloudflare R2 buckets and bucket-scoped publishing credentials."""

import hashlib
from typing import Literal

from .cloudflare_tunnel import TunnelError, api_request

Jurisdiction = Literal["default", "eu", "us", "fedramp"]


async def list_buckets(client, account, jurisdiction):
    params = {"per_page": 1000, "order": "name"}
    buckets = []
    while True:
        page = await api_request(
            client, "GET", f"accounts/{account}/r2/buckets", params=params, headers={"cf-r2-jurisdiction": jurisdiction}
        )
        buckets.extend(bucket["name"] for bucket in page["result"]["buckets"])
        cursor = page["result_info"].get("cursor")
        if not cursor:
            break
        params["cursor"] = cursor
    return {"buckets": buckets, "endpoint": bucket_endpoint(account, jurisdiction)}


def bucket_endpoint(account, jurisdiction):
    prefix = "" if jurisdiction == "default" else jurisdiction + "."
    return f"https://{account}.{prefix}r2.cloudflarestorage.com"


async def provision_bucket_key(client, account, jurisdiction, bucket, name):
    """Create an account-owned S3 credential scoped to objects in one bucket."""
    await api_request(client, "GET", f"accounts/{account}/r2/buckets/{bucket}", headers={"cf-r2-jurisdiction": jurisdiction})
    path = f"accounts/{account}/tokens"
    group = "Workers R2 Storage Bucket Item Write"
    groups = await api_request(client, "GET", path + "/permission_groups", params={"name": group})
    permission = next((g["id"] for g in groups["result"] if g["name"] == group), None)
    if not permission:
        raise TunnelError("The account token cannot issue R2 bucket object credentials.")
    token = (
        await api_request(
            client,
            "POST",
            path,
            json={
                "name": name,
                "policies": [
                    {
                        "effect": "allow",
                        "resources": {f"com.cloudflare.edge.r2.bucket.{account}_{jurisdiction}_{bucket}": "*"},
                        "permission_groups": [{"id": permission}],
                    }
                ],
            },
        )
    )["result"]
    return token["id"], hashlib.sha256(token["value"].encode()).hexdigest()
