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


VALIDATION_LIFECYCLE_RULE_ID = "simpletuner-validation-retention"


async def set_validation_lifecycle_rule(
    client,
    account: str,
    jurisdiction: Jurisdiction,
    bucket: str,
    retention_days: int,
    *,
    prefix: str = "validations/",
) -> dict:
    """Configure or remove the R2 object expiration lifecycle rule for validation media."""
    if not isinstance(retention_days, int) or isinstance(retention_days, bool) or not 0 <= retention_days <= 3650:
        raise ValueError("Validation retention must be between 0 (disabled) and 3650 days.")

    headers = {"cf-r2-jurisdiction": jurisdiction}
    path = f"accounts/{account}/r2/buckets/{bucket}/lifecycle"
    current = await api_request(client, "GET", path, headers=headers)
    result = current.get("result")
    rules = result.get("rules") if isinstance(result, dict) else None
    if not isinstance(rules, list) or not all(isinstance(rule, dict) and isinstance(rule.get("id"), str) for rule in rules):
        raise TunnelError("Could not read the existing R2 lifecycle rules.")
    existing_rules = [rule for rule in rules if rule["id"] != VALIDATION_LIFECYCLE_RULE_ID]

    if retention_days > 0:
        existing_rules.append(
            {
                "id": VALIDATION_LIFECYCLE_RULE_ID,
                "enabled": True,
                "conditions": {"prefix": prefix},
                "deleteObjectsTransition": {
                    "condition": {
                        "type": "Age",
                        "maxAge": retention_days * 86400,
                    }
                },
            }
        )

    await api_request(client, "PUT", path, headers=headers, json={"rules": existing_rules})
    return {
        "bucket": bucket,
        "jurisdiction": jurisdiction,
        "prefix": prefix,
        "retention_days": retention_days,
        "enabled": retention_days > 0,
    }
