"""Read bucket metadata for the dataset editor."""

from .cloudflare_tunnel import api_request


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
    prefix = "" if jurisdiction == "default" else jurisdiction + "."
    return {"buckets": buckets, "endpoint": f"https://{account}.{prefix}r2.cloudflarestorage.com"}
