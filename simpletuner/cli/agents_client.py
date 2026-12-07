"""Transport for Agents CLI commands using the configured SimpleTuner server."""

import json
from urllib.parse import quote, urlencode

from .cloud.api import CloudAPIError, cloud_api_request


def segment(identifier: str) -> str:
    if not identifier or identifier in {".", ".."} or "/" in identifier:
        raise ValueError("Expected a single resource ID")
    return quote(identifier, safe="")


def request(method, path, data=None, *, timeout=30):
    return cloud_api_request(method, "/api/agents" + path, data, timeout=timeout, raise_errors=True)


def list_environments():
    return cloud_api_request("GET", "/api/configs/", raise_errors=True)


def search_parameters(query):
    return cloud_api_request("GET", "/api/fields/search?" + urlencode({"query": query}), raise_errors=True)


def stream_turn(payload, on_progress=None):
    def read(response):
        if response.headers.get_content_type() != "application/x-ndjson":
            return json.load(response)
        for line in response:
            record = json.loads(line)
            if record["type"] == "progress":
                if on_progress:
                    on_progress(record["status"])
            elif record["type"] == "result":
                return record["result"]
            elif record["type"] == "error":
                raise CloudAPIError(record["detail"], record.get("status"))
        raise CloudAPIError("The chat stream closed before the agent returned a reply")

    return cloud_api_request(
        "POST",
        "/api/agents/interact",
        payload,
        timeout=150,
        raise_errors=True,
        accept="application/x-ndjson, application/json",
        read_response=read,
    )
