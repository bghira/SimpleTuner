"""Publish training files to the orchestrator's single-object upload API."""

from urllib.parse import urlsplit

from ..kubeflow import LOCAL_UPLOAD_BUCKET


def orchestrator_destination(url: str, prefix: str, token: str) -> dict:
    parsed = urlsplit(url)
    return {
        "provider": "s3",
        "bucket": LOCAL_UPLOAD_BUCKET,
        "endpoint_url": f"{parsed.scheme}://{parsed.netloc}/api/cloud/storage",
        "access_key": "local",
        "secret_key": token,
        "base_path": prefix,
        "use_ssl": parsed.scheme == "https",
        "request_headers": {"X-SimpleTuner-Secret": token},
        "force_single_part": True,
        "required": True,
    }
