"""Payloads and limits shared by workers and the orchestrator."""

import re
from argparse import ArgumentTypeError
from decimal import Decimal
from ipaddress import ip_address

HDIT_GRID_METRIC_SIZES = (2, 4, 8, 16)
HDIT_ENDPOINT_GRID_METRICS = (
    "hdit_endpoint_grid_loss",
    *(f"hdit_endpoint_grid_loss_{size}px" for size in HDIT_GRID_METRIC_SIZES),
)
WORKER_UI_FIELDS = frozenset({"vast_image_tag", "delete_stopped", "worker_removal_text", "worker_removal_acknowledged"})
WORKER_JSON_INPUTS = ("lycoris_config", "user_prompt_library", "deepspeed_config")
WORKER_LOG_TAIL_SIZE = 50_000
WORKER_HEARTBEAT_SECONDS = 30
WORKER_JOB_PROVIDERS = {"worker", "kubeflow"}
WORKER_JOB_ACTIVE_STATUSES = {"starting", "training", "running"}
GPU_CIRCUIT_BREAKER_ENABLED_ENV = "SIMPLETUNER_GPU_CIRCUIT_BREAKER_ENABLED"
GPU_SLOWDOWN_POLLS_ENV = "SIMPLETUNER_GPU_SLOWDOWN_POLLS"


MAX_WORKER_LIFETIME_SECONDS = 366 * 24 * 60 * 60


def parse_worker_lifetime(value: str) -> int:
    """Parse a positive duration in seconds, minutes, hours, or days."""
    match = re.fullmatch(r"([0-9]{1,9}(?:\.[0-9]{1,6})?)([smhd])", value)
    if match:
        amount, unit = match.groups()
        seconds = Decimal(amount) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
        if 1 <= seconds <= MAX_WORKER_LIFETIME_SECONDS and seconds == int(seconds):
            return int(seconds)
    raise ArgumentTypeError("Use a duration in whole seconds from 1s to 366d, such as 30m or 5.9h.")


def bundled_dataloader(metadata: dict) -> list[dict] | None:
    return metadata.get("dataloader", (metadata.get("config") or {}).get("dataloader_config"))


_CREDENTIAL_FIELDS = {
    "access_key",
    "access_key_id",
    "api_key",
    "authorization",
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "cookie",
    "credentials",
    "headers",
    "password",
    "secret",
    "token",
    "secret_key",
    "storage_options",
}
_CREDENTIAL_SUFFIXES = ("_password", "_secret", "_token", "_credential", "_credentials", "_api_key")
_REMOTE_URL = re.compile(r"^([a-z][a-z0-9+.-]*://)([^/?#]*)([^?#]*)", re.IGNORECASE)


def redact_dataset_config(value):
    """Copy authored settings with credentials and URL authentication removed."""
    if isinstance(value, dict):
        return {key: redact_dataset_config(item) for key, item in value.items() if not _is_credential_field(key)}
    if isinstance(value, list):
        return [redact_dataset_config(item) for item in value]
    if isinstance(value, str) and (match := _REMOTE_URL.match(value)):
        scheme, host, path = match.groups()
        return scheme + host.rsplit("@", 1)[-1] + path
    return value


def _is_credential_field(key: str) -> bool:
    key = key.lower().replace("-", "_")
    return key in _CREDENTIAL_FIELDS or key.endswith(_CREDENTIAL_SUFFIXES)


def normalize_worker_address(value: str | None) -> str | None:
    """Return a hostname or literal IP suitable for contacting a registered worker."""
    if not value:
        return None
    if not isinstance(value, str) or len(value) > 253:
        raise ValueError("Invalid worker address.")
    if ":" in value or re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", value):
        if "%" not in value:
            try:
                return str(ip_address(value))
            except ValueError:
                pass
    elif all(
        re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label) for label in value.removesuffix(".").split(".")
    ):
        return value
    raise ValueError("Enter a hostname or IP address without a scheme or port.")
