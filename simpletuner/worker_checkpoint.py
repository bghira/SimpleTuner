"""Checkpoint requests and durable receipts shared by a worker and its trainer."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID


def checkpoint_receipt_path(trigger_path: Path, request_id: str) -> Path:
    return trigger_path.with_name(f"checkpoint-receipt-{UUID(request_id).hex}.json")


def write_checkpoint_receipt(path: Path, receipt: dict) -> None:
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(receipt), encoding="utf-8")
    staged.replace(path)


def complete_durable_checkpoint(
    trainer, checkpoint: str, trigger_path: Path, request_id: str, checkpoint_base_uri: str | None = None
) -> None:
    from simpletuner.helpers.publishing.providers.s3 import S3PublishingProvider

    path = checkpoint_receipt_path(trigger_path, request_id)
    try:
        manager = trainer.publishing_manager
        providers = [
            provider
            for provider in (manager.providers if manager else [])
            if isinstance(provider, S3PublishingProvider)
            and not (provider.endpoint_url or "").rstrip("/").endswith("/api/cloud/storage")
        ]
        if len(providers) != 1:
            raise ValueError("Durable worker checkpoints require exactly one external S3 publishing destination.")
        provider = providers[0]
        if checkpoint_base_uri:
            uri = provider.published_checkpoint_uri(Path(checkpoint), checkpoint_base_uri, trainer.state["global_step"])
        else:
            uri = provider.publish_checkpoint(Path(checkpoint), request_id=request_id)
    except Exception as exc:
        # Keep the trainer running if storage cannot commit the checkpoint.
        write_checkpoint_receipt(path, {"error": type(exc).__name__})
    else:
        write_checkpoint_receipt(path, {"uri": uri, "step": trainer.state["global_step"]})
