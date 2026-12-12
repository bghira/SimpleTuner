from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from simpletuner.helpers.utils.checkpoint_manager import CHECKPOINT_MANIFEST_FILENAME, CheckpointManager

from .base import PublishingProvider, PublishingResult

logger = logging.getLogger(__name__)


class S3PublishingProvider(PublishingProvider):
    """Publish artifacts to any S3-compatible storage backend."""

    def __init__(self, config: dict[str, Any], *, provider_type: str = "s3"):
        super().__init__(provider_type=provider_type, config=config, display_name=config.get("name"))
        try:
            import boto3
        except ImportError as exc:  # pragma: no cover - exercised only when dependency missing
            raise ImportError(
                "boto3 is required for S3 publishing. Install with `pip install boto3` inside your .venv."
            ) from exc

        session_kwargs: dict[str, Any] = {
            "aws_access_key_id": config.get("access_key") or config.get("aws_access_key_id"),
            "aws_secret_access_key": config.get("secret_key") or config.get("aws_secret_access_key"),
            "aws_session_token": config.get("session_token") or config.get("aws_session_token"),
            "region_name": config.get("region") or config.get("region_name"),
        }
        if config.get("managed_credentials"):
            session_kwargs["aws_access_key_id"] = os.environ["SIMPLETUNER_OUTPUT_ACCESS_KEY"]
            session_kwargs["aws_secret_access_key"] = os.environ["SIMPLETUNER_OUTPUT_SECRET_KEY"]
        profile = config.get("profile")
        if profile:
            session_kwargs["profile_name"] = profile

        self.bucket = config.get("bucket")
        if not self.bucket:
            raise ValueError("S3 publishing requires a bucket name in publishing_config.")
        self.endpoint_url = config.get("endpoint_url")
        self.public_base_url = config.get("public_base_url")
        self.use_ssl = bool(config.get("use_ssl", True))
        self._session = boto3.session.Session(**{k: v for k, v in session_kwargs.items() if v is not None})
        self.request_headers = {str(name): str(value) for name, value in (config.get("request_headers") or {}).items()}
        self.force_single_part = bool(config.get("force_single_part", False))
        options = {}
        if self.force_single_part and self.request_headers:
            from botocore.config import Config

            # The orchestrator accepts raw files and cannot decode AWS chunked trailers.
            options["config"] = Config(request_checksum_calculation="when_required")
        self._client = self._session.client("s3", endpoint_url=self.endpoint_url, use_ssl=self.use_ssl, **options)
        if self.request_headers:
            self._client.meta.events.register("before-sign.s3", self._inject_request_headers)

    def _inject_request_headers(self, request: Any, **_: Any) -> None:
        """Attach configured headers before an S3-compatible request is signed.

        Args:
            request: Botocore request being prepared for signing.
            **_: Unused botocore event metadata.
        """
        for name, value in self.request_headers.items():
            request.headers[name] = value

    def _build_uri(self, key_prefix: str) -> str:
        if self.public_base_url:
            return f"{self.public_base_url.rstrip('/')}/{key_prefix.lstrip('/')}"
        if self.endpoint_url:
            return f"{self.endpoint_url.rstrip('/')}/{self.bucket}/{key_prefix.lstrip('/')}"
        return f"s3://{self.bucket}/{key_prefix.lstrip('/')}"

    def resolve_key_prefix(self, remote_path: str) -> str:
        if not remote_path:
            raise ValueError("Resume checkpoint path is required.")
        candidate = remote_path.strip()
        if candidate.startswith(("s3://", "r2://")):
            parsed = urlparse(candidate)
            bucket = parsed.netloc
            if bucket and bucket != self.bucket:
                raise ValueError(f"Resume checkpoint bucket '{bucket}' does not match configured bucket '{self.bucket}'.")
            return parsed.path.lstrip("/").rstrip("/")
        if candidate.startswith(("http://", "https://")):
            if self.public_base_url and candidate.startswith(self.public_base_url.rstrip("/")):
                return candidate[len(self.public_base_url.rstrip("/")) :].lstrip("/").rstrip("/")
            if self.endpoint_url and candidate.startswith(self.endpoint_url.rstrip("/")):
                remainder = candidate[len(self.endpoint_url.rstrip("/")) :].lstrip("/")
                if remainder.startswith(f"{self.bucket}/"):
                    return remainder[len(f"{self.bucket}/") :].rstrip("/")
            raise ValueError("Resume checkpoint URL does not match configured S3 endpoints.")
        if candidate.startswith("/"):
            return candidate.lstrip("/").rstrip("/")
        return candidate.rstrip("/")

    def download_checkpoint(
        self,
        *,
        key_prefix: str,
        local_dir: str | Path,
        manifest_filename: str,
    ) -> dict[str, Any]:
        key_prefix = key_prefix.strip("/").rstrip("/")
        manifest_key = f"{key_prefix}/{manifest_filename}"
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            response = self._client.get_object(Bucket=self.bucket, Key=manifest_key)
        except self._client.exceptions.NoSuchKey as exc:
            raise FileNotFoundError("Remote checkpoint manifest not found.") from exc

        manifest_bytes = response["Body"].read()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        files = self._checkpoint_members(manifest)
        for entry in files:
            remote_key = f"{key_prefix}/{entry}"
            target_path = local_dir / entry
            target_path.parent.mkdir(parents=True, exist_ok=True)
            self._client.download_file(self.bucket, remote_key, str(target_path))
        manifest_path = local_dir / manifest_filename
        manifest_path.write_bytes(manifest_bytes)
        return manifest

    @staticmethod
    def _checkpoint_members(manifest: Any) -> list[str]:
        files = manifest.get("files") if isinstance(manifest, dict) else None
        if not isinstance(files, list) or not files:
            raise ValueError("Remote checkpoint manifest must list its files.")
        for entry in files:
            if (
                not isinstance(entry, str)
                or "\\" in entry
                or any(part in {"", ".", ".."} for part in entry.split("/"))
                or entry == CHECKPOINT_MANIFEST_FILENAME
            ):
                raise ValueError("Remote checkpoint manifest includes an unsafe or reserved path.")
        if len(set(files)) != len(files):
            raise ValueError("Remote checkpoint manifest lists duplicate files.")
        return files

    def _upload_file(self, path: Path, key: str) -> None:
        if self.force_single_part:
            with path.open("rb") as body:
                self._client.put_object(Bucket=self.bucket, Key=key, Body=body)
        else:
            self._client.upload_file(str(path), self.bucket, key)

    def publish_checkpoint(self, checkpoint_path: Path, *, request_id: str) -> str:
        """Publish one finished checkpoint and return its resume URI after committing the manifest."""
        from uuid import UUID

        request_prefix = UUID(request_id).hex
        manager = CheckpointManager(str(checkpoint_path.parent))
        if not manager.has_guard(checkpoint_path.name):
            raise ValueError("Only completed checkpoints can be published for worker recovery.")
        valid, reason = manager.validate_checkpoint(checkpoint_path.name)
        if not valid:
            raise ValueError(reason)
        manifest_path = checkpoint_path / CHECKPOINT_MANIFEST_FILENAME
        manifest = manager.load_manifest(str(checkpoint_path))
        members = self._checkpoint_members(manifest)
        root = checkpoint_path.resolve()
        paths = [root / name for name in members]
        for path in paths:
            if path.resolve() != path or not path.is_file():
                raise ValueError("Checkpoint contains a missing or symlinked manifest member.")
        destination = self._build_destination_root(f"worker-checkpoints/{request_prefix}/{checkpoint_path.name}")
        for path, member in zip(paths, members, strict=True):
            self._upload_file(path, f"{destination}/{member}")
        self._upload_file(manifest_path, f"{destination}/{CHECKPOINT_MANIFEST_FILENAME}")
        return self._build_uri(destination)

    def publish(
        self,
        artifact_path: str | Path,
        *,
        artifact_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PublishingResult:
        path = Path(artifact_path)
        metadata = dict(metadata) if metadata else {}
        files = self._iter_files(path)
        if not files:
            raise ValueError(f"No files found to publish under {path}")

        destination_root = self._build_destination_root(artifact_name or path.name) or path.name

        for file_path in files:
            relative_key = file_path.relative_to(path).as_posix() if path.is_dir() else file_path.name
            self._upload_file(file_path, f"{destination_root}/{relative_key}")

        uri = self._build_uri("/".join(part for part in destination_root.split("/") if part))
        logger.info("Published %s file(s) to %s", len(files), uri)
        return self._record_result(artifact_path=path, uri=uri, metadata=metadata)


class BackblazeB2PublishingProvider(S3PublishingProvider):
    """Backblaze B2 via its S3-compatible API."""

    def __init__(self, config: dict[str, Any]):
        super().__init__(config, provider_type="backblaze_b2")
