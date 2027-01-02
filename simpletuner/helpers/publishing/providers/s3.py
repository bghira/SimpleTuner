from __future__ import annotations

import contextlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from simpletuner.checkpoint_storage import S3CheckpointStore, checkpoint_members, verified_members
from simpletuner.helpers.utils.checkpoint_manager import CHECKPOINT_MANIFEST_FILENAME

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

    def checkpoint_manifest(self, key_prefix, manifest_filename):
        response = self._client.get_object(Bucket=self.bucket, Key=f"{key_prefix}/{manifest_filename}")
        with contextlib.closing(response["Body"]) as body:
            return body.read()

    def verify_checkpoint_prefix(self, prefix):
        manifest = json.loads(self.checkpoint_manifest(prefix, CHECKPOINT_MANIFEST_FILENAME))
        for member in checkpoint_members(manifest):
            self._client.head_object(Bucket=self.bucket, Key=f"{prefix}/{member}")

    def download_checkpoint(
        self,
        *,
        key_prefix: str,
        local_dir: str | Path,
        manifest_filename: str,
    ) -> dict[str, Any]:
        key_prefix = key_prefix.strip("/").rstrip("/")
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            manifest_bytes = self.checkpoint_manifest(key_prefix, manifest_filename)
        except self._client.exceptions.NoSuchKey as exc:
            raise FileNotFoundError("Remote checkpoint manifest not found.") from exc

        manifest = json.loads(manifest_bytes.decode("utf-8"))
        files = checkpoint_members(manifest)
        for entry in files:
            remote_key = f"{key_prefix}/{entry}"
            target_path = local_dir / entry
            target_path.parent.mkdir(parents=True, exist_ok=True)
            self._client.download_file(self.bucket, remote_key, str(target_path))
        manifest_path = local_dir / manifest_filename
        manifest_path.write_bytes(manifest_bytes)
        return manifest

    def checkpoint_key(self, name: str) -> str:
        return self._build_destination_root(name)

    def checkpoint_names(self):
        prefix = self.checkpoint_key("")
        prefix = prefix + "/" if prefix else ""
        pages = self._client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix + "checkpoint-")
        for page in pages:
            for item in page.get("Contents", []):
                parts = item["Key"].removeprefix(prefix).split("/")
                if len(parts) == 2 and parts[1] == CHECKPOINT_MANIFEST_FILENAME:
                    yield parts[0]

    def _prune_managed_checkpoints(self, current: str, metadata: dict) -> None:
        from simpletuner.worker_checkpoint import protected_worker_checkpoints

        limit = metadata.get("checkpoint_limit")
        job_id = metadata.get("job_id")
        root = self.checkpoint_key("")
        match = re.fullmatch(r"checkpoint-([0-9]+)(-rolling)?", current)
        if not limit or limit < 1 or not match or not job_id or root.split("/")[-1] != job_id:
            return

        protected = protected_worker_checkpoints(f"s3://{self.bucket}/{root}")
        if resume := metadata.get("resume_checkpoint"):
            protected.add(resume)
        suffix = match[2] or ""
        step = int(match[1])
        candidates = []
        for name in self.checkpoint_names():
            older = re.fullmatch(r"checkpoint-([0-9]+)" + suffix, name)
            if older and int(older[1]) < step:
                candidates.append((int(older[1]), name))

        for _, name in sorted(candidates, reverse=True)[limit - 1 :]:
            if name in protected:
                continue
            prefix = self.checkpoint_key(name)
            try:
                manifest = json.loads(self.checkpoint_manifest(prefix, CHECKPOINT_MANIFEST_FILENAME))
                members = checkpoint_members(manifest)
                # The trainer can write the manifest before renaming its temporary directory.
                if manifest.get("checkpoint") not in (name, f"{name}-tmp"):
                    raise ValueError("Checkpoint manifest does not match its directory.")
            except ValueError as exc:
                logger.warning("Skipping invalid checkpoint %s during retention: %s", name, exc)
                continue
            # Withdraw the commit before deleting any member so resume cannot select a partial save.
            self._client.delete_object(Bucket=self.bucket, Key=f"{prefix}/{CHECKPOINT_MANIFEST_FILENAME}")
            for start in range(0, len(members), 1000):
                objects = [{"Key": f"{prefix}/{member}"} for member in members[start : start + 1000]]
                result = self._client.delete_objects(Bucket=self.bucket, Delete={"Objects": objects, "Quiet": True})
                if result.get("Errors"):
                    raise OSError(f"Failed to remove {len(result['Errors'])} files from {name}.")

    def _upload_file(self, path: Path, key: str) -> None:
        if self.force_single_part:
            with path.open("rb") as body:
                self._client.put_object(Bucket=self.bucket, Key=key, Body=body)
        else:
            self._client.upload_file(str(path), self.bucket, key)

    def published_checkpoint_uri(self, path: Path, base_uri: str, step: int) -> str:
        """Confirm the managed upload from this save before reporting it to the orchestrator."""
        prefix = self.checkpoint_key(path.name)
        uri = f"{base_uri}/checkpoint-{step}"
        result = self._last_result
        if (
            not self.config.get("managed_credentials")
            or not self.config.get("checkpoints")
            or result is None
            or result.metadata.get("artifact_stage") != "checkpoint"
            or result.artifact_path != path
            or result.uri != self._build_uri(prefix)
            or uri != f"s3://{self.bucket}/{prefix}"
        ):
            raise ValueError("The requested managed checkpoint was not published by this save.")

        manifest = self.checkpoint_manifest(prefix, CHECKPOINT_MANIFEST_FILENAME)
        if manifest != (path / CHECKPOINT_MANIFEST_FILENAME).read_bytes():
            raise ValueError("Published checkpoint manifest differs from the local save.")
        sizes = {
            item["Key"]: item["Size"]
            for page in self._client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix + "/")
            for item in page.get("Contents", [])
        }
        for member in checkpoint_members(json.loads(manifest)):
            if sizes.get(f"{prefix}/{member}") != (path / member).stat().st_size:
                raise ValueError("Published checkpoint has a missing or incomplete member.")
        return uri

    def publish_checkpoint(self, checkpoint_path: Path, *, request_id: str | None = None) -> str:
        """Commit the manifest last so interrupted uploads are never selected."""
        from uuid import UUID

        name = checkpoint_path.name
        if request_id is not None:
            name = f"worker-checkpoints/{UUID(request_id).hex}/{name}"
        destination = self.checkpoint_key(name)
        for member in verified_members(checkpoint_path):
            self._upload_file(checkpoint_path / member, f"{destination}/{member}")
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
        if metadata.get("artifact_stage") == "checkpoint" and self.config.get("managed_credentials"):
            from botocore.exceptions import BotoCoreError, ClientError

            uri = S3CheckpointStore(self).write(path)
            try:
                self._prune_managed_checkpoints(path.name, metadata)
            except (BotoCoreError, ClientError, OSError, ValueError) as exc:
                logger.warning("Published %s but could not prune managed checkpoints: %s", path.name, exc)
            return self._record_result(artifact_path=path, uri=uri, metadata=metadata)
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
