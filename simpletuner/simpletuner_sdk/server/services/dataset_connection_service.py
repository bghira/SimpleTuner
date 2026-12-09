"""Connection testing helpers for dataset backends."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import status

from simpletuner.helpers.data_backend.aws import test_s3_connection
from simpletuner.helpers.data_backend.config.image import ImageBackendConfig
from simpletuner.helpers.data_backend.csv_url_list import test_csv_manifest
from simpletuner.helpers.data_backend.hub_credentials import sdk_token
from simpletuner.helpers.data_backend.huggingface import test_huggingface_dataset
from simpletuner.helpers.data_backend.webshart import test_webshart_connection
from simpletuner.simpletuner_sdk.server.services.webui_state import WebUIStateStore
from simpletuner.simpletuner_sdk.server.utils.paths import resolve_config_path


def resolve_worker_dataset_snapshot(config: dict, config_dir: Path) -> tuple[dict, list[dict] | None]:
    """Bundle a managed dataloader exactly as for worker launch."""
    if not isinstance(config, dict):
        raise ValueError("The selected environment must contain a model configuration object.")
    config = {key.removeprefix("--"): value for key, value in config.items()}
    if path := config.get("data_backend_config"):
        resolved = resolve_config_path(path, config_dir=config_dir, check_cwd_first=False)
        if resolved and resolved.resolve().is_relative_to(config_dir.resolve()) and resolved.suffix == ".json":
            dataloader = json.loads(resolved.read_text(encoding="utf-8"))
            if not isinstance(dataloader, list):
                raise ValueError("The selected dataset configuration must contain a list of datasets.")
            return config, dataloader
    return config, None


class DatasetConnectionError(Exception):
    """Raised when a dataset connection test fails."""

    def __init__(self, message: str, *, status_code: int = status.HTTP_400_BAD_REQUEST, backend: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.backend = backend


class DatasetConnectionService:
    """Service for validating dataset connectivity before saving configurations."""

    def __init__(self, configs_dir: Optional[str | Path] = None) -> None:
        self._explicit_configs_dir = Path(configs_dir).expanduser() if configs_dir else None

    def _default_configs_dir(self) -> Optional[Path]:
        if self._explicit_configs_dir is not None:
            return self._explicit_configs_dir
        try:
            defaults = WebUIStateStore().load_defaults()
            if defaults.configs_dir:
                return Path(defaults.configs_dir).expanduser()
        except Exception:
            return None
        return None

    def _resolve_path(self, value: Optional[str], configs_dir: Optional[str | Path]) -> Optional[Path]:
        if not value:
            return None
        config_root = Path(configs_dir).expanduser() if configs_dir else self._default_configs_dir()
        resolved: Optional[Path] = None
        try:
            resolved = resolve_config_path(value, config_dir=config_root, check_cwd_first=True)
        except Exception:
            resolved = None
        if resolved:
            return resolved
        candidate = Path(os.path.expanduser(value))
        if candidate.exists():
            return candidate
        return None

    def test_connection(
        self,
        dataset: Dict[str, Any],
        configs_dir: Optional[str | Path] = None,
        *,
        metadata_only: bool = False,
        token_names: tuple[str, ...] = (),
    ) -> Dict[str, Any]:
        dataset_type = (dataset or {}).get("type") or "local"
        dataset_type = str(dataset_type).lower()

        if dataset_type == "csv":
            return self._test_csv(dataset, configs_dir, metadata_only=metadata_only)
        if dataset_type == "huggingface":
            return self._test_huggingface(dataset, metadata_only=metadata_only, token_names=token_names)
        if dataset_type == "aws":
            return self._test_aws(dataset)
        if dataset_type == "webshart":
            return self._test_webshart(dataset, token_names=token_names)

        raise DatasetConnectionError(
            f"Connection tests are not supported for dataset type '{dataset_type}'.", backend=dataset_type
        )

    def _test_csv(
        self, dataset: Dict[str, Any], configs_dir: Optional[str | Path], *, metadata_only: bool
    ) -> Dict[str, Any]:
        csv_file = dataset.get("csv_file")
        caption_column = dataset.get("csv_caption_column") or dataset.get("caption_column")
        url_column = dataset.get("csv_url_column") or dataset.get("url_column") or dataset.get("url")

        resolved = self._resolve_path(csv_file, configs_dir)
        target = str(resolved) if resolved else csv_file
        if not target:
            raise DatasetConnectionError("CSV file path is required", backend="csv")

        try:
            limits = {"max_bytes": 65536} if metadata_only else {}
            details = test_csv_manifest(target, caption_column=caption_column, url_column=url_column, **limits)
        except ValueError as exc:
            raise DatasetConnectionError(str(exc), backend="csv") from exc

        message = "CSV manifest looks good"
        if details.get("warnings"):
            message = "CSV manifest accessible with warnings"

        details.update(
            {
                "resolved_path": str(resolved) if resolved else None,
            }
        )

        return {
            "status": "ok",
            "backend": "csv",
            "message": message,
            "details": details,
        }

    def _test_huggingface(
        self, dataset: Dict[str, Any], *, metadata_only: bool, token_names: tuple[str, ...]
    ) -> Dict[str, Any]:
        dataset_name = dataset.get("dataset_name")
        dataset_config = dataset.get("dataset_config") or dataset.get("config")
        split = dataset.get("split")
        revision = dataset.get("revision")
        streaming = bool(dataset.get("streaming"))
        auth_token = dataset.get("auth_token") or dataset.get("token")

        token = sdk_token(token_names, auth_token)
        if metadata_only:
            details = self._huggingface_metadata(dataset_name, dataset_config, revision, token)
            return {
                "status": "ok",
                "backend": "huggingface",
                "message": "Hugging Face metadata is reachable",
                "details": details,
            }

        try:
            details = test_huggingface_dataset(
                dataset_name=dataset_name,
                dataset_config=dataset_config,
                split=split,
                revision=revision,
                streaming=streaming,
                token=token,
                sample_count=1,
            )
        except ImportError as exc:
            raise DatasetConnectionError(
                str(exc), status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, backend="huggingface"
            ) from exc
        except ValueError as exc:
            raise DatasetConnectionError(str(exc), backend="huggingface") from exc

        message = f"Hugging Face dataset '{dataset_name}' is reachable"
        if details.get("available_splits") and split and split not in details["available_splits"]:
            message = f"Dataset reachable, but split '{split}' not found"

        return {
            "status": "ok",
            "backend": "huggingface",
            "message": message,
            "details": details,
        }

    @staticmethod
    def _huggingface_metadata(dataset_name, dataset_config, revision, token) -> dict:
        """Read declared split metadata without resolving or downloading samples."""
        from httpx import RequestError
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError, HFValidationError

        try:
            hub = HfApi(token=token)
            info = hub.dataset_info(dataset_name, revision=revision, expand=["cardData", "gated"], timeout=10)
            if info.gated:
                hub.auth_check(dataset_name, repo_type="dataset")
        except (HfHubHTTPError, HFValidationError, RequestError, ValueError) as exc:
            raise DatasetConnectionError("Could not read Hugging Face dataset metadata.", backend="huggingface") from exc

        entries = info.card_data.get("dataset_info") if info.card_data else None
        if isinstance(entries, dict):
            entries = [entries]
        entries = [entry for entry in (entries or []) if isinstance(entry, dict)]
        selected = next(
            (entry for entry in entries if entry.get("config_name") == (dataset_config or "default")),
            None,
        )
        if selected is None and len(entries) == 1 and not entries[0].get("config_name"):
            selected = entries[0]
        if selected is None and len(entries) == 1 and dataset_config is None:
            selected = entries[0]
        splits = (selected or {}).get("splits")
        if isinstance(splits, dict):
            return {"available_splits": list(splits)}
        if isinstance(splits, list):
            return {"available_splits": [item["name"] for item in splits if isinstance(item, dict) and item.get("name")]}
        return {"available_splits": []}

    def _test_aws(self, dataset: Dict[str, Any]) -> Dict[str, Any]:
        bucket = dataset.get("aws_bucket_name")
        prefix = dataset.get("aws_data_prefix")
        region = dataset.get("aws_region_name")
        endpoint = dataset.get("aws_endpoint_url")
        access_key = dataset.get("aws_access_key_id")
        secret_key = dataset.get("aws_secret_access_key")

        try:
            details = test_s3_connection(
                bucket_name=bucket,
                prefix=prefix,
                region_name=region,
                endpoint_url=endpoint,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                aws_session_token=dataset.get("aws_session_token"),
            )
        except ValueError as exc:
            raise DatasetConnectionError(str(exc), backend="aws") from exc

        message = f"S3 bucket '{bucket}' reachable"
        if not details.get("sample_keys"):
            message = f"S3 bucket '{bucket}' reachable but no objects found for prefix"

        return {
            "status": "ok",
            "backend": "aws",
            "message": message,
            "details": details,
        }

    def _test_webshart(self, dataset: Dict[str, Any], *, token_names: tuple[str, ...]) -> Dict[str, Any]:
        try:
            config = ImageBackendConfig.from_dict({"id": "connection-test", **dataset, "type": "webshart"}, {})
            details = test_webshart_connection(config, token_names=token_names)
        except ImportError as exc:
            raise DatasetConnectionError(
                "Install WebShart and its storage dependencies to test this connection.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                backend="webshart",
            ) from exc
        except (TypeError, ValueError) as exc:
            raise DatasetConnectionError(str(exc), backend="webshart") from exc

        if details["manifest_checked"]:
            message = "WebShart capture manifest is reachable"
        elif details.get("has_objects") is False:
            message = "WebShart S3 prefix is reachable but contains no objects"
        else:
            message = "WebShart dataset source is reachable"
        return {"status": "ok", "backend": "webshart", "message": message, "details": details}
