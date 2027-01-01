from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

from fastapi import status

from simpletuner.helpers.training.local_metrics import (
    MANIFEST_FILENAME,
    MEDIA_FILENAME,
    METRICS_FILENAME,
    REPORT_FILENAME,
    TIMESTEP_DISTRIBUTION_FILENAME,
    downsample_records,
    read_manifest,
    read_media_records,
    read_metric_records,
    read_timestep_distribution_records,
)
from simpletuner.simpletuner_sdk.server.services.config_store import ConfigStore
from simpletuner.simpletuner_sdk.server.services.webui_state import WebUIStateStore
from simpletuner.worker_protocol import WORKER_JOB_ACTIVE_STATUSES

from .cloud.auth.models import User
from .cloud.base import UnifiedJob
from .cloud.storage.job_repository import get_job_repository
from .worker_run_metrics import WORKER_RUN_METRICS

SUPPORTED_MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".jxl", ".gif", ".mp4", ".webm", ".mov", ".wav"}


class TrainingMetricsServiceError(Exception):
    def __init__(self, message: str, status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _select_records(records: list[dict], start_step, end_step, max_points, metric_names) -> list[dict]:
    requested_metrics = set(metric_names or [])
    selected = []
    for record in records:
        step = int(record.get("step", 0))
        if (start_step is not None and step < start_step) or (end_step is not None and step > end_step):
            continue
        if requested_metrics:
            record = {
                **record,
                "metrics": {name: value for name, value in record.get("metrics", {}).items() if name in requested_metrics},
            }
        selected.append(record)
    return downsample_records(selected, max_points=max_points) if selected else []


def _append_worker_samples(records: list[dict], samples: list[dict], resume_step: int | None) -> None:
    if records:
        first = samples[0]
        # Older managed "latest" launches only supply the starting step in the progress stream.
        boundary = resume_step if resume_step is not None else first["step"]
        while records and records[-1]["step"] > boundary:
            records.pop()
        # Initialization reports the loaded step with a reset loss, before any optimizer update.
        if first["step"] == boundary:
            if records and records[-1]["step"] == boundary:
                samples = samples[1:]
            elif first["metrics"].get("loss") == 0:
                samples[0] = {**first, "metrics": {k: v for k, v in first["metrics"].items() if k != "loss"}}
    records.extend(samples)


class TrainingMetricsService:
    def _get_config_store(self) -> ConfigStore:
        defaults = WebUIStateStore().load_defaults()
        if defaults.configs_dir:
            return ConfigStore(config_dir=Path(defaults.configs_dir).expanduser(), config_type="model")
        return ConfigStore(config_type="model")

    def _environment(self, environment: str) -> tuple[dict[str, Any], Path]:
        store = self._get_config_store()
        try:
            config, _metadata = store.load_config(environment)
        except FileNotFoundError as exc:
            raise TrainingMetricsServiceError(f"Environment '{environment}' not found.", status.HTTP_404_NOT_FOUND) from exc
        except ValueError as exc:
            raise TrainingMetricsServiceError(f"Environment '{environment}' contains invalid configuration.", 422) from exc
        if not isinstance(config, dict):
            raise TrainingMetricsServiceError(f"Environment '{environment}' must contain a model configuration object.", 422)
        output_dir = config.get("--output_dir") or config.get("output_dir")
        if not output_dir:
            raise TrainingMetricsServiceError(
                f"Environment '{environment}' does not have an output_dir configured.",
                status.HTTP_400_BAD_REQUEST,
            )
        return config, Path(os.path.expanduser(str(output_dir))).resolve()

    def list_runs(self) -> dict[str, Any]:
        store = self._get_config_store()
        runs = []
        for metadata in store.list_configs():
            environment = metadata.get("name")
            if not environment:
                continue
            try:
                config, output_dir = self._environment(environment)
                manifest = read_manifest(output_dir)
            except TrainingMetricsServiceError:
                continue
            if not manifest:
                continue
            runs.append(
                {
                    "environment": environment,
                    "run_name": manifest.get("run_name") or environment,
                    "project_name": manifest.get("project_name"),
                    "status": manifest.get("status", "unknown"),
                    "model_family": config.get("--model_family") or config.get("model_family"),
                    "last_step": manifest.get("last_step"),
                    "record_count": int(manifest.get("record_count", 0) or 0),
                    "metric_count": len(manifest.get("metric_names", [])),
                    "updated_at": manifest.get("updated_at"),
                    "has_report": (output_dir / REPORT_FILENAME).is_file(),
                }
            )
        runs.sort(key=lambda run: run.get("updated_at") or "", reverse=True)
        return {"runs": runs, "count": len(runs)}

    def get_run(
        self,
        environment: str,
        *,
        start_step: Optional[int] = None,
        end_step: Optional[int] = None,
        max_points: int = 2000,
        metric_names: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        config, output_dir = self._environment(environment)
        manifest = read_manifest(output_dir)
        if not manifest:
            raise TrainingMetricsServiceError(
                f"Environment '{environment}' has no SimpleTuner training metrics.",
                status.HTTP_404_NOT_FOUND,
            )

        records = _select_records(read_metric_records(output_dir), start_step, end_step, max_points, metric_names)

        media = []
        for record in read_media_records(output_dir):
            relative_path = record.get("path")
            if not isinstance(relative_path, str):
                continue
            path = (output_dir / relative_path).resolve()
            validation_root = (output_dir / "validation_images").resolve()
            if not path.is_file() or not path.is_relative_to(validation_root):
                continue
            enriched = dict(record)
            enriched["url"] = (
                f"/api/metrics/training/runs/{quote(environment, safe='')}/media/{quote(relative_path, safe='/')}"
            )
            media.append(enriched)

        return {
            "run": {
                **manifest,
                "environment": environment,
                "model_family": config.get("--model_family") or config.get("model_family"),
                "has_report": (output_dir / REPORT_FILENAME).is_file(),
            },
            "records": records,
            "media": media,
            "timesteps": read_timestep_distribution_records(output_dir),
            "available_metrics": sorted(manifest.get("metric_names", [])),
            "raw_files": {
                "metrics": METRICS_FILENAME,
                "manifest": MANIFEST_FILENAME,
                "media": MEDIA_FILENAME,
                "timesteps": TIMESTEP_DISTRIBUTION_FILENAME,
                "report": REPORT_FILENAME,
            },
        }

    @staticmethod
    async def _visible_worker_jobs(user: User) -> list[UnifiedJob]:
        user_id = None if user.has_permission("job.view.all") else user.id
        return await get_job_repository().list(job_ids=WORKER_RUN_METRICS.job_ids(), user_id=user_id)

    async def list_worker_runs(self, user: User) -> list[dict]:
        jobs = get_job_repository()
        user_id = None if user.has_permission("job.view.all") else user.id
        return [self._worker_run(chain)[0] for chain in await jobs.worker_metric_histories(user_id)]

    async def latest_worker_samples(self, user: User) -> list[dict]:
        samples = []
        for job in await self._visible_worker_jobs(user):
            if job.status in WORKER_JOB_ACTIVE_STATUSES and (snapshot := WORKER_RUN_METRICS.snapshot(job)):
                _, records = snapshot
                samples.append({"job_id": job.job_id, "worker_id": job.metadata["worker_id"], **records[-1]})
        return samples

    @staticmethod
    def _worker_run(chain: list[tuple[UnifiedJob, dict, int | None]]) -> tuple[dict, list[dict], list[str]]:
        records = []
        for job, saved, resume_step in chain:
            snapshot = WORKER_RUN_METRICS.snapshot(job, include_stale=True)
            if snapshot:
                worker_name, samples = snapshot
            else:
                worker_name = saved["worker_name"]
                samples = saved["older"] + saved["recent"]
            updated_at = samples[-1]["timestamp"]
            _append_worker_samples(records, samples, resume_step)
        config = (job.metadata or {}).get("config") or {}
        if not isinstance(config, dict):
            config = {}
        metric_names = sorted({name for record in records for name in record["metrics"]})
        environment = saved.get("environment", job.config_name)
        lead = job.metadata["worker_id"]
        worker_ids = job.metadata.get("worker_ids") or [lead]
        names_by_id = dict(zip(worker_ids, job.metadata.get("worker_names") or []))
        names_by_id.setdefault(lead, worker_name)
        run = {
            "job_id": job.job_id,
            "job_ids": [part.job_id for part, _, _ in chain],
            "environment": environment,
            "worker": worker_name,
            "workers": [{"id": worker_id, "name": names_by_id.get(worker_id, worker_id)} for worker_id in worker_ids],
            "run_name": config.get("--tracker_run_name") or config.get("tracker_run_name") or environment or job.job_id,
            "model_family": config.get("--model_family") or config.get("model_family"),
            "status": job.status,
            "last_step": records[-1]["step"],
            "record_count": len(records),
            "metric_count": len(metric_names),
            "updated_at": updated_at,
            "has_report": False,
        }
        return run, records, metric_names

    async def get_worker_run(
        self,
        job_id: str,
        user: User,
        *,
        start_step: Optional[int] = None,
        end_step: Optional[int] = None,
        max_points: int = 2000,
        metric_names: Optional[list[str]] = None,
    ) -> dict:
        jobs = get_job_repository()
        user_id = None if user.has_permission("job.view.all") else user.id
        histories = await jobs.worker_metric_histories(user_id, job_id=job_id)
        if not histories:
            raise TrainingMetricsServiceError("Worker training run not found.", status.HTTP_404_NOT_FOUND)
        (chain,) = histories
        job, saved, _ = chain[-1]
        run, records, available_metrics = self._worker_run(chain)
        return {
            "run": run,
            "records": _select_records(records, start_step, end_step, max_points, metric_names),
            "available_metrics": available_metrics,
            "dataset_runtime": WORKER_RUN_METRICS.dataset_runtime(job) or saved.get("dataset_runtime") or [],
            "media": [],
            "timesteps": [],
        }

    def media_path(self, environment: str, relative_path: str) -> Path:
        _config, output_dir = self._environment(environment)
        path = (output_dir / relative_path).resolve()
        validation_root = (output_dir / "validation_images").resolve()
        if not path.is_file() or not path.is_relative_to(validation_root):
            raise TrainingMetricsServiceError("Validation media not found.", status.HTTP_404_NOT_FOUND)
        if path.suffix.lower() not in SUPPORTED_MEDIA_SUFFIXES:
            raise TrainingMetricsServiceError("Unsupported validation media type.", status.HTTP_400_BAD_REQUEST)
        indexed_paths = {record.get("path") for record in read_media_records(output_dir)}
        if path.relative_to(output_dir).as_posix() not in indexed_paths:
            raise TrainingMetricsServiceError("Validation media is not indexed for this run.", status.HTTP_404_NOT_FOUND)
        return path

    def report_path(self, environment: str) -> Path:
        _config, output_dir = self._environment(environment)
        path = output_dir / REPORT_FILENAME
        if not path.is_file():
            raise TrainingMetricsServiceError("Training report not found.", status.HTTP_404_NOT_FOUND)
        return path


TRAINING_METRICS_SERVICE = TrainingMetricsService()
