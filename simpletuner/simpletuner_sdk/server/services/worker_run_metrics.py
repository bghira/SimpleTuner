"""Training history from authenticated worker progress reports."""

import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from time import monotonic
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat

from simpletuner.helpers.training.iteration_tracker import IterationTracker
from simpletuner.worker_protocol import HDIT_ENDPOINT_GRID_METRICS, WORKER_JOB_ACTIVE_STATUSES, WORKER_JOB_PROVIDERS

from .callback_events import ProgressData, parse_number
from .cloud.base import UnifiedJob

_METRIC_NAMES = (
    "loss",
    "parent_loss",
    "hdit_grid_loss",
    *HDIT_ENDPOINT_GRID_METRICS,
    "learning_rate",
    "epoch",
    "steps_per_second",
    "samples_per_second",
    "step_speed_seconds",
    "effective_batch_size",
    "iterations_per_minute_overall",
    "eta_seconds",
    IterationTracker.VALIDATION_INTERVAL_METRIC,
    *(f"iterations_per_minute_{window}m" for window in IterationTracker.DEFAULT_WINDOWS),
)
_SAMPLE_INTERVAL = 5
_PERSIST_INTERVAL = 30
_STALE_AFTER_SECONDS = 30 * 60
_RECENT_SAMPLE_LIMIT = 360
_OLDER_SAMPLE_LIMIT = 360
_MAX_RUNS = 64


_Reason = Literal["read", "prefill", "carry_over", "repack"]
_Count = Annotated[int, Field(ge=0, le=2**64 - 1)]
_Seconds = Annotated[FiniteFloat, Field(ge=0)]


class _DownloadTotals(BaseModel):
    count: _Count
    bytes: _Count
    seconds: _Seconds


class _CacheReasonStats(BaseModel):
    hits: _Count
    misses: _Count
    failures: _Count
    downloads: _DownloadTotals


class _RecentShard(BaseModel):
    name: str = Field(pattern=r"^[^/\\\\?#]{0,256}$")
    reason: _Reason
    bytes: _Count
    seconds: _Seconds
    count: _Count
    by_reason: dict[_Reason, _Count] = Field(max_length=4)


class _ShardCacheStats(BaseModel):
    by_reason: dict[_Reason, _CacheReasonStats] = Field(max_length=4)
    evictions: _Count
    evicted_bytes: _Count
    recent: list[_RecentShard] = Field(max_length=16)


class DatasetRuntimeSample(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=256)
    shard_cache: _ShardCacheStats


@dataclass
class _RunSeries:
    assignment: tuple[str | None, str | None]
    worker_name: str
    samples: deque[tuple[float, dict]] = field(default_factory=lambda: deque(maxlen=_RECENT_SAMPLE_LIMIT))
    older_samples: list[tuple[float, dict]] = field(default_factory=list)
    older_sample_interval: int = _SAMPLE_INTERVAL
    persisted_at: float | None = None
    dataset_runtime: list[dict] | None = None

    def append(self, sampled_at: float, record: dict) -> None:
        if len(self.samples) == _RECENT_SAMPLE_LIMIT:
            oldest = self.samples[0]
            if not self.older_samples or oldest[0] - self.older_samples[-1][0] >= self.older_sample_interval:
                self.older_samples.append(oldest)
                if len(self.older_samples) > _OLDER_SAMPLE_LIMIT:
                    self.older_samples = self.older_samples[::2]
                    self.older_sample_interval *= 2
        self.samples.append((sampled_at, record))


class WorkerRunMetrics:
    def __init__(self):
        self._runs: OrderedDict[str, _RunSeries] = OrderedDict()
        self._lock = Lock()
        self._capture_lock = asyncio.Lock()

    @staticmethod
    def _assignment(job: UnifiedJob) -> tuple[str | None, str | None]:
        # Dispatch updates started_at. A reconnect for the same assignment keeps it.
        return (job.metadata or {}).get("worker_id"), job.started_at

    def record(self, job: UnifiedJob, worker_name: str, payload: dict) -> bool:
        if job.provider not in WORKER_JOB_PROVIDERS or job.status not in WORKER_JOB_ACTIVE_STATUSES:
            return False
        progress = ProgressData.from_mapping(payload)
        if progress is None or progress.current is None or progress.current <= 0 or not progress.current.is_integer():
            return False
        metrics = {key: value for key in _METRIC_NAMES if (value := parse_number(progress.metrics.get(key))) is not None}
        if "step_speed_seconds" not in metrics:
            for alias in ("iteration_step_time_seconds", "seconds_per_step"):
                if (duration := parse_number(progress.metrics.get(alias))) is not None:
                    metrics["step_speed_seconds"] = duration
                    break
        if progress.eta_seconds is not None:
            metrics["eta_seconds"] = progress.eta_seconds
        if not metrics:
            return False

        step = int(progress.current)
        assignment = self._assignment(job)
        with self._lock:
            now = monotonic()
            series = self._runs.get(job.job_id)
            if series is None or series.assignment != assignment:
                series = self._runs[job.job_id] = _RunSeries(assignment, worker_name)
            if series.samples:
                last_time, last = series.samples[-1]
                key = IterationTracker.VALIDATION_INTERVAL_METRIC
                new_interval = key in metrics and metrics[key] != last["metrics"].get(key)
                if step < last["step"] or (now - last_time < _SAMPLE_INTERVAL and not new_interval):
                    return False
                if step == last["step"]:
                    series.samples.pop()
            series.append(now, {"step": step, "timestamp": datetime.now(timezone.utc).isoformat(), "metrics": metrics})
            self._runs.move_to_end(job.job_id)
            if len(self._runs) > _MAX_RUNS:
                self._runs.popitem(last=False)
        return True

    async def capture(self, jobs, job: UnifiedJob, worker_name: str, progress: dict, *, dataset_runtime=None) -> None:
        """Sample reports in memory and periodically persist the bounded series."""
        async with self._capture_lock:
            assignment = self._assignment(job)
            series = self._runs.get(job.job_id)
            if series is None or series.assignment != assignment:
                if saved := await jobs.get_worker_run_history(job, "metrics"):
                    now = monotonic()
                    origin = datetime.now(timezone.utc).timestamp() - now

                    def restore(records):
                        return [
                            (datetime.fromisoformat(record["timestamp"]).timestamp() - origin, record) for record in records
                        ]

                    self._runs[job.job_id] = _RunSeries(
                        assignment,
                        saved["worker_name"],
                        deque(restore(saved["recent"]), maxlen=_RECENT_SAMPLE_LIMIT),
                        restore(saved["older"]),
                        saved["older_sample_interval"],
                        dataset_runtime=saved.get("dataset_runtime"),
                    )
            recorded = self.record(job, worker_name, progress)
            series = self._runs.get(job.job_id)
            if dataset_runtime and series is not None and series.assignment == assignment:
                series.dataset_runtime = [sample.model_dump(mode="json") for sample in dataset_runtime]
            if recorded:
                now = monotonic()
                if series.persisted_at is None or now - series.persisted_at >= _PERSIST_INTERVAL:
                    await self._save(jobs, job, series, now)

    @staticmethod
    async def _save(jobs, job, series, now):
        if await jobs.save_worker_run_history(
            job,
            "metrics",
            {
                "worker_name": series.worker_name,
                "recent": [record for _, record in series.samples],
                "older": [record for _, record in series.older_samples],
                "older_sample_interval": series.older_sample_interval,
                "dataset_runtime": series.dataset_runtime,
            },
        ):
            series.persisted_at = now

    async def finish(self, jobs, job: UnifiedJob) -> None:
        async with self._capture_lock:
            series = self._runs.get(job.job_id)
            if series and series.assignment == self._assignment(job):
                await self._save(jobs, job, series, monotonic())

    def job_ids(self) -> list[str]:
        cutoff = monotonic() - _STALE_AFTER_SECONDS
        with self._lock:
            return [job_id for job_id, series in self._runs.items() if series.samples[-1][0] >= cutoff]

    def dataset_runtime(self, job: UnifiedJob) -> list[dict] | None:
        with self._lock:
            series = self._runs.get(job.job_id)
            if series and series.assignment == self._assignment(job):
                return series.dataset_runtime
        return None

    def snapshot(self, job: UnifiedJob, *, include_stale: bool = False) -> tuple[str, list[dict]] | None:
        cutoff = monotonic() - _STALE_AFTER_SECONDS
        with self._lock:
            series = self._runs.get(job.job_id)
            if (
                series is None
                or series.assignment != self._assignment(job)
                or (not include_stale and series.samples[-1][0] < cutoff)
            ):
                return None
            return series.worker_name, [point for _, point in (*series.older_samples, *series.samples)]


WORKER_RUN_METRICS = WorkerRunMetrics()
