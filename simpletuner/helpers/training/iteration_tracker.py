"""Track iteration timing information for ETA and rate calculations."""

from __future__ import annotations

import math
import time
from collections import deque
from contextlib import contextmanager
from statistics import median
from typing import Callable, Deque, Iterator, Sequence


class IterationTracker:
    """Collects per-step timing information to compute iteration speeds and ETAs."""

    DEFAULT_WINDOWS = (5, 15, 30, 60)
    VALIDATION_INTERVAL_METRIC = "validation_interval_median_seconds"

    def __init__(
        self,
        *,
        windows: Sequence[int] | None = None,
        time_source: Callable[[], float] | None = None,
    ) -> None:
        window_candidates = windows or self.DEFAULT_WINDOWS
        cleaned_windows = sorted({int(value) for value in window_candidates if int(value) > 0})
        if not cleaned_windows:
            raise ValueError("IterationTracker requires at least one positive window size.")
        self._windows: tuple[int, ...] = tuple(cleaned_windows)
        self._max_window_seconds: float = float(self._windows[-1] * 60)
        self._history: Deque[tuple[float, float]] = deque()
        self._paused_seconds = 0.0
        self._training_started_at: float | None = None
        self._starting_step = 0.0
        self._last_timestamp: float | None = None
        self._latest_step_duration: float | None = None
        self._last_validation: tuple[int, float] | None = None
        self._validation_intervals: list[float] = []
        self.validation_metrics: dict[str, float] = {}
        self._time_source: Callable[[], float] = time_source or time.monotonic

    @contextmanager
    def pause_training(self) -> Iterator[None]:
        """Exclude validation from step timing while sample intervals keep wall time."""
        start = self._time_source()
        try:
            yield
        finally:
            self._paused_seconds += self._time_source() - start

    def _training_time(self) -> float:
        return self._time_source() - self._paused_seconds

    def mark_start(self, global_step: float | int = 0) -> None:
        """Record the timestamp and step when training begins or resumes."""
        if self._training_started_at is None:
            now = self._training_time()
            self._starting_step = float(global_step)
            self._training_started_at = now
            self._last_timestamp = now

    def record_step(self, global_step: float | int) -> None:
        """Add a completed global step to the timing history."""
        now = self._training_time()
        if self._training_started_at is None:
            self._training_started_at = now
        if self._last_timestamp is not None:
            duration = now - self._last_timestamp
            if duration >= 0:
                self._latest_step_duration = duration
        self._last_timestamp = now
        self._history.append((now, float(global_step)))
        cutoff = now - self._max_window_seconds
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

    def record_validation(self, global_step: int) -> dict[str, float]:
        """Measure completed sampling rounds once per global step in this session."""
        if self._last_validation is not None and global_step == self._last_validation[0]:
            return {}
        now = self._time_source()
        if self._last_validation is not None:
            self._validation_intervals.append(now - self._last_validation[1])
            self.validation_metrics = {self.VALIDATION_INTERVAL_METRIC: median(self._validation_intervals)}
        self._last_validation = (global_step, now)
        return self.validation_metrics

    @property
    def latest_step_duration(self) -> float | None:
        """Most recent completed step duration, in seconds."""
        return self._latest_step_duration

    def _compute_window_rates(self) -> dict[int, float]:
        """Return iterations-per-minute metrics for the configured windows."""
        if not self._history:
            return {}
        latest_timestamp, latest_step = self._history[-1]
        rates: dict[int, float] = {}
        for window_minutes in self._windows:
            window_seconds = window_minutes * 60
            threshold = latest_timestamp - window_seconds
            anchor: tuple[float, float] | None = None
            for timestamp, recorded_step in self._history:
                if timestamp >= threshold:
                    anchor = (timestamp, recorded_step)
                    break
            if anchor is None:
                continue
            elapsed = latest_timestamp - anchor[0]
            step_delta = latest_step - anchor[1]
            if elapsed <= 0 or step_delta <= 0:
                continue
            rates[window_minutes] = step_delta / (elapsed / 60.0)
        return rates

    def _overall_rate(self) -> float | None:
        if not self._history or self._training_started_at is None:
            return None
        latest_timestamp, latest_step = self._history[-1]
        elapsed = latest_timestamp - self._training_started_at
        completed_steps = latest_step - self._starting_step
        if elapsed <= 0 or completed_steps <= 0:
            return None
        return completed_steps / (elapsed / 60.0)

    def iteration_metrics(self) -> dict[str, float]:
        """Expose a metrics dictionary for logging and webhook payloads."""
        metrics: dict[str, float] = {}
        if self._latest_step_duration is not None:
            metrics["iteration_step_time_seconds"] = self._latest_step_duration
            # Aliases expected by the webUI
            metrics["step_speed_seconds"] = self._latest_step_duration
            metrics["seconds_per_step"] = self._latest_step_duration
        for window_minutes, rate in self._compute_window_rates().items():
            metrics[f"iterations_per_minute_{window_minutes}m"] = rate
        overall_rate = self._overall_rate()
        if overall_rate is not None:
            metrics["iterations_per_minute_overall"] = overall_rate
            # Alias expected by the webUI (convert iterations/minute to iterations/second)
            metrics["steps_per_second"] = overall_rate / 60.0
        return metrics

    def estimate_eta(self, current_step: float | None, total_steps: float | None) -> float | None:
        """Estimate seconds remaining based on iteration speed."""
        if current_step is None or total_steps is None:
            return None
        steps_remaining = max(float(total_steps) - float(current_step), 0.0)
        if steps_remaining <= 0:
            return 0.0
        rates = self._compute_window_rates()
        steps_per_minute: float | None = None
        for window_minutes in sorted(self._windows, reverse=True):
            rate = rates.get(window_minutes)
            if rate:
                steps_per_minute = rate
                break
        if steps_per_minute is None:
            steps_per_minute = self._overall_rate()
        if steps_per_minute is None or steps_per_minute <= 0:
            return None
        steps_per_second = steps_per_minute / 60.0
        if steps_per_second <= 0:
            return None
        eta_seconds = steps_remaining / steps_per_second
        if math.isinf(eta_seconds) or eta_seconds != eta_seconds:
            return None
        return eta_seconds
