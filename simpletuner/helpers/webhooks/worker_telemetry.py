import logging
from collections import deque
from threading import Condition, Thread
from time import monotonic, sleep
from uuid import uuid4

import requests

_BATCH_INTERVAL = 1.0
_DATASET_STATS_INTERVAL = 5.0
_RETRY_INTERVAL = 5.0
_REQUEST_TIMEOUT = 5.0
_DELIVERY_TIMEOUT = (5.0, 20.0)
_DELIVERY_SHUTDOWN_TIMEOUT = 30.0
_DELIVERY_ATTEMPTS = 4
_DELIVERY_QUEUE_SIZE = 128


class WorkerTelemetrySender:
    """Send progress snapshots, validation outputs, and training milestones in the background."""

    def __init__(self, url: str, token: str, session_id: str | None = None):
        self._url = url
        self._validation_url = url.removesuffix("/status") + "/validation"
        self._milestone_url = url.removesuffix("/status") + "/milestone"
        self.callback_url = url.partition("/api/workers/job/")[0] + "/callback"
        self._headers = {"X-Worker-Token": token}
        if session_id:
            self._headers["X-Worker-Session"] = session_id
        self._pending: dict[str, dict] = {}
        self._deliveries: deque[tuple[str, dict]] = deque(maxlen=_DELIVERY_QUEUE_SIZE)
        self._condition = Condition()
        self._closed = False
        self._thread: Thread | None = None
        self._delivery_thread: Thread | None = None
        self._dataset_reporters = ()
        self._next_dataset_report_at = 0.0

    def watch_datasets(self, datasets):
        self._dataset_reporters = tuple(
            (dataset_id, reporter)
            for dataset_id, dataset in datasets.items()
            if (reporter := getattr(dataset.data_backend, "worker_runtime_stats", None)) is not None
        )[:8]

    def _dataset_runtime(self) -> list[dict]:
        reports = []
        for dataset_id, reporter in self._dataset_reporters:
            try:
                if stats := reporter():
                    reports.append({**stats, "dataset_id": dataset_id[:256]})
            except Exception:
                logging.exception("Could not read dataset runtime stats for %s", dataset_id)
        return reports

    def enqueue(self, report: dict) -> None:
        kind = next((key for key in ("rank_observation", "validation", "stage") if key in report), "progress")
        with self._condition:
            if self._closed:
                return
            was_empty = not self._pending
            # Replacing a snapshot moves it behind any older snapshot of the other kind.
            self._pending.pop(kind, None)
            self._pending[kind] = report
            if self._thread is None:
                self._thread = Thread(target=self._send_reports, name="WorkerTelemetry", daemon=True)
                self._thread.start()
            if was_empty:
                self._condition.notify_all()

    def enqueue_validation(self, report: dict) -> None:
        self._enqueue_delivery(self._validation_url, {**report, "delivery_id": str(uuid4())})

    def enqueue_milestone(self, report: dict) -> None:
        self._enqueue_delivery(self._milestone_url, report)

    def _enqueue_delivery(self, url: str, report: dict) -> None:
        with self._condition:
            if self._closed:
                return
            if len(self._deliveries) == self._deliveries.maxlen:
                logging.warning("Worker validation and milestone queue is full; dropping its oldest pending report")
            self._deliveries.append((url, report))
            if self._delivery_thread is None:
                self._delivery_thread = Thread(target=self._send_deliveries, name="WorkerOutput", daemon=True)
                self._delivery_thread.start()
            self._condition.notify_all()

    def close(self) -> None:
        """Attempt a final flush with a bounded shutdown wait."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=_REQUEST_TIMEOUT)
        if self._delivery_thread is not None:
            self._delivery_thread.join(timeout=_DELIVERY_SHUTDOWN_TIMEOUT)
            if self._delivery_thread.is_alive():
                logging.warning("Worker output delivery did not finish before shutdown")

    def _send_reports(self) -> None:
        send_after = monotonic() + _BATCH_INTERVAL
        with requests.Session() as session:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._pending or self._closed)
                    if not self._pending:
                        return
                    self._condition.wait_for(lambda: self._closed, timeout=max(0, send_after - monotonic()))
                    batch, self._pending = self._pending, {}

                interval = self._send_batch(session, batch)
                send_after = monotonic() + interval

    def _send_deliveries(self) -> None:
        with requests.Session() as session:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._deliveries or self._closed)
                    if not self._deliveries:
                        return
                    url, report = self._deliveries.popleft()

                for attempt in range(_DELIVERY_ATTEMPTS):
                    try:
                        self._post(session, url, report, timeout=_DELIVERY_TIMEOUT)
                    except requests.RequestException as exc:
                        response = exc.response
                        retryable = isinstance(
                            exc, (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError)
                        ) or (response is not None and (response.status_code in {408, 429} or response.status_code >= 500))
                        if not retryable or attempt + 1 == _DELIVERY_ATTEMPTS:
                            logging.warning("Could not deliver worker validation output or milestone: %s", exc)
                            break
                        sleep(_RETRY_INTERVAL)
                    else:
                        break

    def _post(self, session: requests.Session, url: str, report: dict, *, timeout=_REQUEST_TIMEOUT) -> None:
        response = session.post(url, headers=self._headers, json=report, timeout=timeout, allow_redirects=False)
        response.raise_for_status()
        if response.status_code in range(300, 400):
            raise requests.HTTPError("Worker telemetry endpoint redirected the request", response=response)

    def _send_batch(self, session: requests.Session, batch: dict) -> float:
        while batch:
            kind = next(iter(batch))
            if kind == "progress" and self._dataset_reporters and monotonic() >= self._next_dataset_report_at:
                self._next_dataset_report_at = monotonic() + _DATASET_STATS_INTERVAL
                if stats := self._dataset_runtime():
                    batch[kind] = {**batch[kind], "dataset_runtime": stats}
            try:
                self._post(session, self._url, batch[kind])
            except requests.RequestException as exc:
                logging.warning("Could not report worker training progress: %s", exc)
                # Older orchestrators reject stage reports. Retrying them would block step updates.
                if kind == "stage" and exc.response is not None and exc.response.status_code == 422:
                    del batch[kind]
                    continue
                with self._condition:
                    if not self._closed:
                        unsuperseded = {key: report for key, report in batch.items() if key not in self._pending}
                        self._pending = unsuperseded | self._pending
                return _RETRY_INTERVAL
            del batch[kind]
        return _BATCH_INTERVAL
