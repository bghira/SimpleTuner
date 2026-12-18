import base64
import hashlib
import logging
import mimetypes
import os
import re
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
_MEDIA_UPLOAD_TIMEOUT = (5.0, 60.0)
_DELIVERY_SHUTDOWN_TIMEOUT = 30.0
_DELIVERY_ATTEMPTS = 4
_DELIVERY_QUEUE_SIZE = 128

_DATA_URL_RE = re.compile(r"^data:(?P<mime>[^;]+);base64,(?P<data>.+)$", re.DOTALL)
_DEFAULT_MEDIA_MIME = {"images": "image/png", "videos": "video/mp4", "audios": "audio/wav"}
_DEFAULT_MEDIA_EXT = {"images": ".png", "videos": ".mp4", "audios": ".wav"}


def _decode_media_item(item: object, kind: str, index: int) -> tuple[bytes, str, str, dict]:
    """Extract raw bytes, MIME type, safe filename, and metadata from a validation media item."""
    meta: dict = {}
    raw_value: str | None = None
    explicit_mime: str | None = None
    explicit_name: str | None = None

    if isinstance(item, str):
        raw_value = item
    elif isinstance(item, dict):
        for key in ("prompt", "caption", "label", "seed", "width", "height", "duration"):
            if key in item and item[key] is not None:
                meta[key] = item[key]
        explicit_mime = item.get("content_type") or item.get("mime_type")
        explicit_name = item.get("name") or item.get("filename")
        for data_key in ("data", "base64", "image", "video", "audio", "content", "src"):
            val = item.get(data_key)
            if isinstance(val, str) and val:
                if data_key == "src" and val.startswith(("http://", "https://", "//")):
                    raise ValueError("Remote media links have no inline payload")
                raw_value = val
                break

    if not raw_value:
        raise ValueError("Validation media item has no base64 payload")

    match = _DATA_URL_RE.match(raw_value.strip())
    if match:
        mime = explicit_mime or match.group("mime").strip()
        b64_payload = match.group("data").strip()
    else:
        mime = explicit_mime or _DEFAULT_MEDIA_MIME.get(kind, "application/octet-stream")
        b64_payload = raw_value.strip()

    raw_bytes = base64.b64decode("".join(b64_payload.split()), validate=True)
    ext = mimetypes.guess_extension(mime) or _DEFAULT_MEDIA_EXT.get(kind, ".bin")
    if ext == ".jpe":
        ext = ".jpg"
    if explicit_name:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(explicit_name)).strip("._") or f"{kind[:-1]}_{index:03d}{ext}"
    else:
        safe_name = f"{kind[:-1]}_{index:03d}{ext}"
    return raw_bytes, mime, safe_name, meta


class WorkerTelemetrySender:
    """Send progress snapshots, validation outputs, and training milestones in the background."""

    def __init__(
        self,
        url: str,
        token: str,
        session_id: str | None = None,
        *,
        relay_url: str | None = None,
        relay_token: str | None = None,
        job_id: str | None = None,
    ):
        self._url = url
        self._validation_url = url.removesuffix("/status") + "/validation"
        self._milestone_url = url.removesuffix("/status") + "/milestone"
        self.callback_url = url.partition("/api/workers/job/")[0] + "/callback"
        self._headers = {"X-Worker-Token": token}
        attempt = os.environ.get("SIMPLETUNER_WORKER_ATTEMPT")
        self._attempt = int(attempt) if attempt else None
        if session_id:
            self._headers["X-Worker-Session"] = session_id
        resolved_relay = relay_url if relay_url is not None else os.environ.get("SIMPLETUNER_CF_RELAY_URL")
        self._relay_url = resolved_relay.rstrip("/") if resolved_relay else None
        self._relay_token = relay_token or os.environ.get("SIMPLETUNER_CF_RELAY_TOKEN") or token
        self._job_id = job_id or os.environ.get("SIMPLETUNER_JOB_ID")
        if self._relay_url:
            self._headers["X-SimpleTuner-Worker-Token"] = os.environ.get("SIMPLETUNER_CF_WORKER_TOKEN", "")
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
        if self._attempt is not None:
            report = {**report, "attempt": self._attempt}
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

    def _upload_validation_media_to_r2(self, session: requests.Session, report: dict) -> dict:
        """Keep binary payloads off the relay, including when signing or upload fails."""
        if not self._relay_url:
            return report
        if not self._job_id:
            raise ValueError("Relay validation requires a job ID")
        if report.get("media_storage") == "cloudflare_r2":
            return report
        if not any(report.get(kind) for kind in ("images", "videos", "audios")):
            return report

        delivery_id = str(report.get("delivery_id") or uuid4())
        step_raw = report.get("step")
        step_segment = f"step-{step_raw}" if step_raw is not None else "step-latest"
        manifest: dict = {
            **report,
            "delivery_id": delivery_id,
            "media_storage": "cloudflare_r2",
        }
        sample_metadata = {field: report[field] for field in ("prompt", "seed") if report.get(field) is not None}
        uploaded_any = False
        flat_media: list[dict] = []
        kind_singular = {"images": "image", "videos": "video", "audios": "audio"}

        for kind in ("images", "videos", "audios"):
            items = report.get(kind)
            if not items:
                continue
            entries: list[dict] = []
            for idx, item in enumerate(items):
                if isinstance(item, dict) and str(item.get("src", "")).startswith(("https://", "http://")):
                    entries.append({"src": item["src"]})
                    continue
                raw_bytes, mime, filename, meta = _decode_media_item(item, kind, idx)
                key = f"validations/{self._job_id}/{step_segment}/{delivery_id}/{kind}-{idx}/{filename}"
                signed = session.post(
                    f"{self._relay_url}/api/workers/job/{self._job_id}/validation-upload",
                    headers={
                        "X-Relay-Token": self._relay_token,
                        "X-Worker-Token": self._headers["X-SimpleTuner-Worker-Token"],
                        "X-Worker-Session": self._headers.get("X-Worker-Session", ""),
                    },
                    json={"key": key, "content_type": mime},
                    timeout=_DELIVERY_TIMEOUT,
                    allow_redirects=False,
                )
                signed.raise_for_status()
                resp = session.put(
                    signed.json()["url"],
                    headers={"Content-Type": mime},
                    data=raw_bytes,
                    timeout=_MEDIA_UPLOAD_TIMEOUT,
                    allow_redirects=False,
                )
                resp.raise_for_status()
                if not 200 <= resp.status_code < 300:
                    raise requests.HTTPError("R2 upload redirected", response=resp)
                entry = {
                    "key": key,
                    "name": filename,
                    "content_type": mime,
                    "size": len(raw_bytes),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    **sample_metadata,
                    **meta,
                }
                entries.append(entry)
                flat_media.append({"kind": kind_singular[kind], **entry})
                uploaded_any = True
            manifest[kind] = entries

        if uploaded_any:
            manifest["media"] = flat_media
            return manifest
        return report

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
                        payload = (
                            self._upload_validation_media_to_r2(session, report) if url == self._validation_url else report
                        )
                        self._post(session, url, payload, timeout=_DELIVERY_TIMEOUT)
                    except (ValueError, KeyError) as exc:
                        logging.warning("Invalid validation media or R2 signing response (%s)", type(exc).__name__)
                        break
                    except requests.RequestException as exc:
                        response = exc.response
                        retryable = isinstance(
                            exc, (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError)
                        ) or (response is not None and (response.status_code in {408, 429} or response.status_code >= 500))
                        if not retryable or attempt + 1 == _DELIVERY_ATTEMPTS:
                            logging.warning(
                                "Could not deliver worker validation output or milestone (%s)", type(exc).__name__
                            )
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
