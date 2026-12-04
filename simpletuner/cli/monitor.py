"""Interactive job monitoring over the SimpleTuner HTTP API."""

import curses
import json
import os
import re
import shutil
import sys
import tempfile
from functools import lru_cache, partial
from pathlib import Path
from queue import Empty, SimpleQueue
from textwrap import wrap
from threading import Thread
from time import monotonic
from urllib.parse import quote, urlencode

from wcwidth import clip, iter_graphemes, strip_sequences, wcswidth

from .cloud.api import CloudAPIError, cloud_api_request
from .cloud.job_control import cancel_job, job_path, log_snapshot, queue_manual_action

_PANES = ("Overview", "Logs", "Checkpoints", "Validation", "Datasets")
_WORKER_PROVIDERS = {"worker", "kubeflow"}
_FINISHED = {"completed", "failed", "cancelled"}
_INTERVAL = 2.0
_TIMEOUT = 2.0
_CHECKPOINT_INTERVAL = 5


def _terminal_text(text: str) -> str:
    clean = strip_sequences(text).expandtabs(4)
    return "".join(char if char.isprintable() or char == "\u200d" else " " for char in clean)


@lru_cache(maxsize=2)
def _wrap_terminal_rows(text: str, columns: int) -> list[str]:
    rows = []
    for line in strip_sequences(text).splitlines():
        row = []
        used = 0
        for part in iter_graphemes(_terminal_text(line)):
            cells = wcswidth(part)
            if used + cells > columns and row:
                rows.append("".join(row))
                row = []
                used = 0
            row.append(part if cells <= columns else "�")
            used += min(cells, columns)
        rows.append("".join(row))
    return rows


def _save_validation_output(response) -> str:
    filename = response.headers.get_filename() or ""
    if not re.fullmatch(r"validation-\d+-(?:image|video|audio)-\d+\.[a-z0-9]+", filename):
        raise CloudAPIError("The server did not return a validation attachment.")

    target_name = Path(filename)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f"{target_name.stem}-", suffix=".part", dir=".")
    temporary = Path(temporary_name)
    target = temporary.with_suffix(target_name.suffix)
    try:
        with os.fdopen(descriptor, "wb") as attachment:
            shutil.copyfileobj(response, attachment)
            if (length := response.headers.get("Content-Length")) is not None and attachment.tell() != int(length):
                raise CloudAPIError("The validation download ended before the attachment was complete.")
        temporary.rename(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target.name


class Monitor:
    def __init__(self, job_id: str | None):
        self.selected = job_id
        self.jobs = []
        self.data = {}
        self.errors = {}
        self.pane = 0
        self.scroll = 0
        self.confirm_stop = None
        self.download_prompt = None
        self.download_number = ""
        self.message = ""
        self.pending = set()
        self.next_poll = {}
        self.results = SimpleQueue()

    def _start(self, resource, job_id, request, *, interval=_INTERVAL):
        now = monotonic()
        key = (resource, job_id)
        if resource in self.pending or now < self.next_poll.get(key, 0):
            return
        self.pending.add(resource)
        self.next_poll[key] = now + interval

        def run():
            try:
                self.results.put((resource, job_id, request(), None))
            except CloudAPIError as error:
                self.results.put((resource, job_id, None, error))

        Thread(target=run, daemon=True).start()

    @staticmethod
    def _get(path, *, timeout=_TIMEOUT):
        return cloud_api_request("GET", path, timeout=timeout, raise_errors=True)

    def refresh(self):
        """Schedule independent HTTP reads without blocking keyboard input or redraw."""
        self._start("jobs", None, partial(self._get, "/api/cloud/jobs?limit=100&summary=true"))
        if not self.selected:
            return

        job_id = self.selected
        path = job_path(job_id)
        detail = self.data.get("detail", {})
        job = detail.get("job", {})
        self._start("detail", job_id, partial(self._get, f"{path}/monitor"))
        if self.pane == 1:
            self._start("logs", job_id, partial(log_snapshot, job_id, timeout=_TIMEOUT, raise_errors=True))
        if self.pane == 2 and (environment := job.get("config_name")):
            query = urlencode({"environment": environment, "job_id": job_id, "names_only": "true"})
            interval = float("inf") if job.get("status") in _FINISHED else _CHECKPOINT_INTERVAL
            self._start(
                "checkpoints", job_id, partial(self._get, f"/api/checkpoints?{query}", timeout=12), interval=interval
            )
        if self.pane == 0 and job.get("provider") in _WORKER_PROVIDERS:
            endpoint = f"/api/metrics/training/jobs/{quote(job_id, safe='')}?max_points=2"
            self._start("metrics", job_id, partial(self._get, endpoint), interval=5)

        if self.pane == 4 and job.get("provider") in _WORKER_PROVIDERS and (environment := job.get("config_name")):
            snapshot = self.data.get("datasets", {})
            if snapshot.get("status") not in _FINISHED or snapshot.get("datasets") is None:
                query = urlencode({"environment": environment, "job_id": job_id})
                self._start(
                    "datasets", job_id, partial(self._get, f"/api/datasets/remote-config?{query}", timeout=8), interval=5
                )

    def receive(self) -> bool:
        changed = False
        while True:
            try:
                resource, job_id, result, error = self.results.get_nowait()
            except Empty:
                return changed
            self.pending.remove(resource)
            if job_id is not None and job_id != self.selected:
                continue
            changed = True
            if resource == "download":
                self.message = str(error) if error else f"Saved {result}"
                continue
            if resource == "action":
                self.message = str(error) if error else result.get("message", f"Job {job_id} cancelled.")
                self.next_poll.pop(("detail", job_id), None)
                continue
            if error:
                self.errors[resource] = str(error)
                if resource == "checkpoints":
                    self.next_poll[(resource, job_id)] = monotonic() + _CHECKPOINT_INTERVAL
                if error.status in {401, 403, 404}:
                    self.data.pop(resource, None)
                    if resource == "detail":
                        self.data.pop("datasets", None)
                continue
            if resource == "datasets":
                if not result or result.get("job_id") != job_id:
                    self.data.pop(resource, None)
                    self.errors[resource] = "No dataset configuration returned for the selected job."
                    continue
            self.errors.pop(resource, None)
            if resource == "jobs":
                self.jobs = result["jobs"]
                if self.selected is None and self.jobs:
                    self.select(self.jobs[0]["job_id"])
            else:
                self.data[resource] = result

    def select(self, job_id):
        if job_id != self.selected:
            self.selected = job_id
            self.data.clear()
            self.errors = {key: value for key, value in self.errors.items() if key == "jobs"}
            self.next_poll = {key: value for key, value in self.next_poll.items() if key[1] is None}
            self.message = ""
            self.confirm_stop = None
            self.download_prompt = None
            self.scroll = 0

    def move(self, offset):
        job_ids = [job["job_id"] for job in self.jobs]
        if self.selected in job_ids:
            index = job_ids.index(self.selected)
            self.select(job_ids[min(len(job_ids) - 1, max(0, index + offset))])
        elif job_ids:
            self.select(job_ids[-1] if offset < 0 else job_ids[0])

    def action(self, action):
        detail = self.data.get("detail", {})
        if "detail" in self.errors or "action" in self.pending:
            return
        options = {"timeout": 8, "raise_errors": True}
        if action == "stop":
            if not detail.get("can_cancel"):
                return
            if self.confirm_stop != self.selected:
                self.confirm_stop = self.selected
                return
            request = partial(cancel_job, self.selected, **options)
            self.confirm_stop = None
        else:
            if not detail.get("can_run_manual_action"):
                return
            request = partial(queue_manual_action, self.selected, action, **options)
        self.message = f"Requesting {action}…"
        self._start("action", self.selected, request, interval=0)

    @staticmethod
    def validation_outputs(validations):
        return [
            (event["id"], output["kind"], output["index"])
            for event in reversed(validations)
            for output in event["outputs"]
            if output.get("downloadable")
        ]

    def start_download(self):
        if "download" in self.pending or "detail" in self.errors:
            return
        validations = self.data.get("detail", {}).get("validations", [])
        if self.validation_outputs(validations):
            self.download_prompt = validations
            self.download_number = ""

    def download_key(self, key):
        if key == 27:
            self.download_prompt = None
        elif key in (curses.KEY_BACKSPACE, 8, 127):
            self.download_number = self.download_number[:-1]
        elif ord("0") <= key <= ord("9") and len(self.download_number) < 6:
            self.download_number += chr(key)
        elif key in (10, 13, curses.KEY_ENTER):
            outputs = self.validation_outputs(self.download_prompt)
            index = int(self.download_number or "0")
            self.download_prompt = None
            if not 1 <= index <= len(outputs):
                self.message = "Choose one of the listed output numbers."
                return
            event_id, kind, output_index = outputs[index - 1]
            endpoint = f"{job_path(self.selected)}/validation/{int(event_id)}/{kind}/{int(output_index)}"
            self.message = "Downloading validation output…"
            request = partial(
                cloud_api_request, "GET", endpoint, timeout=30, raise_errors=True, read_response=_save_validation_output
            )
            self._start("download", self.selected, request, interval=0)

    def lines(self, width: int | None = None) -> list[str]:
        if self.selected is None:
            return ["Waiting for jobs…" if ("jobs" in self.pending or self.errors) else "No jobs to display."]
        detail = self.data.get("detail", {})
        job = detail.get("job", {})
        if not job:
            return [self.selected, "Loading job details…"] if "detail" not in self.errors else [self.selected]

        lines = [f"{job.get('config_name') or 'Unnamed'}  [{job['status']}]", job["job_id"], ""]
        if self.pane == 1:
            log = self.data.get("logs", {}).get("logs", "Waiting for logs…")
            return lines + (_wrap_terminal_rows(log, width) if width else log.splitlines())
        if self.pane == 2:
            inventory = self.data.get("checkpoints")
            if inventory is None:
                return lines + ["Waiting for checkpoints…" if job.get("config_name") else "No environment recorded."]
            if inventory.get("scope") == "output-directory":
                lines.append("Recorded output directory (may include other runs)")
            if inventory.get("message"):
                lines.append(inventory["message"])
            checkpoints = [checkpoint["name"] for checkpoint in inventory.get("checkpoints", [])]
            return lines + (checkpoints or ["No checkpoints."])
        if self.pane == 3:
            validations = self.download_prompt or detail.get("validations", [])
            if not validations:
                return lines + ["No validation events received."]
            rows = []
            number = 0
            for event in reversed(validations):
                rows.append(f"{event['timestamp'][:19]}  {event.get('message') or 'Validation complete'}")
                for output in event["outputs"]:
                    if output.get("downloadable"):
                        number += 1
                        rows.append(f"  {number}. {output['reference']}")
                    else:
                        rows.append(f"  {output['reference']}")
            return lines + (_wrap_terminal_rows("\n".join(rows), width) if width else rows)

        if self.pane == 4:
            dataset_lines = self.dataset_lines(job)
            if width:
                dataset_lines = [part for line in dataset_lines for part in self.wrap_dataset_line(line, width)]
            return lines + dataset_lines

        if position := job.get("queue_position"):
            lines.append(f"Queue position  {position}")
        if estimate := job.get("estimated_wait_seconds"):
            lines.append(f"Estimated wait  {estimate:.0f} s")
        if job.get("error_message"):
            lines.extend(job["error_message"].splitlines())
        if job["status"] in {"starting", "running", "training"}:
            for stage in detail.get("stages", []):
                percent = stage.get("percent")
                suffix = "" if percent is None else f"  {percent:.0f}%"
                lines.append(f"{stage['label'] or stage['key']}  {stage['status']}{suffix}")

        progress = detail.get("progress") or {}
        records = self.data.get("metrics", {}).get("records", [])
        latest = records[-1] if records else {}
        step = progress.get("step")
        if step is None:
            step = latest.get("step")
        if step is not None:
            total = progress.get("total_steps")
            lines.append(f"Step  {step:g}" + (f" / {total:g}" if total is not None else ""))
        metrics = {**latest.get("metrics", {}), **progress.get("metrics", {})}
        if progress.get("loss") is not None:
            metrics["loss"] = progress["loss"]
        for key, label in (("loss", "Loss"), ("steps_per_second", "Steps/s"), ("samples_per_second", "Samples/s")):
            if metrics.get(key) is not None:
                lines.append(f"{label}  {metrics[key]:.5g}")

        for member in detail.get("members", []):
            stale = " (stale)" if member.get("stale") else ""
            lines.append(f"Rank {member['rank']}  {member['name']}{stale}")
            for gpu in member.get("gpus", []):
                sensors = []
                for name, label in (
                    ("gpu_utilization_percent", "util"),
                    ("memory_used_percent", "memory"),
                    ("temperature_celsius", "°C"),
                ):
                    if gpu.get(name) is not None:
                        unit = "" if label == "°C" else "%"
                        sensors.append(f"{gpu[name]:g}{unit} {label}")
                lines.append(f"  GPU {gpu['index']}  {'  '.join(sensors)}")
        return lines

    def dataset_lines(self, job) -> list[str]:
        if job.get("provider") not in _WORKER_PROVIDERS:
            return ["Dataset configuration is available for worker and Kubeflow jobs."]
        if not job.get("config_name"):
            return ["No environment recorded for this job."]
        if "datasets" in self.errors:
            return [self.errors["datasets"]]
        if "datasets" not in self.data:
            return ["Waiting for dataset configuration…"]

        snapshot = self.data["datasets"]
        datasets = snapshot.get("datasets")
        provenance = {
            "worker": "Live worker configuration",
            "snapshot": "Saved worker snapshot",
            "launch": "Launch configuration",
        }.get(snapshot.get("source"))
        lines = [f"{provenance} · Read-only"] if provenance else []
        if snapshot.get("error"):
            lines.append(snapshot["error"])
        if datasets is None:
            return lines or ["Dataset configuration is unavailable for this job."]
        if not datasets:
            return lines + ["No datasets configured."]
        return lines + json.dumps(datasets, ensure_ascii=False, indent=2).splitlines()

    @staticmethod
    def wrap_dataset_line(line: str, width: int) -> list[str]:
        content = line.lstrip(" ")
        indent = len(line) - len(content)
        prefix = " " * min(indent, width // 3)
        return wrap(content, width, initial_indent=prefix, subsequent_indent=prefix + "  ") or [""]

    def draw(self, screen):
        height, width = screen.getmaxyx()
        screen.erase()

        def put(row, col, text, *, size=None, style=0):
            limit = min(width - col - 1, size if size is not None else width)
            if row < height and limit > 0:
                clean = clip(_terminal_text(str(text)), 0, limit)
                try:
                    screen.addstr(row, col, clean, style)
                except curses.error:
                    # A wide Unicode character may straddle the right edge.
                    pass

        if height < 9 or width < 32:
            put(0, 0, "Enlarge terminal. q quit")
            screen.refresh()
            return

        split = min(32, width // 3)
        content_height = height - 6
        put(0, 0, "SimpleTuner Monitor", style=curses.A_BOLD)
        put(1, 0, "Jobs", style=curses.A_BOLD)
        put(1, split, _PANES[self.pane], style=curses.A_BOLD)
        ids = [job["job_id"] for job in self.jobs]
        top = max(0, ids.index(self.selected) - content_height + 1) if self.selected in ids else 0
        for row, job in enumerate(self.jobs[top : top + content_height], start=2):
            selected = job["job_id"] == self.selected
            label = f"{job['job_id'][:8]} {job.get('status', '')} {job.get('config_name') or ''}"
            put(row, 0, label, size=split - 1, style=curses.A_REVERSE if selected else 0)
        for row in range(2, height - 4):
            put(row, split - 1, "│")

        lines = self.lines(width - split - 1)
        heading, body = lines[:2], lines[2:]
        for row, line in enumerate(heading, start=2):
            put(row, split, line)
        body_height = content_height - len(heading)
        end = max(0, len(body) - body_height)
        offset = max(0, end - self.scroll) if self.pane == 1 else min(end, self.scroll)
        for row, line in enumerate(body[offset : offset + body_height], start=2 + len(heading)):
            put(row, split, line)

        status = self.message
        resource = ("metrics", "logs", "checkpoints", "detail", "datasets")[self.pane]
        if error := self.errors.get("detail") or self.errors.get("jobs") or self.errors.get(resource):
            status = error
        if self.download_prompt is not None:
            status = f"Output {self.download_number or '_'}  Enter save  Esc cancel"
        if self.confirm_stop:
            status = f"Stop {self.confirm_stop}? y confirm, Esc cancel"
        put(height - 3, 0, status)
        put(height - 2, 0, "↑/↓ jobs   Tab pane   PgUp/PgDn scroll   q quit")
        detail = self.data.get("detail", {})
        controls = []
        if self.pane == 3 and "detail" not in self.errors and self.validation_outputs(detail.get("validations", [])):
            controls.append("D download output")
        if detail.get("can_run_manual_action") and "detail" not in self.errors:
            controls.append("C checkpoint   V validate")
        if detail.get("can_cancel") and "detail" not in self.errors:
            controls.append("S stop")
        put(height - 1, 0, "   ".join(controls))
        screen.refresh()

    def run(self, screen):
        screen.timeout(100)
        changed = True
        while True:
            self.refresh()
            if self.receive() or changed:
                self.draw(screen)
            key = screen.getch()
            changed = key != -1
            if key in (ord("q"), ord("Q")):
                return
            if self.confirm_stop:
                if key in (ord("y"), ord("Y")):
                    self.action("stop")
                elif key != -1:
                    self.confirm_stop = None
            elif self.download_prompt is not None and key not in (curses.KEY_PPAGE, curses.KEY_NPAGE):
                self.download_key(key)
            elif self.pane == 3 and key in (ord("d"), ord("D")):
                self.start_download()
            elif key in (curses.KEY_UP, curses.KEY_DOWN):
                self.move(-1 if key == curses.KEY_UP else 1)
            elif key == ord("\t"):
                self.pane = (self.pane + 1) % len(_PANES)
                self.scroll = 0
            elif key in (curses.KEY_PPAGE, curses.KEY_NPAGE):
                height, width = screen.getmaxyx()
                lines = self.lines(max(1, width - min(32, width // 3) - 1))
                size = max(1, height - 6 - len(lines[:2]))
                delta = size if key == curses.KEY_PPAGE else -size
                end = max(0, len(lines[2:]) - size)
                self.scroll = min(end, max(0, min(end, self.scroll) + (delta if self.pane == 1 else -delta)))
            elif key in (ord("c"), ord("C"), ord("v"), ord("V"), ord("s"), ord("S")):
                self.action({"c": "checkpoint", "v": "validation", "s": "stop"}[chr(key).lower()])


def cmd_monitor(args) -> int:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("The monitor requires an interactive terminal.", file=sys.stderr)
        return 1
    try:
        curses.wrapper(Monitor(args.job_id).run)
    except KeyboardInterrupt:
        pass
    except curses.error as error:
        print(f"Could not initialize the terminal monitor: {error}", file=sys.stderr)
        return 1
    return 0
