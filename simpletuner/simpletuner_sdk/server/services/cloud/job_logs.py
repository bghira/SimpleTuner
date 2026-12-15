"""Job log fetching and parsing utilities.

Handles fetching logs from cloud providers and local jobs,
and parsing training progress from log content.
"""

from __future__ import annotations

import glob
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

from simpletuner.helpers.utils.log_text import strip_ansi
from simpletuner.worker_protocol import WORKER_LOG_TAIL_SIZE

from .base import JobType
from .credential_resolver import get_replicate_job_auth
from .external_ids import get_external_job_id
from .factory import ProviderFactory

if TYPE_CHECKING:
    from .base import UnifiedJob

logger = logging.getLogger(__name__)

_WORKER_LOG_BREAK = re.compile(r"\r\n?|\n")
_TRAINING_PROGRESS = re.compile(r"^(Epoch \d+/\d+,? Steps:)\s*\d+%\|[^|]*\|\s*(\d+/\d+)\s*\[")
_TRACEBACK_AFTER_PROGRESS = re.compile(r"\]\s*(?=(?:\[rank\s*\d+\]:\s*)?Traceback \(most recent call last\):)", re.I)


@dataclass
class InlineProgress:
    """Compact progress info for job list display."""

    job_id: str
    stage: Optional[str] = None
    last_log: Optional[str] = None
    progress: Optional[float] = None


def parse_training_stage(lines: List[str]) -> Tuple[Optional[str], Optional[float]]:
    """Parse log lines to extract training stage and progress.

    Args:
        lines: Log lines to parse (searches in reverse for efficiency)

    Returns:
        Tuple of (stage_name, progress_percent)
    """
    stage = "Training"
    progress = None

    for line in reversed(lines[-50:]):
        line_lower = line.lower()

        if "preprocessing" in line_lower or "loading" in line_lower:
            stage = "Preprocessing"
            break
        elif "warming up" in line_lower or "warmup" in line_lower:
            stage = "Warmup"
            break
        elif "saving checkpoint" in line_lower or "checkpoint" in line_lower:
            stage = "Saving checkpoint"
            break
        elif "validat" in line_lower:
            stage = "Validation"
            break
        elif "epoch" in line_lower or "step" in line_lower:
            stage = "Training"
            step_match = re.search(r"step\s+(\d+)[/\s]+(\d+)", line_lower)
            if step_match:
                current, total = int(step_match.group(1)), int(step_match.group(2))
                if total > 0:
                    progress = round((current / total) * 100, 1)
                break

            epoch_match = re.search(r"epoch\s+(\d+)[/\s]+(\d+)", line_lower)
            if epoch_match:
                current, total = int(epoch_match.group(1)), int(epoch_match.group(2))
                if total > 0:
                    progress = round((current / total) * 100, 1)
                break

    return stage, progress


async def fetch_job_logs(job: "UnifiedJob", max_bytes: int = 50000) -> str:
    """Fetch logs for a job.

    Args:
        job: The job to fetch logs for
        max_bytes: Maximum bytes to return for local and worker jobs

    Returns:
        Log content as a string
    """
    streams = await fetch_job_log_streams(job, max_bytes)
    return render_log_streams(streams)


async def fetch_job_log_streams(job: "UnifiedJob", max_bytes: int = 50000) -> dict[str, str]:
    """Return independently rolling snapshots, keyed by source within the job."""
    if job.provider == "kubeflow":
        from ..kubeflow_job_service import get_kubeflow_job_service

        service = get_kubeflow_job_service()
        logs = await service.get_logs(job) if service else "(Kubeflow service is unavailable)"
        return {"": logs}
    if job.provider == "worker":
        from .storage.job_repository import get_job_repository

        log_tails = await get_job_repository().get_worker_log_tails(job.job_id)
        if not log_tails:
            return {"": "(No logs received from the remote worker)"}
        lead = (job.metadata or {}).get("worker_id")
        if lead and "" in log_tails:
            log_tails.setdefault(lead, log_tails.pop(""))
        return {source: _format_worker_log_tail(tail, max_bytes) for source, tail in log_tails.items()}
    if job.job_type == JobType.CLOUD and job.provider:
        return {"": await _fetch_cloud_logs(job)}
    if job.job_type == JobType.LOCAL:
        return {"": _fetch_local_logs(job, max_bytes)}
    return {}


def render_log_streams(streams: dict[str, str]) -> str:
    if len(streams) == 1:
        return next(iter(streams.values()))
    return "\n".join(f"===== {source} =====\n{text.rstrip()}" for source, text in streams.items())


def _format_worker_log_tail(log_tail: str, max_bytes: int) -> str:
    return "\n".join(worker_log_lines(log_tail)).encode("utf-8")[-max_bytes:].decode("utf-8", errors="ignore")


def worker_log_lines(log_tail: str, *, include_progress: bool = True) -> list[str]:
    """Clean worker output and collapse repeated progress redraws."""
    frames = _WORKER_LOG_BREAK.split(log_tail)
    if len(log_tail) >= WORKER_LOG_TAIL_SIZE and len(frames) > 1:
        # The tail can start inside a line or an ANSI escape.
        frames = frames[1:]

    lines = []
    previous_step = None
    for frame in frames:
        line = strip_ansi(frame)
        if line != frame and not line.strip():
            continue
        match = _TRAINING_PROGRESS.match(line)
        if match and not include_progress:
            traceback_start = _TRACEBACK_AFTER_PROGRESS.search(line, match.end())
            if traceback_start is None:
                continue
            line = line[traceback_start.end() :]
            match = None
        step = match.groups() if match else None
        if step is not None and step == previous_step:
            lines[-1] = line
        else:
            lines.append(line)
        previous_step = step

    return lines


async def _fetch_cloud_logs(job: "UnifiedJob") -> str:
    """Fetch logs from cloud provider."""
    try:
        client = ProviderFactory.get_provider(job.provider)
        external_id = get_external_job_id(job)
        if not external_id:
            return "(Job has not reached the provider yet)"
        return await client.get_job_logs(external_id, **(await get_replicate_job_auth(job)))
    except ValueError:
        return f"(Unknown provider: {job.provider})"
    except Exception as exc:
        logger.error("Error fetching logs for cloud job %s: %s", job.job_id, exc)
        return f"(Error fetching logs: {exc})"


def _runtime_log_paths(runtime: Path, job_id: str) -> list[Path]:
    if not runtime.is_dir() or runtime.is_symlink() or Path(job_id).name != job_id:
        return []
    return [
        directory / "stdout.log"
        for directory in runtime.glob(glob.escape(f"trainer_{job_id}_") + "*")
        if not directory.is_symlink() and (directory / "stdout.log").is_file()
    ]


def clear_local_job_logs(job: UnifiedJob) -> None:
    """Unlink per-job trainer stdout. Worker log tails cascade with the job row."""
    if job.job_type != JobType.LOCAL or job.provider not in (None, "local"):
        return
    from simpletuner.simpletuner_sdk import process_keeper

    directories = {Path(tempfile.gettempdir())}
    if job.output_url:
        directories.add(Path(job.output_url) / ".simpletuner_runtime")
    if runtime := os.environ.get("SIMPLETUNER_RUNTIME_DIR"):
        directories.add(Path(runtime).expanduser())
    for directory in directories:
        for path in _runtime_log_paths(directory, job.job_id):
            # mkdtemp appends eight characters. A longer suffix can belong to a different job with the same prefix.
            suffix = path.parent.name.removeprefix(f"trainer_{job.job_id}_")
            if re.fullmatch(r"[a-z0-9_]{8}", suffix):
                path.unlink(missing_ok=True)
    if tracked := process_keeper.get_process_log_file(job.job_id):
        Path(tracked).unlink(missing_ok=True)


def _find_log_path(output_dir: str, job_id: str) -> Optional[str]:
    """Use exact trainer stdout when the output directory has per-job logs."""
    runtime = Path(output_dir) / ".simpletuner_runtime"
    matches = _runtime_log_paths(runtime, job_id)
    if matches:
        return str(max(matches, key=os.path.getmtime))
    legacy_path = os.path.join(output_dir, "debug.log")
    return legacy_path if not runtime.is_dir() and os.path.isfile(legacy_path) else None


def _is_captionflow_job(job: "UnifiedJob") -> bool:
    metadata = getattr(job, "metadata", None) or {}
    return getattr(job, "provider", None) == "captionflow" or metadata.get("handler") == "captionflow"


def _captionflow_log_paths(output_dir: str) -> List[str]:
    logs_dir = os.path.join(output_dir, "logs")
    if not os.path.isdir(logs_dir):
        return []

    paths = []
    orchestrator = os.path.join(logs_dir, "orchestrator.log")
    if os.path.exists(orchestrator):
        paths.append(orchestrator)

    paths.extend(sorted(glob.glob(os.path.join(logs_dir, "worker-*.log"))))
    return paths


def _local_log_path(job: UnifiedJob) -> str | None:
    from simpletuner.simpletuner_sdk import process_keeper

    if job.output_url:
        if _is_captionflow_job(job):
            paths = _captionflow_log_paths(job.output_url)
            if paths:
                return max(paths, key=os.path.getmtime)
        elif path := _find_log_path(job.output_url, job.job_id):
            return path
    return process_keeper.get_process_log_file(job.job_id)


def _read_tail(path: str, max_bytes: int) -> str:
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        if size > max_bytes:
            f.seek(-max_bytes, 2)
            f.readline()
        else:
            f.seek(0)
        return f.read().decode("utf-8", errors="replace")


def _fetch_captionflow_logs(output_dir: str, max_bytes: int) -> str:
    paths = _captionflow_log_paths(output_dir)
    if not paths:
        return "(CaptionFlow log file not found)"

    per_file_bytes = max(4096, max_bytes // max(1, len(paths)))
    sections = []
    for path in paths:
        try:
            content = _read_tail(path, per_file_bytes).strip()
        except Exception as exc:
            content = f"(Error reading log file: {exc})"
        label = os.path.relpath(path, output_dir)
        sections.append(f"===== {label} =====\n{content}")
    return "\n\n".join(sections)


def _fetch_local_logs(job: "UnifiedJob", max_bytes: int = 50000) -> str:
    """Fetch logs from local job output directory."""
    output_dir = job.output_url
    if output_dir and _is_captionflow_job(job):
        return _fetch_captionflow_logs(output_dir, max_bytes)

    log_path = _local_log_path(job)
    if not log_path:
        if not output_dir:
            return "(No output directory recorded)"
        # Check if the runtime directory exists at all
        runtime_dir = os.path.join(output_dir, ".simpletuner_runtime")
        if os.path.isdir(runtime_dir):
            # Runtime dir exists but no matching job - job may have been cancelled early
            return f"(No log file found for job {job.job_id} - job may have been cancelled before training started)"
        return "(Log file not found - no training output directory exists)"

    try:
        return strip_ansi(_read_tail(log_path, max_bytes))
    except Exception as exc:
        return f"(Error reading log file: {exc})"


async def get_inline_progress(job: "UnifiedJob") -> InlineProgress:
    """Get compact inline progress for job list display.

    Args:
        job: The job to get progress for

    Returns:
        InlineProgress with stage, last log line, and progress percentage
    """
    from .base import CloudJobStatus

    result = InlineProgress(job_id=job.job_id)

    if job.status != CloudJobStatus.RUNNING.value:
        return result

    if job.job_type == JobType.CLOUD and job.provider:
        try:
            client = ProviderFactory.get_provider(job.provider)
            external_id = get_external_job_id(job)
            if not external_id:
                return result
            logs = await client.get_job_logs(external_id, **(await get_replicate_job_auth(job)))
            if logs:
                lines = logs.strip().split("\n")
                if lines:
                    result.last_log = _truncate_line(lines[-1])
                    result.stage, result.progress = parse_training_stage(lines)
        except Exception as exc:
            logger.debug("Error fetching inline progress for %s: %s", job.job_id, exc)

    elif job.job_type == JobType.LOCAL:
        output_dir = job.output_url
        if output_dir:
            log_path = None
            if _is_captionflow_job(job):
                paths = _captionflow_log_paths(output_dir)
                if paths:
                    log_path = max(paths, key=os.path.getmtime)
            else:
                log_path = _find_log_path(output_dir, job.job_id)
            if log_path:
                try:
                    with open(log_path, "rb") as f:
                        f.seek(0, 2)
                        size = f.tell()
                        read_size = min(2048, size)
                        f.seek(-read_size, 2)
                        content = f.read().decode("utf-8", errors="replace")
                        lines = content.strip().split("\n")
                        if lines:
                            result.last_log = _truncate_line(lines[-1])
                            result.stage, result.progress = parse_training_stage(lines)
                except Exception as exc:
                    logger.debug("Error reading inline progress for local job %s: %s", job.job_id, exc)

    return result


def _truncate_line(line: str, max_length: int = 80) -> str:
    """Truncate a line for display."""
    line = line.strip()
    if len(line) > max_length:
        return line[: max_length - 3] + "..."
    return line


async def stream_local_logs(job: "UnifiedJob", poll_interval: float = 0.5):
    """Stream log lines from a local job as an async generator.

    Yields new lines as they appear in the log file, similar to `tail -f`.

    Args:
        job: The job to stream logs for
        poll_interval: How often to check for new content (seconds)

    Yields:
        Log lines as they appear
    """
    import asyncio

    log_path = _local_log_path(job)
    if not log_path and not job.output_url:
        yield "(No output directory recorded)"
        return

    # Wait for log file to appear (up to 30 seconds)
    wait_time = 0
    while not log_path and wait_time < 30:
        await asyncio.sleep(1)
        wait_time += 1
        log_path = _local_log_path(job)

    if not log_path:
        yield "(Log file not found)"
        return

    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            # Start from beginning and stream all content
            while True:
                line = f.readline()
                if line:
                    yield line.rstrip("\n\r")
                else:
                    # No new content, wait and check again
                    await asyncio.sleep(poll_interval)

                    # Check if file was rotated/replaced
                    new_path = _local_log_path(job)
                    if new_path and new_path != log_path:
                        # File changed, reopen
                        break

    except Exception as exc:
        yield f"(Error reading log file: {exc})"
