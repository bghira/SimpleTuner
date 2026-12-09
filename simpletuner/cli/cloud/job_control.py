"""Job-scoped requests shared by the terminal monitor and CLI commands."""

import time
from urllib.parse import quote, urlencode

from simpletuner.helpers.utils.log_text import new_log_lines

from .api import CloudAPIError, cloud_api_request

TERMINAL_STATES = {"completed", "failed", "cancelled"}


def job_path(job_id: str) -> str:
    return f"/api/cloud/jobs/{quote(job_id, safe='')}"


def cancel_job(job_id: str, **request_options) -> dict:
    return cloud_api_request("POST", f"{job_path(job_id)}/cancel", **request_options)


def queue_manual_action(job_id: str, action: str, **request_options) -> dict:
    targets = cloud_api_request("GET", "/api/training/control-targets", **request_options)
    target = next((item for item in targets if item["job_id"] == job_id and item["available"]), None)
    if target is None:
        raise CloudAPIError(f"Job {job_id} does not currently support {action}.")
    params = {"job_id": job_id}
    if target["worker_id"]:
        params["worker_id"] = target["worker_id"]
    return cloud_api_request("POST", f"/api/training/{action}/run?{urlencode(params)}", **request_options)


def cmd_manual_action(args) -> int:
    action = {"checkpoint": "checkpoint", "validate": "validation"}[args.jobs_action]
    try:
        result = queue_manual_action(args.job_id, action)
    except CloudAPIError as error:
        print(f"Error: {error}")
        return 1
    print(f"{args.job_id}  {result['message']}")
    return 0


def log_snapshot(job_id: str, **request_options) -> dict:
    return cloud_api_request("GET", f"{job_path(job_id)}/logs", **request_options)


def show_job_logs(job_id: str, follow: bool) -> int:
    if not follow:
        snapshot = log_snapshot(job_id)
        print(snapshot.get("logs") or "No logs available for this job.")
        return 0

    print(f"Following logs for job {job_id}... (Ctrl+C to stop)", flush=True)
    previous = {}
    try:
        while True:
            snapshot = log_snapshot(job_id)
            streams = snapshot["streams"]
            current = {source: logs.splitlines() for source, logs in streams.items()}
            for source, lines in current.items():
                suffix = new_log_lines(previous.get(source, []), lines)
                if suffix:
                    if source:
                        print(f"===== {source} =====")
                    print("\n".join(suffix), flush=True)

            status = snapshot["status"]
            if status in TERMINAL_STATES:
                print(f"\n--- Job {status} ---")
                return 0

            previous = current
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopped following logs.")
        return 0
