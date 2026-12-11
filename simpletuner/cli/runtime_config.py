"""Inspect and update a managed trainer without editing its saved environment."""

import json
import math
import time
from urllib.parse import quote
from uuid import uuid4

from .cloud.api import CloudAPIError, cloud_api_request


def add_parser(commands):
    config = commands.add_parser("config", help="Inspect or change a running trainer's settings")
    actions = config.add_subparsers(dest="config_action", required=True)
    for action in ("list", "get", "set", "history"):
        parser = actions.add_parser(action)
        parser.add_argument("job_id")
        parser.add_argument("--format", choices=["text", "json"], default="text")
        if action == "get":
            parser.add_argument("setting")
        elif action == "set":
            parser.add_argument("changes", nargs="+", metavar="KEY=VALUE")
            parser.add_argument("--dry-run", action="store_true")
            parser.add_argument("--no-wait", action="store_true")
            parser.add_argument("--timeout", type=float, default=60)
        elif action == "history":
            parser.add_argument("--request-id")


def _changes(args):
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Timeout must be positive")
    changes = {}
    for assignment in args.changes:
        key, sep, value = assignment.partition("=")
        if not key or not sep or key in changes:
            raise ValueError("Use distinct KEY=VALUE assignments")
        try:
            number = json.loads(value)
        except ValueError:
            raise ValueError(f"{key} requires a number") from None
        if type(number) not in (int, float) or (isinstance(number, float) and not math.isfinite(number)):
            raise ValueError(f"{key} requires a finite number")
        changes[key] = number
    return changes


def _call(args):
    path = f"/api/training/jobs/{quote(args.job_id, safe='')}/runtime-config"
    if args.config_action == "history":
        suffix = "/" + quote(args.request_id, safe="") if args.request_id else ""
        return cloud_api_request("GET", path + "/changes" + suffix, raise_errors=True)
    if args.config_action == "set":
        changes = _changes(args)
    snapshot = cloud_api_request("GET", path, raise_errors=True)
    if args.config_action == "list":
        return snapshot
    if args.config_action == "get":
        for name, setting in snapshot["settings"].items():
            if args.setting in (name, setting.get("alias")):
                return dict(snapshot, settings={name: setting})
        raise ValueError("Setting unavailable for this job")
    request_id = str(uuid4())
    payload = dict(
        request_id=request_id,
        execution_id=snapshot["execution_id"],
        expected_revision=snapshot["revision"],
        changes=changes,
        dry_run=args.dry_run,
    )
    deadline = time.monotonic() + args.timeout
    result = None
    try:
        result = cloud_api_request("PATCH", path, payload, timeout=args.timeout, raise_errors=True)
        while not args.no_wait and result["status"] == "queued":
            remaining = deadline - time.monotonic()
            time.sleep(max(0, min(0.25, remaining / 2)))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out")
            result = cloud_api_request("GET", f"{path}/changes/{request_id}", timeout=remaining, raise_errors=True)
        return result
    except (CloudAPIError, TimeoutError) as exc:
        if result is None and isinstance(exc, CloudAPIError) and exc.status in (400, 401, 403, 404, 409, 422):
            return dict(request_id=request_id, status="rejected", error=str(exc))
        reason = str(exc) or "Timed out"
        return dict(request_id=request_id, status="unknown", error=f"{reason}. Check history for this request ID.")


def _display(result):
    if "settings" in result:
        print(f"Revision {result['revision']} — changes apply at a synchronized step")
        for name, setting in result["settings"].items():
            print(f"{name:<32} {str(setting['value']):<12} {setting['type']}  {setting['constraint']}")
        return
    for entry in result if isinstance(result, list) else [result]:
        details = []
        if "revision" in entry:
            details.append(f"revision {entry['revision']}")
        if "global_step" in entry:
            details.append(f"step {entry['global_step']}")
        print(entry["request_id"], entry["status"], *details)
        for name, change in entry.get("changes", {}).items():
            print(f"  {name}  {change['previous']} → {change['value']}")
        if entry.get("error"):
            print(entry["error"])


def run(args):
    try:
        result = _call(args)
    except (CloudAPIError, TimeoutError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}) if args.format == "json" else f"Error: {exc}")
        return 1
    if args.format == "json":
        print(json.dumps(result))
    else:
        _display(result)
    return int(args.config_action == "set" and result["status"] not in ("applied", "validated", "queued"))
