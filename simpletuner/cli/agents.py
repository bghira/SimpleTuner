"""Agents command group and autonomous run history."""

import sys
from urllib.parse import urlencode

from .agents_client import request, segment
from .cloud.api import CloudAPIError
from .common import print_json


def add_agents_parser(subparsers):
    from .agents_admin import add_admin_parsers
    from .agents_interact import add_interact_parser

    parser = subparsers.add_parser("agents", help="Configure agents, manage templates and chat with the orchestrator")
    parser.set_defaults(func=lambda _: parser.print_help())
    actions = parser.add_subparsers(title="Agent commands")
    add_admin_parsers(actions)
    add_interact_parser(actions)
    runs = actions.add_parser("runs", help="Start or inspect autonomous agent runs")
    commands = runs.add_subparsers(dest="run_action", required=True)
    commands.add_parser("list", help="List recent runs and unread failures")
    jobs = commands.add_parser("jobs", help="List training jobs in an environment")
    jobs.add_argument("--env", required=True, metavar="ENVIRONMENT")
    start = commands.add_parser("start", help="Run a template against a training job")
    start.add_argument("--template", required=True, metavar="ID")
    start.add_argument("--job", required=True, metavar="ID")
    show = commands.add_parser("show", help="Show a run and its outcome")
    show.add_argument("id")
    log = commands.add_parser("log", help="Print the retained CLI transcript")
    log.add_argument("id")
    ack = commands.add_parser("acknowledge", help="Mark a specific failure as seen")
    ack.add_argument("id")
    ack.add_argument("--version", required=True, help="failure_version from runs show")
    runs.set_defaults(func=cmd_runs)


def dispatch(args):
    try:
        result = args.func(args)
        return 0 if result is None else result
    except KeyboardInterrupt:
        return 130
    except (CloudAPIError, ValueError, OSError) as exc:
        print(f"Agents: {exc}", file=sys.stderr)
        if isinstance(exc, CloudAPIError) and exc.status in (401, 403):
            print("Remote agent access requires an administrator API key in SIMPLETUNER_API_KEY.", file=sys.stderr)
        return 1


def cmd_runs(args):
    action = args.run_action
    if action == "list":
        print_json(request("GET", "/runs"))
    elif action == "jobs":
        print_json(request("GET", "/training-jobs?" + urlencode({"environment": args.env})))
    elif action == "start":
        print_json(request("POST", "/runs", {"template_id": args.template, "job_id": args.job}))
    else:
        path = f"/runs/{segment(args.id)}"
        if action == "show":
            print_json(request("GET", path))
        elif action == "acknowledge":
            request("POST", path + "/acknowledge", {"version": args.version})
        elif action == "log":
            after = 0
            while True:
                result = request("GET", f"{path}/log?after={after}&limit=64")
                if result["retention"] != "retained":
                    print(f"Session log: {result['retention']}", file=sys.stderr)
                    return 1
                sys.stdout.write(result["text"])
                if not result["has_more"]:
                    break
                after = result["cursor"]
    return 0
