"""Interactive agent commands and conversation API operations."""

import argparse
import json
import sys
from time import sleep
from urllib.parse import urlencode

from .agents_client import request, segment, stream_turn
from .cloud.api import CloudAPIError

_BACKEND_HINT = "Check the server backend with simpletuner agents config show."


def session_path(session):
    return f"/interact/{segment(session)}"


def history(session):
    return request("GET", session_path(session))


def change_history(session, operation, index, revision, content=None):
    data = {"operation": operation, "index": index, "revision": revision}
    if content is not None:
        data["content"] = content
    return request("PATCH", session_path(session), data)


def cancel_wait(session, revision=None):
    query = "?" + urlencode({"revision": revision}) if revision else ""
    return request("DELETE", session_path(session) + "/wait" + query)


def browse_form(session, form_id, field, path=None, cursor=None):
    query = {"field_id": field}
    if path is not None:
        query["path"] = path
    if cursor is not None:
        query["cursor"] = cursor
    return request("GET", f"{session_path(session)}/forms/{segment(form_id)}/browse?{urlencode(query)}")


def turn_payload(*, session=None, revision=None, environment=None, template=None, include_datasets=False):
    payload = {"include_datasets": include_datasets}
    for field, value in {
        "session_id": session,
        "revision": revision,
        "environment": environment,
        "template_id": template,
    }.items():
        if value is not None:
            payload[field] = value
    return payload


def json_object(value):
    try:
        data = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object")
    return data


def add_interact_parser(subparsers):
    parser = subparsers.add_parser("interact", help="Chat with agents and manage saved conversations")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prompt", help="Send a message, or supply replacement text for --edit")
    source.add_argument("--stdin", action="store_true", help="Read the message or replacement text from stdin")
    source.add_argument(
        "--form-response", type=json_object, metavar="JSON", help='Submit {"form_id": "...", "values": {...}}'
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metadata", action="store_true", help="List the backend and available templates")
    mode.add_argument("--sessions", action="store_true", help="List saved conversations")
    mode.add_argument("--history", action="store_true", help="Show the conversation with message indices")
    mode.add_argument("--rename", metavar="TITLE", help="Rename the conversation")
    mode.add_argument("--edit", type=int, metavar="INDEX", help="Replace a message without removing subsequent messages")
    mode.add_argument("--rewind", type=int, metavar="INDEX", help="Remove messages after this index")
    mode.add_argument("--cancel-wait", action="store_true", help="Stop listening for a training event")
    mode.add_argument("--wait", action="store_true", help="Wait for a suspended conversation to resume")
    mode.add_argument("--browse", metavar="FIELD", help="Browse an authorized dataset path field")
    parser.add_argument("--form-id", help="Pending form ID for --browse")
    parser.add_argument("--path", help="Dataset path for --browse")
    parser.add_argument("--cursor", help="Page cursor for --browse")
    parser.add_argument("--session", "--session-id", dest="session", help="Resume or manage a saved conversation")
    parser.add_argument("--revision", help="Require this conversation revision")
    parser.add_argument("--template", "--template-id", dest="template", help="Template for a new conversation")
    parser.add_argument("--env", "--environment", dest="environment", help="Saved training environment")
    parser.add_argument("--include-datasets", action="store_true", help="Include authorized dataset context")
    parser.add_argument(
        "--unsaved-edits", action="store_true", help="Mark an environment as having unsaved edits (single turn)"
    )
    parser.add_argument("--switch-result", type=json_object, metavar="JSON", help="Report a completed client-side switch")
    parser.add_argument("--parameter-search-result", type=json_object, metavar="JSON", help="Report a client-side lookup")
    parser.add_argument("--json", action="store_true", help="Write one JSON result to stdout")
    parser.set_defaults(func=cmd_interact)
    return parser


def action_lines(action):
    kind = action["type"]
    if kind == "request_form":
        lines = [f"Form: {action['title']} ({action['form_id']})"]
        for field in action["fields"]:
            label = field["label"]
            code = field["id"]
            options = field.get("options")
            requirement = "required" if field["required"] else "optional"
            line = f"  {label} [{code}; {field['type']}; {requirement}]"
            if options:
                line += " " + " / ".join(options)
            lines.append(line)
        return lines
    if kind == "switch_environment":
        return [f"Suggested training environment: {action['environment']}"]
    if kind == "parameter_search":
        return [f"Suggested parameter search: {action['query']}"]
    return [f"Action: {json.dumps(action, ensure_ascii=False)}"]


def wait_line(wait):
    return f"Waiting for {wait['event']} on {wait['job_id']}"


def history_text(data):
    lines = []
    if data.get("title"):
        lines.append(data["title"])
    for index, message in enumerate(data["messages"]):
        lines.append(f"[{index}] {message['role']}: {message['content']}")
        if action := message.get("action"):
            lines.extend(action_lines(action))
    if wait := data.get("wait"):
        lines.append(wait_line(wait))
    lines.append(f"Revision: {data['revision']}")
    return "\n".join(lines)


def _output(data, as_json):
    if as_json:
        print(json.dumps(data, ensure_ascii=False))
    elif data is None:
        print("Conversation renamed.")
    elif "reply" in data:
        print(data["reply"])
        if action := data.get("action"):
            print(*action_lines(action), sep="\n")
        if wait := data.get("wait"):
            print(wait_line(wait))
        print(f"Session: {data['session_id']}  Revision: {data['revision']}", file=sys.stderr)
    elif "messages" in data:
        print(history_text(data))
    elif "sessions" in data:
        for item in data["sessions"]:
            print(f"{item['id']}  {item['title']}")
        if not data["sessions"]:
            print("No saved conversations.")
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False))


def _read_message(args, *, implicit=False):
    if args.prompt is not None:
        return args.prompt.strip()
    if args.stdin or (implicit and not sys.stdin.isatty()):
        return sys.stdin.read().strip()
    return None


def _command(args):
    session = args.session
    mutation = args.rename is not None or args.edit is not None or args.rewind is not None or args.cancel_wait
    direct = mutation or args.history or args.wait or args.browse is not None
    listing = args.metadata or args.sessions
    has_source = args.prompt is not None or args.stdin or args.form_response is not None
    if (listing or direct) and has_source and (args.edit is None or args.form_response is not None):
        raise ValueError("A message or form response cannot be combined with this operation.")
    if args.unsaved_edits and (listing or direct or not args.environment):
        raise ValueError("--unsaved-edits requires --env and a single message or form response.")
    if listing:
        return request("GET", "/interact" if args.metadata else "/interact/sessions")
    if direct:
        if not session:
            raise ValueError("This operation requires --session ID.")
        if args.history:
            return history(session)
        if args.rename is not None:
            request("PUT", session_path(session) + "/title", {"title": args.rename})
            return None
        if args.browse is not None:
            if not args.form_id:
                raise ValueError("--browse requires --form-id.")
            return browse_form(session, args.form_id, args.browse, args.path, args.cursor)
        if args.cancel_wait:
            return cancel_wait(session, args.revision or history(session)["revision"])
        if args.wait:
            result = history(session)
            if wait := result.get("wait"):
                print(wait_line(wait), file=sys.stderr, flush=True)
            while result.get("wait"):
                sleep(2)
                result = history(session)
            return result
        revision = args.revision or history(session)["revision"]
        if args.edit is not None:
            content = _read_message(args, implicit=True)
            if not content:
                raise ValueError("--edit requires replacement text via --prompt or stdin.")
            return change_history(session, "edit", args.edit, revision, content)
        return change_history(session, "rewind", args.rewind, revision)

    if args.include_datasets and not args.environment:
        raise ValueError("--include-datasets requires --env.")
    if args.revision and not session:
        raise ValueError("--revision requires --session.")
    if args.form_response is not None:
        if not session:
            raise ValueError("--form-response requires --session.")
        source = {"form_response": args.form_response}
    else:
        message = _read_message(args, implicit=True)
        if message is None and sys.stdout.isatty() and not args.json:
            if args.unsaved_edits:
                raise ValueError("--unsaved-edits is for a single turn. Supply --prompt, --stdin, or --form-response.")
            from .agents_tui import run_chat

            return run_chat(args)
        if not message:
            raise ValueError("Supply --prompt TEXT or pipe a message on stdin. Open a terminal to start interactive chat.")
        source = {"message": message}
    payload = turn_payload(
        session=session,
        revision=args.revision,
        environment=args.environment,
        template=args.template,
        include_datasets=args.include_datasets,
    )
    if args.unsaved_edits:
        payload["unsaved_edits"] = True
    for key in ("switch_result", "parameter_search_result"):
        if (value := getattr(args, key)) is not None:
            payload[key] = value
    return stream_turn({**payload, **source}, lambda status: print(status, file=sys.stderr, flush=True))


def cmd_interact(args):
    try:
        result = _command(args)
        if isinstance(result, int):
            return result
        _output(result, args.json)
        return 0
    except (CloudAPIError, ValueError) as exc:
        print(f"Agent interaction failed: {exc}", file=sys.stderr)
        if isinstance(exc, CloudAPIError) and exc.status == 409 and "agent tool" in str(exc):
            print(_BACKEND_HINT, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
