"""Configuration and prompt template commands for SimpleTuner agents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agents_client import request, segment

_CONFIG_OPTIONS = {
    "enabled": {"action": argparse.BooleanOptionalAction},
    "backend": {"choices": ("codex", "claude", "gemini", "opencode", "ollama", "custom")},
    "model": {},
    "max_context_tokens": {"type": int},
    "instruction_dirs": {"help": "Colon-separated directories on the server"},
    "binary": {"help": "Executable for the custom backend"},
    "arguments": {"help": "Argument string for the custom backend"},
    "api_url": {"help": "Server origin made available to agent prompts"},
    "log_retention_jobs": {"type": int},
}
_LAUNCHER_OPTIONS = {
    "visible": {"action": argparse.BooleanOptionalAction},
    "destination": {"choices": ("floating", "interact")},
}
_TRIGGER_OPTIONS = {
    "enabled": {"action": argparse.BooleanOptionalAction},
    "events": {},
    "threshold": {"type": int, "help": "Trigger every N matching events"},
}
_TEMPLATE_OPTIONS = {
    "name": {},
    "description": {},
    "builtin": {"action": argparse.BooleanOptionalAction},
    **_TRIGGER_OPTIONS,
}
_TEMPLATE_FIELDS = (*_TEMPLATE_OPTIONS, "prompt")


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def _select(data, fields):
    return {key: data[key] for key in fields if key in data}


def _update(path, fields, changes):
    payload = {**_select(request("GET", path), fields), **changes}
    return request("PUT", path, payload)


def _config_show(_args):
    print(_json(request("GET", "/config")))


def _config_set(args):
    changes = _select(vars(args), _CONFIG_OPTIONS)
    if not changes:
        raise ValueError("Specify at least one configuration setting to change")
    print(_json(_update("/config", _CONFIG_OPTIONS, changes)))


def _launcher(args):
    changes = _select(vars(args), _LAUNCHER_OPTIONS)
    result = _update("/launcher", _LAUNCHER_OPTIONS, changes) if changes else request("GET", "/launcher")
    print(_json(result))


def _models(args):
    result = request("GET", "/ollama/models")
    if args.format == "json":
        print(_json(result))
    else:
        for model in result["models"]:
            print(model)


def _template(template_id):
    for item in request("GET", "/templates")["templates"]:
        if item["id"] == template_id:
            return item
    raise ValueError(f"Template not found: {template_id}")


def _template_list(args):
    result = request("GET", "/templates")
    if args.format == "json":
        print(_json(result))
    else:
        for item in result["templates"]:
            print(f'{item["id"]}\t{item["name"]}')


def _template_show(args):
    print(_json(_template(args.id)))


def _template_export(args):
    data = _json(_template(args.id)) + "\n"
    if args.output is None:
        print(data, end="")
    else:
        args.output.write_text(data, encoding="utf-8")


def _template_file(args):
    content = args.file.read_text(encoding="utf-8")
    input_format = args.input_format or ("json" if args.file.suffix.lower() == ".json" else "text")
    if input_format == "text":
        return {"prompt": content}
    payload = json.loads(content)
    if not isinstance(payload, dict):
        raise ValueError("Template JSON must contain an object")
    payload.pop("id", None)
    return payload


def _template_save(args):
    payload = {**_template_file(args), **_select(vars(args), _TEMPLATE_OPTIONS)}
    if args.id is None:
        if not payload.get("name"):
            raise ValueError("Specify --name or include a name in the template JSON")
        result = request("POST", "/templates", payload)
    else:
        existing = _select(_template(args.id), _TEMPLATE_FIELDS)
        result = request("PUT", f"/templates/{segment(args.id)}", {**existing, **payload})
    print(_json(result))


def _template_triggers(args):
    changes = _select(vars(args), _TRIGGER_OPTIONS)
    existing = _select(_template(args.id), _TEMPLATE_FIELDS)
    if not changes:
        print(_json(_select(existing, _TRIGGER_OPTIONS)))
        return
    path = f"/templates/{segment(args.id)}"
    updated = {**existing, **changes}
    if "events" not in changes and existing["events"] == ["job.failed"]:
        result = request("PATCH", f"{path}/failure-trigger", _select(updated, ("enabled", "threshold")))
    else:
        result = request("PUT", path, updated)
    print(_json(result))


def _template_delete(args):
    print(_json(request("DELETE", f"/templates/{segment(args.id)}")))


def _template_render(args):
    payload = {"environment": args.env}
    if args.job is not None:
        payload["job_id"] = args.job
    result = request("POST", f"/templates/{segment(args.id)}/render", payload)
    print(_json(result) if args.format == "json" else result["prompt"])


def _flags(parser, fields):
    for key, options in fields.items():
        if key == "events":
            event = parser.add_mutually_exclusive_group()
            event.add_argument("--event", dest="events", action="append", default=argparse.SUPPRESS)
            event.add_argument("--clear-events", dest="events", action="store_const", const=[], default=argparse.SUPPRESS)
        else:
            parser.add_argument("--" + key.replace("_", "-"), default=argparse.SUPPRESS, **options)


def _format(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--format", choices=("text", "json"), default="text")
    group.add_argument("--json", dest="format", action="store_const", const="json")


def _command(subparsers, name, help_text, func, **kwargs):
    parser = subparsers.add_parser(name, help=help_text, **kwargs)
    parser.set_defaults(func=func)
    return parser


def add_admin_parsers(subparsers):
    config = subparsers.add_parser("config", help="Manage agent configuration").add_subparsers(required=True)
    _command(config, "show", "Show agent settings and backend availability", _config_show, aliases=["get"])
    config_set = _command(config, "set", "Update agent settings", _config_set)
    _flags(config_set, {key: value for key, value in _CONFIG_OPTIONS.items() if key != "max_context_tokens"})
    context = config_set.add_mutually_exclusive_group()
    _flags(context, {"max_context_tokens": _CONFIG_OPTIONS["max_context_tokens"]})
    context.add_argument(
        "--auto-context-tokens",
        dest="max_context_tokens",
        action="store_const",
        const=None,
        default=argparse.SUPPRESS,
        help="Use the backend's context window instead of setting a limit",
    )
    _format(_command(config, "models", "List models from the server's Ollama instance", _models))
    _flags(_command(config, "launcher", "Show or update chat launcher preferences", _launcher), _LAUNCHER_OPTIONS)

    templates = subparsers.add_parser("templates", help="Manage agent prompt templates").add_subparsers(required=True)
    _format(_command(templates, "list", "List templates", _template_list))
    _command(templates, "show", "Show a template as JSON", _template_show).add_argument("id")
    export = _command(templates, "export", "Export a template as reusable JSON", _template_export)
    export.add_argument("id")
    export.add_argument("-o", "--output", type=Path, help="Write to this file instead of standard output")
    for name in ("create", "update"):
        save = _command(templates, name, f"{name.capitalize()} a template from a UTF-8 prompt or JSON file", _template_save)
        if name == "update":
            save.add_argument("id")
        else:
            save.set_defaults(id=None)
        save.add_argument("file", type=Path)
        save.add_argument(
            "--input-format", choices=("text", "json"), help="Override the format inferred from the file suffix"
        )
        _flags(save, _TEMPLATE_OPTIONS)
    triggers = _command(templates, "triggers", "Show or update automatic triggers for a template", _template_triggers)
    triggers.add_argument("id")
    _flags(triggers, _TRIGGER_OPTIONS)
    _command(templates, "delete", "Delete a custom template", _template_delete).add_argument("id")
    preview = _command(
        templates, "render", "Preview a template with server context without running an agent", _template_render
    )
    preview.add_argument("id")
    preview.add_argument("--env", required=True, help="Training environment name")
    preview.add_argument("--job", help="Training job ID")
    _format(preview)
