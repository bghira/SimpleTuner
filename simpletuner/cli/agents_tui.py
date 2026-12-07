"""A responsive terminal chat against the Agents Interact API."""

import curses
import json
import math
from queue import Empty, SimpleQueue
from threading import Thread
from time import monotonic

from wcwidth import clip, wcswidth

from .agents_client import list_environments, request, search_parameters, stream_turn
from .agents_interact import (
    _BACKEND_HINT,
    action_lines,
    browse_form,
    cancel_wait,
    change_history,
    history,
    session_path,
    turn_payload,
    wait_line,
)
from .cloud.api import CloudAPIError
from .monitor import _terminal_text, _wrap_terminal_rows

_HELP = (
    "/sessions · /open ID · /new · /reload · /rename TITLE",
    "/edit INDEX TEXT · /rewind INDEX · /cancel-wait",
    "/env NAME (empty clears) · /envs · /template ID · /templates · /datasets on|off",
    "/fill · /answer JSON · /browse FIELD [PATH] · /more · /switch · /lookup · /select INDEX",
    "PgUp/PgDn scroll · Up/Down previous input · /quit or Ctrl-C exit · // sends a leading slash",
)


class Chat:
    def __init__(self, args):
        self.session = args.session
        self.revision = args.revision
        self.environment = args.environment
        self.template = args.template
        self.datasets = args.include_datasets
        self.messages = []
        self.wait = None
        self.next_poll = 0
        self.title = None
        self.note = []
        self.status = "Type a message or /help."
        self.progress = SimpleQueue()
        self.pending = None
        self.form = None
        self.receipt = {}
        self.matches = []
        self.browse_page = None
        self.page_offset = 0
        self.input = ""
        self.cursor = 0
        self.previous = []
        self.previous_offset = 0
        self.minimum_revision = args.revision

    @property
    def action(self):
        return self.messages[-1].get("action") if self.messages else None

    def start(self, label, work, apply, *, quiet=False):
        if not quiet:
            self.status = label
        self.pending = (apply, quiet)

        def run():
            try:
                result = work()
            except Exception as exc:
                self.progress.put(("error", exc))
            else:
                self.progress.put(("done", result))

        Thread(target=run, daemon=True).start()

    def receive(self):
        changed = False
        while True:
            try:
                kind, value = self.progress.get_nowait()
            except Empty:
                return changed
            changed = True
            if kind == "progress":
                self.status = value
                continue
            apply, quiet = self.pending
            self.pending = None
            if kind == "error":
                self.status = str(value)
                if isinstance(value, CloudAPIError) and value.status == 409:
                    if "agent tool" in str(value):
                        self.show([_BACKEND_HINT])
                    else:
                        self.status += " Use /reload to refresh the conversation."
                continue
            if not quiet:
                self.status = "Ready."
            try:
                apply(value)
            except ValueError as exc:
                self.status = str(exc)

    def clear_action_state(self):
        self.receipt = {}
        self.matches = []
        self.form = None
        self.browse_page = None

    def load(self, data):
        if self.revision != data["revision"]:
            self.clear_action_state()
            self.note = []
            self.page_offset = 0
        self.revision = data["revision"]
        self.messages = data["messages"]
        self.title = data.get("title")
        self.template = data.get("template_id")
        self.wait = data.get("wait")
        self.next_poll = monotonic() + 2

    def open(self, session, *, quiet=False):
        def apply(data):
            self.session = session
            self.load(data)
            if self.minimum_revision is not None:
                if self.revision == self.minimum_revision:
                    self.minimum_revision = None
                else:
                    self.status = "Conversation changed. Use /reload to accept the latest revision."

        self.start("Loading conversation…", lambda: history(session), apply, quiet=quiet)

    def send(self, source):
        if self.minimum_revision and self.minimum_revision != self.revision:
            raise ValueError("Use /reload to accept the latest conversation revision.")
        payload = {
            **turn_payload(
                session=self.session,
                revision=self.revision,
                environment=self.environment,
                template=self.template if not self.session else None,
                include_datasets=self.datasets,
            ),
            **self.receipt,
            **source,
        }

        def apply(result):
            self.session = result["session_id"]
            self.revision = result["revision"]
            self.minimum_revision = None
            user = result["user_message"] if "form_response" in source else {"role": "user", "content": source["message"]}
            assistant = {"role": "assistant", "content": result["reply"], "action": result.get("action")}
            self.messages = [*self.messages, user, assistant][-result["retained_messages"] :]
            self.wait = result.get("wait")
            self.clear_action_state()
            self.note = []
            self.page_offset = 0
            self.next_poll = monotonic() + 2

        self.start(
            "Waiting for agent…",
            lambda: stream_turn(payload, lambda status: self.progress.put(("progress", status))),
            apply,
        )

    def form_action(self):
        action = self.action
        if not action or action["type"] != "request_form":
            raise ValueError("No form is pending.")
        return action

    def answer(self, values):
        action = self.form_action()
        if not isinstance(values, dict):
            raise ValueError("Provide a JSON object keyed by field ID.")
        self.send({"form_response": {"form_id": action["form_id"], "values": values}})

    def fill(self, text):
        action = self.form_action()
        index, values = self.form
        field = action["fields"][index]
        if not text and field["required"]:
            raise ValueError("This field is required.")
        if text:
            kind = field["type"]
            if kind == "number":
                try:
                    text = int(text)
                except ValueError:
                    text = float(text)
                if abs(text) > 1e308 or not math.isfinite(text):
                    raise ValueError("Enter a finite number.")
            elif kind == "select" and text not in field["options"]:
                raise ValueError("Enter one of the listed choices.")
            values[field["id"]] = text
        if index + 1 == len(action["fields"]):
            self.answer(values)
            self.form = None
        else:
            self.form = (index + 1, values)

    def show(self, lines):
        self.note = lines
        self.page_offset = 0

    def set_environment(self, name, *, suggested=False):
        if not name:
            self.environment = None
            self.datasets = False
            self.receipt.pop("switch_result", None)
            self.status = "Environment cleared."
            return
        previous = self.environment

        def apply(data):
            available = name in {item["name"] for item in data["configs"]}
            outcome = "unavailable"
            if available:
                self.environment = name
                outcome = "already_active" if previous == name else "switched"
                self.status = f"Chat environment: {name}"
            else:
                self.status = f"Saved environment not found: {name}"
            if suggested:
                self.receipt["switch_result"] = {
                    "requested": name,
                    "active": self.environment,
                    "outcome": outcome,
                }
            else:
                self.receipt.pop("switch_result", None)

        self.start("Checking saved environments…", list_environments, apply)

    @staticmethod
    def field_line(field):
        name = field.get("arg_name") or field["name"]
        return f"{name}  {field.get('ui_label') or ''}  {field.get('tab') or ''}".strip()

    def select_field(self, index):
        field = self.matches[index]
        self.receipt["parameter_search_result"] = {"query": self.action["query"], "outcome": "selected"}
        lines = [f"Selected {self.field_line(field)}"]
        if field.get("help_text"):
            lines.append(field["help_text"])
        self.show(lines)

    def lookup(self):
        action = self.action
        if not action or action["type"] != "parameter_search":
            raise ValueError("No parameter lookup was requested.")
        query = action["query"]

        def work():
            try:
                return search_parameters(query), None
            except CloudAPIError as exc:
                return None, str(exc)

        def apply(result):
            data, error = result
            self.matches = data["results"] if data else []
            if error:
                self.receipt["parameter_search_result"] = {"query": query, "outcome": "unavailable"}
                self.show([error])
            elif not self.matches:
                self.receipt["parameter_search_result"] = {"query": query, "outcome": "none"}
                self.show([f"No matching parameters for {query}."])
            elif len(self.matches) == 1:
                self.select_field(0)
            else:
                self.receipt["parameter_search_result"] = {"query": query, "outcome": "multiple"}
                self.show(
                    ["Matching parameters. Use /select INDEX to select one."]
                    + [f"[{index}] {self.field_line(item)}" for index, item in enumerate(self.matches)]
                )

        self.start("Looking up parameters…", work, apply)

    def browse(self, field=None, path=None):
        action = self.form_action()
        if field is None:
            if not self.browse_page or not self.browse_page[2]:
                raise ValueError("No additional results.")
            field, path, cursor = self.browse_page
        else:
            cursor = None

        def apply(data):
            self.browse_page = (field, path, data.get("nextCursor"))
            lines = [data["currentPath"]]
            if parent := data.get("parentPath"):
                lines.append(f"Parent: {parent}")
            if notice := data.get("notice"):
                lines.append(notice)
            lines.extend(f"[directory] {item['path']}" for item in data["directories"])
            lines.extend(item["path"] for item in data["files"])
            if data.get("nextCursor"):
                lines.append("Use /more for additional results.")
            self.show(lines)

        self.start("Browsing dataset…", lambda: browse_form(self.session, action["form_id"], field, path, cursor), apply)

    def command(self, cmd, arg):
        if cmd == "/help":
            self.show(list(_HELP))
        elif cmd == "/sessions":
            self.start(
                "Loading conversations…",
                lambda: request("GET", "/interact/sessions"),
                lambda data: self.show(
                    [f"{item['id']}  {item['title']}" for item in data["sessions"]] or ["No saved conversations."]
                ),
            )
        elif cmd in ("/templates", "/template"):
            if cmd == "/template":
                if self.session:
                    raise ValueError("Start /new before selecting a different template.")
                self.template = arg or None
                self.status = f"Template: {arg or 'none'}"
            else:
                self.start(
                    "Loading templates…",
                    lambda: request("GET", "/interact"),
                    lambda data: self.show(
                        [f"Backend: {data['backend']}"] + [f"{item['id']}  {item['name']}" for item in data["templates"]]
                    ),
                )
        elif cmd == "/new":
            self.session = self.revision = self.minimum_revision = self.title = self.wait = None
            self.messages = []
            self.clear_action_state()
            self.show([])
            self.status = "New conversation."
        elif cmd in ("/open", "/reload"):
            session = arg if cmd == "/open" else self.session
            if not session:
                raise ValueError("Use /sessions and /open ID to load a saved conversation.")
            self.minimum_revision = None
            self.open(session)
        elif cmd in ("/edit", "/rewind", "/rename", "/cancel-wait"):
            self.modify(cmd, arg)
        elif cmd == "/env":
            self.set_environment(arg)
        elif cmd == "/envs":
            self.start(
                "Loading environments…",
                list_environments,
                lambda data: self.show([item["name"] for item in data["configs"]] or ["No saved environments."]),
            )
        elif cmd == "/datasets":
            if arg not in ("on", "off") or (arg == "on" and not self.environment):
                raise ValueError("Use /datasets on or /datasets off after selecting an environment.")
            self.datasets = arg == "on"
            self.status = f"Dataset context {arg}."
        elif cmd == "/fill":
            self.form_action()
            self.form = (0, {})
        elif cmd == "/answer":
            self.answer(json.loads(arg))
        elif cmd == "/browse":
            field, _, path = arg.partition(" ")
            if not field:
                raise ValueError("Use /browse FIELD [PATH].")
            self.browse(field, path or None)
        elif cmd == "/more":
            self.browse()
        elif cmd == "/switch":
            action = self.action
            if not action or action["type"] != "switch_environment":
                raise ValueError("No environment switch was requested.")
            self.set_environment(action["environment"], suggested=True)
        elif cmd == "/lookup":
            self.lookup()
        elif cmd == "/select":
            if not arg.isdecimal() or not 0 <= int(arg) < len(self.matches):
                raise ValueError("Run /lookup and use /select INDEX with a listed result.")
            self.select_field(int(arg))
        else:
            raise ValueError("Unknown command. Use /help or start with // to send a slash.")

    def modify(self, cmd, arg):
        if not self.session or not self.revision:
            raise ValueError("Load a saved conversation first.")
        if self.minimum_revision and self.minimum_revision != self.revision:
            raise ValueError("Use /reload to accept the latest conversation revision.")
        if cmd == "/rename":
            if not arg:
                raise ValueError("Use /rename TITLE.")
            self.start(
                "Renaming conversation…",
                lambda: request("PUT", session_path(self.session) + "/title", {"title": arg}),
                lambda _: setattr(self, "title", arg),
            )
            return
        if cmd == "/cancel-wait":
            self.start("Cancelling wait…", lambda: cancel_wait(self.session, self.revision), self.load)
            return
        index, _, content = arg.partition(" ")
        if not index.isdecimal() or (cmd == "/edit") != bool(content.strip()):
            raise ValueError("Use /edit INDEX TEXT or /rewind INDEX.")
        self.start(
            "Updating history…",
            lambda: change_history(self.session, cmd[1:], int(index), self.revision, content or None),
            self.load,
        )

    def submit(self):
        text = self.input.strip()
        if text == "/quit":
            return True
        if self.pending:
            self.status = "Request in progress."
            return False
        try:
            if self.form is not None:
                self.fill(text)
            elif text.startswith("/") and not text.startswith("//"):
                cmd, _, arg = text.partition(" ")
                self.command(cmd, arg.strip())
            elif text:
                self.send({"message": text[1:] if text.startswith("//") else text})
        except ValueError as exc:
            self.status = str(exc)
            return False
        if text:
            self.previous.append(text)
        self.input = ""
        self.cursor = self.previous_offset = 0
        return False

    def prompt(self):
        if self.form is not None:
            index, _ = self.form
            field = self.form_action()["fields"][index]
            return field["label"] + (" (optional)" if not field["required"] else "") + " › "
        return "You › "

    def lines(self, columns, height):
        lines = []
        for index, message in enumerate(self.messages):
            lines.append(f"[{index}] {message['role']}: {message['content']}")
            if action := message.get("action"):
                lines.extend(action_lines(action))
        if self.action:
            tip = {
                "request_form": "Use /fill or /answer JSON.",
                "switch_environment": "Use /switch to accept the suggested chat environment.",
                "parameter_search": "Use /lookup to find matching fields.",
            }.get(self.action["type"])
            if tip:
                lines.append(tip)
        lines.extend(self.note)
        rows = _wrap_terminal_rows("\n".join(lines), columns)
        bottom = max(0, len(rows) - height)
        self.page_offset = min(self.page_offset, bottom)
        start = bottom - self.page_offset
        return rows[start : start + height]

    def draw(self, screen):
        height, width = screen.getmaxyx()
        screen.erase()

        def put(row, text, style=0):
            try:
                screen.addstr(row, 0, clip(_terminal_text(text), 0, width - 1), style)
            except curses.error:
                pass

        if height < 8 or width < 24:
            put(0, "Enlarge terminal. Ctrl-C exits.")
        else:
            put(0, f"SimpleTuner Agents · {self.title or self.session or 'New chat'}", curses.A_BOLD)
            dataset_suffix = " · datasets included" if self.datasets else ""
            put(1, f"Env: {self.environment or 'none'} · Template: {self.template or 'none'}{dataset_suffix}")
            for row, line in enumerate(self.lines(width - 1, height - 6), 2):
                put(row, line)
            if self.wait:
                put(height - 4, wait_line(self.wait))
            put(height - 3, self.status)
            put(height - 2, "/help commands · PgUp/PgDn history · Esc clear · Ctrl-C exit")
            prompt = clip(_terminal_text(self.prompt()), 0, (width - 1) // 2)
            before = _terminal_text(self.input[: self.cursor])
            after = _terminal_text(self.input[self.cursor :])
            room = width - 2 - wcswidth(prompt)
            while wcswidth(before) > room:
                before = before[1:]
            put(height - 1, prompt + before + after, curses.A_BOLD)
            screen.move(height - 1, wcswidth(prompt + before))
        screen.refresh()

    def edit(self, key, height):
        if key in (curses.KEY_PPAGE, curses.KEY_NPAGE):
            delta = max(1, height - 6)
            self.page_offset = max(0, self.page_offset + (delta if key == curses.KEY_PPAGE else -delta))
        elif key == curses.KEY_LEFT:
            self.cursor = max(0, self.cursor - 1)
        elif key == curses.KEY_RIGHT:
            self.cursor = min(len(self.input), self.cursor + 1)
        elif key in (curses.KEY_HOME, "\x01"):
            self.cursor = 0
        elif key in (curses.KEY_END, "\x05"):
            self.cursor = len(self.input)
        elif key in (curses.KEY_UP, curses.KEY_DOWN) and self.form is None:
            delta = 1 if key == curses.KEY_UP else -1
            self.previous_offset = max(0, min(len(self.previous), self.previous_offset + delta))
            self.input = self.previous[-self.previous_offset] if self.previous_offset else ""
            self.cursor = len(self.input)
        elif key in (curses.KEY_BACKSPACE, "\x7f", "\x08") and self.cursor > 0:
            self.input = self.input[: self.cursor - 1] + self.input[self.cursor :]
            self.cursor -= 1
        elif key == curses.KEY_DC:
            self.input = self.input[: self.cursor] + self.input[self.cursor + 1 :]
        elif key == "\x1b":
            self.form = None
            self.input = ""
            self.cursor = 0
        elif isinstance(key, str) and key.isprintable():
            self.input = self.input[: self.cursor] + key + self.input[self.cursor :]
            self.cursor += 1

    def run(self, screen):
        screen.keypad(True)
        screen.timeout(100)
        if self.session:
            self.open(self.session)
        else:

            def backend_status(data):
                if data["backend_ready"]:
                    self.status = "Ready. Type a message or use /envs to choose a training environment."
                else:
                    self.status = "Agent backend is disabled or unavailable."
                    self.show([_BACKEND_HINT])

            self.start("Checking the agent backend…", lambda: request("GET", "/launcher", timeout=5), backend_status)
        changed = True
        while True:
            if self.receive() or changed:
                self.draw(screen)
            if not self.pending and self.wait and monotonic() >= self.next_poll:
                self.next_poll = monotonic() + 2
                self.open(self.session, quiet=True)
            try:
                key = screen.get_wch()
            except curses.error:
                changed = False
                continue
            if key in ("\n", "\r", curses.KEY_ENTER):
                if self.submit():
                    return
            else:
                self.edit(key, screen.getmaxyx()[0])
            changed = True


def run_chat(args):
    try:
        curses.wrapper(Chat(args).run)
    except curses.error as exc:
        raise ValueError(f"Unable to start terminal chat: {exc}") from exc
    return 0
