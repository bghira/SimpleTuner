"""Classify native CLI events without forwarding provider payloads to chat clients."""

from __future__ import annotations

import json
from typing import Literal

from .context_window import claude_result_context

ProgressKind = Literal["thinking", "tool", "responding", "working"]


def supports_live_progress(backend: str) -> bool:
    return backend in {"codex", "ollama", "claude", "gemini", "opencode"}


_CODEX_TOOLS = ("command_execution", "file_change", "mcp_tool_call", "collab_tool_call", "web_search")


class NativeChat:
    """Track a bounded native event stream, keeping only potential final answer text."""

    def __init__(self, backend: str, model: str = ""):
        self.backend = backend
        self.model = model
        self.context_window: int | None = None
        self.terminal = False
        self._parts: list[str] = []
        self._stop_message_id: str | None = None

    @property
    def text(self) -> str | None:
        return "".join(self._parts) if self.terminal else None

    def event(self, line: bytes) -> ProgressKind | None:
        if not line.strip():
            return None
        event = json.loads(line.decode("utf-8"))
        kind = event["type"]
        if self.backend in {"codex", "ollama"}:
            if kind == "turn.started":
                self.terminal = False
                return "working"
            if kind in ("turn.completed", "turn.failed"):
                self.terminal = kind == "turn.completed"
            if kind in ("item.started", "item.updated", "item.completed"):
                item = event["item"]["type"]
                if item == "reasoning":
                    return "thinking"
                if item in _CODEX_TOOLS:
                    return "tool"
                if item == "agent_message":
                    return "responding"
        elif self.backend == "claude":
            if kind == "system" and event.get("subtype") == "init":
                return "working"
            if kind == "stream_event":
                stream = event["event"]
                if stream.get("type") == "content_block_start":
                    block = stream["content_block"]["type"]
                    if block == "thinking":
                        return "thinking"
                    if block == "tool_use":
                        return "tool"
                    if block == "text":
                        return "responding"
            if kind == "result":
                self.terminal = event.get("subtype") == "success" and event.get("is_error") is False
                self._parts = [self._text(event["result"])] if self.terminal else []
                self.context_window = claude_result_context(event, self.model)
        elif self.backend == "gemini":
            if kind == "init":
                return "working"
            if kind in ("tool_use", "tool_result"):
                self._parts.clear()
                self.terminal = False
                return "tool"
            if kind == "message" and event.get("role") == "assistant":
                self._parts.append(self._text(event["content"]))
                self.terminal = False
                return "responding"
            if kind == "result":
                self.terminal = event.get("status") == "success"
        elif self.backend == "opencode":
            if kind in ("step_start", "tool_use", "error", "retry"):
                self._parts.clear()
                self.terminal = False
                self._stop_message_id = None
                if kind in ("step_start", "retry"):
                    return "working"
                if kind == "tool_use":
                    return "tool"
            if kind == "reasoning":
                return "thinking"
            if kind == "text":
                part = event["part"]
                self._parts.append(self._text(part["text"]))
                # OpenCode may reconcile missing text after the matching step finished.
                self.terminal = (
                    self.terminal and self._stop_message_id is not None and (self._stop_message_id == part.get("messageID"))
                )
                return "responding"
            if kind == "step_finish":
                part = event["part"]
                self.terminal = part.get("reason") == "stop"
                self._stop_message_id = part.get("messageID") if self.terminal else None
            if kind == "background_wait":
                return "working"
        return None

    @staticmethod
    def _text(value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("Expected native assistant text")
        return value
