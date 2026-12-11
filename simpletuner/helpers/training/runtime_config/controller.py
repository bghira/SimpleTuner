"""Apply runtime changes only on the training thread at a synchronized step."""

import json
import logging
from pathlib import Path

from .registry import HANDLERS, normalize

logger = logging.getLogger(__name__)


class RuntimeConfigController:
    def __init__(self, trainer):
        self.trainer = trainer
        self.revision = 0
        self.applied_step = None
        self.overrides = {}
        self.channel = None

    def snapshot(self):
        return {
            "revision": self.revision,
            "applied_step": self.applied_step,
            "settings": {key: h.describe(self.trainer) for key, h in HANDLERS.items() if h.available(self.trainer)},
        }

    def _prepare(self, changes):
        prepared = []
        for key, value in normalize(changes).items():
            handler = HANDLERS[key]
            if not handler.available(self.trainer):
                raise ValueError(f"{key} is unavailable for this run")
            prepared.append(handler.prepare(self.trainer, value))
        return prepared

    def _commit(self, prepared):
        attempted = []
        try:
            for change in prepared:
                attempted.append(change)
                handler = HANDLERS[change.name]
                handler.apply(self.trainer, change)
                if handler.read(self.trainer) != change.value:
                    raise RuntimeError(f"Could not verify {change.name}")
        except Exception:
            logger.exception("Rolling back runtime configuration")
            for change in reversed(attempted):
                HANDLERS[change.name].rollback(self.trainer, change)
            return False
        return True

    def execute(self, request, step):
        result = {"request_id": request["request_id"], "global_step": step, "revision": self.revision}
        try:
            if request["expected_revision"] != self.revision:
                raise ValueError("Runtime configuration has changed. Refresh and retry.")
            prepared = self._prepare(request["changes"])
        except ValueError as exc:
            return dict(result, status="rejected", error=str(exc))
        result["changes"] = {c.name: {"previous": c.previous, "value": c.value} for c in prepared}
        if request.get("dry_run"):
            return dict(result, status="validated")
        if not self._commit(prepared):
            return dict(result, status="failed", error="Change failed and was rolled back")
        self.overrides.update({c.name: c.value for c in prepared})
        self.revision += 1
        self.applied_step = step
        return dict(result, status="applied", revision=self.revision)

    def apply_pending(self, step):
        if self.channel is None:
            return
        request = self.channel.receive()
        if request is not None:
            result = self.execute(request, step)
            self.channel.complete(result, self.snapshot())

    def save(self, directory):
        if self.revision:
            state = {
                "schema_version": 1,
                "revision": self.revision,
                "applied_step": self.applied_step,
                "overrides": self.overrides,
            }
            (Path(directory) / "runtime_config.json").write_text(json.dumps(state))

    def restore(self, directory):
        path = Path(directory) / "runtime_config.json"
        if not path.exists():
            return
        state = json.loads(path.read_text())
        if state["schema_version"] != 1:
            raise ValueError("Unsupported runtime configuration checkpoint version")
        if not self._commit(self._prepare(state["overrides"])):
            raise RuntimeError("Could not restore runtime configuration")
        self.overrides = state["overrides"]
        self.revision = state["revision"]
        self.applied_step = state["applied_step"]
