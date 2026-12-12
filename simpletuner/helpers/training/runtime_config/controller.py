"""Apply runtime changes only on the training thread at a synchronized step."""

import json
import logging
from pathlib import Path

from .registry import handlers, normalize

logger = logging.getLogger(__name__)


class RuntimeConfigController:
    def __init__(self, trainer):
        self.trainer = trainer
        self.handlers = handlers()
        self.revision = 0
        self.applied_step = None
        self.overrides = {}
        self.channel = None
        self.consensus = None

    def snapshot(self):
        return {
            "revision": self.revision,
            "applied_step": self.applied_step,
            "settings": {key: h.describe(self.trainer) for key, h in self.handlers.items() if h.available(self.trainer)},
        }

    def _prepare(self, changes):
        prepared = []
        for key, value in normalize(changes).items():
            handler = self.handlers[key]
            if not handler.available(self.trainer):
                raise ValueError(f"{key} is unavailable for this run")
            prepared.append(handler.prepare(self.trainer, value))
        return prepared

    def _commit(self, prepared):
        attempted = []
        failed = False
        try:
            for change in prepared:
                attempted.append(change)
                handler = self.handlers[change.name]
                handler.apply(self.trainer, change)
                if handler.read(self.trainer) != change.value:
                    raise RuntimeError(f"Could not verify {change.name}")
        except Exception:
            logger.exception("Rolling back runtime configuration")
            failed = True
        if self.consensus:
            failed = any(self.consensus(failed))
        if failed:
            rollback_failed = False
            for change in reversed(attempted):
                try:
                    self.handlers[change.name].rollback(self.trainer, change)
                except Exception:
                    logger.exception("Runtime rollback failed")
                    rollback_failed = True
            if any(self.consensus(rollback_failed) if self.consensus else [rollback_failed]):
                raise RuntimeError("Cannot continue after inconsistent runtime configuration")
        return not failed

    def execute(self, request, step):
        result = {"request_id": request["request_id"], "global_step": step, "revision": self.revision}
        error = None
        try:
            if request["expected_revision"] != self.revision:
                raise ValueError("Runtime configuration has changed. Refresh and retry.")
            prepared = self._prepare(request["changes"])
        except ValueError as exc:
            error = str(exc)
        if self.consensus:
            votes = self.consensus((step, self.revision, error))
            if any(vote[:2] != (step, self.revision) for vote in votes):
                raise RuntimeError("Ranks disagree about runtime revision or step")
            error = next((vote[2] for vote in votes if vote[2]), None)
        if error:
            return dict(result, status="rejected", error=error)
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

    def checkpoint_state(self):
        return {
            "schema_version": 1,
            "revision": self.revision,
            "applied_step": self.applied_step,
            "overrides": self.overrides,
        }

    def save(self, directory):
        if self.revision:
            (Path(directory) / "runtime_config.json").write_text(json.dumps(self.checkpoint_state()))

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
