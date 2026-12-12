"""Durable request/reply channel shared by the launcher and training process."""

import json
import os
import sqlite3
from uuid import uuid4


class RuntimeJournal:
    def __init__(self, path, execution_id=None, *, terminal=False):
        self.db = sqlite3.connect(path, timeout=5, isolation_level=None)
        self.execution_id = execution_id
        self.terminal = terminal

    def close(self):
        self.db.close()

    def begin(self, execution_id=None):
        self.execution_id = execution_id or uuid4().hex
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY, execution TEXT, snapshot TEXT);
            CREATE TABLE IF NOT EXISTS changes (
                request_id TEXT PRIMARY KEY, execution TEXT, actor INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP,
                request TEXT NOT NULL, result TEXT
            );
            CREATE INDEX IF NOT EXISTS pending_changes ON changes(execution) WHERE result IS NULL;
        """
        )
        self.db.execute("INSERT OR REPLACE INTO run VALUES (1, ?, NULL)", (self.execution_id,))
        return self.execution_id

    def is_current(self):
        return bool(self.db.execute("SELECT 1 FROM run WHERE execution=?", (self.execution_id,)).fetchone())

    def ready(self):
        return bool(self.db.execute("SELECT 1 FROM run WHERE snapshot IS NOT NULL").fetchone())

    def snapshot(self):
        run = self.db.execute("SELECT execution, snapshot FROM run").fetchone()
        if not run or not run[1]:
            raise ValueError("Trainer has not advertised runtime settings")
        return dict(json.loads(run[1]), execution_id=run[0])

    def publish(self, snapshot):
        updated = self.db.execute("UPDATE run SET snapshot=? WHERE execution=?", (json.dumps(snapshot), self.execution_id))
        if not updated.rowcount:
            raise ValueError("This execution is no longer active")

    def enqueue(self, request, actor):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            previous = self.lookup(request["request_id"])
            if previous:
                if previous["request"] != request or previous["actor"] != actor:
                    raise ValueError("Request ID already used")
                return previous
            if self.db.execute(
                "SELECT 1 FROM changes WHERE execution=? AND result IS NULL", (request["execution_id"],)
            ).fetchone():
                raise ValueError("Another runtime update is pending")
            current = self.snapshot()
            if request["execution_id"] != current["execution_id"] or request["expected_revision"] != current["revision"]:
                raise ValueError("Runtime configuration changed. Refresh and retry.")
            self.db.execute(
                "INSERT INTO changes(request_id, execution, actor, request) VALUES (?,?,?,?)",
                (request["request_id"], request["execution_id"], actor, json.dumps(request)),
            )
            return self.lookup(request["request_id"])

    def receive(self):
        row = self.db.execute(
            "SELECT request FROM changes WHERE execution=? AND result IS NULL AND execution=(SELECT execution FROM run) ORDER BY rowid LIMIT 1",
            (self.execution_id,),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def complete(self, result, snapshot):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.publish(snapshot)
            changed = self.db.execute(
                "UPDATE changes SET result=? WHERE request_id=? AND execution=? AND result IS NULL",
                (json.dumps(result), result["request_id"], self.execution_id),
            )
            if not changed.rowcount:
                raise ValueError("Unknown or completed runtime request")

    def history(self, request_id=None):
        query = "SELECT request_id, actor, created, request, result, execution=(SELECT execution FROM run) FROM changes"
        if request_id:
            query += " WHERE request_id=?"
        rows = self.db.execute(query + " ORDER BY rowid DESC", (request_id,) if request_id else ())
        return [
            dict(
                actor=actor,
                created=created,
                request=json.loads(request),
                **(json.loads(result) if result else self._pending(key, active)),
            )
            for key, actor, created, request, result, active in rows
        ]

    def _pending(self, key, active):
        if self.terminal or not active:
            return dict(request_id=key, status="unknown", error="Training execution ended without acknowledgement.")
        return dict(request_id=key, status="queued")

    def lookup(self, request_id):
        rows = self.history(request_id)
        return rows[0] if rows else None


def connect_controller(controller):
    path = os.environ.get("SIMPLETUNER_RUNTIME_CONFIG_DB")
    if not path:
        return
    accelerator = controller.trainer.accelerator
    execution = os.environ["SIMPLETUNER_RUNTIME_EXECUTION"]
    recovery = [
        change
        for change in json.loads(os.environ.get("SIMPLETUNER_RUNTIME_RECOVERY", "[]"))
        if change["revision"] > controller.revision
    ]
    if accelerator.num_processes > 1:
        from ..multi_process import gather_across_processes
        from .distributed import DistributedChannel

        state = (execution, controller.checkpoint_state(), recovery)
        if any(peer != state for peer in gather_across_processes(state)):
            raise RuntimeError("Ranks disagree about the runtime checkpoint or pending recovery")
        journal = RuntimeJournal(path, execution) if accelerator.is_main_process else None
        controller.channel = DistributedChannel(journal, accelerator)
        controller.consensus = controller.channel.agree
    else:
        journal = controller.channel = RuntimeJournal(path, execution)

    for change in recovery:
        result = controller.execute(change["request"], change["global_step"])
        if result["status"] != "applied" or result["revision"] != change["revision"]:
            raise RuntimeError("Cannot reconcile runtime configuration with the last checkpoint")
    if journal:
        journal.publish(controller.snapshot())
