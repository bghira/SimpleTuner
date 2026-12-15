"""Persist one job milestone or deadline per agent continuation."""

from __future__ import annotations

import time
from sqlite3 import Connection
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from simpletuner.helpers.webhooks.events import TrainerEvent

WaitEvent = Literal[
    "job.started",
    "job.completed",
    "job.failed",
    "host.unavailable",
    "job.cancelled",
    "checkpoint_saved",
    "validation_completed",
]
SQL_NOW = "((julianday('now') - 2440587.5) * 86400.0)"
STATUS_EVENT_SQL = """CASE NEW.status
    WHEN 'pending' THEN 'job.queued' WHEN 'queued' THEN 'job.queued'
    WHEN 'running' THEN 'job.started' WHEN 'training' THEN 'job.started'
    WHEN 'completed' THEN 'job.completed'
    WHEN 'failed' THEN
        CASE WHEN json_extract(NEW.metadata, '$.vast_retryable') = 1 THEN 'host.unavailable' ELSE 'job.failed' END
    WHEN 'cancelled' THEN 'job.cancelled' END"""


class WaitForEventAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["wait_for_event"]
    event: WaitEvent
    timeout_seconds: int = Field(ge=1, le=86_400, strict=True)
    context: str | None = Field(default=None, max_length=1000)
    job_id: str | None = Field(default=None, min_length=1, max_length=255)


def initialize_waits(db: Connection) -> None:
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_event_waits (
            kind TEXT NOT NULL,
            target_id TEXT NOT NULL,
            job_id TEXT NOT NULL,
            event TEXT NOT NULL,
            registered_at REAL NOT NULL,
            deadline REAL NOT NULL,
            context TEXT,
            matched INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (kind, target_id)
        )
    """
    )
    db.execute(
        """
        CREATE INDEX IF NOT EXISTS agent_event_wait_pending ON agent_event_waits(job_id, event, deadline)
        WHERE matched=0
    """
    )
    for operation, suffix, changed in (
        ("INSERT", "insert", ""),
        ("UPDATE OF status", "transition", f"AND ({STATUS_EVENT_SQL.replace('NEW.', 'OLD.')}) IS NOT ({STATUS_EVENT_SQL})"),
    ):
        db.execute(f"DROP TRIGGER IF EXISTS agent_event_wait_job_{suffix}")
        db.execute(
            f"""
            CREATE TRIGGER agent_event_wait_job_{suffix} AFTER {operation} ON jobs
            WHEN ({STATUS_EVENT_SQL}) IS NOT NULL {changed}
            BEGIN
                UPDATE agent_event_waits SET matched=1
                WHERE matched=0 AND job_id=NEW.job_id AND event=({STATUS_EVENT_SQL}) AND deadline>{SQL_NOW};
            END
        """
        )


def register_wait(db: Connection, kind: str, target_id: str, job_id: str, request: WaitForEventAction) -> None:
    now = time.time()
    db.execute(
        """INSERT INTO agent_event_waits(kind,target_id,job_id,event,registered_at,deadline,context)
           VALUES (?,?,?,?,?,?,?)""",
        (kind, target_id, job_id, request.event, now, now + request.timeout_seconds, request.context),
    )


def ready_wait(db: Connection, kind: str, target_id: str) -> dict | None:
    row = db.execute(
        """SELECT job_id,event,context,matched FROM agent_event_waits
           WHERE kind=? AND target_id=? AND (matched=1 OR deadline<=?)""",
        (kind, target_id, time.time()),
    ).fetchone()
    if row is None:
        return None
    job_id, event, context, matched = row
    return {
        "job_id": job_id,
        "event": event if matched else None,
        "requested_event": event,
        "reason": "event" if matched else "timeout",
        "context": context,
    }


def delete_wait(db: Connection, kind: str, target_id: str) -> None:
    db.execute("DELETE FROM agent_event_waits WHERE kind=? AND target_id=?", (kind, target_id))


def match_trainer_event(db: Connection, job_id: str, event: TrainerEvent, occurred_at: float) -> None:
    db.execute(
        f"""UPDATE agent_event_waits SET matched=1
            WHERE matched=0 AND job_id=? AND event=? AND registered_at<=? AND deadline>MAX(?,{SQL_NOW})""",
        (job_id, event, occurred_at, occurred_at),
    )


def publish_trainer_event(job_id: str, event: TrainerEvent, occurred_at: float) -> None:
    from ..cloud.storage.job_repository import get_job_repository

    with get_job_repository().transaction() as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='agent_event_waits'").fetchone():
            match_trainer_event(db, job_id, event, occurred_at)
