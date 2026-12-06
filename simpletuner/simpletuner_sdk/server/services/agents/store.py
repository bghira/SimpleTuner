"""Durable agent queue. Event capture commits in the same transaction as job state."""

from __future__ import annotations

import hashlib
import json
import time
from uuid import uuid4

from ..cloud.storage.base import BaseSQLiteStore
from .templates import REPAIR, AgentConfig, AgentTemplate, FailureTrigger

RUN_SUMMARY = "id,template_id,json_extract(template,'$.name') AS template_name,job_id,event,status,created_at"
STATUS_EVENTS = {
    "pending": "job.queued",
    "queued": "job.queued",
    "running": "job.started",
    "training": "job.started",
    "completed": "job.completed",
    "failed": "job.failed",
    "cancelled": "job.cancelled",
}


class AgentStore(BaseSQLiteStore):
    def _init_schema(self):
        with self.transaction() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_config(id INTEGER PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS agent_templates(id TEXT PRIMARY KEY, builtin INTEGER NOT NULL, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS agent_signals(
                    seq INTEGER PRIMARY KEY, template_id TEXT NOT NULL, job_id TEXT NOT NULL, event TEXT NOT NULL,
                    series TEXT NOT NULL, processed INTEGER DEFAULT 0, UNIQUE(template_id,job_id,event));
                CREATE INDEX IF NOT EXISTS pending_agent_signals ON agent_signals(seq) WHERE processed=0;
                CREATE TABLE IF NOT EXISTS agent_streaks(
                    template_id TEXT, series TEXT, event TEXT, n INTEGER, PRIMARY KEY(template_id,series,event));
                CREATE TABLE IF NOT EXISTS agent_runs(
                    id TEXT PRIMARY KEY, template_id TEXT NOT NULL, job_id TEXT NOT NULL, event TEXT NOT NULL,
                    status TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT(strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    template TEXT NOT NULL, output TEXT NOT NULL DEFAULT '', token_hash TEXT UNIQUE, touched REAL);
                CREATE INDEX IF NOT EXISTS agent_run_status ON agent_runs(status,created_at);
            """
            )
            if db.execute("INSERT OR IGNORE INTO agent_config VALUES(1,?)", (AgentConfig().model_dump_json(),)).rowcount:
                db.execute("INSERT INTO agent_templates VALUES('job-repair',1,?)", (REPAIR.model_dump_json(),))
            db.execute(
                """UPDATE agent_templates SET data = json_set(data, '$.description',
                       CASE WHEN id = 'job-repair' AND json_extract(data, '$.prompt') = ? THEN ? ELSE '' END)
                   WHERE json_type(data, '$.description') IS NULL""",
                (REPAIR.prompt, REPAIR.description),
            )
            cases = " ".join(f"WHEN '{status}' THEN '{event}'" for status, event in STATUS_EVENTS.items())
            state_event = f"(CASE NEW.status {cases} END)"
            for name, operation, event in (
                ("submitted", "INSERT", "'job.submitted'"),
                ("initial", "INSERT", state_event),
                ("transition", "UPDATE OF status", state_event),
            ):
                changed = "AND OLD.status != NEW.status" if name == "transition" else ""
                db.execute(
                    f"""
                    CREATE TRIGGER IF NOT EXISTS agent_job_{name} AFTER {operation} ON jobs
                    WHEN (SELECT json_extract(data,'$.enabled') FROM agent_config WHERE id=1)
                        AND json_extract(NEW.metadata,'$.parent_job_id') IS NULL {changed}
                    BEGIN
                        INSERT OR IGNORE INTO agent_signals(template_id,job_id,event,series)
                        SELECT t.id, NEW.job_id, {event},
                            json_array(NEW.user_id,NEW.provider,COALESCE(NEW.config_name,NEW.job_id))
                        FROM agent_templates t WHERE json_extract(t.data,'$.enabled') AND (
                            {event} IN (SELECT value FROM json_each(t.data,'$.events'))
                            OR ({event}='job.completed' AND 'job.failed' IN (SELECT value FROM json_each(t.data,'$.events')))
                        );
                    END
                """
                )

    def config(self):
        with self.transaction() as db:
            return json.loads(db.execute("SELECT data FROM agent_config WHERE id=1").fetchone()[0])

    def save_config(self, cfg):
        with self.transaction() as db:
            db.execute("UPDATE agent_config SET data=? WHERE id=1", (cfg.model_dump_json(),))
            if not cfg.enabled:
                db.execute("DELETE FROM agent_signals WHERE processed=0")
                db.execute("DELETE FROM agent_streaks")
                db.execute("UPDATE agent_runs SET status='cancelled',token_hash=NULL WHERE status IN ('queued','running')")

    def templates(self):
        with self.transaction() as db:
            return [
                dict(id=r["id"], builtin=bool(r["builtin"]), **json.loads(r["data"]))
                for r in db.execute("SELECT * FROM agent_templates ORDER BY builtin DESC, json_extract(data,'$.name')")
            ]

    def save_template(self, template, template_id=None, *, builtin=None):
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            if template_id is None:
                template_id = uuid4().hex
                builtin = bool(builtin)
                db.execute("INSERT INTO agent_templates VALUES(?,?,?)", (template_id, builtin, template.model_dump_json()))
            else:
                row = db.execute("SELECT data,builtin FROM agent_templates WHERE id=?", (template_id,)).fetchone()
                if row is None:
                    raise KeyError("Template no longer exists")
                if builtin is None:
                    builtin = bool(row["builtin"])
                previous = AgentTemplate.model_validate_json(row["data"])
                if isinstance(template, FailureTrigger):
                    if previous.events != ["job.failed"]:
                        raise ValueError("This template uses custom events. Edit its triggers in Templates.")
                    template = previous.model_copy(update=template.model_dump())
                elif "description" not in template.model_fields_set:
                    template = template.model_copy(update={"description": previous.description})
                db.execute(
                    "UPDATE agent_templates SET data=?, builtin=? WHERE id=?",
                    (template.model_dump_json(), builtin, template_id),
                )
                if (
                    previous.enabled != template.enabled
                    or previous.threshold != template.threshold
                    or set(previous.events) != set(template.events)
                ):
                    db.execute("DELETE FROM agent_streaks WHERE template_id=?", (template_id,))
                    db.execute("DELETE FROM agent_signals WHERE template_id=? AND processed=0", (template_id,))
                    db.execute(
                        """UPDATE agent_runs SET status='cancelled' WHERE template_id=? AND status='queued' AND event!='manual'
                           AND event NOT IN (SELECT value FROM json_each(?))""",
                        (template_id, json.dumps(template.events if template.enabled else [])),
                    )
        return dict(id=template_id, builtin=bool(builtin), **template.model_dump())

    def delete_template(self, template_id):
        with self.transaction() as db:
            if not db.execute("DELETE FROM agent_templates WHERE id=? AND builtin=0", (template_id,)).rowcount:
                raise ValueError("Only existing custom templates can be removed")
            db.execute("DELETE FROM agent_streaks WHERE template_id=?", (template_id,))
            db.execute("DELETE FROM agent_signals WHERE template_id=?", (template_id,))
            db.execute("UPDATE agent_runs SET status='cancelled' WHERE template_id=? AND status='queued'", (template_id,))

    @staticmethod
    def _enqueue(db, template_id, job_id, event, template):
        run_id = uuid4().hex
        db.execute(
            "INSERT INTO agent_runs(id,template_id,job_id,event,status,template) VALUES(?,?,?,?,'queued',?)",
            (run_id, template_id, job_id, event, template),
        )
        return run_id

    def training_jobs(self, environment, user_id):
        with self.transaction() as db:
            rows = db.execute(
                """SELECT job_id, status, created_at FROM jobs
                   WHERE config_name = ? AND (? IS NULL OR user_id = ?)
                     AND COALESCE(provider, '') != 'captionflow'
                     AND NOT COALESCE(json_extract(metadata, '$.group_check'), 0)
                   ORDER BY created_at DESC, rowid DESC""",
                (environment, user_id, user_id),
            )
            return [dict(row) for row in rows]

    def manual(self, template_id, job_id):
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            if not json.loads(db.execute("SELECT data FROM agent_config WHERE id=1").fetchone()[0])["enabled"]:
                raise ValueError("Enable agents in Configuration before starting a run")
            template = db.execute("SELECT data FROM agent_templates WHERE id=?", (template_id,)).fetchone()
            if not template or not db.execute("SELECT 1 FROM jobs WHERE job_id=?", (job_id,)).fetchone():
                raise KeyError("Job or template does not exist")
            run_id = self._enqueue(db, template_id, job_id, "manual", template[0])
        return self.run(run_id)

    def launch_failed(self, run_id, message):
        with self.transaction() as db:
            db.execute(
                "UPDATE agent_runs SET status='failed',output=?,token_hash=NULL WHERE id=? AND status IN ('queued','running')",
                (message, run_id),
            )

    def next_run(self):
        with self.transaction() as db:
            if not db.execute("SELECT json_extract(data,'$.enabled') FROM agent_config WHERE id=1").fetchone()[0]:
                return None
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """UPDATE agent_runs SET status='failed', token_hash=NULL,
                output=output || char(10) || 'Agent runner stopped responding.'
                WHERE status='running' AND touched < ?""",
                (time.time() - 120,),
            )
            for signal in db.execute(
                """SELECT s.*, t.data FROM agent_signals s JOIN agent_templates t ON s.template_id=t.id
                                        WHERE processed=0 ORDER BY seq LIMIT 100"""
            ).fetchall():
                event = signal["event"]
                series = (signal["template_id"], signal["series"])
                template = json.loads(signal["data"])
                if event == "job.completed":
                    db.execute("DELETE FROM agent_streaks WHERE template_id=? AND series=? AND event='job.failed'", series)
                if event in template["events"]:
                    n = db.execute(
                        """INSERT INTO agent_streaks VALUES(?,?,?,1) ON CONFLICT(template_id,series,event)
                                      DO UPDATE SET n=n+1 RETURNING n""",
                        (*series, event),
                    ).fetchone()[0]
                    if n % template["threshold"] == 0:
                        self._enqueue(db, signal["template_id"], signal["job_id"], event, signal["data"])
                db.execute("UPDATE agent_signals SET processed=1 WHERE seq=?", (signal["seq"],))
            row = db.execute(
                """SELECT id FROM agent_runs WHERE status='queued'
                             AND NOT EXISTS(SELECT 1 FROM agent_runs WHERE status='running') ORDER BY rowid LIMIT 1"""
            ).fetchone()
            return row[0] if row else None

    def runs(self):
        with self.transaction() as db:
            return [dict(row) for row in db.execute(f"SELECT {RUN_SUMMARY} FROM agent_runs ORDER BY rowid DESC LIMIT 100")]

    @staticmethod
    def _retry_id(db, run_id, job_id):
        row = db.execute(
            "SELECT job_id FROM worker_job_retries WHERE principal=? AND idempotency_key=? AND parent_job_id=?",
            (f"agent:{run_id}", run_id, job_id),
        ).fetchone()
        return row[0] if row else None

    def run(self, run_id):
        with self.transaction() as db:
            row = db.execute(
                f"""SELECT {RUN_SUMMARY},output,
                    (SELECT config_name FROM jobs WHERE jobs.job_id=agent_runs.job_id) AS config_name
                    FROM agent_runs WHERE id=?""",
                (run_id,),
            ).fetchone()
            if not row:
                raise KeyError("Agent run does not exist")
            return dict(row, retry_job_id=self._retry_id(db, run_id, row["job_id"]))

    def claim(self, run_id, token):
        with self.transaction() as db:
            row = db.execute(
                """UPDATE agent_runs SET status='running',token_hash=?,touched=? WHERE id=? AND status='queued'
                             AND NOT EXISTS(SELECT 1 FROM agent_runs WHERE status='running') RETURNING *""",
                (self.token_hash(token), time.time(), run_id),
            ).fetchone()
            if row:
                return dict(row)

    @staticmethod
    def token_hash(token):
        return hashlib.sha256(token.encode()).hexdigest()

    def progress(self, run_id, output, status="running"):
        with self.transaction() as db:
            return db.execute(
                """UPDATE agent_runs SET output=?,status=?,touched=?,
                              token_hash=CASE WHEN ?='running' THEN token_hash ELSE NULL END WHERE id=? AND status='running'""",
                (output, status, time.time(), status, run_id),
            ).rowcount

    def authorize(self, token):
        with self.transaction() as db:
            row = db.execute(
                """SELECT r.id,r.job_id,j.metadata FROM agent_runs r JOIN jobs j ON j.job_id=r.job_id
                              WHERE token_hash=? AND r.status='running' AND r.touched>=?
                              AND (SELECT json_extract(data,'$.enabled') FROM agent_config WHERE id=1)""",
                (self.token_hash(token), time.time() - 120),
            ).fetchone()
            if not row:
                return None
            meta = json.loads(row["metadata"] or "{}")
            workers = meta.get("worker_ids") or ([meta["worker_id"]] if meta.get("worker_id") else [])
            retry_id = self._retry_id(db, row["id"], row["job_id"])
            return dict(id=row["id"], job_id=row["job_id"], worker_ids=workers, children=[retry_id] if retry_id else [])

    def job_context(self, job_id):
        with self.transaction() as db:
            row = db.execute("SELECT config_name,provider,status,metadata FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row:
                raise ValueError("Original job is no longer available")
            meta = json.loads(row["metadata"] or "{}")
            return dict(
                config_name=row["config_name"] or "",
                provider=row["provider"] or "",
                status=row["status"],
                worker_ids=meta.get("worker_ids") or ([meta["worker_id"]] if meta.get("worker_id") else []),
            )
