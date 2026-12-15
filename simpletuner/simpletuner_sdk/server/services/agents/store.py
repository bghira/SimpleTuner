"""Durable agent queue. Event capture commits in the same transaction as job state."""

from __future__ import annotations

import hashlib
import json
import time
from uuid import uuid4

from ..cloud.storage.base import BaseSQLiteStore
from .event_waits import STATUS_EVENT_SQL, delete_wait, initialize_waits, ready_wait, register_wait
from .outcomes import Outcome
from .templates import (
    DEFAULT_LOG_RETENTION_JOBS,
    LEGACY_REPAIR_PROMPT,
    REPAIR,
    AgentConfig,
    AgentLauncherPreferences,
    AgentTemplate,
    FailureTrigger,
)

RUN_SUMMARY = (
    "id,template_id,json_extract(template,'$.name') AS template_name,job_id,event,status,created_at,attempt,failure_version,"
    "(SELECT config_name FROM jobs WHERE jobs.job_id=agent_runs.job_id) AS config_name"
)
TRAINING_JOBS_SCOPE = """config_name = ? AND (? IS NULL OR user_id = ?)
                         AND COALESCE(provider, '') != 'captionflow'
                         AND NOT COALESCE(json_extract(metadata, '$.group_check'), 0)"""


class AgentStore(BaseSQLiteStore):
    def _init_schema(self):
        with self.transaction() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_config(id INTEGER PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS agent_launcher(id INTEGER PRIMARY KEY, data TEXT NOT NULL);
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
                CREATE TABLE IF NOT EXISTS agent_log_sessions(
                    run_id TEXT NOT NULL UNIQUE REFERENCES agent_runs(id) ON DELETE CASCADE,
                    job_id TEXT NOT NULL, expired INTEGER NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS agent_log_active_jobs ON agent_log_sessions(job_id) WHERE expired=0;
                CREATE TABLE IF NOT EXISTS agent_log_chunks(
                    seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES agent_log_sessions(run_id) ON DELETE CASCADE,
                    text TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS agent_log_chunks_run ON agent_log_chunks(run_id,seq);
            """
            )
            db.execute("BEGIN IMMEDIATE")
            initialize_waits(db)
            if "trigger_error" not in {row["name"] for row in db.execute("PRAGMA table_info(agent_signals)")}:
                db.execute("ALTER TABLE agent_signals ADD COLUMN trigger_error TEXT")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(agent_runs)")}
            for name, kind in (
                ("trigger_error", "TEXT"),
                ("attempt", "INTEGER"),
                ("outcome", "TEXT"),
                ("failure_version", "TEXT"),
                ("acknowledged_at", "REAL"),
                ("runner_pid", "INTEGER"),
                ("history_state", "TEXT NOT NULL DEFAULT 'current'"),
            ):
                if name not in columns:
                    db.execute(f"ALTER TABLE agent_runs ADD COLUMN {name} {kind}")
            if "history_cleared" in columns and "history_state" not in columns:
                db.execute("UPDATE agent_runs SET history_state='archived' WHERE history_cleared=1")
                db.execute("ALTER TABLE agent_runs DROP COLUMN history_cleared")
            db.execute("CREATE INDEX IF NOT EXISTS agent_run_history ON agent_runs(history_state)")
            db.execute("CREATE INDEX IF NOT EXISTS agent_run_job_attempt ON agent_runs(job_id,attempt)")
            db.execute(
                """CREATE INDEX IF NOT EXISTS agent_run_unread ON agent_runs(touched)
                          WHERE failure_version IS NOT NULL AND acknowledged_at IS NULL"""
            )
            if "attempt" not in columns:
                db.execute(
                    """WITH attempts AS MATERIALIZED (
                                SELECT id, row_number() OVER(PARTITION BY job_id ORDER BY rowid) AS n FROM agent_runs
                                WHERE touched IS NOT NULL
                              )
                              UPDATE agent_runs SET attempt=(SELECT n FROM attempts WHERE attempts.id=agent_runs.id)"""
                )
            if db.execute("INSERT OR IGNORE INTO agent_config VALUES(1,?)", (AgentConfig().model_dump_json(),)).rowcount:
                db.execute("INSERT INTO agent_templates VALUES('job-repair',1,?)", (REPAIR.model_dump_json(),))
            db.execute("INSERT OR IGNORE INTO agent_launcher VALUES(1,?)", (AgentLauncherPreferences().model_dump_json(),))
            db.execute(
                """UPDATE agent_templates SET data=json_set(data,'$.prompt',?)
                   WHERE id='job-repair' AND json_extract(data,'$.prompt')=?""",
                (REPAIR.prompt, LEGACY_REPAIR_PROMPT),
            )
            db.execute(
                """UPDATE agent_templates SET data = json_set(data, '$.description',
                       CASE WHEN id = 'job-repair' AND json_extract(data, '$.prompt') = ? THEN ? ELSE '' END)
                   WHERE json_type(data, '$.description') IS NULL""",
                (REPAIR.prompt, REPAIR.description),
            )
            for name, operation, event in (
                ("submitted", "INSERT", "'job.submitted'"),
                ("initial", "INSERT", STATUS_EVENT_SQL),
                ("transition", "UPDATE OF status", STATUS_EVENT_SQL),
            ):
                db.execute(f"DROP TRIGGER IF EXISTS agent_job_{name}")
                changed = "AND OLD.status != NEW.status" if name == "transition" else ""
                trigger_error = "NULL" if name == "submitted" else "CASE WHEN NEW.status='failed' THEN NEW.error_message END"
                db.execute(
                    f"""
                    CREATE TRIGGER agent_job_{name} AFTER {operation} ON jobs
                    WHEN (SELECT json_extract(data,'$.enabled') FROM agent_config WHERE id=1)
                        AND NOT COALESCE(json_extract(NEW.metadata, '$.imported'), 0)
                        AND json_extract(NEW.metadata,'$.parent_job_id') IS NULL {changed}
                    BEGIN
                        INSERT OR IGNORE INTO agent_signals(template_id,job_id,event,series,trigger_error)
                        SELECT t.id, NEW.job_id, {event},
                            json_array(NEW.user_id,NEW.provider,COALESCE(NEW.config_name,NEW.job_id)), {trigger_error}
                        FROM agent_templates t WHERE json_extract(t.data,'$.enabled') AND (
                            {event} IN (SELECT value FROM json_each(t.data,'$.events'))
                            OR ({event}='job.completed' AND 'job.failed' IN (SELECT value FROM json_each(t.data,'$.events')))
                        );
                    END
                """
                )

            # Retire automatic work queued by older account imports, preserving run history.
            imported = "SELECT job_id FROM jobs WHERE json_extract(metadata, '$.imported')=1"
            db.execute(
                f"UPDATE agent_signals SET processed=1,trigger_error=NULL WHERE processed=0 AND job_id IN ({imported})"
            )
            db.execute(
                f"""UPDATE agent_runs SET status='cancelled' WHERE event!='manual'
                    AND status='queued' AND job_id IN ({imported})"""
            )

    def config(self):
        with self.transaction() as db:
            cfg = json.loads(db.execute("SELECT data FROM agent_config WHERE id=1").fetchone()[0])
            cfg.setdefault("log_retention_jobs", DEFAULT_LOG_RETENTION_JOBS)
            cfg.setdefault("max_context_tokens", None)
            return cfg

    def save_config(self, cfg):
        with self.transaction() as db:
            db.execute("UPDATE agent_config SET data=? WHERE id=1", (cfg.model_dump_json(),))
            self._prune_logs(db, cfg.log_retention_jobs)
            if not cfg.enabled:
                db.execute("DELETE FROM agent_signals WHERE processed=0")
                db.execute("DELETE FROM agent_streaks")
                db.execute(
                    "UPDATE agent_runs SET status='cancelled',token_hash=NULL WHERE status IN ('queued','running','waiting')"
                )
                db.execute("DELETE FROM agent_event_waits")

    def launcher_preferences(self) -> AgentLauncherPreferences:
        with self.transaction() as db:
            data = db.execute("SELECT data FROM agent_launcher WHERE id=1").fetchone()[0]
            return AgentLauncherPreferences.model_validate_json(data)

    def save_launcher_preferences(self, preferences: AgentLauncherPreferences):
        with self.transaction() as db:
            db.execute("UPDATE agent_launcher SET data=? WHERE id=1", (preferences.model_dump_json(),))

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
                        """UPDATE agent_runs SET status='cancelled'
                           WHERE template_id=? AND status IN ('queued','waiting') AND event!='manual'
                           AND event NOT IN (SELECT value FROM json_each(?))""",
                        (template_id, json.dumps(template.events if template.enabled else [])),
                    )
                    self._delete_cancelled_waits(db)
        return dict(id=template_id, builtin=bool(builtin), **template.model_dump())

    def delete_template(self, template_id):
        with self.transaction() as db:
            if not db.execute("DELETE FROM agent_templates WHERE id=? AND builtin=0", (template_id,)).rowcount:
                raise ValueError("Only existing custom templates can be removed")
            db.execute("DELETE FROM agent_streaks WHERE template_id=?", (template_id,))
            db.execute("DELETE FROM agent_signals WHERE template_id=?", (template_id,))
            db.execute(
                "UPDATE agent_runs SET status='cancelled' WHERE template_id=? AND status IN ('queued','waiting')",
                (template_id,),
            )
            self._delete_cancelled_waits(db)

    @staticmethod
    def _delete_cancelled_waits(db):
        db.execute(
            "DELETE FROM agent_event_waits WHERE kind='run' AND target_id IN (SELECT id FROM agent_runs WHERE status='cancelled')"
        )

    @staticmethod
    def _enqueue(db, template_id, job_id, event, template, trigger_error=None):
        run_id = uuid4().hex
        db.execute(
            "INSERT INTO agent_runs(id,template_id,job_id,event,status,template,trigger_error) VALUES(?,?,?,?,'queued',?,?)",
            (run_id, template_id, job_id, event, template, trigger_error),
        )
        return run_id

    def training_jobs(self, environment, user_id):
        with self.transaction() as db:
            rows = db.execute(
                f"""SELECT job_id, status, created_at FROM jobs WHERE {TRAINING_JOBS_SCOPE}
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

    def launch_failed(self, run_id, message, *, selected_at=None, runner_pid=None):
        with self.transaction() as db:
            failed = db.execute(
                """UPDATE agent_runs SET status='failed',output=CASE WHEN output='' THEN ? ELSE output || char(10) || ? END,
                                         token_hash=NULL,touched=?,outcome=?,failure_version=?
                   WHERE id=? AND (
                       (status IN ('queued','waiting') AND touched IS ?)
                       OR (status='running' AND runner_pid = ?)
                   )""",
                (
                    message,
                    message,
                    time.time(),
                    Outcome.runner_failure(run_id, "Agent runner could not finish. See output.").model_dump_json(),
                    uuid4().hex,
                    run_id,
                    selected_at,
                    runner_pid,
                ),
            ).rowcount
            if failed:
                delete_wait(db, "run", run_id)

    def next_run(self, *, with_selection=False):
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT json_extract(data,'$.enabled') FROM agent_config WHERE id=1").fetchone()[0]:
                return None
            now = time.time()
            for row in db.execute(
                "SELECT id FROM agent_runs WHERE status='running' AND touched < ?", (now - 120,)
            ).fetchall():
                outcome = Outcome.runner_failure(row["id"], "Agent runner stopped responding.")
                db.execute(
                    """UPDATE agent_runs SET status='failed',token_hash=NULL,touched=?,outcome=?,failure_version=?,
                                             output=output || char(10) || ?
                       WHERE id=?""",
                    (now, outcome.model_dump_json(), uuid4().hex, outcome.summary, row["id"]),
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
                        self._enqueue(
                            db, signal["template_id"], signal["job_id"], event, signal["data"], signal["trigger_error"]
                        )
                db.execute("UPDATE agent_signals SET processed=1,trigger_error=NULL WHERE seq=?", (signal["seq"],))
            row = db.execute(
                """SELECT r.id,r.touched FROM agent_runs r
                   LEFT JOIN agent_event_waits w ON w.kind='run' AND w.target_id=r.id
                   WHERE r.status IN ('queued','waiting') AND (r.status='queued' OR w.matched=1 OR w.deadline<=?)
                     AND NOT EXISTS(SELECT 1 FROM agent_runs WHERE status='running')
                   ORDER BY r.rowid LIMIT 1""",
                (now,),
            ).fetchone()
            if row:
                return (row["id"], row["touched"]) if with_selection else row["id"]

    def runs(self, *, archived=False, limit=100, offset=0):
        with self.transaction() as db:
            return [
                dict(row)
                for row in db.execute(
                    f"SELECT {RUN_SUMMARY} FROM agent_runs WHERE history_state=? ORDER BY rowid DESC LIMIT ? OFFSET ?",
                    ("archived" if archived else "current", limit, offset),
                )
            ]

    def has_current_runs(self, status):
        with self.transaction() as db:
            return (
                db.execute(
                    "SELECT 1 FROM agent_runs WHERE status=? AND history_state='current' LIMIT 1", (status,)
                ).fetchone()
                is not None
            )

    def archive_completed_runs(self, run_id=None):
        query = "UPDATE agent_runs SET history_state='archived' WHERE status='completed' AND history_state='current'"
        with self.transaction() as db:
            if run_id is None:
                return db.execute(query).rowcount
            return db.execute(query + " AND id=?", (run_id,)).rowcount

    def clear_run_history(self, *, archived=False, include_failed=True):
        status_filter = "status IN ('completed','failed')" if include_failed else "status='completed'"
        eligible = f"history_state=? AND {status_filter}"
        state = "archived" if archived else "current"
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                f"DELETE FROM agent_log_sessions WHERE run_id IN (SELECT id FROM agent_runs WHERE {eligible})",
                (state,),
            )
            return db.execute(
                f"UPDATE agent_runs SET history_state='cleared',output='',trigger_error=NULL,failure_version=NULL WHERE {eligible}",
                (state,),
            ).rowcount

    def unread_failure(self):
        with self.transaction() as db:
            row = db.execute(
                """SELECT id, job_id, failure_version AS version, json_extract(outcome,'$.summary') AS summary
                   FROM agent_runs WHERE failure_version IS NOT NULL AND acknowledged_at IS NULL
                   ORDER BY touched DESC, rowid DESC LIMIT 1"""
            ).fetchone()
            return dict(row) if row else None

    def acknowledge_all_failures(self):
        with self.transaction() as db:
            return db.execute(
                """UPDATE agent_runs SET acknowledged_at=?
                   WHERE failure_version IS NOT NULL AND acknowledged_at IS NULL""",
                (time.time(),),
            ).rowcount

    def acknowledge(self, run_id, version):
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT failure_version FROM agent_runs WHERE id=?", (run_id,)).fetchone()
            if not row:
                raise KeyError("Agent run does not exist")
            if row["failure_version"] != version:
                raise ValueError("This run does not have that failure version")
            db.execute(
                "UPDATE agent_runs SET acknowledged_at=? WHERE id=? AND acknowledged_at IS NULL",
                (time.time(), run_id),
            )

    @staticmethod
    def _retry_id(db, run_id, job_id):
        row = db.execute(
            "SELECT job_id FROM worker_job_retries WHERE principal=? AND idempotency_key=? AND parent_job_id=?",
            (f"agent:{run_id}", run_id, job_id),
        ).fetchone()
        return row[0] if row else None

    def run(self, run_id):
        with self.transaction() as db:
            db.execute("BEGIN")
            row = db.execute(
                f"""SELECT {RUN_SUMMARY},output,outcome,acknowledged_at,history_state,trigger_error,
                           CASE WHEN trigger_error IS NULL AND event IN ('job.failed','host.unavailable')
                                     AND history_state!='cleared' THEN
                               (SELECT error_message FROM jobs WHERE job_id=agent_runs.job_id AND status='failed')
                           END AS current_job_error
                    FROM agent_runs WHERE id=?""",
                (run_id,),
            ).fetchone()
            if not row:
                raise KeyError("Agent run does not exist")
            waiting = db.execute(
                "SELECT job_id,event,deadline FROM agent_event_waits WHERE kind='run' AND target_id=?", (run_id,)
            ).fetchone()
            return dict(
                row,
                outcome=json.loads(row["outcome"]) if row["outcome"] else None,
                retry_job_id=self._retry_id(db, run_id, row["job_id"]),
                wait=dict(waiting) if waiting else None,
            )

    def claim(self, run_id, token, *, runner_pid=None):
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            wake = ready_wait(db, "run", run_id)
            row = db.execute(
                """UPDATE agent_runs AS current SET status='running',token_hash=?,touched=?,runner_pid=?,
                       attempt=COALESCE(attempt,(SELECT COALESCE(MAX(previous.attempt),0)+1 FROM agent_runs previous
                                WHERE previous.job_id=current.job_id))
                   WHERE id=? AND (status='queued' OR (status='waiting' AND ?))
                       AND NOT EXISTS(SELECT 1 FROM agent_runs WHERE status='running') RETURNING *""",
                (self.token_hash(token), time.time(), runner_pid, run_id, wake is not None),
            ).fetchone()
            if row:
                if wake is not None:
                    delete_wait(db, "run", run_id)
                db.execute("INSERT OR IGNORE INTO agent_log_sessions(run_id,job_id) VALUES(?,?)", (run_id, row["job_id"]))
                cfg = json.loads(db.execute("SELECT data FROM agent_config WHERE id=1").fetchone()[0])
                self._prune_logs(db, cfg.get("log_retention_jobs", DEFAULT_LOG_RETENTION_JOBS))
                return dict(row, wait_wake=wake)

    def suspend(self, run_id, output, action):
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            # The template may have been removed or its trigger disabled while the CLI was running.
            if db.execute(
                """UPDATE agent_runs SET status='cancelled',token_hash=NULL,touched=?,output=?
                   WHERE id=? AND status='running' AND NOT EXISTS(
                       SELECT 1 FROM agent_templates t WHERE t.id=agent_runs.template_id AND
                       (agent_runs.event='manual' OR (json_extract(t.data,'$.enabled') AND
                        agent_runs.event IN (SELECT value FROM json_each(t.data,'$.events')))))""",
                (time.time(), output, run_id),
            ).rowcount:
                return False
            row = db.execute("SELECT job_id FROM agent_runs WHERE id=? AND status='running'", (run_id,)).fetchone()
            if not row:
                return False
            job_id = action.job_id if action.job_id is not None else row["job_id"]
            if job_id != row["job_id"] and job_id != self._retry_id(db, run_id, row["job_id"]):
                raise ValueError("An agent run can only wait for its original job or its own retry")
            register_wait(db, "run", run_id, job_id, action)
            db.execute(
                "UPDATE agent_runs SET status='waiting',output=?,token_hash=NULL,touched=? WHERE id=?",
                (output, time.time(), run_id),
            )
            return True

    @staticmethod
    def _prune_logs(db, retention):
        expired = db.execute(
            """UPDATE agent_log_sessions SET expired=1 WHERE expired=0
               AND run_id NOT IN (SELECT id FROM agent_runs WHERE status IN ('waiting','running') OR history_state='archived')
               AND job_id NOT IN (
                   SELECT s.job_id FROM agent_log_sessions s JOIN agent_runs r ON r.id=s.run_id
                   WHERE s.expired=0 AND r.history_state='current'
                   GROUP BY s.job_id ORDER BY MAX(s.rowid) DESC LIMIT ?
               ) RETURNING run_id""",
            (retention,),
        )
        db.executemany("DELETE FROM agent_log_chunks WHERE run_id=?", expired.fetchall())

    def append_log(self, run_id, text):
        if text:
            with self.transaction() as db:
                db.execute(
                    """INSERT INTO agent_log_chunks(run_id,text)
                       SELECT run_id,? FROM agent_log_sessions WHERE run_id=? AND expired=0""",
                    (text, run_id),
                )

    def session_log(self, run_id, after, limit):
        with self.transaction() as db:
            db.execute("BEGIN")
            row = db.execute(
                """SELECT r.status,s.expired FROM agent_runs r LEFT JOIN agent_log_sessions s ON s.run_id=r.id
                   WHERE r.id=? AND r.history_state!='cleared'""",
                (run_id,),
            ).fetchone()
            if not row:
                raise KeyError("Agent run does not exist")
            chunks = db.execute(
                "SELECT seq,text FROM agent_log_chunks WHERE run_id=? AND seq>? ORDER BY seq LIMIT ?",
                (run_id, after, limit + 1),
            ).fetchall()
            page = chunks[:limit]
            previous = None
            if after:
                previous = db.execute(
                    "SELECT text FROM agent_log_chunks WHERE run_id=? AND seq=?", (run_id, after)
                ).fetchone()
            return {
                "status": row["status"],
                "retention": {None: "not_recorded", 0: "retained", 1: "expired"}[row["expired"]],
                "text": "".join(chunk["text"] for chunk in page),
                "cursor": page[-1]["seq"] if page else after,
                "has_more": len(chunks) > limit,
                "starts_mid_line": previous is not None and not previous[0].endswith("\n"),
            }

    @staticmethod
    def token_hash(token):
        return hashlib.sha256(token.encode()).hexdigest()

    def progress(self, run_id, output, status="running", *, outcome=None):
        failure_version = uuid4().hex if outcome is not None and outcome.status in ("failed", "blocked") else None
        with self.transaction() as db:
            return db.execute(
                """UPDATE agent_runs SET output=?,status=?,touched=?,outcome=?,failure_version=?,
                              token_hash=CASE WHEN ?='running' THEN token_hash ELSE NULL END WHERE id=? AND status='running'""",
                (
                    output,
                    status,
                    time.time(),
                    outcome.model_dump_json() if outcome else None,
                    failure_version,
                    status,
                    run_id,
                ),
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

    def job_context(self, job_id, before_attempt=None):
        with self.transaction() as db:
            row = db.execute("SELECT config_name,provider,status,metadata FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row:
                raise ValueError("Original job is no longer available")
            return self._job_context(db, row, job_id, before_attempt)

    def preview_job_context(self, job_id, environment, user_id):
        with self.transaction() as db:
            db.execute("BEGIN")
            row = db.execute(
                f"""SELECT config_name,provider,status,metadata FROM jobs
                    WHERE job_id = ? AND {TRAINING_JOBS_SCOPE}""",
                (job_id, environment, user_id, user_id),
            ).fetchone()
            if not row:
                raise KeyError("Training job not found in the selected environment")
            attempt = db.execute("SELECT COALESCE(MAX(attempt),0)+1 FROM agent_runs WHERE job_id=?", (job_id,)).fetchone()[0]
            return attempt, self._job_context(db, row, job_id, attempt)

    @staticmethod
    def _job_context(db, row, job_id, before_attempt):
        meta = json.loads(row["metadata"] or "{}")
        prior = db.execute(
            """SELECT attempt, json_extract(outcome,'$.last_context') AS last_context,
                      json_extract(outcome,'$.pull_request') AS pull_request,
                      json_extract(outcome,'$.commit') AS "commit"
               FROM agent_runs WHERE job_id=? AND attempt<? AND
                   (last_context IS NOT NULL OR pull_request IS NOT NULL OR "commit" IS NOT NULL)
               ORDER BY attempt DESC LIMIT 1""",
            (job_id, before_attempt),
        ).fetchone()
        return dict(
            last_context=prior["last_context"] if prior else None,
            prior_attempt=(
                dict(attempt=prior["attempt"], pull_request=prior["pull_request"], commit=prior["commit"]) if prior else None
            ),
            config_name=row["config_name"] or "",
            provider=row["provider"] or "",
            status=row["status"],
            worker_ids=meta.get("worker_ids") or ([meta["worker_id"]] if meta.get("worker_id") else []),
        )
