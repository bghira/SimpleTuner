"""Job repository for CRUD operations on training jobs.

This module provides the JobRepository class for managing job persistence,
separated from provider config and audit logging concerns.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from simpletuner.checkpoint_storage import is_checkpoint_name
from simpletuner.worker_protocol import WORKER_JOB_ACTIVE_STATUSES

from ..base import CloudJobStatus, JobType, UnifiedJob
from ..spending import init_spending
from .base import BaseSQLiteStore, get_default_db_path
from .job_runtime import init_job_runtime

logger = logging.getLogger(__name__)

# Schema version for this repository
# v9: Identify previously imported Replicate account history
SCHEMA_VERSION = 9


def _metric_chains(rows, job_id, limit):
    """Follow earlier submissions only. Two resumes of one checkpoint remain independent branches."""
    jobs = {}
    previous_by_directory = {}
    parents = {}
    for row in rows:
        key = row["job_id"]
        scope = (row["user_id"], row["provider"], row["config_name"])
        source = row["source"]
        # Environment storage reuses a worker directory. Managed storage pins the source job explicitly.
        if row["destination"] == "environment" and row["output_dir"] and not row["replay"]:
            directory = (*scope, row["worker_id"], row["output_dir"])
            if not source and row["resume"] == "loaded" and row["requested"] in ("latest", row["loaded_checkpoint"]):
                source = previous_by_directory.get(directory)
            previous_by_directory[directory] = key
        parent = jobs.get(source)
        jobs[key] = row
        if not parent or row["resume"] == "fresh" or parent["status"] in WORKER_JOB_ACTIVE_STATUSES:
            continue
        if scope != (parent["user_id"], parent["provider"], parent["config_name"]):
            continue
        step = row["resume_step"]
        if step is None and is_checkpoint_name(row["checkpoint"] or ""):
            step = int(row["checkpoint"].split("-")[1])
        parents[key] = (source, step)

    if job_id is not None:
        heads = [job_id] if job_id in jobs else []
    else:
        heads = jobs.keys() - {source for source, _ in parents.values()}
        heads = sorted(
            heads,
            key=lambda key: (
                jobs[key]["status"] in WORKER_JOB_ACTIVE_STATUSES,
                jobs[key]["completed_at"] or jobs[key]["started_at"] or jobs[key]["created_at"],
                key,
            ),
            reverse=True,
        )[:limit]

    chains = []
    for key in heads:
        chain = []
        while key in parents:
            source, step = parents[key]
            chain.append((key, step))
            key = source
        chain.append((key, None))
        chains.append(chain[::-1])
    return chains


class JobRepository(BaseSQLiteStore):
    """Repository for job persistence.

    Handles CRUD operations for training jobs, separated from
    provider configuration and audit logging.
    """

    def _get_default_db_path(self) -> Path:
        return get_default_db_path("jobs.db")

    def _init_schema(self) -> None:
        """Initialize the jobs table schema."""
        conn = self._get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()

            # Create jobs table (unified with queue fields as of v5)
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    provider TEXT,
                    status TEXT NOT NULL,
                    config_name TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    cost_usd REAL,
                    hardware_type TEXT,
                    error_message TEXT,
                    output_url TEXT,
                    upload_token TEXT,
                    user_id INTEGER,
                    metadata TEXT DEFAULT '{}',
                    -- Queue/scheduling fields (merged from QueueStore in v5)
                    priority INTEGER NOT NULL DEFAULT 10,
                    priority_override INTEGER,
                    queue_position INTEGER NOT NULL DEFAULT 0,
                    queued_at TEXT,
                    requires_approval INTEGER DEFAULT 0,
                    approval_id INTEGER,
                    attempt INTEGER DEFAULT 1,
                    max_attempts INTEGER DEFAULT 3,
                    team_id TEXT,
                    org_id INTEGER,
                    estimated_cost REAL DEFAULT 0.0,
                    allocated_gpus TEXT,
                    num_processes INTEGER DEFAULT 1
                )
            """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS worker_job_logs (
                    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                    log_tail TEXT NOT NULL,
                    worker_id TEXT NOT NULL,
                    PRIMARY KEY (job_id, worker_id)
                )
                """
            )

            cursor.execute(
                """CREATE TABLE IF NOT EXISTS trainer_rank_observations (
                    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                    worker_id TEXT NOT NULL, rank INTEGER NOT NULL, observation TEXT NOT NULL,
                    PRIMARY KEY (job_id, worker_id, rank)
                )"""
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS worker_job_retries (
                    principal TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    parent_job_id TEXT NOT NULL,
                    required_revision TEXT,
                    job_id TEXT NOT NULL,
                    PRIMARY KEY (principal, idempotency_key)
                )
                """
            )

            # Create indexes for common queries
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC)
            """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)
            """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_upload_token ON jobs(upload_token)
            """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_user_id ON jobs(user_id)
            """
            )

            # Create schema_version table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY
                )
            """
            )

            # Check and run schema migrations
            cursor.execute("SELECT version FROM schema_version LIMIT 1")
            row = cursor.fetchone()
            if row is None:
                cursor.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
            else:
                current_version = row["version"]
                if current_version < SCHEMA_VERSION:
                    self._run_migrations(cursor, current_version, SCHEMA_VERSION)
                    cursor.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))

            # Queue-related indexes (v5) - created after migrations ensure columns exist
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_priority ON jobs(priority DESC)
            """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_queue_position ON jobs(queue_position)
            """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_scheduling ON jobs(status, priority DESC, queued_at ASC)
            """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_team_id ON jobs(team_id)
            """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_org_id ON jobs(org_id)
            """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_local_running ON jobs(job_type, status)
                WHERE job_type = 'local' AND status = 'running'
            """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS worker_run_history (
                    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    worker_id TEXT NOT NULL,
                    started_at TEXT,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (job_id, kind)
                )
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_worker_run_history_kind ON worker_run_history(kind)")
            init_spending(conn)
            init_job_runtime(conn)
            conn.commit()
        except Exception as exc:
            logger.error("Failed to initialize jobs schema: %s", exc)
            raise
        finally:
            conn.close()

    def _run_migrations(self, cursor, from_version: int, to_version: int) -> None:
        """Run schema migrations."""
        logger.info("Running job schema migrations from v%d to v%d", from_version, to_version)

        if from_version < 3 <= to_version:
            # v3: Add user_id column
            cursor.execute("PRAGMA table_info(jobs)")
            existing_columns = {row["name"] for row in cursor.fetchall()}

            if "user_id" not in existing_columns:
                cursor.execute("ALTER TABLE jobs ADD COLUMN user_id INTEGER")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_user_id ON jobs(user_id)")
                logger.info("Added user_id column to jobs table")

        if from_version < 5 <= to_version:
            # v5: Merge queue fields from QueueStore
            cursor.execute("PRAGMA table_info(jobs)")
            existing_columns = {row["name"] for row in cursor.fetchall()}

            queue_columns = [
                ("priority", "INTEGER NOT NULL DEFAULT 10"),
                ("priority_override", "INTEGER"),
                ("queue_position", "INTEGER NOT NULL DEFAULT 0"),
                ("queued_at", "TEXT"),
                ("requires_approval", "INTEGER DEFAULT 0"),
                ("approval_id", "INTEGER"),
                ("attempt", "INTEGER DEFAULT 1"),
                ("max_attempts", "INTEGER DEFAULT 3"),
                ("team_id", "TEXT"),
                ("org_id", "INTEGER"),
                ("estimated_cost", "REAL DEFAULT 0.0"),
                ("allocated_gpus", "TEXT"),
                ("num_processes", "INTEGER DEFAULT 1"),
            ]

            for col_name, col_def in queue_columns:
                if col_name not in existing_columns:
                    cursor.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}")
                    logger.info("Added %s column to jobs table", col_name)

            # Create new indexes
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_priority ON jobs(priority DESC)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_queue_position ON jobs(queue_position)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_scheduling ON jobs(status, priority DESC, queued_at ASC)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_team_id ON jobs(team_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_jobs_org_id ON jobs(org_id)")
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_local_running ON jobs(job_type, status)
                WHERE job_type = 'local' AND status = 'running'
            """
            )
            logger.info("Queue fields merged into jobs table (v5 migration complete)")

        if from_version < 6 <= to_version:
            cursor.execute(
                "UPDATE jobs SET status = 'running' WHERE status = 'training' AND provider IN ('worker', 'kubeflow')"
            )

        if from_version < 7 <= to_version:
            cursor.execute("PRAGMA table_info(worker_job_logs)")
            if "worker_id" not in {row["name"] for row in cursor.fetchall()}:
                cursor.execute("ALTER TABLE worker_job_logs ADD COLUMN worker_id TEXT")

        if from_version < 8 <= to_version:
            cursor.execute("ALTER TABLE worker_job_logs RENAME TO old_worker_job_logs")
            cursor.execute(
                """
                CREATE TABLE worker_job_logs (
                    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                    log_tail TEXT NOT NULL,
                    worker_id TEXT NOT NULL,
                    PRIMARY KEY (job_id, worker_id)
                )
                """
            )
            cursor.execute(
                """
                INSERT INTO worker_job_logs (job_id, log_tail, worker_id)
                SELECT job_id, log_tail, COALESCE(worker_id, '')
                FROM old_worker_job_logs
                """
            )
            cursor.execute("DROP TABLE old_worker_job_logs")

        if from_version < 9 <= to_version:
            # The account importer stored exactly the prediction ID and model.
            cursor.execute(
                """UPDATE jobs SET metadata=json_set(metadata, '$.imported', 1)
                   WHERE job_type='cloud' AND provider='replicate' AND user_id IS NULL
                     AND config_name IS NULL AND queued_at IS NULL
                     AND json_extract(metadata, '$.prediction_id')=job_id
                     AND json_type(metadata, '$.model') IS NOT NULL
                     AND (SELECT COUNT(*) FROM json_each(jobs.metadata))=2"""
            )

    async def add(self, job: UnifiedJob) -> bool:
        """Add a new job to the repository.

        Args:
            job: The job to add.

        Returns:
            True if inserted, False if already exists.
        """
        loop = asyncio.get_running_loop()

        def _insert():
            conn = self._get_connection()
            try:
                inserted = self._insert_job(conn, job)
                conn.commit()
                return inserted
            finally:
                conn.close()

        async with self._lock:
            inserted = await loop.run_in_executor(None, _insert)
            if not inserted:
                logger.debug("Job %s already exists, skipping add", job.job_id)
            return inserted

    @staticmethod
    def _insert_job(conn, job: UnifiedJob) -> bool:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR IGNORE INTO jobs (
                job_id, job_type, provider, status, config_name,
                created_at, started_at, completed_at, cost_usd,
                hardware_type, error_message, output_url, upload_token, user_id, metadata,
                priority, priority_override, queue_position, queued_at,
                requires_approval, approval_id, attempt, max_attempts,
                team_id, org_id, estimated_cost, allocated_gpus, num_processes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                job.job_id,
                job.job_type.value,
                job.provider,
                job.status,
                job.config_name,
                job.created_at,
                job.started_at,
                job.completed_at,
                job.cost_usd,
                job.hardware_type,
                job.error_message,
                job.output_url,
                job.upload_token,
                job.user_id,
                json.dumps(job.metadata),
                job.priority,
                job.priority_override,
                job.queue_position,
                job.queued_at,
                1 if job.requires_approval else 0,
                job.approval_id,
                job.attempt,
                job.max_attempts,
                job.team_id,
                job.org_id,
                job.estimated_cost,
                json.dumps(job.allocated_gpus) if job.allocated_gpus else None,
                job.num_processes,
            ),
        )
        return cursor.rowcount > 0

    async def create_worker_retry(
        self, parent: UnifiedJob, child: UnifiedJob, principal: str, key: str | None, revision: str | None
    ) -> tuple[str, bool]:
        """Record replay lineage, deduplication, and the pending job in one transaction."""

        def create(conn):
            conn.execute("BEGIN IMMEDIATE")
            if key is not None:
                existing = conn.execute(
                    """
                    SELECT parent_job_id, required_revision, job_id FROM worker_job_retries
                    WHERE principal = ? AND idempotency_key = ?
                    """,
                    (principal, key),
                ).fetchone()
                if existing:
                    if (existing["parent_job_id"], existing["required_revision"]) != (parent.job_id, revision):
                        raise ValueError("The idempotency key belongs to a different retry request.")
                    return existing["job_id"], False

            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (parent.job_id,)).fetchone()
            if (
                not row
                or row["provider"] != "worker"
                or row["status"] != parent.status
                or row["user_id"] != parent.user_id
                or json.loads(row["metadata"]) != parent.metadata
            ):
                raise ValueError("The original job changed before the retry could be queued.")

            if not self._insert_job(conn, child):
                raise ValueError("The new retry job ID already exists.")
            if key is not None:
                conn.execute(
                    "INSERT INTO worker_job_retries VALUES (?, ?, ?, ?, ?)",
                    (principal, key, parent.job_id, revision, child.job_id),
                )
            return child.job_id, True

        (result,) = await self.execute_in_transaction([create])
        return result

    def record_rank_observation(self, job_id: str, worker_id: str, observation: dict) -> None:
        """Only the assigned reporter can record a rank. A delayed startup cannot erase a resume result."""
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO trainer_rank_observations (job_id, worker_id, rank, observation)
                   SELECT job_id, :worker, :rank, :report FROM jobs WHERE job_id = :job AND (
                     (:worker = '' AND provider = 'local') OR (:worker != '' AND (
                       json_extract(metadata, '$.worker_id') = :worker OR
                       :worker IN (SELECT value FROM json_each(jobs.metadata, '$.worker_ids')))))
                   ON CONFLICT(job_id, worker_id, rank) DO UPDATE SET observation = excluded.observation
                   WHERE json_extract(excluded.observation, '$.resume') != 'pending'
                      OR json_extract(trainer_rank_observations.observation, '$.resume') = 'pending'""",
                {"job": job_id, "worker": worker_id, "rank": observation["rank"], "report": json.dumps(observation)},
            )

    def rank_observations(self, job_id: str) -> list[dict]:
        with self.transaction() as conn:
            rows = conn.execute(
                """SELECT worker_id, observation FROM trainer_rank_observations WHERE job_id = ?
                   ORDER BY rank, worker_id""",
                (job_id,),
            )
            return [{"worker_id": worker or None, **json.loads(data)} for worker, data in rows]

    async def record_worker_launch_input(self, job_id: str, worker_id: str, launch_input: dict) -> None:
        """Accept the first launch report from each currently assigned rank."""

        def record(conn):
            conn.execute(
                """
                UPDATE jobs SET metadata = json_patch(metadata, ?)
                WHERE job_id = ? AND provider = 'worker' AND status IN ('starting', 'running', 'training')
                  AND (json_extract(metadata, '$.worker_id') = ?
                       OR ? IN (SELECT value FROM json_each(jobs.metadata, '$.worker_ids')))
                  AND ? NOT IN (SELECT key FROM json_each(jobs.metadata, '$.launch_inputs'))
                """,
                (json.dumps({"launch_inputs": {worker_id: launch_input}}), job_id, worker_id, worker_id, worker_id),
            )

        await self.execute_in_transaction([record])

    async def record_worker_checkpoint(
        self,
        job_id: str,
        worker_id: str,
        attempt: int,
        request_id: str,
        session_id: str | None,
        *,
        receipt: dict | None = None,
    ) -> bool:
        """Claim a checkpoint request or record its receipt for the same live assignment."""
        state = {"id": request_id, "session_id": session_id, "attempt": attempt}
        if receipt is not None:
            state["receipt"] = receipt
        where = (
            "job_id = ? AND attempt = ? AND json_extract(metadata, '$.worker_id') = ? "
            "AND status IN ('starting', 'training', 'running')"
        )
        params = [json.dumps(state), job_id, attempt, worker_id]
        if receipt is None:
            where += (
                " AND json_type(metadata, '$.worker_rollover') IS NULL"
                " AND (json_type(metadata, '$.durable_checkpoint') IS NULL "
                "OR json_type(metadata, '$.durable_checkpoint.receipt') IS NOT NULL)"
            )
        else:
            where += (
                " AND json_extract(metadata, '$.durable_checkpoint.id') = ? "
                "AND json_extract(metadata, '$.durable_checkpoint.session_id') IS ? "
                "AND (json_type(metadata, '$.durable_checkpoint.receipt') IS NULL "
                "OR json_extract(metadata, '$.durable_checkpoint.receipt') = json(?))"
            )
            params += [request_id, session_id, json.dumps(receipt)]

        metadata = "json_set(metadata, '$.durable_checkpoint', json(?))"
        if receipt is not None and "uri" in receipt:
            metadata = "json_set(metadata, '$.durable_checkpoint', json(?), '$.last_durable_checkpoint', json(?))"
            params.insert(1, json.dumps(state))

        def record(conn):
            return conn.execute(f"UPDATE jobs SET metadata = {metadata} WHERE {where}", params).rowcount == 1

        (updated,) = await self.execute_in_transaction([record])
        return updated

    async def begin_worker_rollover(
        self, job_id: str, worker_id: str, attempt: int, session_id: str, request_id: str
    ) -> dict | None:
        """Atomically mark a planned stop and claim its checkpoint request."""

        def begin(conn):
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT metadata FROM jobs WHERE job_id = ? AND attempt = ? AND provider = 'worker'
                   AND status IN ('running', 'starting', 'training')
                   AND json_extract(metadata, '$.worker_id') = ?
                   AND json_extract(metadata, '$.worker_session_id') = ?
                   AND json_extract(metadata, '$.worker_ids') IS NULL""",
                (job_id, attempt, worker_id, session_id),
            ).fetchone()
            if not row:
                return None
            metadata = json.loads(row["metadata"])
            if state := metadata.get("worker_rollover"):
                return state
            checkpoint = metadata.get("durable_checkpoint") or {}
            if (
                checkpoint.get("session_id") == session_id
                and checkpoint.get("attempt") == attempt
                and "receipt" not in checkpoint
            ):
                request = checkpoint
            else:
                request = {"id": request_id, "session_id": session_id, "attempt": attempt}
            metadata["durable_checkpoint"] = request
            state = {"request_id": request["id"], "session_id": session_id}
            metadata["worker_rollover"] = state
            conn.execute("UPDATE jobs SET metadata = ? WHERE job_id = ?", (json.dumps(metadata), job_id))
            return state

        (state,) = await self.execute_in_transaction([begin])
        return state

    async def finish_worker_rollover(
        self, job_id: str, worker_id: str, attempt: int, session_id: str, now: datetime, *, incompatibility: str | None
    ) -> bool:
        """Claim the replacement attempt or fail if this process saved no usable checkpoint."""

        def finish(conn):
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, metadata FROM jobs WHERE job_id = ? AND attempt = ? AND provider = 'worker'",
                (job_id, attempt),
            ).fetchone()
            if not row or row["status"] not in WORKER_JOB_ACTIVE_STATUSES:
                return False
            metadata = json.loads(row["metadata"])
            if metadata.get("worker_id") != worker_id or metadata.get("worker_session_id") != session_id:
                return False
            request = metadata.get("durable_checkpoint") or {}
            rollover = metadata.pop("worker_rollover", {})
            receipt = (
                request.get("receipt", {})
                if (
                    rollover.get("session_id") == session_id
                    and request.get("id") == rollover.get("request_id")
                    and request.get("session_id") == session_id
                    and request.get("attempt") == attempt
                )
                else {}
            )
            error = incompatibility
            if not receipt.get("uri"):
                error = (
                    "Worker reached its lifetime without saving a durable checkpoint. Check the S3 publishing destination."
                )
            if error:
                conn.execute(
                    "UPDATE jobs SET status = 'failed', completed_at = ?, error_message = ? WHERE job_id = ?",
                    (now.isoformat(), error, job_id),
                )
                return True

            metadata.setdefault("worker_rollover_history", []).append(
                {"attempt": attempt, "session_id": session_id, "checkpoint": receipt}
            )
            launch_input = (metadata.get("launch_inputs") or {}).get(worker_id, {})
            metadata["worker_resume"] = {
                "worker_id": worker_id,
                "uri": receipt["uri"],
                "config_sha256": launch_input.get("config_sha256"),
                "dataset_sha256": launch_input.get("dataset_sha256"),
            }
            for field in (
                "worker_id",
                "worker_session_id",
                "durable_checkpoint",
                "needs_reconciliation",
                "launch_inputs",
            ):
                metadata.pop(field, None)
            conn.execute(
                """UPDATE jobs SET status = 'pending', attempt = attempt + 1, metadata = ?,
                          started_at = NULL, completed_at = NULL, error_message = NULL
                   WHERE job_id = ?""",
                (json.dumps(metadata), job_id),
            )
            return True

        (claimed,) = await self.execute_in_transaction([finish])
        return claimed

    async def update(
        self,
        job_id: str,
        updates: Dict[str, Any],
        *,
        worker_id: str | None = None,
        worker_log_tail: str | None = None,
        expected_status: str | None = None,
        expected_attempt: int | None = None,
    ) -> bool:
        """Update an existing job.

        Args:
            job_id: The job ID to update.
            updates: Dictionary of field updates.
            worker_id: Require the job to still be assigned to this worker.
            worker_log_tail: Record the worker's final output with its status update.
            expected_status: Require this status before applying the update.
            expected_attempt: Require this attempt before applying the update.

        Returns:
            True if the update matched the job, its assignment and status.
        """
        loop = asyncio.get_running_loop()

        def _update():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()

                set_clauses = []
                values = []
                for key, value in updates.items():
                    if key == "metadata":
                        set_clauses.append("metadata = json_patch(metadata, ?)")
                        values.append(json.dumps(value))
                    else:
                        set_clauses.append(f"{key} = ?")
                        values.append(value)

                if not set_clauses:
                    return False

                values.append(job_id)
                query = f"UPDATE jobs SET {', '.join(set_clauses)} WHERE job_id = ?"
                if worker_id is not None:
                    query += " AND json_extract(metadata, '$.worker_id') = ?"
                    values.append(worker_id)
                    if "status" in updates and updates["status"] != "cancelled":
                        query += " AND status != 'cancelled'"
                if expected_status is not None:
                    query += " AND status = ?"
                    values.append(expected_status)
                if expected_attempt is not None:
                    query += " AND attempt = ? AND status IN ('starting', 'training', 'running')"
                    values.append(expected_attempt)
                cursor.execute(query, values)
                updated = cursor.rowcount > 0
                if updated and worker_log_tail is not None:
                    self._write_worker_log_tail(conn, job_id, worker_log_tail, worker_id)
                conn.commit()
                return updated
            finally:
                conn.close()

        async with self._lock:
            return await loop.run_in_executor(None, _update)

    @staticmethod
    def _write_worker_log_tail(conn, job_id: str, log_tail: str, worker_id: str | None) -> None:
        conn.execute(
            """
            INSERT INTO worker_job_logs (job_id, log_tail, worker_id) VALUES (?, ?, ?)
            ON CONFLICT(job_id, worker_id) DO UPDATE SET log_tail = excluded.log_tail
            WHERE worker_job_logs.log_tail != excluded.log_tail
            """,
            (job_id, log_tail, worker_id or ""),
        )

    async def finish_group_member(self, job_id, worker_id, status, error, log_tail) -> bool:
        """Return true only to the reporter that moved the whole job to a terminal state."""

        def finish(conn):
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT metadata, status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return False
            metadata = json.loads(row["metadata"])
            members = metadata.get("worker_ids", [])
            completed = set(metadata.get("completed_workers", []))
            if worker_id not in members:
                return False
            if metadata.get("group_check") and worker_id not in metadata.get("check_results", {}):
                conn.execute(
                    "UPDATE jobs SET metadata = json_patch(metadata, ?) WHERE job_id = ?",
                    (json.dumps({"check_results": {worker_id: status}}), job_id),
                )
            if row["status"] not in {"starting", "running", "training", "failed"} or worker_id in completed:
                return False
            if log_tail:
                self._write_worker_log_tail(conn, job_id, log_tail, worker_id)
            if row["status"] == "failed":
                return False
            if status == "completed":
                completed.add(worker_id)
                conn.execute(
                    "UPDATE jobs SET metadata = json_set(metadata, '$.completed_workers', json(?)) WHERE job_id = ?",
                    (json.dumps(sorted(completed)), job_id),
                )
                if completed != set(members):
                    return False
            conn.execute(
                "UPDATE jobs SET status = ?, completed_at = ?, error_message = ? WHERE job_id = ?",
                (status, datetime.now(timezone.utc).isoformat(), error, job_id),
            )
            return True

        (result,) = await self.execute_in_transaction([finish])
        return result

    async def record_worker_heartbeat(self, job_id: str, worker_id: str, log_tail: str | None) -> None:
        """Store output and clear a stale local PID error for an active remote job."""
        orphan_error = "Job orphaned (no PID tracked)"

        def _record(conn):
            updated = conn.execute(
                """
                UPDATE jobs
                SET error_message = CASE WHEN error_message = ? THEN NULL ELSE error_message END,
                    completed_at = CASE WHEN error_message = ? THEN NULL ELSE completed_at END
                WHERE job_id = ? AND provider IN ('worker', 'kubeflow')
                  AND status IN ('starting', 'training', 'running')
                  AND (
                    json_extract(metadata, '$.worker_id') = ?
                    OR ? IN (SELECT value FROM json_each(jobs.metadata, '$.worker_ids'))
                  )
                  AND ? NOT IN (SELECT value FROM json_each(jobs.metadata, '$.completed_workers'))
                  AND (error_message = ? OR ? IS NOT NULL)
                """,
                (orphan_error, orphan_error, job_id, worker_id, worker_id, worker_id, orphan_error, log_tail),
            ).rowcount
            if updated and log_tail is not None:
                self._write_worker_log_tail(conn, job_id, log_tail, worker_id)

        await self.execute_in_transaction([_record])

    async def get_worker_log_tails(self, job_id: str) -> dict[str, str]:
        """Fetch bounded log tails keyed by the reporting worker."""

        def _read():
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    "SELECT worker_id, log_tail FROM worker_job_logs WHERE job_id = ? ORDER BY worker_id", (job_id,)
                )
                return {row["worker_id"]: row["log_tail"] for row in rows}
            finally:
                conn.close()

        return await asyncio.to_thread(_read)

    async def get_worker_log_tail(self, job_id: str) -> str | None:
        tails = await self.get_worker_log_tails(job_id)
        return "\n".join(tails.values()) if tails else None

    _WORKER_LOG_SOURCE = """COALESCE(NULLIF(worker_job_logs.worker_id, ''), CASE
        WHEN jobs.status IN ('starting', 'running', 'training')
          OR NOT COALESCE(json_array_length(jobs.metadata, '$.worker_ids'), 0)
        THEN json_extract(jobs.metadata, '$.worker_id')
    END)"""

    async def latest_worker_log(self, worker_id: str, user_id: int | None) -> tuple[str, str] | None:
        def _read():
            with self.transaction() as conn:
                row = conn.execute(
                    f"""
                    SELECT jobs.job_id, log_tail FROM worker_job_logs JOIN jobs USING (job_id)
                    WHERE {self._WORKER_LOG_SOURCE} = ? AND (? IS NULL OR jobs.user_id = ?)
                      AND jobs.provider IN ('worker', 'kubeflow') AND trim(log_tail) != ''
                    ORDER BY COALESCE(jobs.started_at, jobs.created_at) DESC, worker_job_logs.worker_id DESC
                    LIMIT 1
                    """,
                    (worker_id, user_id, user_id),
                ).fetchone()
                return (row["job_id"], row["log_tail"]) if row else None

        return await asyncio.to_thread(_read)

    async def list_worker_log_tails(self, user_id: int | None, since: datetime) -> list[tuple[str, str, str]]:
        """Return visible active and recently finished log tails with a known source."""

        def _read():
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    f"""
                    SELECT jobs.job_id, log_tail, {self._WORKER_LOG_SOURCE} AS source_id
                    FROM worker_job_logs JOIN jobs USING (job_id)
                    WHERE jobs.provider = 'worker' AND (? IS NULL OR jobs.user_id = ?)
                      AND NOT COALESCE(json_extract(jobs.metadata, '$.group_check'), 0)
                      AND (jobs.status IN ('starting', 'running', 'training') OR jobs.completed_at >= ?)
                    """,
                    (user_id, user_id, since.isoformat()),
                )
                return [(row["job_id"], row["source_id"], row["log_tail"]) for row in rows if row["source_id"]]
            finally:
                conn.close()

        return await asyncio.to_thread(_read)

    _WORKER_ASSIGNMENT = """
        provider IN ('worker', 'kubeflow')
        AND (? IS NULL OR user_id = ?)
        AND json_extract(metadata, '$.worker_id') IS NOT NULL
        AND NOT COALESCE(json_extract(metadata, '$.group_check'), 0)
    """

    async def save_worker_run_history(self, job: UnifiedJob, kind: str, payload: dict | list) -> bool:
        """Save history only while the reported assignment still belongs to this job."""
        worker_id = job.metadata["worker_id"]

        def _save(conn):
            return (
                conn.execute(
                    """
                INSERT INTO worker_run_history AS saved (job_id, kind, worker_id, started_at, payload)
                SELECT job_id, ?, ?, started_at, ? FROM jobs
                WHERE job_id = ? AND started_at IS ? AND json_extract(metadata, '$.worker_id') = ?
                  AND provider IN ('worker', 'kubeflow')
                  AND NOT COALESCE(json_extract(metadata, '$.group_check'), 0)
                ON CONFLICT(job_id, kind) DO UPDATE SET worker_id = excluded.worker_id,
                    started_at = excluded.started_at,
                    payload = CASE
                        WHEN saved.kind = 'metrics' AND saved.worker_id = excluded.worker_id
                            AND saved.started_at IS excluded.started_at
                            AND json_extract(saved.payload, '$.environment') IS NOT NULL
                        THEN json_set(excluded.payload, '$.environment', json_extract(saved.payload, '$.environment'))
                        ELSE excluded.payload
                    END
                """,
                    (kind, worker_id, json.dumps(payload), job.job_id, job.started_at, worker_id),
                ).rowcount
                > 0
            )

        (saved,) = await self.execute_in_transaction([_save])
        return saved

    async def get_worker_run_history(self, job: UnifiedJob, kind: str) -> dict | list | None:
        def _load():
            with self.transaction() as conn:
                row = conn.execute(
                    """
                    SELECT payload FROM worker_run_history
                    WHERE job_id = ? AND kind = ? AND started_at IS ? AND worker_id = ?
                    """,
                    (job.job_id, kind, job.started_at, (job.metadata or {}).get("worker_id")),
                ).fetchone()
                return json.loads(row["payload"]) if row else None

        return await asyncio.to_thread(_load)

    def check_environment_merge(self, names: list[str]) -> None:
        with self.transaction() as conn:
            active = conn.execute(
                """
                SELECT 1 FROM jobs WHERE config_name IN (SELECT value FROM json_each(?))
                  AND status IN ('pending', 'queued', 'starting', 'running', 'training', 'uploading')
                LIMIT 1
                """,
                (json.dumps(names),),
            ).fetchone()
            if active:
                raise ValueError("Wait for queued or active training jobs to finish before merging these environments.")

    def merge_worker_metrics(self, sources: list[str], target: str, owner: int) -> None:
        """Group saved metrics under the target while preserving job and checkpoint ancestry."""
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE worker_run_history AS history
                SET payload = json_set(payload, '$.environment', ?)
                FROM jobs
                WHERE history.job_id = jobs.job_id AND history.kind = 'metrics' AND jobs.user_id = ?
                  AND COALESCE(json_extract(history.payload, '$.environment'), jobs.config_name)
                      IN (SELECT value FROM json_each(?))
                """,
                (target, owner, json.dumps(sources)),
            )

    async def worker_metric_histories(
        self, user_id: int | None, *, job_id: str | None = None, limit: int = 100
    ) -> list[list[tuple[UnifiedJob, dict, int | None]]]:
        """Load the selected runs and their checkpoint ancestors in one read transaction."""

        def read():
            with self.transaction() as conn:
                conn.execute("BEGIN")
                rows = conn.execute(
                    """
                    SELECT jobs.job_id, jobs.user_id, jobs.config_name, jobs.provider, jobs.status,
                           jobs.started_at, jobs.completed_at, jobs.created_at, history.worker_id,
                           json_extract(metadata, '$.checkpoint_source.job_id') AS source,
                           json_extract(metadata, '$.checkpoint_source.name') AS checkpoint,
                           json_extract(metadata, '$.output_destination.kind') AS destination,
                           json_extract(metadata, '$.replay_output_nonce') IS NOT NULL AS replay,
                           COALESCE(json_extract(metadata, '$.config."--output_dir"'),
                                    json_extract(metadata, '$.config.output_dir')) AS output_dir,
                           COALESCE(json_extract(metadata, '$.config."--resume_from_checkpoint"'),
                                    json_extract(metadata, '$.config.resume_from_checkpoint')) AS requested,
                           json_extract(observation, '$.resume') AS resume,
                           json_extract(observation, '$.checkpoint') AS loaded_checkpoint,
                           json_extract(observation, '$.resume_step') AS resume_step
                    FROM worker_run_history AS history JOIN jobs USING (job_id)
                    LEFT JOIN trainer_rank_observations AS ranks
                      ON ranks.job_id = jobs.job_id AND ranks.worker_id = history.worker_id AND ranks.rank = 0
                    WHERE history.kind = 'metrics' AND (:owner IS NULL OR jobs.user_id = :owner)
                      AND history.worker_id = json_extract(jobs.metadata, '$.worker_id')
                      AND history.started_at IS jobs.started_at
                      AND (:job IS NULL OR jobs.config_name IS (SELECT config_name FROM jobs WHERE job_id = :job))
                    ORDER BY COALESCE(jobs.started_at, jobs.created_at), jobs.rowid
                    """,
                    {"owner": user_id, "job": job_id},
                )
                chains = _metric_chains(rows, job_id, limit)
                ids = {key for chain in chains for key, _ in chain}
                histories = {
                    row["job_id"]: (self._row_to_job(row), json.loads(row["payload"]))
                    for row in conn.execute(
                        """
                        SELECT jobs.*, history.payload FROM jobs JOIN worker_run_history AS history USING (job_id)
                        WHERE history.kind = 'metrics' AND jobs.job_id IN (SELECT value FROM json_each(?))
                        """,
                        (json.dumps(list(ids)),),
                    )
                }
                return [[(*histories[key], step) for key, step in chain] for chain in chains]

        return await asyncio.to_thread(read)

    async def worker_resume_runs(self, owner, environment, source_id=None):
        def lookup():
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """
                    SELECT job_id, job_type, provider, status, config_name, created_at, started_at, user_id,
                           json_object('output_destination', json_extract(metadata, '$.output_destination'),
                                       'worker_id', json_extract(metadata, '$.worker_id'),
                                       'worker_ids', json_extract(metadata, '$.worker_ids'),
                                       'output_directory', json_extract(metadata, '$.output_directory'),
                                       'worker_output_archive', json_extract(metadata, '$.worker_output_archive')) AS metadata
                    FROM jobs
                    WHERE user_id = ? AND config_name = ? AND provider = 'worker' AND (? IS NULL OR job_id = ?)
                      AND started_at IS NOT NULL AND status IN ('completed', 'failed', 'cancelled')
                      AND json_extract(metadata, '$.output_destination.kind') IN ('return', 'directory', 'hub', 's3')
                    ORDER BY started_at DESC, job_id DESC
                    """,
                    (owner, environment, source_id, source_id),
                )
                return [
                    UnifiedJob(
                        **{**dict(row), "job_type": JobType(row["job_type"]), "metadata": json.loads(row["metadata"])}
                    )
                    for row in rows
                ]
            finally:
                conn.close()

        return await asyncio.to_thread(lookup)

    async def get_checkpoint_source_job(self, environment: str, user_id: int | None) -> UnifiedJob | None:
        """Prefer live training, then the last run that started in this environment."""

        def _get():
            conn = self._get_connection()
            try:
                row = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE config_name = ? AND (? IS NULL OR user_id = ?)
                      AND NOT COALESCE(json_extract(metadata, '$.group_check'), 0)
                      AND ((COALESCE(provider, 'local') = 'local' AND job_type = 'local')
                           OR (provider IN ('worker', 'kubeflow') AND json_extract(metadata, '$.worker_id') IS NOT NULL))
                      AND (status IN ('starting', 'running', 'training')
                           OR (started_at IS NOT NULL AND status IN ('completed', 'failed', 'cancelled')))
                    ORDER BY (status IN ('starting', 'running', 'training')) DESC,
                             COALESCE(started_at, created_at) DESC, job_id DESC
                    LIMIT 1
                    """,
                    (environment, user_id, user_id),
                ).fetchone()
                return self._row_to_job(row) if row else None
            finally:
                conn.close()

        return await asyncio.to_thread(_get)

    async def list_active_worker_environments(self, user_id: int | None) -> set[str]:
        def _list():
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    f"""SELECT DISTINCT config_name FROM jobs WHERE {self._WORKER_ASSIGNMENT}
                        AND status IN ('starting', 'running', 'training')""",
                    (user_id, user_id),
                )
                return {row["config_name"] for row in rows}
            finally:
                conn.close()

        return await asyncio.to_thread(_list)

    async def get_worker_source_job(
        self, environment: str, user_id: int | None, *, active_only: bool = False
    ) -> UnifiedJob | None:
        """Prefer live training, then the most recent visible worker assignment."""

        def _get():
            with self.transaction() as conn:
                row = conn.execute(
                    f"""
                    SELECT * FROM jobs WHERE {self._WORKER_ASSIGNMENT} AND config_name = ?
                      AND (status IN ('starting', 'running', 'training') OR
                           (NOT ? AND started_at IS NOT NULL AND status IN ('completed', 'failed', 'cancelled')))
                    ORDER BY (status IN ('starting', 'running', 'training')) DESC,
                             COALESCE(started_at, created_at) DESC, job_id DESC
                    LIMIT 1
                    """,
                    (user_id, user_id, environment, active_only),
                ).fetchone()
                return self._row_to_job(row) if row else None

        return await asyncio.to_thread(_get)

    async def get(self, job_id: str) -> Optional[UnifiedJob]:
        """Get a job by ID.

        Args:
            job_id: The job ID to retrieve.

        Returns:
            The job if found, None otherwise.
        """
        loop = asyncio.get_running_loop()

        def _get():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
                row = cursor.fetchone()
                if row:
                    return self._row_to_job(row)
                return None
            finally:
                conn.close()

        return await loop.run_in_executor(None, _get)

    async def get_by_upload_token(self, upload_token: str) -> Optional[UnifiedJob]:
        """Get a job by its upload token (for S3 auth validation).

        Args:
            upload_token: The upload token to search for.

        Returns:
            The job if found and active, None otherwise.
        """
        if not upload_token:
            return None

        active_statuses = (
            CloudJobStatus.PENDING.value,
            CloudJobStatus.UPLOADING.value,
            CloudJobStatus.QUEUED.value,
            CloudJobStatus.RUNNING.value,
        )

        loop = asyncio.get_running_loop()

        def _get():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                placeholders = ",".join("?" * len(active_statuses))
                cursor.execute(
                    f"SELECT * FROM jobs WHERE upload_token = ? AND status IN ({placeholders})",
                    (upload_token, *active_statuses),
                )
                row = cursor.fetchone()
                if row:
                    return self._row_to_job(row)
                return None
            finally:
                conn.close()

        return await loop.run_in_executor(None, _get)

    async def list_active_training_jobs(self, environment: str | None = None) -> list[UnifiedJob]:
        """Return jobs that have started training or are preparing to train."""

        def _list():
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE status IN ('starting', 'running', 'training')
                      AND (? IS NULL OR config_name = ?)
                      AND NOT COALESCE(json_extract(metadata, '$.group_check'), 0)
                    ORDER BY COALESCE(started_at, created_at) DESC
                    """,
                    (environment, environment),
                )
                return [self._row_to_job(row) for row in rows]
            finally:
                conn.close()

        return await asyncio.to_thread(_list)

    @staticmethod
    def list_filters(
        job_type: JobType | None,
        status: str | tuple[str, ...] | None,
        user_id: int | None,
        provider: str | None,
        *,
        requires_approval: bool | None = None,
    ) -> tuple[str, list[Any]]:
        query = "WHERE 1=1"
        params = []
        if job_type:
            query += " AND job_type = ?"
            params.append(job_type.value)
        if isinstance(status, tuple):
            placeholders = ", ".join("?" for _ in status)
            query += f" AND status IN ({placeholders})"
            params.extend(status)
        elif status:
            query += " AND status = ?"
            params.append(status)
        if requires_approval is not None:
            query += " AND COALESCE(requires_approval, 0) = ?"
            params.append(requires_approval)
        if user_id is not None:
            query += " AND user_id = ?"
            params.append(user_id)
        if provider == "local" and job_type == JobType.LOCAL:
            query += " AND (provider = 'local' OR provider IS NULL)"
        elif provider:
            query += " AND provider = ?"
            params.append(provider)
        return query, params

    async def finished_job_ids(
        self, job_type: JobType | None, status: str | None, user_id: int | None, provider: str | None
    ) -> list[str]:
        """Snapshot matching IDs without fetching job metadata or limiting the result to one page."""
        where, params = self.list_filters(job_type, status, user_id, provider)
        terminal = sorted(CloudJobStatus.terminal_values())
        placeholders = ", ".join("?" for _ in terminal)

        def read(conn):
            rows = conn.execute(f"SELECT job_id FROM jobs {where} AND status IN ({placeholders})", [*params, *terminal])
            return [row["job_id"] for row in rows]

        (ids,) = await self.execute_in_transaction([read])
        return ids

    async def list(
        self,
        limit: int = 100,
        offset: int = 0,
        job_type: Optional[JobType] = None,
        status: str | tuple[str, ...] | None = None,
        user_id: Optional[int] = None,
        provider: Optional[str] = None,
        *,
        job_ids: Optional[List[str]] = None,
        requires_approval: bool | None = None,
    ) -> List[UnifiedJob]:
        """List jobs with optional filtering and pagination.

        Args:
            limit: Maximum number of jobs to return.
            offset: Number of jobs to skip for pagination.
            job_type: Filter by job type (local/cloud).
            status: Filter by one or more job statuses.
            user_id: Filter by user ID (for job isolation).
            provider: Filter by cloud provider (e.g., 'runpod', 'lambda').
            job_ids: Limit the result to these jobs.
            requires_approval: Filter by the job's approval flag.

        Returns:
            List of UnifiedJob objects.
        """
        if job_ids == []:
            return []
        loop = asyncio.get_running_loop()

        def _list():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                where, params = self.list_filters(job_type, status, user_id, provider, requires_approval=requires_approval)
                query = "SELECT * FROM jobs " + where

                if job_ids:
                    placeholders = ", ".join("?" for _ in job_ids)
                    query += f" AND job_id IN ({placeholders})"
                    params.extend(job_ids)

                query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
                params.append(limit)
                params.append(offset)

                cursor.execute(query, params)
                return [self._row_to_job(row) for row in cursor.fetchall()]
            finally:
                conn.close()

        return await loop.run_in_executor(None, _list)

    async def delete(
        self, job_id: str, *, expected_status: str | None = None, on_delete: Callable[[], None] | None = None
    ) -> bool:
        """Delete a matching row and its associated logs in the same write transaction."""

        def remove(conn):
            query = "DELETE FROM jobs WHERE job_id = ?"
            params = [job_id]
            if expected_status is not None:
                query += " AND status = ?"
                params.append(expected_status)
            deleted = conn.execute(query, params).rowcount > 0
            if deleted and on_delete:
                on_delete()
            return deleted

        (deleted,) = await self.execute_in_transaction([remove])
        return deleted

    async def cleanup_old(self, retention_days: int = 90) -> int:
        """Remove jobs older than retention_days.

        Args:
            retention_days: Number of days to retain jobs.

        Returns:
            Number of jobs removed.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        cutoff_iso = cutoff.isoformat()

        loop = asyncio.get_running_loop()

        def _cleanup():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM jobs WHERE created_at < ?", (cutoff_iso,))
                conn.commit()
                return cursor.rowcount
            finally:
                conn.close()

        async with self._lock:
            return await loop.run_in_executor(None, _cleanup)

    async def get_history_for_chart(self, days: int = 30) -> List[Dict[str, Any]]:
        """Get job history aggregated by day for chart display.

        Args:
            days: Number of days of history.

        Returns:
            List of daily aggregates.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        cutoff_iso = cutoff.isoformat()

        loop = asyncio.get_running_loop()

        def _aggregate():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT
                        date(created_at) as date_key,
                        COUNT(*) as total_jobs,
                        SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                        SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed,
                        SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) as cancelled,
                        SUM(CASE WHEN job_type = 'local' THEN 1 ELSE 0 END) as local_jobs,
                        SUM(CASE WHEN job_type = 'cloud' THEN 1 ELSE 0 END) as cloud_jobs,
                        COALESCE(SUM(cost_usd), 0) as total_cost_usd
                    FROM jobs
                    WHERE created_at >= ?
                    GROUP BY date(created_at)
                    ORDER BY date_key
                """,
                    (cutoff_iso,),
                )

                return [
                    {
                        "date": row["date_key"],
                        "total_jobs": row["total_jobs"],
                        "completed": row["completed"],
                        "failed": row["failed"],
                        "cancelled": row["cancelled"],
                        "local_jobs": row["local_jobs"],
                        "cloud_jobs": row["cloud_jobs"],
                        "total_cost_usd": row["total_cost_usd"],
                    }
                    for row in cursor.fetchall()
                ]
            finally:
                conn.close()

        return await loop.run_in_executor(None, _aggregate)

    async def get_metrics_summary(self, days: int = 30) -> Dict[str, Any]:
        """Get summary metrics for the dashboard.

        Args:
            days: Number of days to summarize.

        Returns:
            Dictionary of metrics.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        cutoff_iso = cutoff.isoformat()

        loop = asyncio.get_running_loop()

        def _summarize():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()

                cursor.execute(
                    """
                    SELECT
                        COUNT(*) as total_jobs,
                        COALESCE(SUM(cost_usd), 0) as total_cost
                    FROM jobs
                    WHERE created_at >= ?
                """,
                    (cutoff_iso,),
                )
                totals = cursor.fetchone()

                cursor.execute(
                    """
                    SELECT status, COUNT(*) as count
                    FROM jobs
                    WHERE created_at >= ?
                    GROUP BY status
                """,
                    (cutoff_iso,),
                )
                status_counts = {row["status"]: row["count"] for row in cursor.fetchall()}

                cursor.execute(
                    """
                    SELECT AVG(
                        (julianday(completed_at) - julianday(started_at)) * 86400
                    ) as avg_duration
                    FROM jobs
                    WHERE created_at >= ?
                      AND status = 'completed'
                      AND started_at IS NOT NULL
                      AND completed_at IS NOT NULL
                """,
                    (cutoff_iso,),
                )
                avg_row = cursor.fetchone()
                avg_duration = avg_row["avg_duration"] if avg_row else None

                return {
                    "total_cost_30d": totals["total_cost"],
                    "job_count_30d": totals["total_jobs"],
                    "avg_job_duration_seconds": avg_duration,
                    "jobs_by_status": status_counts,
                }
            finally:
                conn.close()

        return await loop.run_in_executor(None, _summarize)

    def _row_to_job(self, row) -> UnifiedJob:
        """Convert a database row to a UnifiedJob."""
        metadata = {}
        if row["metadata"]:
            try:
                metadata = json.loads(row["metadata"])
            except json.JSONDecodeError:
                pass

        # Handle columns that may not exist in older databases
        def safe_get(key, default=None):
            try:
                val = row[key]
                return val if val is not None else default
            except (IndexError, KeyError):
                return default

        # Parse allocated_gpus from JSON
        allocated_gpus = None
        allocated_gpus_str = safe_get("allocated_gpus")
        if allocated_gpus_str:
            try:
                allocated_gpus = json.loads(allocated_gpus_str)
            except json.JSONDecodeError:
                pass

        return UnifiedJob(
            job_id=row["job_id"],
            job_type=JobType(row["job_type"]),
            provider=row["provider"],
            status=row["status"],
            config_name=row["config_name"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            cost_usd=row["cost_usd"],
            hardware_type=row["hardware_type"],
            error_message=row["error_message"],
            output_url=row["output_url"],
            upload_token=row["upload_token"],
            user_id=safe_get("user_id"),
            metadata=metadata,
            # Queue/scheduling fields (v5)
            priority=safe_get("priority", 10),
            priority_override=safe_get("priority_override"),
            queue_position=safe_get("queue_position", 0),
            queued_at=safe_get("queued_at"),
            requires_approval=bool(safe_get("requires_approval", 0)),
            approval_id=safe_get("approval_id"),
            attempt=safe_get("attempt", 1),
            max_attempts=safe_get("max_attempts", 3),
            team_id=safe_get("team_id"),
            org_id=safe_get("org_id"),
            estimated_cost=safe_get("estimated_cost", 0.0),
            allocated_gpus=allocated_gpus,
            num_processes=safe_get("num_processes", 1),
        )

    # --- Queue/Scheduling Methods (merged from QueueStore) ---

    async def mark_running(self, job_id: str) -> bool:
        """Mark a job as running and set started_at timestamp."""
        now = datetime.now(timezone.utc).isoformat()
        return await self.update(job_id, {"status": CloudJobStatus.RUNNING.value, "started_at": now})

    async def mark_completed(self, job_id: str) -> bool:
        """Mark a job as completed and set completed_at timestamp."""
        now = datetime.now(timezone.utc).isoformat()
        return await self.update(job_id, {"status": CloudJobStatus.COMPLETED.value, "completed_at": now})

    async def mark_failed(self, job_id: str, error: str) -> bool:
        """Mark a job as failed with error message."""
        now = datetime.now(timezone.utc).isoformat()
        return await self.update(
            job_id,
            {"status": CloudJobStatus.FAILED.value, "completed_at": now, "error_message": error},
        )

    async def mark_cancelled(self, job_id: str) -> bool:
        """Mark a job as cancelled."""
        now = datetime.now(timezone.utc).isoformat()
        return await self.update(job_id, {"status": CloudJobStatus.CANCELLED.value, "completed_at": now})

    async def get_pending_local_jobs(self) -> List[UnifiedJob]:
        """Get all pending local jobs awaiting GPU allocation."""
        loop = asyncio.get_running_loop()

        def _get():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT * FROM jobs
                    WHERE job_type = 'local' AND status IN ('pending', 'queued')
                      AND COALESCE(requires_approval, 0) = 0
                      AND COALESCE(provider, '') NOT IN ('kubeflow', 'worker')
                    ORDER BY priority DESC, queued_at ASC
                    """
                )
                return [self._row_to_job(row) for row in cursor.fetchall()]
            finally:
                conn.close()

        return await loop.run_in_executor(None, _get)

    async def get_running_local_jobs(self) -> List[UnifiedJob]:
        """Get all running local jobs."""
        loop = asyncio.get_running_loop()

        def _get():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT * FROM jobs
                    WHERE job_type = 'local' AND status = 'running'
                      AND COALESCE(provider, '') NOT IN ('kubeflow', 'worker')
                    ORDER BY started_at ASC
                    """
                )
                return [self._row_to_job(row) for row in cursor.fetchall()]
            finally:
                conn.close()

        return await loop.run_in_executor(None, _get)

    async def get_allocated_gpus(self) -> set:
        """Get all GPU indices currently allocated to running local jobs."""
        loop = asyncio.get_running_loop()

        def _get():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT allocated_gpus FROM jobs
                    WHERE job_type = 'local' AND status = 'running' AND allocated_gpus IS NOT NULL
                      AND COALESCE(provider, '') NOT IN ('kubeflow', 'worker')
                    """
                )
                allocated: set = set()
                for row in cursor.fetchall():
                    gpus = json.loads(row["allocated_gpus"])
                    if isinstance(gpus, list):
                        allocated.update(gpus)
                return allocated
            finally:
                conn.close()

        return await loop.run_in_executor(None, _get)

    async def update_allocated_gpus(self, job_id: str, gpus: Optional[List[int]]) -> bool:
        """Update the allocated GPUs for a job."""
        gpus_json = json.dumps(gpus) if gpus else None
        return await self.update(job_id, {"allocated_gpus": gpus_json})

    async def count_running_local_jobs(self) -> int:
        """Count the number of running local jobs."""
        loop = asyncio.get_running_loop()

        def _count():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT COUNT(*) as cnt FROM jobs
                    WHERE job_type = 'local' AND status = 'running'
                      AND COALESCE(provider, '') NOT IN ('kubeflow', 'worker')
                    """
                )
                return cursor.fetchone()["cnt"]
            finally:
                conn.close()

        return await loop.run_in_executor(None, _count)

    async def count_running(self) -> int:
        """Count total running jobs (all types)."""
        loop = asyncio.get_running_loop()

        def _count():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) as cnt FROM jobs WHERE status = 'running'")
                return cursor.fetchone()["cnt"]
            finally:
                conn.close()

        return await loop.run_in_executor(None, _count)

    async def get_queue_stats(self) -> Dict[str, Any]:
        """Get queue statistics for monitoring."""
        loop = asyncio.get_running_loop()

        def _get_stats():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                stats = {}

                cursor.execute(
                    """
                    SELECT CASE WHEN status IN ('pending', 'queued') AND requires_approval = 1 THEN 'blocked'
                                ELSE status END AS queue_status,
                           COUNT(*) AS cnt
                    FROM jobs
                    GROUP BY queue_status
                    """
                )
                counts = {row["queue_status"]: row["cnt"] for row in cursor.fetchall()}
                stats["by_status"] = counts
                stats["queue_depth"] = counts.get("pending", 0) + counts.get("queued", 0)

                # Running count
                stats["running"] = stats["by_status"].get("running", 0)

                # Average wait time (for completed jobs)
                cursor.execute(
                    """
                    SELECT AVG(JULIANDAY(started_at) - JULIANDAY(queued_at)) * 86400 as avg_wait
                    FROM jobs
                    WHERE status = 'completed' AND started_at IS NOT NULL AND queued_at IS NOT NULL
                    """
                )
                row = cursor.fetchone()
                stats["avg_wait_seconds"] = row["avg_wait"] if row else None

                return stats
            finally:
                conn.close()

        return await loop.run_in_executor(None, _get_stats)

    async def count_gpus_by_org(self) -> Dict[int, int]:
        """Get count of allocated GPUs per organization for running local jobs."""
        loop = asyncio.get_running_loop()

        def _count():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT org_id, allocated_gpus FROM jobs
                    WHERE job_type = 'local' AND status = 'running'
                    AND org_id IS NOT NULL AND allocated_gpus IS NOT NULL
                    """
                )
                org_gpu_counts: Dict[int, int] = {}
                for row in cursor.fetchall():
                    org_id = row["org_id"]
                    gpus = json.loads(row["allocated_gpus"])
                    if isinstance(gpus, list):
                        org_gpu_counts[org_id] = org_gpu_counts.get(org_id, 0) + len(gpus)
                return org_gpu_counts
            finally:
                conn.close()

        return await loop.run_in_executor(None, _count)

    async def get_org_gpu_usage(self, org_id: int) -> int:
        """Get the number of GPUs currently used by a specific organization."""
        loop = asyncio.get_running_loop()

        def _count():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT allocated_gpus FROM jobs
                    WHERE job_type = 'local' AND status = 'running'
                    AND org_id = ? AND allocated_gpus IS NOT NULL
                    """,
                    (org_id,),
                )
                total_gpus = 0
                for row in cursor.fetchall():
                    gpus = json.loads(row["allocated_gpus"])
                    if isinstance(gpus, list):
                        total_gpus += len(gpus)
                return total_gpus
            finally:
                conn.close()

        return await loop.run_in_executor(None, _count)

    async def list_pending_by_priority(self, limit: int = 50) -> List[UnifiedJob]:
        """List dispatchable cloud jobs. Replicate submissions are already scheduled by the provider."""
        loop = asyncio.get_running_loop()

        def _list():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT * FROM jobs
                    WHERE status IN ('pending', 'queued')
                      AND COALESCE(requires_approval, 0) = 0
                      AND job_type != 'local'
                      AND COALESCE(provider, '') != 'replicate'
                      AND completed_at IS NULL
                    ORDER BY priority DESC, queued_at ASC
                    LIMIT ?
                    """,
                    (limit,),
                )
                return [self._row_to_job(row) for row in cursor.fetchall()]
            finally:
                conn.close()

        return await loop.run_in_executor(None, _list)

    async def count_running_by_user(self) -> Dict[int, int]:
        """Get running job count per user."""
        loop = asyncio.get_running_loop()

        def _count():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT user_id, COUNT(*) as running_count
                    FROM jobs
                    WHERE status = 'running' AND user_id IS NOT NULL
                    GROUP BY user_id
                    """
                )
                return {row["user_id"]: row["running_count"] for row in cursor.fetchall()}
            finally:
                conn.close()

        return await loop.run_in_executor(None, _count)

    async def count_running_by_team(self) -> Dict[str, int]:
        """Get running job count per team."""
        loop = asyncio.get_running_loop()

        def _count():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT team_id, COUNT(*) as running_count
                    FROM jobs
                    WHERE status = 'running' AND team_id IS NOT NULL
                    GROUP BY team_id
                    """
                )
                return {row["team_id"]: row["running_count"] for row in cursor.fetchall()}
            finally:
                conn.close()

        return await loop.run_in_executor(None, _count)

    async def get_positions_batch(self, job_ids: List[str]) -> Dict[str, int]:
        """Get queue positions for multiple jobs."""
        if not job_ids:
            return {}

        loop = asyncio.get_running_loop()

        def _get_batch():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                placeholders = ",".join("?" * len(job_ids))
                cursor.execute(
                    f"SELECT job_id, queue_position FROM jobs WHERE job_id IN ({placeholders})",
                    job_ids,
                )
                return {row["job_id"]: row["queue_position"] for row in cursor.fetchall()}
            finally:
                conn.close()

        return await loop.run_in_executor(None, _get_batch)

    async def recalculate_queue_positions(self) -> int:
        """Recalculate queue positions for pending jobs."""
        loop = asyncio.get_running_loop()

        def _recalculate():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                # Get pending jobs ordered by priority and queue time
                cursor.execute(
                    """
                    SELECT job_id FROM jobs
                    WHERE status IN ('pending', 'queued')
                      AND COALESCE(requires_approval, 0) = 0
                    ORDER BY priority DESC, queued_at ASC
                    """
                )
                job_ids = [row["job_id"] for row in cursor.fetchall()]

                # Update positions
                for i, job_id in enumerate(job_ids, start=1):
                    cursor.execute(
                        "UPDATE jobs SET queue_position = ? WHERE job_id = ?",
                        (i, job_id),
                    )
                conn.commit()
                return len(job_ids)
            finally:
                conn.close()

        async with self._lock:
            return await loop.run_in_executor(None, _recalculate)

    async def cleanup_old_entries(self, days: int = 30) -> int:
        """Clean up old completed/failed/cancelled jobs.

        Args:
            days: Delete terminal jobs older than this many days

        Returns:
            Number of jobs deleted
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        cutoff_iso = cutoff.isoformat()

        loop = asyncio.get_running_loop()

        def _cleanup():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    DELETE FROM jobs
                    WHERE completed_at < ?
                    AND status IN ('completed', 'failed', 'cancelled')
                    """,
                    (cutoff_iso,),
                )
                conn.commit()
                return cursor.rowcount
            finally:
                conn.close()

        async with self._lock:
            return await loop.run_in_executor(None, _cleanup)


# Singleton accessor
_job_repository: Optional[JobRepository] = None


def get_job_repository() -> JobRepository:
    """Get the singleton JobRepository instance."""
    global _job_repository
    if _job_repository is None:
        _job_repository = JobRepository()
    return _job_repository
