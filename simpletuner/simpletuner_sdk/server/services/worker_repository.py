"""Worker repository for CRUD operations on GPU workers.

This module provides the WorkerRepository class for managing worker persistence.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import secrets
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from types import EllipsisType
from typing import Any, Dict, List, Optional

from ..models.worker import Worker, WorkerStatus, WorkerType
from .cloud.storage.base import BaseSQLiteStore, get_default_db_path

logger = logging.getLogger(__name__)

# Schema version for this repository
SCHEMA_VERSION = 13


class WorkerRepository(BaseSQLiteStore):
    """Repository for worker persistence.

    Handles CRUD operations for GPU workers.
    """

    def _get_default_db_path(self) -> Path:
        return get_default_db_path("workers.db")

    def _init_schema(self) -> None:
        """Initialize the workers table schema."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            # Create workers table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS workers (
                    worker_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    worker_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    token_hash TEXT NOT NULL UNIQUE,
                    user_id INTEGER NOT NULL,
                    gpu_info TEXT,
                    provider TEXT,
                    labels TEXT,
                    current_job_id TEXT,
                    bound_job_id TEXT,
                    last_heartbeat TEXT,
                    connected_at TEXT,
                    created_at TEXT NOT NULL,
                    system_sample TEXT,
                    distributed_address_override TEXT,
                    gpu_ids TEXT,
                    drain_requested INTEGER NOT NULL DEFAULT 0,
                    revision TEXT,
                    package_version TEXT,
                    code_revision TEXT,
                    session_id TEXT,
                    update_enabled INTEGER NOT NULL DEFAULT 0,
                    source_update TEXT,
                    power_session TEXT,
                    vast_rental TEXT,
                    gpu_circuit_breaker_enabled INTEGER NOT NULL DEFAULT 1,
                    gpu_slowdown_polls INTEGER NOT NULL DEFAULT 1,
                    transport TEXT NOT NULL DEFAULT 'inherit'
                )
            """
            )

            cursor.execute(
                """CREATE TABLE IF NOT EXISTS worker_enrollments (
                    ticket_hash TEXT PRIMARY KEY, worker_id TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
                    user_id INTEGER NOT NULL, expires_at INTEGER NOT NULL, claimed INTEGER NOT NULL DEFAULT 0
                )"""
            )

            # Create indexes for common queries
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_workers_status ON workers(status)
            """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_workers_user_id ON workers(user_id)
            """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_workers_token_hash ON workers(token_hash)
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

            # Check and initialize schema version
            cursor.execute("SELECT version FROM schema_version LIMIT 1")
            row = cursor.fetchone()
            if row is None:
                cursor.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
            else:
                current_version = row["version"]
                if current_version < SCHEMA_VERSION:
                    self._run_migrations(cursor, current_version, SCHEMA_VERSION)
                    cursor.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))

            conn.commit()
        except Exception as exc:
            logger.error("Failed to initialize workers schema: %s", exc)
            raise
        finally:
            conn.close()

    def _run_migrations(self, cursor, from_version: int, to_version: int) -> None:
        """Run schema migrations."""
        logger.info("Running worker schema migrations from v%d to v%d", from_version, to_version)
        if from_version < 2 <= to_version:
            columns = {row["name"] for row in cursor.execute("PRAGMA table_info(workers)").fetchall()}
            if "connected_at" not in columns:
                cursor.execute("ALTER TABLE workers ADD COLUMN connected_at TEXT")
        if from_version < 3 <= to_version:
            columns = {row["name"] for row in cursor.execute("PRAGMA table_info(workers)").fetchall()}
            if "system_sample" not in columns:
                cursor.execute("ALTER TABLE workers ADD COLUMN system_sample TEXT")

        if from_version < 4 <= to_version:
            cursor.execute("ALTER TABLE workers ADD COLUMN distributed_address_override TEXT")

        if from_version < 5 <= to_version:
            cursor.execute("ALTER TABLE workers ADD COLUMN gpu_ids TEXT")

        if from_version < 6 <= to_version:
            cursor.execute("ALTER TABLE workers ADD COLUMN drain_requested INTEGER NOT NULL DEFAULT 0")
            cursor.execute(
                "UPDATE workers SET drain_requested = 1, "
                "status = CASE WHEN current_job_id IS NULL THEN 'offline' ELSE 'busy' END "
                "WHERE status = 'draining' AND COALESCE(provider, '') != 'kubeflow'"
            )

        if from_version < 7 <= to_version:
            cursor.execute("ALTER TABLE workers ADD COLUMN revision TEXT")
            cursor.execute("ALTER TABLE workers ADD COLUMN session_id TEXT")
            cursor.execute("ALTER TABLE workers ADD COLUMN update_enabled INTEGER NOT NULL DEFAULT 0")
            cursor.execute("ALTER TABLE workers ADD COLUMN source_update TEXT")

        if from_version < 8 <= to_version:
            columns = {row["name"] for row in cursor.execute("PRAGMA table_info(workers)")}
            for column in ("gpu_circuit_breaker_enabled", "gpu_slowdown_polls"):
                if column not in columns:
                    cursor.execute(f"ALTER TABLE workers ADD COLUMN {column} INTEGER NOT NULL DEFAULT 1")

        if from_version < 9 <= to_version:
            columns = {row["name"] for row in cursor.execute("PRAGMA table_info(workers)")}
            for column in ("package_version", "code_revision"):
                if column not in columns:
                    cursor.execute(f"ALTER TABLE workers ADD COLUMN {column} TEXT")

        if from_version < 10 <= to_version:
            columns = {row["name"] for row in cursor.execute("PRAGMA table_info(workers)")}
            if "power_session" not in columns:
                cursor.execute("ALTER TABLE workers ADD COLUMN power_session TEXT")

        if from_version < 11 <= to_version:
            columns = {row["name"] for row in cursor.execute("PRAGMA table_info(workers)")}
            if "vast_rental" not in columns:
                cursor.execute("ALTER TABLE workers ADD COLUMN vast_rental TEXT")

        if from_version < 12 <= to_version:
            columns = {row["name"] for row in cursor.execute("PRAGMA table_info(workers)")}
            if "bound_job_id" not in columns:
                cursor.execute("ALTER TABLE workers ADD COLUMN bound_job_id TEXT")
            cursor.execute(
                "UPDATE workers SET bound_job_id = current_job_id "
                "WHERE provider = 'kubeflow' AND worker_type = 'ephemeral' AND current_job_id IS NOT NULL "
                "AND bound_job_id IS NULL"
            )

        if from_version < 13 <= to_version:
            columns = {row["name"] for row in cursor.execute("PRAGMA table_info(workers)")}
            if "transport" not in columns:
                cursor.execute("ALTER TABLE workers ADD COLUMN transport TEXT NOT NULL DEFAULT 'inherit'")

    def issue_enrollment(self, name: str, user_id: int) -> tuple[str, str]:
        """Issue a ten-minute ticket. Unused tickets never appear in the worker inventory."""
        ticket = "st_enroll_" + secrets.token_urlsafe(32)
        worker_id = "worker-" + secrets.token_urlsafe(8)
        now = int(time.time())
        with self.transaction() as db:
            db.execute("DELETE FROM worker_enrollments WHERE expires_at <= ?", (now,))
            db.execute(
                "INSERT INTO worker_enrollments(ticket_hash, worker_id, name, user_id, expires_at) VALUES (?, ?, ?, ?, ?)",
                (self.hash_token(ticket), worker_id, name, user_id, now + 600),
            )
        return worker_id, ticket

    def exchange_enrollment(self, ticket: str, claim: str) -> str | None:
        """Only the first worker can redeem or retry, including after a lost response."""
        token = hmac.digest(ticket.encode(), claim.encode(), "sha256").hex()
        token_hash = self.hash_token(token)
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            grant = db.execute(
                "SELECT * FROM worker_enrollments WHERE ticket_hash = ? AND expires_at > ?",
                (self.hash_token(ticket), int(time.time())),
            ).fetchone()
            if grant is None:
                return None
            if grant["claimed"]:
                worker = db.execute(
                    "SELECT token_hash FROM workers WHERE worker_id = ? AND connected_at IS NULL",
                    (grant["worker_id"],),
                ).fetchone()
                return token if worker and hmac.compare_digest(worker["token_hash"], token_hash) else None
            db.execute(
                """INSERT INTO workers(worker_id, name, worker_type, status, token_hash, user_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    grant["worker_id"],
                    grant["name"],
                    WorkerType.EPHEMERAL.value,
                    WorkerStatus.CONNECTING.value,
                    token_hash,
                    grant["user_id"],
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            db.execute("UPDATE worker_enrollments SET claimed = 1 WHERE worker_id = ?", (grant["worker_id"],))
        return token

    async def create_worker(self, worker: Worker) -> Worker:
        """Create a new worker.

        Args:
            worker: The worker to create.

        Returns:
            The created worker.

        Raises:
            ValueError: If a worker with the same ID or token hash already exists.
        """
        loop = asyncio.get_running_loop()

        def _insert():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO workers (
                        worker_id, name, worker_type, status, token_hash, user_id,
                        gpu_info, provider, labels, current_job_id, last_heartbeat, connected_at, created_at,
                        distributed_address_override, gpu_ids, drain_requested, revision, session_id, update_enabled,
                        source_update, gpu_circuit_breaker_enabled, gpu_slowdown_polls, package_version, code_revision, vast_rental, bound_job_id, transport
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        worker.worker_id,
                        worker.name,
                        worker.worker_type.value,
                        worker.status.value,
                        worker.token_hash,
                        worker.user_id,
                        json.dumps(worker.gpu_info) if worker.gpu_info else None,
                        worker.provider,
                        json.dumps(worker.labels) if worker.labels else None,
                        worker.current_job_id,
                        worker.last_heartbeat.isoformat() if worker.last_heartbeat else None,
                        worker.connected_at.isoformat() if worker.connected_at else None,
                        worker.created_at.isoformat(),
                        worker.distributed_address_override,
                        json.dumps(worker.gpu_ids) if worker.gpu_ids else None,
                        worker.drain_requested,
                        worker.revision,
                        worker.session_id,
                        worker.update_enabled,
                        json.dumps(worker.source_update) if worker.source_update is not None else None,
                        worker.gpu_circuit_breaker_enabled,
                        worker.gpu_slowdown_polls,
                        worker.package_version,
                        worker.code_revision,
                        json.dumps(worker.vast_rental) if worker.vast_rental else None,
                        worker.bound_job_id,
                        worker.transport or "inherit",
                    ),
                )
                conn.commit()
                return worker
            finally:
                conn.close()

        async with self._lock:
            return await loop.run_in_executor(None, _insert)

    async def get_worker(self, worker_id: str) -> Optional[Worker]:
        """Get a worker by ID.

        Args:
            worker_id: The worker ID to retrieve.

        Returns:
            The worker if found, None otherwise.
        """
        loop = asyncio.get_running_loop()

        def _get():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,))
                row = cursor.fetchone()
                if row:
                    return self._row_to_worker(row)
                return None
            finally:
                conn.close()

        return await loop.run_in_executor(None, _get)

    async def providers_for_workers(self, worker_ids: set[str]) -> dict[str, str]:
        """Resolve older job history without loading worker credentials or GPU inventories."""

        def lookup():
            with self.transaction() as conn:
                return dict(
                    conn.execute(
                        """SELECT worker_id, provider FROM workers
                       WHERE provider IS NOT NULL AND worker_id IN (SELECT value FROM json_each(?))""",
                        (json.dumps(sorted(worker_ids)),),
                    ).fetchall()
                )

        return await asyncio.to_thread(lookup)

    async def vast_worker_for_machine(self, user_id: int, host_id: int, machine_id: int) -> str | None:
        """Find the owner's standalone registration without touching its credentials."""

        def lookup():
            with self.transaction() as conn:
                row = conn.execute(
                    """SELECT worker_id FROM workers
                       WHERE user_id = ? AND provider = 'vast' AND worker_type = 'persistent'
                         AND json_extract(labels, '$.vast_host') = ?
                         AND json_extract(labels, '$.vast_machine') = ?
                         AND json_extract(labels, '$.worker_pool') IS NULL
                       ORDER BY created_at DESC LIMIT 1""",
                    (user_id, str(host_id), str(machine_id)),
                ).fetchone()
                return row[0] if row else None

        return await asyncio.to_thread(lookup)

    async def get_worker_by_token_hash(self, token_hash: str) -> Optional[Worker]:
        """Get a worker by its token hash (for authentication).

        Args:
            token_hash: The token hash to search for.

        Returns:
            The worker if found, None otherwise.
        """
        if not token_hash:
            return None

        loop = asyncio.get_running_loop()

        def _get():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM workers WHERE token_hash = ?", (token_hash,))
                row = cursor.fetchone()
                if row:
                    return self._row_to_worker(row)
                return None
            finally:
                conn.close()

        return await loop.run_in_executor(None, _get)

    async def list_workers(
        self,
        user_id: Optional[int] = None,
        status: Optional[WorkerStatus] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Worker]:
        """List workers with optional filtering and pagination.

        Args:
            user_id: Filter by user ID.
            status: Filter by worker status.
            limit: Maximum number of workers to return.
            offset: Number of workers to skip for pagination.

        Returns:
            List of Worker objects.
        """
        loop = asyncio.get_running_loop()

        def _list():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                query = "SELECT * FROM workers WHERE 1=1"
                params: List[Any] = []

                if user_id is not None:
                    query += " AND user_id = ?"
                    params.append(user_id)
                if status:
                    query += (
                        " AND (CASE WHEN json_extract(power_session, '$.stopping') THEN 'stopping'"
                        " WHEN drain_requested THEN 'draining' ELSE status END) = ?"
                    )
                    params.append(status.value)

                query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
                params.append(limit)
                params.append(offset)

                cursor.execute(query, params)
                return [self._row_to_worker(row) for row in cursor.fetchall()]
            finally:
                conn.close()

        return await loop.run_in_executor(None, _list)

    async def update_worker(
        self,
        worker_id: str,
        updates: Dict[str, Any],
        *,
        expected_job_id: str | None | EllipsisType = ...,
        expected_idle_session: str | None = None,
        expected_session_id: str | None | EllipsisType = ...,
        expected_source_update: dict | None | EllipsisType = ...,
        expected_power_session: dict | None | EllipsisType = ...,
        expected_vast_rental: dict | None | EllipsisType = ...,
        expected_drain_requested: bool | None = None,
        expected_token_hash: str | None = None,
    ) -> Optional[Worker]:
        """Update an existing worker.

        Args:
            worker_id: The worker ID to update.
            updates: Dictionary of field updates.
            expected_job_id: When supplied, update only the observed job assignment.
            expected_idle_session: Require an idle, unassigned worker with this session ID.
            expected_session_id: Require the worker's observed process session.
            expected_source_update: Require the current persisted source update record.
            expected_drain_requested: Require the current drain setting.
            expected_token_hash: Reject a concurrent credential rotation.

        Returns:
            The updated worker if found, None otherwise.
        """
        loop = asyncio.get_running_loop()

        def _update():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()

                set_clauses = []
                values = []
                for key, value in updates.items():
                    # Handle special types
                    if key in (
                        "gpu_info",
                        "labels",
                        "system_sample",
                        "gpu_ids",
                        "source_update",
                        "power_session",
                        "vast_rental",
                    ) and isinstance(value, (dict, list)):
                        set_clauses.append(f"{key} = ?")
                        values.append(json.dumps(value))
                    elif key == "last_heartbeat" and isinstance(value, datetime):
                        set_clauses.append(f"{key} = ?")
                        values.append(value.isoformat())
                    elif key == "connected_at" and isinstance(value, datetime):
                        set_clauses.append(f"{key} = ?")
                        values.append(value.isoformat())
                    elif key == "status" and isinstance(value, WorkerStatus):
                        set_clauses.append(f"{key} = ?")
                        values.append(value.value)
                    elif key == "worker_type" and isinstance(value, WorkerType):
                        set_clauses.append(f"{key} = ?")
                        values.append(value.value)
                    else:
                        set_clauses.append(f"{key} = ?")
                        values.append(value)

                if not set_clauses:
                    return None

                values.append(worker_id)
                query = f"UPDATE workers SET {', '.join(set_clauses)} WHERE worker_id = ?"
                if expected_job_id is not ...:
                    query += " AND current_job_id IS ?"
                    values.append(expected_job_id)
                if expected_session_id is not ...:
                    query += " AND session_id IS ?"
                    values.append(expected_session_id)
                if expected_idle_session is not None:
                    query += " AND session_id = ? AND status = 'idle' AND current_job_id IS NULL"
                    values.append(expected_idle_session)
                if expected_source_update is not ...:
                    query += " AND source_update IS ?"
                    values.append(json.dumps(expected_source_update) if expected_source_update is not None else None)
                if expected_power_session is not ...:
                    query += " AND power_session IS ?"
                    values.append(json.dumps(expected_power_session) if expected_power_session is not None else None)
                if expected_vast_rental is not ...:
                    query += " AND vast_rental IS ?"
                    values.append(json.dumps(expected_vast_rental) if expected_vast_rental is not None else None)
                if expected_token_hash is not None:
                    query += " AND token_hash = ?"
                    values.append(expected_token_hash)
                if expected_drain_requested is not None:
                    query += " AND drain_requested = ?"
                    values.append(expected_drain_requested)
                cursor.execute(query, values)
                conn.commit()

                if cursor.rowcount > 0:
                    # Fetch and return updated worker
                    cursor.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,))
                    row = cursor.fetchone()
                    if row:
                        return self._row_to_worker(row)
                return None
            finally:
                conn.close()

        async with self._lock:
            return await loop.run_in_executor(None, _update)

    async def reserve_group(self, worker_ids: list[str], job_id: str, *, expected_session_id: str | None = None) -> bool:
        """Reserve every selected host or roll the whole reservation back."""

        def reserve():
            conn = self._get_connection()
            try:
                placeholders = ",".join("?" for _ in worker_ids)
                query = (
                    f"UPDATE workers SET status = 'busy', current_job_id = ? WHERE worker_id IN ({placeholders})"
                    " AND COALESCE(json_extract(power_session, '$.stopping'), 0) = 0"
                    " AND drain_requested = 0 AND status = 'idle' AND current_job_id IS NULL AND bound_job_id IS NULL AND worker_type != 'peer'"
                    " AND (json_extract(gpu_info, '$.lifetime_deadline') IS NULL"
                    " OR julianday(json_extract(gpu_info, '$.lifetime_deadline')) > julianday('now'))"
                )
                params = [job_id, *worker_ids]
                if expected_session_id is not None:
                    query += " AND session_id = ?"
                    params.append(expected_session_id)
                cursor = conn.execute(query, params)
                if cursor.rowcount != len(worker_ids):
                    conn.rollback()
                    return False
                conn.commit()
                return True
            finally:
                conn.close()

        async with self._lock:
            return await asyncio.to_thread(reserve)

    async def delete_worker(self, worker_id: str, *, expected_job_id: str | None | EllipsisType = ...) -> bool:
        """Delete a worker from the repository.

        Args:
            worker_id: The worker ID to delete.
            expected_job_id: When supplied, delete only the observed job assignment.

        Returns:
            True if deleted, False if missing or the assignment changed.
        """
        loop = asyncio.get_running_loop()

        def _delete():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                query = "DELETE FROM workers WHERE worker_id = ? AND power_session IS NULL"
                parameters = (worker_id,)
                if expected_job_id is not ...:
                    query += " AND current_job_id IS ?"
                    parameters += (expected_job_id,)
                cursor.execute(query, parameters)
                conn.commit()
                return cursor.rowcount > 0
            finally:
                conn.close()

        async with self._lock:
            return await loop.run_in_executor(None, _delete)

    async def get_idle_worker_for_job(
        self,
        gpu_requirements: Optional[Dict[str, Any]] = None,
        labels: Optional[Dict[str, str]] = None,
        *,
        user_id: Optional[int] = None,
        is_connected: Callable[[str], bool] | None = None,
    ) -> Optional[Worker]:
        """Get an idle worker that matches job requirements.

        Args:
            gpu_requirements: GPU requirements (e.g., {"vram_gb": 40})
            labels: Required labels that worker must have
            user_id: Restrict selection to workers owned by this user.
            is_connected: Check live command-stream availability when selecting a worker.

        Returns:
            An idle worker that matches requirements, or None if no match found.
        """
        loop = asyncio.get_running_loop()

        def _get():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                query = (
                    "SELECT * FROM workers WHERE status = ? AND current_job_id IS NULL "
                    "AND bound_job_id IS NULL AND worker_type != ? AND drain_requested = 0"
                )
                params = [WorkerStatus.IDLE.value, WorkerType.PEER.value]
                if user_id is not None:
                    query += " AND user_id = ?"
                    params.append(user_id)
                cursor.execute(query, params)
                return cursor.fetchall()
            finally:
                conn.close()

        for row in await loop.run_in_executor(None, _get):
            if is_connected is not None and not is_connected(row["worker_id"]):
                continue
            worker = self._row_to_worker(row)
            if worker.power_session or worker.scheduling_status != WorkerStatus.IDLE:
                continue
            if gpu_requirements and "vram_gb" in gpu_requirements:
                if worker.gpu_info.get("vram_gb", 0) < gpu_requirements["vram_gb"]:
                    continue
            if labels and not all((worker.labels or {}).get(key) == value for key, value in labels.items()):
                continue
            return worker
        return None

    async def update_heartbeat(self, worker_id: str) -> bool:
        """Update the last heartbeat timestamp for a worker.

        Args:
            worker_id: The worker ID to update.

        Returns:
            True if updated, False if not found.
        """
        now = datetime.now(timezone.utc)
        worker = await self.update_worker(worker_id, {"last_heartbeat": now})
        return worker is not None

    async def get_stale_workers(self, timeout_seconds: int = 300) -> List[Worker]:
        """Get workers that haven't sent a heartbeat recently.

        Args:
            timeout_seconds: Number of seconds without heartbeat to consider stale.

        Returns:
            List of stale workers.
        """
        loop = asyncio.get_running_loop()

        def _get():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                # Get workers with status != OFFLINE that have stale heartbeats
                cursor.execute(
                    """
                    SELECT * FROM workers
                    WHERE status != ?
                    AND (last_heartbeat IS NULL OR last_heartbeat < datetime('now', '-' || ? || ' seconds'))
                    """,
                    (WorkerStatus.OFFLINE.value, timeout_seconds),
                )
                return [self._row_to_worker(row) for row in cursor.fetchall()]
            finally:
                conn.close()

        return await loop.run_in_executor(None, _get)

    def _row_to_worker(self, row) -> Worker:
        """Convert a database row to a Worker."""
        gpu_info = {}
        if row["gpu_info"]:
            try:
                gpu_info = json.loads(row["gpu_info"])
            except json.JSONDecodeError:
                # Malformed GPU info JSON; use empty dict
                pass

        labels = {}
        if row["labels"]:
            try:
                labels = json.loads(row["labels"])
            except json.JSONDecodeError:
                # Malformed labels JSON; use empty dict
                pass

        last_heartbeat = None
        if row["last_heartbeat"]:
            try:
                last_heartbeat = datetime.fromisoformat(row["last_heartbeat"].replace("Z", "+00:00"))
            except (ValueError, TypeError):
                # Invalid timestamp format; leave as None
                pass

        connected_at = None
        if row["connected_at"]:
            try:
                connected_at = datetime.fromisoformat(row["connected_at"].replace("Z", "+00:00"))
            except (ValueError, TypeError):
                # Invalid timestamp format; leave as None
                pass

        created_at = datetime.now(timezone.utc)
        if row["created_at"]:
            try:
                created_at = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
            except (ValueError, TypeError):
                # Invalid timestamp format; use current time
                pass

        return Worker(
            worker_id=row["worker_id"],
            name=row["name"],
            worker_type=WorkerType(row["worker_type"].lower()),
            status=WorkerStatus(row["status"].lower()),
            drain_requested=bool(row["drain_requested"]),
            revision=row["revision"],
            package_version=row["package_version"],
            code_revision=row["code_revision"],
            session_id=row["session_id"],
            update_enabled=bool(row["update_enabled"]),
            source_update=json.loads(row["source_update"]) if row["source_update"] is not None else None,
            vast_rental=json.loads(row["vast_rental"]) if row["vast_rental"] else None,
            power_session=json.loads(row["power_session"]) if row["power_session"] else None,
            token_hash=row["token_hash"],
            user_id=row["user_id"],
            gpu_info=gpu_info,
            distributed_address_override=row["distributed_address_override"],
            gpu_ids=json.loads(row["gpu_ids"]) if row["gpu_ids"] else None,
            gpu_circuit_breaker_enabled=bool(row["gpu_circuit_breaker_enabled"]),
            gpu_slowdown_polls=row["gpu_slowdown_polls"],
            provider=row["provider"],
            labels=labels,
            current_job_id=row["current_job_id"],
            bound_job_id=row["bound_job_id"],
            transport=(row["transport"] if "transport" in row.keys() and row["transport"] else "inherit"),
            last_heartbeat=last_heartbeat,
            connected_at=connected_at,
            created_at=created_at,
            system_sample=json.loads(row["system_sample"]) if row["system_sample"] else None,
        )

    @staticmethod
    def hash_token(token: str) -> str:
        """Hash a worker token using SHA256.

        Args:
            token: The plaintext token to hash.

        Returns:
            The SHA256 hex digest of the token.
        """
        return hashlib.sha256(token.encode()).hexdigest()


# Singleton accessor
_worker_repository: Optional[WorkerRepository] = None


def get_worker_repository() -> WorkerRepository:
    """Get the singleton WorkerRepository instance."""
    global _worker_repository
    if _worker_repository is None:
        _worker_repository = WorkerRepository()
    return _worker_repository
