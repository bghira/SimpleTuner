"""Idempotency key storage for job submission deduplication.

Provides storage and lookup of idempotency keys to prevent duplicate
job submissions from network retries or client errors.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from .async_base import AsyncSQLiteStore

logger = logging.getLogger(__name__)


class IdempotencyStore(AsyncSQLiteStore):
    """Store for idempotency key tracking.

    Idempotency keys allow clients to safely retry job submission requests.
    If a request with the same key is received within the TTL, the original
    job_id is returned instead of creating a duplicate job.
    """

    async def _init_schema(self) -> None:
        """Initialize the idempotency_keys table."""
        async with self.transaction() as conn:
            await conn.execute("BEGIN IMMEDIATE")
            columns = await conn.execute_fetchall("PRAGMA table_info(idempotency_keys)")
            legacy = columns and "fingerprint" not in {row["name"] for row in columns}
            if legacy:
                await conn.execute("ALTER TABLE idempotency_keys RENAME TO legacy_keys")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    idempotency_key TEXT NOT NULL, user_id INTEGER NOT NULL, job_id TEXT,
                    fingerprint TEXT, owner TEXT, expires_at TEXT NOT NULL,
                    PRIMARY KEY(user_id, idempotency_key)
                )
            """
            )
            if legacy:
                await conn.execute(
                    """
                    INSERT INTO idempotency_keys(idempotency_key,user_id,job_id,expires_at)
                    SELECT idempotency_key,COALESCE(user_id,-1),job_id,expires_at FROM legacy_keys
                """
                )
                await conn.execute("DROP TABLE legacy_keys")
            await conn.execute("CREATE INDEX IF NOT EXISTS idx_idempotency_expires ON idempotency_keys(expires_at)")

    async def claim(self, key, user_id, fingerprint, owner):
        """Return an existing job, or acquire exclusive ownership before any side effects."""
        now = datetime.now(timezone.utc)
        scope = (user_id if user_id is not None else -1, key)
        async with self.transaction() as conn:
            await conn.execute(
                "DELETE FROM idempotency_keys WHERE expires_at <= ? AND job_id IS NOT NULL", (now.isoformat(),)
            )
            inserted = await conn.execute(
                """INSERT OR IGNORE INTO idempotency_keys(user_id,idempotency_key,fingerprint,owner,expires_at)
                   VALUES(?,?,?,?,?)""",
                (*scope, fingerprint, owner, (now + timedelta(hours=24)).isoformat()),
            )
            if inserted.rowcount:
                return None
            cursor = await conn.execute(
                "SELECT job_id,fingerprint FROM idempotency_keys WHERE user_id=? AND idempotency_key=?", scope
            )
            row = await cursor.fetchone()
            if row["fingerprint"] is not None and row["fingerprint"] != fingerprint:
                raise ValueError("Idempotency key already used for a different submission")
            if not row["job_id"]:
                raise ValueError("Submission in progress or outcome unknown. Check job history before retrying.")
            return row["job_id"]

    async def finish(self, owner, job_id):
        async with self.transaction() as conn:
            if job_id is None:
                await conn.execute("DELETE FROM idempotency_keys WHERE owner=? AND job_id IS NULL", (owner,))
            else:
                expires = datetime.now(timezone.utc) + timedelta(hours=24)
                await conn.execute(
                    "UPDATE idempotency_keys SET job_id=?, expires_at=? WHERE owner=?", (job_id, expires.isoformat(), owner)
                )

    async def check(self, key: str, user_id: Optional[int] = None) -> Optional[str]:
        row = await self.fetch_one(
            "SELECT job_id FROM idempotency_keys WHERE user_id=? AND idempotency_key=? AND expires_at>?",
            (user_id if user_id is not None else -1, key, datetime.now(timezone.utc).isoformat()),
        )
        return row["job_id"] if row else None

    async def store(self, key: str, job_id: str, user_id: Optional[int] = None, ttl_hours: int = 24) -> None:
        expires = datetime.now(timezone.utc) + timedelta(hours=ttl_hours)
        async with self.transaction() as conn:
            await conn.execute(
                "INSERT INTO idempotency_keys(user_id,idempotency_key,job_id,expires_at) VALUES(?,?,?,?)",
                (user_id if user_id is not None else -1, key, job_id, expires.isoformat()),
            )

    async def cleanup_expired(self) -> int:
        """Remove expired idempotency keys.

        Returns:
            Number of keys deleted
        """
        now = datetime.now(timezone.utc).isoformat()

        async with self.transaction() as conn:
            cursor = await conn.execute("DELETE FROM idempotency_keys WHERE job_id IS NOT NULL AND expires_at < ?", (now,))
            return cursor.rowcount


# Singleton access
_instance: Optional[IdempotencyStore] = None


async def get_idempotency_store() -> IdempotencyStore:
    """Get the singleton IdempotencyStore instance."""
    global _instance
    if _instance is None:
        _instance = await IdempotencyStore.get_instance()
    return _instance
