"""Quota management store.

Handles quota storage and retrieval at user, level, org, team, and global scopes.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import List, Optional

from ..quotas import Quota, QuotaAction, QuotaType
from .base import BaseAuthStore

logger = logging.getLogger(__name__)


class QuotaStore(BaseAuthStore):
    """Store for quota management.

    Handles CRUD operations for quotas at various scopes:
    - User: Specific to one user
    - Level: Applies to all users with a level
    - Organization: Ceiling for an org
    - Team: Ceiling for a team
    - Global: Default fallback
    """

    def _init_schema(self, cursor) -> None:
        """Initialize the quotas table schema."""
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS quotas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quota_type TEXT NOT NULL,
                limit_value REAL NOT NULL,
                action TEXT NOT NULL DEFAULT 'block',
                user_id INTEGER,
                level_id INTEGER,
                org_id INTEGER,
                team_id INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                created_by INTEGER,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (level_id) REFERENCES levels(id) ON DELETE CASCADE,
                FOREIGN KEY (org_id) REFERENCES organizations(id) ON DELETE CASCADE,
                FOREIGN KEY (team_id) REFERENCES teams(id) ON DELETE CASCADE
            )
        """
        )

        # Migrate legacy quotas table: add org_id and team_id columns if missing
        cursor.execute("PRAGMA table_info(quotas)")
        existing_columns = {row["name"] for row in cursor.fetchall()}
        if "org_id" not in existing_columns:
            cursor.execute("ALTER TABLE quotas ADD COLUMN org_id INTEGER")
            logger.info("Added org_id column to quotas table")
        if "team_id" not in existing_columns:
            cursor.execute("ALTER TABLE quotas ADD COLUMN team_id INTEGER")
            logger.info("Added team_id column to quotas table")

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_quotas_user ON quotas(user_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_quotas_level ON quotas(level_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_quotas_org ON quotas(org_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_quotas_team ON quotas(team_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_quotas_type ON quotas(quota_type)")

    async def set(
        self,
        quota_type: str,
        limit_value: float,
        action: str = "block",
        user_id: Optional[int] = None,
        level_id: Optional[int] = None,
        org_id: Optional[int] = None,
        team_id: Optional[int] = None,
        created_by: Optional[int] = None,
    ) -> int:
        """Set a quota (upsert).

        Args:
            quota_type: Type of quota (cost_monthly, concurrent_jobs, etc.)
            limit_value: The limit value
            action: Action when exceeded (block, warn, require_approval)
            user_id: If set, applies to specific user
            level_id: If set, applies to users with this level
            org_id: If set, applies as org ceiling
            team_id: If set, applies as team ceiling
            created_by: User ID of admin creating the quota

        Returns:
            The quota ID

        Note: Exactly one of user_id, level_id, org_id, team_id should be set,
        or all None for global default.
        """
        now = datetime.now(timezone.utc).isoformat()
        loop = asyncio.get_running_loop()

        def _set():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()

                cursor.execute("BEGIN IMMEDIATE")
                # Check if quota already exists for this scope
                if user_id is not None:
                    cursor.execute(
                        "SELECT id FROM quotas WHERE quota_type = ? AND user_id = ?",
                        (quota_type, user_id),
                    )
                elif level_id is not None:
                    cursor.execute(
                        "SELECT id FROM quotas WHERE quota_type = ? AND level_id = ? AND user_id IS NULL",
                        (quota_type, level_id),
                    )
                elif org_id is not None:
                    cursor.execute(
                        "SELECT id FROM quotas WHERE quota_type = ? AND org_id = ? AND team_id IS NULL",
                        (quota_type, org_id),
                    )
                elif team_id is not None:
                    cursor.execute(
                        "SELECT id FROM quotas WHERE quota_type = ? AND team_id = ?",
                        (quota_type, team_id),
                    )
                else:
                    cursor.execute(
                        """SELECT id FROM quotas WHERE quota_type = ?
                           AND user_id IS NULL AND level_id IS NULL
                           AND org_id IS NULL AND team_id IS NULL""",
                        (quota_type,),
                    )

                existing = cursor.fetchone()

                if existing:
                    cursor.execute(
                        """
                        UPDATE quotas SET limit_value = ?, action = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (limit_value, action, now, existing["id"]),
                    )
                    quota_id = existing["id"]
                else:
                    cursor.execute(
                        """
                        INSERT INTO quotas
                        (quota_type, limit_value, action, user_id, level_id, org_id, team_id, created_at, updated_at, created_by)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (quota_type, limit_value, action, user_id, level_id, org_id, team_id, now, now, created_by),
                    )
                    quota_id = cursor.lastrowid

                conn.commit()
                return quota_id
            finally:
                conn.close()

        async with self._lock:
            return await loop.run_in_executor(None, _set)

    async def delete(self, quota_id: int) -> bool:
        """Delete a quota.

        Args:
            quota_id: Quota ID to delete

        Returns:
            True if deleted, False if not found
        """
        loop = asyncio.get_running_loop()

        def _delete():
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM quotas WHERE id = ?", (quota_id,))
                conn.commit()
                return cursor.rowcount > 0
            finally:
                conn.close()

        async with self._lock:
            return await loop.run_in_executor(None, _delete)

    async def _read(self, where: str, params=()) -> List[Quota]:
        def read():
            conn = self._get_connection()
            try:
                rows = conn.execute(f"SELECT q.* FROM quotas q {where}", params)
                return [
                    Quota(
                        id=row["id"],
                        quota_type=QuotaType(row["quota_type"]),
                        limit_value=row["limit_value"],
                        action=QuotaAction(row["action"]),
                        user_id=row["user_id"],
                        level_id=row["level_id"],
                        team_id=row["team_id"],
                        org_id=row["org_id"],
                    )
                    for row in rows
                ]
            finally:
                conn.close()

        return await asyncio.to_thread(read)

    async def get(self, quota_id: int) -> Optional[Quota]:
        rows = await self._read("WHERE id = ?", (quota_id,))
        return rows[0] if rows else None

    async def get_for_user(self, user_id: int) -> List[Quota]:
        return await self._read("WHERE user_id = ?", (user_id,))

    async def get_for_levels(self, level_ids: List[int]) -> List[Quota]:
        if not level_ids:
            return []
        placeholders = ",".join("?" * len(level_ids))
        return await self._read(
            f"JOIN levels l ON q.level_id = l.id WHERE q.level_id IN ({placeholders}) ORDER BY l.priority DESC, q.id",
            level_ids,
        )

    async def get_for_org(self, org_id: int) -> List[Quota]:
        return await self._read("WHERE org_id = ? AND team_id IS NULL", (org_id,))

    async def get_for_teams(self, team_ids: List[int]) -> List[Quota]:
        if not team_ids:
            return []
        placeholders = ",".join("?" * len(team_ids))
        return await self._read(f"WHERE team_id IN ({placeholders})", team_ids)

    async def get_global(self) -> List[Quota]:
        return await self._read("WHERE user_id IS NULL AND level_id IS NULL AND org_id IS NULL AND team_id IS NULL")

    async def list_all(self) -> List[Quota]:
        return await self._read("ORDER BY quota_type, user_id, level_id, org_id, team_id")


# Singleton accessor
_instance: Optional[QuotaStore] = None


def get_quota_store() -> QuotaStore:
    """Get the singleton QuotaStore instance."""
    global _instance
    if _instance is None:
        _instance = QuotaStore()
    return _instance
