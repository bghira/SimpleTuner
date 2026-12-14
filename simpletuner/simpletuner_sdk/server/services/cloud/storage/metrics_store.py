"""Metrics storage for aggregated job statistics.

Provides aggregated metrics queries for dashboards, billing,
and operational monitoring.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from ..base import JobType
from .async_base import AsyncSQLiteStore
from .job_repository import JobRepository

logger = logging.getLogger(__name__)


# Managed workers remain identifiable in the spending ledger after teardown.
# Match assignments by membership so distributed jobs count once. Exclude
# connectivity checks and the predictions hosting workers between jobs.
_PROVIDER_JOBS = """
    WITH provider_workers AS (
        SELECT worker FROM spending WHERE provider = ?1 AND worker IS NOT NULL
    ), provider_jobs AS (
        SELECT * FROM jobs
        WHERE (
            ?1 IS NULL OR provider = ?1 OR
            (?1 = 'local' AND provider IS NULL AND job_type = 'local') OR
            (provider = 'worker' AND (
                json_extract(metadata, '$.worker_id') IN provider_workers OR
                EXISTS (SELECT 1 FROM json_each(metadata, '$.worker_ids') WHERE value IN provider_workers)
            ))
        )
        AND NOT COALESCE(json_extract(metadata, '$.group_check'), 0)
        AND NOT EXISTS (
            SELECT 1 FROM spending s WHERE s.provider = jobs.provider AND s.worker IS NOT NULL
            AND s.resource = COALESCE(json_extract(jobs.metadata, '$.prediction_id'), jobs.job_id)
        )
    )
"""


class MetricsStore(AsyncSQLiteStore):
    """Store for aggregated job metrics.

    Provides pre-computed aggregations over job data for efficient
    dashboard rendering and reporting.
    """

    async def _init_schema(self) -> None:
        """No additional tables needed - queries against jobs table."""
        # Metrics are computed from the jobs table, no separate schema needed.
        # Just verify connection works.
        await self._get_connection()

    async def average_prediction_duration(self, provider: str, profile: str):
        row = await self.fetch_one(
            """SELECT AVG((julianday(completed_at) - julianday(started_at)) * 86400) AS seconds
               FROM jobs WHERE job_type='cloud' AND provider=? AND status='completed'
               AND json_extract(metadata, '$.hardware_profile')=? AND completed_at > started_at AND created_at >= ?""",
            (provider, profile, (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()),
        )
        return row["seconds"]

    async def get_summary(self, days: int = 30, provider: str | None = None) -> Dict[str, Any]:
        """Get summary metrics for the specified period.

        Args:
            days: Number of days to include in the summary
            provider: Restrict the summary to this provider.

        Returns:
            Costs, job counts, runtime hours, average duration and status breakdown
        """
        now = datetime.now(timezone.utc)
        cutoff = (now - timedelta(days=days)).isoformat()

        status_rows = await self.fetch_all(
            _PROVIDER_JOBS
            + """
            SELECT status, COUNT(*) AS count, TOTAL(cost_usd) AS cost,
                   AVG(ROUND((julianday(completed_at) - julianday(started_at)) * 86400, 3))
                       FILTER (WHERE status = 'completed' AND julianday(completed_at) >= julianday(started_at)) AS avg_duration
            FROM provider_jobs WHERE created_at >= ? GROUP BY status
            """,
            (provider, cutoff),
        )
        status_counts = {row["status"]: row["count"] for row in status_rows}
        avg_duration = next((row["avg_duration"] for row in status_rows if row["status"] == "completed"), None)

        runtime = await self.runtime_by_source(now, days, cloud_provider=provider)

        return {
            "total_cost_usd": sum(row["cost"] for row in status_rows),
            "job_count": sum(status_counts.values()),
            "total_runtime_hours": sum(runtime.values()),
            "avg_job_duration_seconds": avg_duration,
            "jobs_by_status": status_counts,
            "period_days": days,
        }

    async def runtime_by_source(
        self,
        now: datetime,
        days: int,
        *,
        cloud_provider: str | None = None,
        job_type: JobType | None = None,
        status: str | None = None,
        user_id: int | None = None,
        provider: str | None = None,
    ) -> dict[str, float]:
        """Sum runtime for matching jobs across all pages. Zero days selects all retained history."""
        where, params = JobRepository.list_filters(job_type, status, user_id, provider)
        cutoff = (now - timedelta(days=days)).isoformat() if days else None
        # Count only the overlapping part of each run, even when it began before the cutoff.
        rows = await self.fetch_all(
            _PROVIDER_JOBS
            + f"""
            , runs AS (
                SELECT CASE WHEN job_type = 'cloud' THEN 'cloud'
                            WHEN provider IN ('worker', 'kubeflow') THEN provider
                            ELSE 'local' END AS source,
                       MAX(julianday(started_at), COALESCE(julianday(?2), 0)) AS start,
                       MIN(julianday(COALESCE(completed_at, ?3)), julianday(?3)) AS finish
                FROM provider_jobs {where} AND started_at IS NOT NULL AND (
                    status IN ('starting', 'running', 'training') OR
                    (completed_at IS NOT NULL AND status IN ('completed', 'failed', 'cancelled', 'canceled'))
                )
            )
            SELECT source, TOTAL(ROUND((finish - start) * 86400, 3)) / 3600 AS hours
            FROM runs WHERE finish > start GROUP BY source
            """,
            (cloud_provider, cutoff, now.isoformat(), *params),
        )
        return {row["source"]: row["hours"] for row in rows}

    async def get_daily_breakdown(self, days: int = 30, provider: str | None = None) -> List[Dict[str, Any]]:
        """Get job statistics aggregated by day.

        Args:
            days: Number of days to include
            provider: Restrict the breakdown to this provider.

        Returns:
            Daily job counts by status and type
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

        rows = await self.fetch_all(
            _PROVIDER_JOBS
            + """
            SELECT
                date(created_at) as date_key,
                COUNT(*) as total_jobs,
                SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed,
                SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) as cancelled,
                SUM(CASE WHEN job_type = 'local' THEN 1 ELSE 0 END) as local_jobs,
                SUM(CASE WHEN job_type = 'cloud' THEN 1 ELSE 0 END) as cloud_jobs
            FROM provider_jobs WHERE created_at >= ?
            GROUP BY date(created_at)
            ORDER BY date_key
            """,
            (provider, cutoff),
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
            }
            for row in rows
        ]

    async def get_user_summary(
        self,
        user_id: int,
        days: int = 30,
    ) -> Dict[str, Any]:
        """Get metrics summary for a specific user.

        Args:
            user_id: User to get metrics for
            days: Number of days to include

        Returns:
            Dict with user-specific metrics
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

        totals_row = await self.fetch_one(
            """
            SELECT COUNT(*) as total_jobs, COALESCE(SUM(cost_usd), 0) as total_cost
            FROM jobs WHERE user_id = ? AND created_at >= ?
            """,
            (user_id, cutoff),
        )

        status_rows = await self.fetch_all(
            """
            SELECT status, COUNT(*) as count FROM jobs
            WHERE user_id = ? AND created_at >= ? GROUP BY status
            """,
            (user_id, cutoff),
        )
        status_counts = {row["status"]: row["count"] for row in status_rows}

        # Active jobs count
        active_row = await self.fetch_one(
            """
            SELECT COUNT(*) as active FROM jobs
            WHERE user_id = ? AND status IN ('pending', 'uploading', 'queued', 'running')
            """,
            (user_id,),
        )

        return {
            "total_cost_usd": totals_row["total_cost"] if totals_row else 0,
            "job_count": totals_row["total_jobs"] if totals_row else 0,
            "jobs_by_status": status_counts,
            "active_jobs": active_row["active"] if active_row else 0,
            "period_days": days,
        }

    async def get_provider_breakdown(self, days: int = 30) -> List[Dict[str, Any]]:
        """Get job statistics grouped by provider.

        Args:
            days: Number of days to include

        Returns:
            List of per-provider stats
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

        rows = await self.fetch_all(
            """
            SELECT
                provider,
                COUNT(*) as total_jobs,
                SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed,
                COALESCE(SUM(cost_usd), 0) as total_cost_usd,
                AVG(CASE
                    WHEN status = 'completed' AND started_at IS NOT NULL AND completed_at IS NOT NULL
                    THEN (julianday(completed_at) - julianday(started_at)) * 86400
                    ELSE NULL
                END) as avg_duration_seconds
            FROM jobs
            WHERE created_at >= ? AND provider IS NOT NULL
            GROUP BY provider
            ORDER BY total_jobs DESC
            """,
            (cutoff,),
        )

        return [
            {
                "provider": row["provider"],
                "total_jobs": row["total_jobs"],
                "completed": row["completed"],
                "failed": row["failed"],
                "total_cost_usd": row["total_cost_usd"],
                "avg_duration_seconds": row["avg_duration_seconds"],
            }
            for row in rows
        ]

    async def get_cost_by_period(
        self,
        period: str = "day",
        days: int = 30,
        user_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Get cost aggregated by time period.

        Args:
            period: Aggregation period ('day', 'week', 'month')
            days: Number of days to include
            user_id: Optional user filter

        Returns:
            List of period costs
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

        # SQLite date formatting for different periods
        if period == "week":
            date_fmt = "strftime('%Y-W%W', created_at)"
        elif period == "month":
            date_fmt = "strftime('%Y-%m', created_at)"
        else:
            date_fmt = "date(created_at)"

        query = f"""
            SELECT
                {date_fmt} as period_key,
                COALESCE(SUM(cost_usd), 0) as total_cost_usd,
                COUNT(*) as job_count
            FROM jobs
            WHERE created_at >= ?
        """
        params: List[Any] = [cutoff]

        if user_id is not None:
            query += " AND user_id = ?"
            params.append(user_id)

        query += f" GROUP BY {date_fmt} ORDER BY period_key"

        rows = await self.fetch_all(query, tuple(params))

        return [
            {
                "period": row["period_key"],
                "total_cost_usd": row["total_cost_usd"],
                "job_count": row["job_count"],
            }
            for row in rows
        ]


# Singleton access
_instance: Optional[MetricsStore] = None


async def get_metrics_store() -> MetricsStore:
    """Get the singleton MetricsStore instance."""
    global _instance
    if _instance is None:
        _instance = await MetricsStore.get_instance()
    return _instance
