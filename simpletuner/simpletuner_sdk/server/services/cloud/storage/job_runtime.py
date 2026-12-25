"""Job runtime that outlives queue records and log retention."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from ..replicate_profiles import REPLICATE_HARDWARE_PROFILES


@dataclass(frozen=True)
class JobRuntime:
    hours_by_source: dict[str, float]
    gpu_hours_by_source: dict[str, float]
    gpu_hours_incomplete: bool
    lifetime_hours: float


# Use the provider snapshot captured at dispatch. Older jobs only have an
# on-demand instance or worker assignments linked to the spending ledger.
TRAINING_JOBS = """
    SELECT jobs.*, COALESCE(json_extract(metadata, '$.prediction_id'), job_id) AS resource,
           CASE WHEN jobs.provider = 'worker' THEN
               CASE WHEN json_array_length(metadata, '$.worker_providers') > 0
                        THEN json_extract(metadata, '$.worker_providers')
                    WHEN json_extract(metadata, '$.on_demand_instance') IS NOT NULL THEN json_array('vast')
                    ELSE (
                        SELECT json_group_array(DISTINCT s.provider) FROM spending s
                        WHERE s.worker IS NOT NULL AND (
                            s.worker = json_extract(jobs.metadata, '$.worker_id')
                            OR s.worker IN (SELECT value FROM json_each(jobs.metadata, '$.worker_ids'))
                        )
                    )
               END
           END AS managed_providers
    FROM jobs
    WHERE NOT COALESCE(json_extract(metadata, '$.group_check'), 0)
      AND NOT EXISTS (
          SELECT 1 FROM spending s WHERE s.provider = jobs.provider AND s.worker IS NOT NULL
          AND s.resource = COALESCE(json_extract(jobs.metadata, '$.prediction_id'), jobs.job_id)
      )
"""

# The delete trigger also runs on plain SQLite connections. Use the same profile
# catalog for submitted jobs and older imports which only recorded the model.
_PROFILE_GPUS = " ".join(
    f"WHEN '{key}' THEN {profile.num_gpus}"
    for profile in REPLICATE_HARDWARE_PROFILES.values()
    for key in (profile.id, profile.model, profile.hardware_type)
)

RUN_INTERVALS = f"""
    SELECT job_id, resource, COALESCE(provider, 'local') AS provider, job_type, user_id, status, managed_providers,
           COALESCE(
               CASE
                   WHEN hardware_type = 'cpu' COLLATE NOCASE THEN 0
                   WHEN provider = 'worker' THEN COALESCE(
                       json_extract(metadata, '$.worker_launch.topology.nnodes') *
                           json_extract(metadata, '$.worker_launch.topology.nproc_per_node'),
                       NULLIF(json_array_length(metadata, '$.worker_launch.gpu_ids[0]'), 0),
                       MAX(COALESCE(json_array_length(metadata, '$.worker_ids'), 0), COALESCE(num_processes, 1))
                   )
                   WHEN provider = 'replicate' THEN
                       CASE COALESCE(json_extract(metadata, '$.hardware_profile'), json_extract(metadata, '$.model'),
                                     hardware_type) {_PROFILE_GPUS} END
                   WHEN json_valid(allocated_gpus) THEN NULLIF(json_array_length(allocated_gpus), 0)
               END,
               num_processes, 1
           ) AS gpu_count,
           julianday(started_at) AS start, julianday(completed_at) AS finish
    FROM training_jobs
    WHERE started_at IS NOT NULL AND (completed_at IS NULL OR julianday(completed_at) IS NOT NULL) AND (
        status IN ('starting', 'running', 'training') OR
        (completed_at IS NOT NULL AND status IN ('completed', 'failed', 'cancelled', 'canceled'))
    )
"""


def init_job_runtime(conn: sqlite3.Connection) -> None:
    """Freeze elapsed time, GPU count and provider attribution atomically with any job deletion."""
    conn.execute("CREATE INDEX IF NOT EXISTS spending_worker ON spending(worker) WHERE worker IS NOT NULL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS job_runtime_history (
            provider TEXT NOT NULL, resource TEXT NOT NULL, job_type TEXT NOT NULL,
            user_id INTEGER, status TEXT NOT NULL, start REAL NOT NULL, finish REAL NOT NULL,
            managed_providers TEXT, gpu_count INTEGER, PRIMARY KEY (provider, resource)
        )"""
    )
    if not conn.execute("SELECT 1 FROM pragma_table_info('job_runtime_history') WHERE name = 'gpu_count'").fetchone():
        # Already cleared jobs have no allocation to recover. Keep their wall time.
        conn.execute("ALTER TABLE job_runtime_history ADD COLUMN gpu_count INTEGER")
    trigger = f"""CREATE TRIGGER preserve_job_runtime BEFORE DELETE ON jobs
        WHEN OLD.started_at IS NOT NULL
        BEGIN
            INSERT INTO job_runtime_history(
                provider, resource, job_type, user_id, status, start, finish, managed_providers, gpu_count
            )
            WITH training_jobs AS ({TRAINING_JOBS}), runs AS ({RUN_INTERVALS})
            SELECT provider, resource, job_type, user_id,
                   CASE WHEN finish IS NULL THEN 'removed' ELSE status END,
                   start, MIN(COALESCE(finish, julianday('now')), julianday('now')), managed_providers, gpu_count
            FROM runs WHERE job_id = OLD.job_id AND start < julianday('now')
              AND (finish > start OR OLD.completed_at IS NULL)
            ON CONFLICT(provider, resource) DO NOTHING;
        END"""
    # Keep the stored trigger in sync when the supported hardware profiles change.
    saved = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = 'preserve_job_runtime'").fetchone()
    if not saved or saved[0] != trigger:
        conn.execute("DROP TRIGGER IF EXISTS preserve_job_runtime")
        conn.execute(trigger)
