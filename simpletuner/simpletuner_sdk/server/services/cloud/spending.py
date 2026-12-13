"""Provider budgets and user cost quotas share a ledger independent of job retention."""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

logger = logging.getLogger(__name__)
PERIODS = {"daily": 1, "weekly": 7, "monthly": 30, "yearly": 365}


class BudgetDenied(Exception):
    """A paid operation could not be authorized."""


@dataclass
class Usage:
    estimated: float = 0
    billed: float = 0
    reserved: float = 0

    @property
    def spent(self):
        return self.estimated + self.billed


def status(config, usage):
    amount = config.get("cost_limit_amount") or 0
    period = config.get("cost_limit_period", "monthly")
    enabled = bool(config.get("cost_limit_enabled") and amount > 0)
    percent = usage.spent * 100 / amount if enabled else 0
    exceeded = enabled and usage.spent >= amount
    warning = percent >= 80 and not exceeded
    message = None
    if exceeded or warning:
        label = "Cost limit exceeded" if exceeded else "Approaching limit"
        message = f"{label}: ${usage.spent:.2f} / ${amount:.2f} ({period})"
    return dict(
        enabled=enabled,
        limit_amount=amount,
        period=period,
        action=config.get("cost_limit_action", "warn"),
        current_spend=usage.spent,
        estimated_usd=usage.estimated,
        stop_running=config.get("cost_limit_stop_running", False),
        billed_usd=usage.billed,
        reserved_usd=usage.reserved,
        percent_used=round(percent, 1),
        is_exceeded=exceeded,
        is_warning=warning,
        message=message,
    )


async def provider_status(store, provider):
    config = await store.get_provider_config(provider)
    usage = await store.spending.usage(PERIODS.get(config.get("cost_limit_period"), 30), provider=provider)
    return status(config, usage)


def init_spending(conn):
    conn.execute(
        """CREATE TABLE IF NOT EXISTS spending (
        provider TEXT NOT NULL, resource TEXT NOT NULL, user_id INTEGER, account TEXT, worker TEXT,
        start REAL NOT NULL, end REAL, hourly REAL NOT NULL DEFAULT 0,
        amount REAL, committed REAL DEFAULT 0, managed INTEGER DEFAULT 0,
        PRIMARY KEY(provider,resource))"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS spend_end ON spending(end)")
    conn.execute("CREATE TABLE IF NOT EXISTS spending_alerts (subject TEXT PRIMARY KEY, level INTEGER, updated REAL)")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS budget_holds (
        id TEXT PRIMARY KEY, provider TEXT, user_id INTEGER, amount REAL, expires REAL)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS rental_rates (
        resource TEXT, start REAL, end REAL, hourly REAL NOT NULL, PRIMARY KEY(resource,start))"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS vast_bills (
        resource TEXT, start REAL, end REAL, amount REAL NOT NULL, PRIMARY KEY(resource,start,end))"""
    )
    # Both upload IDs and account imports can refer to the same prediction.
    values = """
        provider, COALESCE(json_extract(metadata,'$.prediction_id'),job_id), user_id,
        json_extract(metadata,'$.replicate_credential_name'),
        COALESCE(unixepoch(started_at),unixepoch(created_at)),
        CASE WHEN status IN ('completed','failed','cancelled','canceled')
             THEN COALESCE(unixepoch(completed_at),unixepoch(created_at)) END,
        CASE WHEN started_at IS NULL THEN 0 ELSE COALESCE(json_extract(metadata,'$.usd_per_second')*3600, 0) END, cost_usd,
        COALESCE(json_extract(metadata,'$.budget_usd'),0),
        json_extract(metadata,'$.usd_per_second') IS NOT NULL AND json_extract(metadata,'$.imported') IS NULL
    """
    source = f"""INSERT INTO spending(provider,resource,user_id,account,start,end,hourly,amount,committed,managed)
        SELECT {values} FROM jobs WHERE provider IS NOT NULL AND
        (cost_usd IS NOT NULL OR json_extract(metadata,'$.usd_per_second') IS NOT NULL)"""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='spend_insert'").fetchone():
        conn.execute(source + " ON CONFLICT DO NOTHING")
    for operation in ("INSERT", "UPDATE"):
        conn.execute(
            f"""CREATE TRIGGER IF NOT EXISTS spend_{operation} AFTER {operation} ON jobs
            WHEN NEW.cost_usd IS NOT NULL OR NEW.provider='replicate'
            BEGIN
            {source} AND job_id=NEW.job_id ON CONFLICT(provider,resource) DO UPDATE SET
                user_id=COALESCE(spending.user_id,excluded.user_id),
                start=excluded.start, end=excluded.end, amount=COALESCE(excluded.amount,spending.amount),
                hourly=MAX(spending.hourly,excluded.hourly),
                committed=MAX(spending.committed,excluded.committed),
                managed=MAX(spending.managed,excluded.managed),
                account=COALESCE(spending.account,excluded.account)
                WHERE spending.worker IS NULL;
            END"""
        )


def _change_rate(conn, resource, rate, now):
    row = conn.execute("SELECT hourly FROM rental_rates WHERE resource=? AND end IS NULL", (resource,)).fetchone()
    if row and row[0] == rate:
        return
    conn.execute("UPDATE rental_rates SET end=? WHERE resource=? AND end IS NULL", (now, resource))
    if rate is not None:
        conn.execute("INSERT INTO rental_rates VALUES(?,?,NULL,?)", (resource, now, rate))


def _usage(conn, now, days, provider=None, user_id=None):
    params = dict(now=now, cutoff=now - days * 86400, provider=provider, user=user_id)
    scope = "(:provider IS NULL OR provider=:provider) AND (:user IS NULL OR user_id=:user)"
    row = conn.execute(
        f"""WITH costs AS (
        SELECT end,CASE WHEN provider='vast' AND managed THEN committed*MAX(0,1-(:now-start)/60) ELSE committed END committed,
            CASE WHEN provider='vast' AND managed THEN 0
                 WHEN amount IS NOT NULL AND end IS NOT NULL THEN amount
                 ELSE MAX(COALESCE(amount,0), hourly * MAX(0,COALESCE(end,:now)-MAX(start,:cutoff))/3600) END usd
        FROM spending WHERE {scope} AND (end IS NULL OR end>=:cutoff))
        SELECT COALESCE(SUM(usd),0),
            COALESCE(SUM(CASE WHEN end IS NULL THEN MAX(0,committed-usd) ELSE 0 END),0)
            + (SELECT COALESCE(SUM(amount),0) FROM budget_holds WHERE {scope} AND expires>:now)
        FROM costs""",
        params,
    ).fetchone()
    usage = Usage(estimated=row[0], reserved=row[1])
    if provider is None or provider == "vast":
        # Replace only the covered part of each rate interval with the provider bill.
        rates = conn.execute(
            """WITH owned AS (
              SELECT resource FROM spending WHERE provider='vast' AND managed=1 AND (:user IS NULL OR user_id=:user)),
            rates AS (SELECT resource,MAX(start,:cutoff) a,MIN(COALESCE(end,:now),:now) b,hourly
              FROM rental_rates JOIN owned USING(resource) WHERE end IS NULL OR end>:cutoff),
            bills AS (SELECT resource,MAX(start,:cutoff) a,MIN(end,:now) b,amount/(end-start) per_second
              FROM vast_bills JOIN owned USING(resource) WHERE end>:cutoff AND start<:now)
            SELECT COALESCE(SUM(hourly*MAX(0,b-a-COALESCE((
                SELECT SUM(MAX(0,MIN(bills.b,rates.b)-MAX(bills.a,rates.a)))
                FROM bills WHERE bills.resource=rates.resource),0))/3600),0),
                (SELECT COALESCE(SUM((b-a)*per_second),0) FROM bills)
            FROM rates""",
            params,
        ).fetchone()
        usage.estimated += rates[0]
        usage.billed += rates[1]
    return usage


@dataclass
class Reservation:
    id: str
    amount: float
    warning: str | None = None


class Spending:
    def __init__(self, store, jobs):
        self.store = store
        self.jobs = jobs

    async def usage(self, days, *, provider=None, user_id=None):
        def read():
            with self.jobs.transaction() as conn:
                return _usage(conn, time.time(), days, provider, user_id)

        return await asyncio.to_thread(read)

    async def daily_costs(self, days, *, provider=None):
        """Difference successive UTC cutoffs against one consistent ledger snapshot."""

        def read():
            with self.jobs.transaction() as conn:
                conn.execute("BEGIN")
                now = time.time()
                cutoff = now - days * 86400
                boundary = now - (now % 86400)
                later = 0
                totals = {}
                while True:
                    start = max(cutoff, boundary)
                    cumulative = _usage(conn, now, (now - start) / 86400, provider=provider).spent
                    if cumulative != later:
                        totals[datetime.fromtimestamp(start, timezone.utc).date().isoformat()] = cumulative - later
                    if start == cutoff:
                        return totals
                    later = cumulative
                    boundary -= 86400

        return await asyncio.to_thread(read)

    async def alert_users(self):
        def read():
            with self.jobs.transaction() as conn:
                rows = conn.execute(
                    """
                    SELECT user_id FROM spending WHERE user_id IS NOT NULL AND (end IS NULL OR end >= unixepoch()-2592000)
                    UNION SELECT user_id FROM jobs WHERE user_id IS NOT NULL AND
                        (status IN ('pending','queued','uploading','running') OR unixepoch(created_at)>=unixepoch()-86400)
                """
                )
                return [row[0] for row in rows]

        return await asyncio.to_thread(read)

    async def claim_alerts(self, levels):
        """Claim rising thresholds across monitor processes. Re-arm after recovery."""

        def claim():
            with self.jobs.transaction() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM spending_alerts WHERE updated IS NOT NULL AND updated <= ?", (time.time() - 300,))
                previous = dict(conn.execute("SELECT subject, level FROM spending_alerts").fetchall())
                for subject in previous.keys() - levels.keys():
                    conn.execute("DELETE FROM spending_alerts WHERE subject=?", (subject,))
                for subject, level in levels.items():
                    if previous.get(subject) != level:
                        pending = time.time() if level > previous.get(subject, 0) else None
                        conn.execute("INSERT OR REPLACE INTO spending_alerts VALUES(?,?,?)", (subject, level, pending))
                return [key for key, level in levels.items() if level > previous.get(key, 0)]

        return await asyncio.to_thread(claim)

    async def confirm_alert(self, subject, level):
        def confirm():
            with self.jobs.transaction() as conn:
                conn.execute("UPDATE spending_alerts SET updated=NULL WHERE subject=? AND level=?", (subject, level))

        await asyncio.to_thread(confirm)

    async def track(self, provider, resource, user_id, hourly, *, worker=None, account=None, committed=0, if_new=False):
        """Bind an accepted resource before releasing its admission hold."""

        def record():
            with self.jobs.transaction() as conn:
                conn.execute("BEGIN IMMEDIATE")
                now = time.time()
                result = conn.execute(
                    """INSERT INTO spending(provider,resource,user_id,account,worker,start,hourly,committed,managed)
                    VALUES(?,?,?,?,?,?,?,?,1) ON CONFLICT(provider,resource) DO UPDATE SET
                    user_id=excluded.user_id, account=COALESCE(excluded.account,spending.account),
                    start=excluded.start, worker=excluded.worker, hourly=excluded.hourly, committed=excluded.committed, managed=1, end=NULL WHERE NOT ?""",
                    (provider, resource, user_id, account, worker, now, hourly, committed, if_new),
                )
                if provider == "vast" and result.rowcount:
                    _change_rate(conn, resource, hourly, now)

        await asyncio.to_thread(record)

    async def rentals(self):
        def read():
            with self.jobs.transaction() as conn:
                return [
                    dict(r)
                    for r in conn.execute(
                        """SELECT * FROM spending WHERE managed=1 AND
                    (end IS NULL OR (provider='vast' AND end>?))""",
                        (time.time() - 30 * 86400,),
                    )
                ]

        return await asyncio.to_thread(read)

    async def observe(self, provider, resource, hourly, *, amount=None, started=None):
        """None closes an allocation. Zero is an observed free or queued state."""

        def record():
            with self.jobs.transaction() as conn:
                conn.execute("BEGIN IMMEDIATE")
                now = time.time()
                updated = conn.execute(
                    """UPDATE spending SET end=?,hourly=COALESCE(?,hourly),amount=COALESCE(?,amount),
                    start=COALESCE(?,start) WHERE provider=? AND resource=? AND end IS NULL""",
                    (now if hourly is None else None, hourly, amount, started, provider, resource),
                )
                if updated.rowcount and provider == "vast":
                    _change_rate(conn, resource, hourly, now)

        await asyncio.to_thread(record)

    async def reconcile_charges(self, account, charges):
        def record():
            with self.jobs.transaction() as conn:
                conn.execute("BEGIN IMMEDIATE")
                for resource, items in charges.items():
                    if not conn.execute(
                        "SELECT 1 FROM spending WHERE provider='vast' AND resource=? AND account=?", (resource, str(account))
                    ).fetchone():
                        continue
                    conn.execute("DELETE FROM vast_bills WHERE resource=?", (resource,))
                    conn.executemany("INSERT INTO vast_bills VALUES(?,?,?,?)", [(resource, *item) for item in items])

        await asyncio.to_thread(record)

    def _reserve(self, provider, user_id, estimate, quotas, approved=False):
        with self.jobs.transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = time.time()
            conn.execute("DELETE FROM budget_holds WHERE expires<=?", (now,))
            row = conn.execute("SELECT config FROM provider_config WHERE provider=?", (provider,)).fetchone()
            config = json.loads(row[0]) if row else {}
            period = config.get("cost_limit_period", "monthly")
            usage = _usage(conn, now, PERIODS.get(period, 30), provider)
            result = status(config, usage)
            hold = Reservation(uuid4().hex, estimate, result["message"])
            if result["enabled"]:
                projected = usage.spent + usage.reserved + estimate
                if (
                    result["is_exceeded"]
                    or projected > result["limit_amount"]
                    or (estimate > 0 and usage.spent + usage.reserved >= result["limit_amount"])
                ):
                    hold.warning = (
                        result["message"]
                        if result["is_exceeded"]
                        else (f"{provider} {period} budget would be exceeded including reservations (${projected:.2f}).")
                    )
                    if result["action"] == "block":
                        raise BudgetDenied(hold.warning)
            for days, quota in quotas:
                usage = _usage(conn, now, days, user_id=user_id)
                used = usage.spent + usage.reserved
                if usage.spent >= quota.limit_value or used + estimate > quota.limit_value:
                    hold.warning = f"User {quota.quota_type.value} quota would be exceeded."
                    if quota.action.value == "block" or (quota.action.value == "require_approval" and not approved):
                        raise BudgetDenied(hold.warning)
            if estimate:
                conn.execute(
                    "INSERT INTO budget_holds VALUES(?,?,?,?,?)",
                    (hold.id, provider, user_id, estimate, now + 300),
                )
            return hold

    def _release(self, hold):
        with self.jobs.transaction() as conn:
            conn.execute("DELETE FROM budget_holds WHERE id=?", (hold.id,))

    @asynccontextmanager
    async def authorize(self, provider, user_id, estimate=0, *, approved=False):
        from .auth.quotas import QuotaChecker, QuotaType
        from .auth.user_store import UserStore

        quotas = []
        try:
            if user_id is not None:
                effective = await QuotaChecker(self.store, UserStore()).get_effective_quotas(user_id)
                quotas = [
                    (days, quota)
                    for key, days in (
                        (QuotaType.COST_DAILY, 1),
                        (QuotaType.COST_MONTHLY, 30),
                    )
                    if key in effective
                    for quota in effective[key].thresholds
                ]
            hold = await asyncio.to_thread(self._reserve, provider, user_id, estimate, quotas, approved)
        except BudgetDenied:
            raise
        except Exception as exc:
            logger.exception("Could not verify %s budget", provider)
            raise BudgetDenied("Unable to verify spending limits. Try again later.") from exc
        try:
            if hold.warning:
                logger.warning("%s", hold.warning)
            yield hold
        finally:
            if estimate:
                await asyncio.to_thread(self._release, hold)
