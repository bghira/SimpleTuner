"""Per-user pool membership and durable, versioned worker startup requests."""

import json
from contextlib import asynccontextmanager
from typing import Callable

from pydantic import BaseModel, Field

from ..worker_pools import Member, Placement, PoolName, PricingPolicy
from .async_base import AsyncSQLiteStore


class PoolSettings(BaseModel):
    pools: dict[PoolName, list[Member]] = Field(default_factory=dict)
    pricing_policies: dict[PoolName, PricingPolicy] = Field(default_factory=dict)
    bans: dict[int, str] = Field(default_factory=dict)
    excluded_countries: set[str] = Field(default_factory=set)
    hero_dismissed: bool = False

    def pricing_policy(self, pool: str) -> PricingPolicy:
        return self.pricing_policies.get(pool, "lowest_total")

    def add(self, pool: str, member: Member):
        members = self.pools.setdefault(pool, [])
        if member not in members:
            members.append(member)

    def remove(self, pool: str, member: Member):
        members = self.pools.get(pool, [])
        if member in members:
            members.remove(member)
            if not members:
                del self.pools[pool]
                self.pricing_policies.pop(pool, None)

    def vast(self):
        pools = {}
        for name, members in self.pools.items():
            hosts = [int(m.target) for m in members if m.provider == "vast"]
            if hosts:
                pools[name] = hosts
        return {
            "pool_names": list(self.pools),
            "pools": pools,
            "bans": self.bans,
            "excluded_countries": sorted(self.excluded_countries),
            "hero_dismissed": self.hero_dismissed,
        }


class WorkerPoolStore(AsyncSQLiteStore):
    async def _init_schema(self):
        async with self.transaction() as conn:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute("CREATE TABLE IF NOT EXISTS worker_pools (user_id INTEGER PRIMARY KEY, data TEXT NOT NULL)")
            await conn.execute(
                """CREATE TABLE IF NOT EXISTS worker_placements (
                    user_id INTEGER, request_id TEXT, revision INTEGER, phase TEXT, cancel INTEGER DEFAULT 0,
                    data TEXT NOT NULL, PRIMARY KEY (user_id, request_id))"""
            )
            legacy = await self.fetch_one("SELECT name FROM sqlite_master WHERE type='table' AND name='vast_preferences'")
            if legacy:
                for row in await self.fetch_all("SELECT user_id, data FROM vast_preferences"):
                    raw = json.loads(row["data"])
                    settings = PoolSettings(bans=raw["bans"], hero_dismissed=raw["hero_dismissed"])
                    for pool, hosts in raw["pools"].items():
                        for host in hosts:
                            settings.add(pool, Member(provider="vast", target=str(host)))
                    await conn.execute(
                        "INSERT OR IGNORE INTO worker_pools VALUES (?, ?)", (row["user_id"], settings.model_dump_json())
                    )

    async def settings(self, user_id: int) -> PoolSettings:
        row = await self.fetch_one("SELECT data FROM worker_pools WHERE user_id = ?", (user_id,))
        return PoolSettings.model_validate_json(row["data"]) if row else PoolSettings()

    async def update(self, user_id: int, change: Callable[[PoolSettings], object]) -> PoolSettings:
        async with self.edit(user_id) as prefs:
            change(prefs)
        return prefs

    @asynccontextmanager
    async def edit(self, user_id: int):
        async with self.transaction() as conn:
            await conn.execute("BEGIN IMMEDIATE")
            prefs = await self.settings(user_id)
            yield prefs
            await conn.execute(
                "INSERT INTO worker_pools VALUES (?, ?) ON CONFLICT(user_id) DO UPDATE SET data = excluded.data",
                (user_id, prefs.model_dump_json()),
            )

    async def submit(self, state: Placement):
        async with self.transaction() as conn:
            await conn.execute(
                "INSERT INTO worker_placements(user_id,request_id,revision,phase,data) VALUES (?,?,?,?,?)",
                (state.user_id, state.request.request_id.hex, 0, state.phase, state.model_dump_json()),
            )

    async def save(self, state: Placement):
        previous = state.revision
        updated = state.model_copy(update={"revision": previous + 1})
        async with self.transaction() as conn:
            if state.phase == "launching":
                await conn.execute("BEGIN IMMEDIATE")
                current = await self.settings(state.user_id)
                if state.selected.member not in current.pools.get(state.request.pool, []):
                    return False
            result = await conn.execute(
                """UPDATE worker_placements SET phase=?, data=?, revision=revision+1
                   WHERE user_id=? AND request_id=? AND revision=? AND (? != 'launching' OR cancel=0)""",
                (
                    updated.phase,
                    updated.model_dump_json(),
                    state.user_id,
                    state.request.request_id.hex,
                    previous,
                    updated.phase,
                ),
            )
            if result.rowcount:
                state.revision += 1
                return True
            return False

    async def worker_rental(self, worker):
        """Resolve the allocation for this exact placement attempt."""
        parts = worker.worker_id.split("-")
        if len(parts) != 4 or parts[:2] != ["pool", str(worker.user_id)]:
            return None
        row = await self.fetch_one(
            "SELECT data FROM worker_placements WHERE user_id=? AND request_id=?", (worker.user_id, parts[2])
        )
        if row:
            placement = Placement.model_validate_json(row["data"])
            if (
                placement.worker_id == worker.worker_id
                and placement.selected
                and placement.selected.member.provider == worker.provider
            ):
                return placement.resource
        return None

    async def placements(self, user_id=None):
        if user_id is None:
            rows = await self.fetch_all(
                "SELECT data, cancel FROM worker_placements WHERE phase IN ('queued','launching','connecting','releasing')"
            )
        else:
            rows = await self.fetch_all(
                """SELECT data, cancel FROM worker_placements WHERE user_id=?
                   AND (phase IN ('queued','launching','connecting','releasing','unknown')
                        OR rowid IN (SELECT rowid FROM worker_placements WHERE user_id=? ORDER BY rowid DESC LIMIT 50))
                   ORDER BY rowid DESC""",
                (user_id, user_id),
            )
        return [(Placement.model_validate_json(row["data"]), bool(row["cancel"])) for row in rows]

    async def cancel(self, user_id, request_id):
        async with self.transaction() as conn:
            result = await conn.execute(
                """UPDATE worker_placements SET cancel=1 WHERE user_id=? AND request_id=?
                   AND phase IN ('queued','launching','connecting','releasing')""",
                (user_id, request_id.hex),
            )
            return result.rowcount == 1
