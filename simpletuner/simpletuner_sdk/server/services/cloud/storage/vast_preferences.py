"""Per-user Vast marketplace preferences."""

from typing import Annotated, Callable

from pydantic import BaseModel, Field, PositiveInt, StringConstraints

from .async_base import AsyncSQLiteStore

PoolName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class VastPreferences(BaseModel):
    hero_dismissed: bool = False
    pools: dict[PoolName, list[PositiveInt]] = Field(default_factory=dict)
    bans: dict[PositiveInt, str] = Field(default_factory=dict)

    def remove_host(self, pool: str, host_id: int):
        members = self.pools.get(pool, [])
        if host_id in members:
            members.remove(host_id)
            if not members:
                del self.pools[pool]


class VastPreferencesStore(AsyncSQLiteStore):
    async def _init_schema(self):
        async with self.transaction() as conn:
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS vast_preferences (user_id INTEGER PRIMARY KEY, data TEXT NOT NULL)"
            )

    async def get(self, user_id: int) -> VastPreferences:
        row = await self.fetch_one("SELECT data FROM vast_preferences WHERE user_id = ?", (user_id,))
        return VastPreferences.model_validate_json(row["data"]) if row else VastPreferences()

    async def update(self, user_id: int, change: Callable[[VastPreferences], object]) -> VastPreferences:
        async with self.transaction() as conn:
            await conn.execute("BEGIN IMMEDIATE")
            prefs = await self.get(user_id)
            change(prefs)
            await conn.execute(
                "INSERT INTO vast_preferences VALUES (?, ?) ON CONFLICT(user_id) DO UPDATE SET data = excluded.data",
                (user_id, prefs.model_dump_json()),
            )
            return prefs
