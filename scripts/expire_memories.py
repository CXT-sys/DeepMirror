"""Archive expired memories and remove their vectors.

Run periodically (cron / systemd timer), e.g. once per day::

    docker compose exec api python -m scripts.expire_memories

Expiry only moves rows to ``status='archived'``; rows are never deleted.
"""

from __future__ import annotations

import asyncio
import logging

import asyncpg
from qdrant_client import AsyncQdrantClient

from app.config import settings
from app.database import run_migrations
from app.memory import MemoryManager

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


async def main() -> None:
    pool = await asyncpg.create_pool(settings.database_url, min_size=1, max_size=2)
    qdrant = (
        AsyncQdrantClient(location=settings.qdrant_local_path)
        if settings.qdrant_local_path
        else AsyncQdrantClient(url=settings.qdrant_url, timeout=20)
    )
    try:
        await run_migrations(pool)
        manager = MemoryManager(pool, qdrant, None)
        count = await manager.expire_due(settings.default_user_id)
        print(f"Archived {count} expired memories.")
    finally:
        await qdrant.close()
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
