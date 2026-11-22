"""Rebuild the Qdrant memory index from PostgreSQL (the source of truth).

Usage::

    python -m scripts.reindex_memories                 # full rebuild
    python -m scripts.reindex_memories --incremental   # upsert active rows only
    python -m scripts.reindex_memories --count         # only report active rows

A full rebuild is safe: Qdrant holds no data that cannot be regenerated from
``memory_items``. Deleted/superseded memories are not re-indexed.
"""

from __future__ import annotations

import argparse
import asyncio
import logging

import asyncpg
from qdrant_client import AsyncQdrantClient

from app.config import settings
from app.database import run_migrations
from app.memory import MemoryManager

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default=None, help="override QDRANT_COLLECTION")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="do not drop the collection; upsert active memories only",
    )
    parser.add_argument("--count", action="store_true", help="only count active memories")
    args = parser.parse_args()

    pool = await asyncpg.create_pool(settings.database_url, min_size=1, max_size=3)
    collection = args.collection or settings.qdrant_collection
    qdrant = (
        AsyncQdrantClient(location=settings.qdrant_local_path)
        if settings.qdrant_local_path
        else AsyncQdrantClient(url=settings.qdrant_url, timeout=45)
    )
    try:
        await run_migrations(pool)
        async with pool.acquire() as conn:
            active = await conn.fetchval(
                """SELECT COUNT(*) FROM memory_items
                   WHERE status='active'
                     AND (valid_until IS NULL OR valid_until > NOW())"""
            )
        if args.count:
            print(f"Active memories in PostgreSQL: {active}")
            return
        manager = MemoryManager(pool, qdrant, None, collection=collection)
        if not args.incremental:
            await manager.initialize(recreate=True, warmup=False)
        elif not await qdrant.collection_exists(collection):
            await manager.initialize(warmup=False)
        indexed = await manager.rebuild_index(
            recreate=False, batch_size=max(1, args.batch_size), collection=collection
        )
        print(
            f"Indexed {indexed} active memories into Qdrant collection '{collection}' "
            f"(PostgreSQL rows: {active})."
        )
    finally:
        await qdrant.close()
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
