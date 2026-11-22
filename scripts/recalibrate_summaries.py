"""Re-calibrate conversation summaries from the original messages.

Compression is incremental, so a summary can drift over a long conversation.
This maintenance command deactivates active summaries and marks all raw messages
uncompacted; the next chat turn rebuilds L1/L2 from the original dialogue.

Usage::

    python -m scripts.recalibrate_summaries --conversation-id <uuid>
    python -m scripts.recalibrate_summaries --all

Historical summary versions are kept (inactive) for audit. Original messages are
never deleted.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from uuid import UUID

import asyncpg

from app.config import settings
from app.database import run_migrations
from app.repositories import SummaryRepository

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--conversation-id", type=UUID)
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()

    pool = await asyncpg.create_pool(settings.database_url, min_size=1, max_size=2)
    try:
        await run_migrations(pool)
        repository = SummaryRepository(pool)
        if args.all:
            async with pool.acquire() as conn:
                async with conn.transaction():
                    messages_result = await conn.execute(
                        "UPDATE messages SET compacted=FALSE WHERE compacted=TRUE"
                    )
                    summaries_result = await conn.execute(
                        "UPDATE conversation_summaries SET is_active=FALSE WHERE is_active=TRUE"
                    )
            print(
                f"Reset all conversations: {messages_result}, active summaries: {summaries_result}. "
                "The next turn in each conversation rebuilds summaries."
            )
            return
        messages_reset, summaries_reset = await repository.reset_for_recompaction(
            args.conversation_id
        )
        print(
            f"Conversation {args.conversation_id}: uncompacted {messages_reset} messages, "
            f"deactivated {summaries_reset} active summaries. "
            "The next chat turn rebuilds L1/L2 from the original dialogue."
        )
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
