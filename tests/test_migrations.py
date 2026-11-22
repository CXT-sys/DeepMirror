from __future__ import annotations

from pathlib import Path

import pytest

from app.database import discover_migrations, run_migrations


@pytest.mark.asyncio
async def test_migrations_apply_once_and_are_idempotent(pool) -> None:
    first = await run_migrations(pool)
    second = await run_migrations(pool)
    assert first == []
    assert second == []
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT version, name FROM schema_migrations ORDER BY version")
    versions = [row["version"] for row in rows]
    assert versions == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_memory_and_summary_columns_exist(pool) -> None:
    async with pool.acquire() as conn:
        memory_columns = {
            row["column_name"]
            for row in await conn.fetch(
                """SELECT column_name FROM information_schema.columns
                   WHERE table_name='memory_items'"""
            )
        }
        summary_columns = {
            row["column_name"]
            for row in await conn.fetch(
                """SELECT column_name FROM information_schema.columns
                   WHERE table_name='conversation_summaries'"""
            )
        }
    assert {"superseded_by", "keywords", "access_count", "source_conversation_id"} <= memory_columns
    assert {"structured", "source_message_ids", "compression_run_id"} <= summary_columns


def test_discover_migrations_order_and_duplicates(tmp_path: Path) -> None:
    (tmp_path / "002_second.sql").write_text("SELECT 1;", encoding="utf-8")
    (tmp_path / "001_first.sql").write_text("SELECT 1;", encoding="utf-8")
    (tmp_path / "notes.sql").write_text("-- ignored", encoding="utf-8")
    versions = [version for version, _, _, _ in discover_migrations(tmp_path)]
    assert versions == [1, 2]

    (tmp_path / "001_duplicate.sql").write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(RuntimeError):
        discover_migrations(tmp_path)
