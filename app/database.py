"""PostgreSQL connection helpers and the migration runner.

The schema is defined by numbered files in ``sql/``. ``schema_migrations`` records
what has been applied and a SHA-256 checksum so an already applied migration can
never be silently edited. Each migration runs in its own transaction:

* the first is the historical baseline and is idempotent, which lets existing
  databases (created before the migration runner existed) be adopted safely;
* later migrations only add columns/tables/indexes, never drop user data.

Application startup calls :func:`initialize_database`, so a fresh deployment and
an existing deployment both converge to the same schema without manual steps.
"""

from __future__ import annotations

import hashlib
import logging
import re
import zlib
from pathlib import Path
from uuid import UUID

import asyncpg

logger = logging.getLogger(__name__)

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"
_MIGRATION_PATTERN = re.compile(r"^(?P<version>\d{3})_(?P<name>[A-Za-z0-9_\-]+)\.sql$")
_MIGRATION_LOCK_KEY = zlib.crc32(b"deepmirror:schema-migrations")


def discover_migrations(directory: Path | None = None) -> list[tuple[int, str, Path, str]]:
    """Return ``(version, name, path, checksum)`` sorted by version."""
    root = directory or SQL_DIR
    found: dict[int, tuple[int, str, Path, str]] = {}
    for path in sorted(root.glob("*.sql")):
        match = _MIGRATION_PATTERN.match(path.name)
        if not match:
            logger.warning("Ignoring SQL file that is not a numbered migration: %s", path.name)
            continue
        version = int(match.group("version"))
        if version in found:
            raise RuntimeError(
                f"Duplicate migration version {version}: {found[version][2].name} and {path.name}"
            )
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        found[version] = (version, match.group("name"), path, checksum)
    return [found[key] for key in sorted(found)]


async def run_migrations(pool: asyncpg.Pool, directory: Path | None = None) -> list[int]:
    """Apply pending migrations and return the versions applied in this call."""
    migrations = discover_migrations(directory)
    applied_now: list[int] = []
    async with pool.acquire() as conn:
        await conn.execute(
            """CREATE TABLE IF NOT EXISTS schema_migrations (
                   version INTEGER PRIMARY KEY,
                   name TEXT NOT NULL,
                   checksum TEXT NOT NULL,
                   applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
               )"""
        )
        await conn.execute("SELECT pg_advisory_lock($1)", _MIGRATION_LOCK_KEY)
        try:
            rows = await conn.fetch("SELECT version, name, checksum FROM schema_migrations")
            applied = {row["version"]: row for row in rows}
            for version, name, path, checksum in migrations:
                recorded = applied.get(version)
                if recorded is not None:
                    if recorded["checksum"] != checksum:
                        raise RuntimeError(
                            f"Migration {path.name} changed after being applied. "
                            "Create a new numbered migration instead of editing history."
                        )
                    continue
                sql = path.read_text(encoding="utf-8")
                async with conn.transaction():
                    await conn.execute(sql)
                    await conn.execute(
                        """INSERT INTO schema_migrations(version, name, checksum)
                           VALUES($1, $2, $3)""",
                        version,
                        name,
                        checksum,
                    )
                applied_now.append(version)
                logger.info("Applied database migration %s", path.name)
        finally:
            await conn.execute("SELECT pg_advisory_unlock($1)", _MIGRATION_LOCK_KEY)
    return applied_now


async def initialize_database(pool: asyncpg.Pool) -> None:
    """Backward-compatible entry point: create the schema / apply migrations."""
    await run_migrations(pool)


async def check_database(pool: asyncpg.Pool) -> bool:
    try:
        value = await pool.fetchval("SELECT 1")
        return value == 1
    except Exception:  # pragma: no cover - depends on external service
        logger.exception("Database health check failed")
        return False


async def ensure_conversation(pool: asyncpg.Pool, conversation_id: UUID, user_id: str) -> None:
    """Backward-compatible helper kept for external callers."""
    async with pool.acquire() as conn:
        await conn.execute(
            """INSERT INTO conversations(id, user_id) VALUES($1, $2)
               ON CONFLICT (id) DO UPDATE SET updated_at = NOW()""",
            conversation_id,
            user_id,
        )


async def insert_message(
    pool: asyncpg.Pool,
    conversation_id: UUID,
    role: str,
    content: str,
    token_estimate: int = 0,
) -> int:
    """Backward-compatible helper kept for external callers."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """INSERT INTO messages(conversation_id, role, content, token_estimate)
               VALUES($1, $2, $3, $4) RETURNING id""",
            conversation_id,
            role,
            content,
            token_estimate,
        )
        await conn.execute(
            "UPDATE conversations SET updated_at = NOW() WHERE id = $1",
            conversation_id,
        )
        return int(row["id"])
