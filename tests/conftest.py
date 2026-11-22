"""Shared test fixtures.

Integration tests use a real PostgreSQL instance (``TEST_DATABASE_URL``) and an
in-process Qdrant local client. When PostgreSQL is not reachable, database tests
are skipped explicitly instead of silently passing.
"""

from __future__ import annotations

import json
import os
from typing import Any, Sequence
from uuid import uuid4

import pytest

# Environment must be set before importing app.config (module-level settings).
TEST_DSN = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://postgres@127.0.0.1:55432/deepmirror_test"
)
os.environ.setdefault("DATABASE_URL", TEST_DSN)
os.environ.setdefault("API_ACCESS_TOKEN", "test-api-token")
os.environ.setdefault("DEEPSEEK_API_KEY", "test-deepseek-key-1234567890")
os.environ.setdefault("QDRANT_LOCAL_PATH", ":memory:")

import asyncpg  # noqa: E402
import pytest_asyncio  # noqa: E402
from qdrant_client import AsyncQdrantClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.database import run_migrations  # noqa: E402

TABLES = (
    "stream_events",
    "stream_runs",
    "compression_runs",
    "uploaded_files",
    "memory_item_versions",
    "memory_events",
    "memory_items",
    "project_events",
    "projects",
    "search_sources",
    "conversation_summaries",
    "model_usage",
    "messages",
    "conversations",
)


def make_settings(**overrides: Any) -> Settings:
    """Small, deterministic configuration for tests (not production values)."""
    values: dict[str, Any] = dict(
        deepseek_api_key="test-deepseek-key-1234567890",
        test_api_key="",
        api_access_token="test-api-token",
        database_url=TEST_DSN,
        qdrant_local_path=":memory:",
        embedding_model="test-embedding",
        embedding_dimensions=32,
        model_context_tokens=6000,
        model_output_tokens=1000,
        context_soft_limit_ratio=0.6,
        context_warn_ratio=0.8,
        context_safety_buffer_ratio=0.05,
        recent_turn_count=2,
        summary_level1_max_tokens=200,
        summary_level2_max_tokens=200,
        summary_request_max_tokens=300,
        max_memory_items=4,
        memory_inject_token_budget=300,
        memory_min_score=0.0,
        memory_min_quality=0.0,
        memory_search_candidates=10,
        memory_dedupe_similarity=0.95,
        memory_supersede_similarity=0.8,
        search_inject_token_budget=300,
        search_max_results=3,
        search_max_fetch=2,
        search_max_queries=2,
        search_page_max_chars=2000,
        search_cache_ttl_seconds=300,
    )
    values.update(overrides)
    return Settings(**values)


@pytest_asyncio.fixture
async def pool() -> asyncpg.Pool:
    try:
        pool = await asyncpg.create_pool(TEST_DSN, min_size=1, max_size=6, timeout=5)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"PostgreSQL not available at TEST_DATABASE_URL: {type(exc).__name__}")
    await run_migrations(pool)
    await pool.execute(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE")
    yield pool
    await pool.close()


@pytest_asyncio.fixture
async def qdrant() -> AsyncQdrantClient:
    client = AsyncQdrantClient(location=":memory:")
    yield client
    await client.close()


async def create_conversation(
    pool: asyncpg.Pool, user_id: str = "local", title: str = "Test conversation"
):
    conversation_id = uuid4()
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO conversations(id, user_id, title) VALUES($1,$2,$3)",
            conversation_id,
            user_id,
            title,
        )
    return conversation_id


async def insert_messages(
    pool: asyncpg.Pool,
    conversation_id,
    messages: Sequence[tuple[str, str]],
    *,
    metadata: dict[str, Any] | None = None,
) -> list[int]:
    ids: list[int] = []
    async with pool.acquire() as conn:
        async with conn.transaction():
            for role, content in messages:
                ids.append(
                    await conn.fetchval(
                        """INSERT INTO messages(conversation_id, role, content, metadata)
                           VALUES($1,$2,$3,$4::jsonb) RETURNING id""",
                        conversation_id,
                        role,
                        content,
                        json.dumps(metadata or {}),
                    )
                )
    return ids
