"""Database access layer.

Business logic (graph nodes, context manager, memory manager, API routes) never
builds SQL inline; it goes through these small repositories. This keeps the
PostgreSQL schema in one place and makes the logic unit-testable with a real
database or a narrow fake.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Iterable, Sequence
from uuid import UUID

import asyncpg

logger = logging.getLogger(__name__)

JSON_COLUMNS = ("metadata", "structured")


def _decode(row: asyncpg.Record | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    for column in JSON_COLUMNS:
        value = data.get(column)
        if isinstance(value, str):
            try:
                data[column] = json.loads(value)
            except json.JSONDecodeError:
                data[column] = {}
    return data


def _decode_many(rows: Iterable[asyncpg.Record]) -> list[dict[str, Any]]:
    return [item for item in (_decode(row) for row in rows) if item is not None]


def _affected(result: str) -> int:
    """Parse asyncpg's ``UPDATE <n>`` command tag."""
    try:
        return int(str(result).split()[-1])
    except (TypeError, ValueError, IndexError):
        return 0


class ConversationRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def ensure(
        self,
        conversation_id: UUID,
        user_id: str,
        *,
        title: str | None = None,
        project_id: UUID | None = None,
    ) -> dict[str, Any]:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """INSERT INTO conversations(id, user_id, title, project_id)
                   VALUES($1, $2, COALESCE($3, 'New conversation'), $4)
                   ON CONFLICT (id) DO UPDATE
                     SET updated_at = NOW(),
                         project_id = COALESCE(EXCLUDED.project_id, conversations.project_id),
                         title = CASE WHEN $3::text IS NOT NULL AND conversations.title = 'New conversation'
                                      THEN EXCLUDED.title ELSE conversations.title END
                   RETURNING *""",
                conversation_id,
                user_id,
                title,
                project_id,
            )
        return _decode(row) or {}

    async def get(self, conversation_id: UUID, user_id: str | None = None) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            if user_id is None:
                row = await conn.fetchrow("SELECT * FROM conversations WHERE id=$1", conversation_id)
            else:
                row = await conn.fetchrow(
                    "SELECT * FROM conversations WHERE id=$1 AND user_id=$2", conversation_id, user_id
                )
        return _decode(row)

    async def list(self, user_id: str, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT c.*, COUNT(m.id) AS message_count
                   FROM conversations c
                   LEFT JOIN messages m ON m.conversation_id = c.id
                   WHERE c.user_id=$1
                   GROUP BY c.id
                   ORDER BY c.updated_at DESC
                   LIMIT $2 OFFSET $3""",
                user_id,
                max(1, min(limit, 200)),
                max(0, offset),
            )
        return _decode_many(rows)

    async def update(
        self,
        conversation_id: UUID,
        user_id: str,
        *,
        title: str | None = None,
        project_id: UUID | None = None,
    ) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """UPDATE conversations
                   SET title = COALESCE($3, title),
                       project_id = COALESCE($4, project_id),
                       updated_at = NOW()
                   WHERE id=$1 AND user_id=$2
                   RETURNING *""",
                conversation_id,
                user_id,
                title,
                project_id,
            )
        return _decode(row)

    async def delete(self, conversation_id: UUID, user_id: str) -> bool:
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM conversations WHERE id=$1 AND user_id=$2", conversation_id, user_id
            )
        return result.endswith("1")

    async def touch(self, conversation_id: UUID) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE conversations SET updated_at=NOW() WHERE id=$1", conversation_id
            )


class MessageRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def insert(
        self,
        conversation_id: UUID,
        role: str,
        content: str,
        token_estimate: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    """INSERT INTO messages(conversation_id, role, content, token_estimate, metadata)
                       VALUES($1, $2, $3, $4, $5::jsonb) RETURNING id""",
                    conversation_id,
                    role,
                    content,
                    max(0, int(token_estimate)),
                    json.dumps(metadata or {}, ensure_ascii=False, default=str),
                )
                await conn.execute(
                    "UPDATE conversations SET updated_at=NOW() WHERE id=$1", conversation_id
                )
        return int(row["id"])

    async def get(self, message_id: int) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM messages WHERE id=$1", message_id)
        return _decode(row)

    async def upsert_client(
        self,
        conversation_id: UUID,
        client_id: str,
        role: str,
        content: str,
        *,
        token_estimate: int = 0,
        metadata: dict[str, Any] | None = None,
        status: str = "done",
        parent_client_id: str | None = None,
        selected_child_id: str | None = None,
        created_at: Any | None = None,
    ) -> int:
        """Idempotent mirror of a browser message keyed by its UUID."""
        async with self.pool.acquire() as conn:
            return int(
                await conn.fetchval(
                    """INSERT INTO messages
                       (conversation_id, role, content, token_estimate, metadata, status,
                        client_id, client_parent_id, selected_child_id, created_at, updated_at)
                       VALUES($1,$2,$3,$4,$5::jsonb,$6,$7,$8,$9,
                              COALESCE($10::timestamptz, NOW()), NOW())
                       ON CONFLICT (conversation_id, client_id) WHERE client_id IS NOT NULL
                       DO UPDATE SET
                         role=EXCLUDED.role,
                         content=EXCLUDED.content,
                         token_estimate=EXCLUDED.token_estimate,
                         metadata=EXCLUDED.metadata,
                         status=EXCLUDED.status,
                         client_parent_id=EXCLUDED.client_parent_id,
                         selected_child_id=EXCLUDED.selected_child_id,
                         updated_at=NOW()
                       RETURNING id""",
                    conversation_id,
                    role,
                    content,
                    token_estimate,
                    json.dumps(metadata or {}, ensure_ascii=False, default=str),
                    status,
                    client_id,
                    parent_client_id,
                    selected_child_id,
                    created_at,
                )
            )

    async def recent(self, conversation_id: UUID, limit: int = 10) -> list[dict[str, Any]]:
        """Most recent messages, returned oldest-first (good for prompts)."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT * FROM messages
                   WHERE conversation_id=$1
                   ORDER BY id DESC LIMIT $2""",
                conversation_id,
                max(1, limit),
            )
        return list(reversed(_decode_many(rows)))

    async def uncompacted(self, conversation_id: UUID) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT * FROM messages
                   WHERE conversation_id=$1 AND compacted=FALSE
                   ORDER BY id ASC""",
                conversation_id,
            )
        return _decode_many(rows)

    async def page(
        self, conversation_id: UUID, limit: int = 100, before_id: int | None = None
    ) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            if before_id is None:
                rows = await conn.fetch(
                    """SELECT * FROM messages WHERE conversation_id=$1
                       ORDER BY id DESC LIMIT $2""",
                    conversation_id,
                    max(1, min(limit, 500)),
                )
            else:
                rows = await conn.fetch(
                    """SELECT * FROM messages WHERE conversation_id=$1 AND id < $2
                       ORDER BY id DESC LIMIT $3""",
                    conversation_id,
                    before_id,
                    max(1, min(limit, 500)),
                )
        return list(reversed(_decode_many(rows)))

    async def count(self, conversation_id: UUID) -> int:
        async with self.pool.acquire() as conn:
            return int(
                await conn.fetchval(
                    "SELECT COUNT(*) FROM messages WHERE conversation_id=$1", conversation_id
                )
            )

    async def count_uncompacted(self, conversation_id: UUID) -> int:
        async with self.pool.acquire() as conn:
            return int(
                await conn.fetchval(
                    """SELECT COUNT(*) FROM messages
                       WHERE conversation_id=$1 AND compacted=FALSE""",
                    conversation_id,
                )
            )

    async def mark_compacted(self, message_ids: Sequence[int]) -> None:
        if not message_ids:
            return
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE messages SET compacted=TRUE WHERE id=ANY($1::bigint[])",
                list(message_ids),
            )

    async def delete_for_conversation(self, conversation_id: UUID) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute("DELETE FROM messages WHERE conversation_id=$1", conversation_id)


class SummaryRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def active(self, conversation_id: UUID) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT * FROM conversation_summaries
                   WHERE conversation_id=$1 AND is_active=TRUE
                   ORDER BY level DESC, created_at ASC""",
                conversation_id,
            )
        return _decode_many(rows)

    async def active_level(self, conversation_id: UUID, level: int) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """SELECT * FROM conversation_summaries
                   WHERE conversation_id=$1 AND level=$2 AND is_active=TRUE
                   ORDER BY created_at DESC LIMIT 1""",
                conversation_id,
                level,
            )
        return _decode(row)

    async def insert_version(
        self,
        conversation_id: UUID,
        level: int,
        content: str,
        *,
        from_message_id: int | None,
        to_message_id: int | None,
        parent_ids: Sequence[UUID] = (),
        token_estimate: int = 0,
        structured: dict[str, Any] | None = None,
        source_message_ids: Sequence[int] = (),
        model: str = "",
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        compression_run_id: UUID | None = None,
        actual_input_tokens: int | None = None,
        estimated_input_tokens: int | None = None,
        compression_status: str = "complete",
        covered_turn_count: int = 0,
    ) -> UUID:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                if level in (1, 2):
                    await conn.execute(
                        """UPDATE conversation_summaries SET is_active=FALSE
                           WHERE conversation_id=$1 AND level=$2 AND is_active=TRUE""",
                        conversation_id,
                        level,
                    )
                version = await conn.fetchval(
                    """SELECT COALESCE(MAX(version), 0)+1 FROM conversation_summaries
                       WHERE conversation_id=$1 AND level=$2""",
                    conversation_id,
                    level,
                )
                summary_id = await conn.fetchval(
                    """INSERT INTO conversation_summaries
                       (conversation_id, level, version, content, covers_from_message_id,
                        covers_to_message_id, parent_summary_ids, token_estimate, structured,
                        source_message_ids, model, input_tokens, output_tokens, compression_run_id,
                        actual_input_tokens, estimated_input_tokens, compression_status,
                        covered_turn_count)
                       VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9::jsonb,$10::bigint[],$11,$12,$13,$14,
                              $15,$16,$17,$18)
                       RETURNING id""",
                    conversation_id,
                    level,
                    version,
                    content,
                    from_message_id,
                    to_message_id,
                    list(parent_ids),
                    token_estimate,
                    json.dumps(structured, ensure_ascii=False, default=str) if structured else None,
                    list(source_message_ids),
                    model,
                    input_tokens,
                    output_tokens,
                    compression_run_id,
                    actual_input_tokens,
                    estimated_input_tokens,
                    compression_status,
                    covered_turn_count,
                )
        return summary_id

    async def deactivate(self, conversation_id: UUID, level: int) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """UPDATE conversation_summaries SET is_active=FALSE
                   WHERE conversation_id=$1 AND level=$2 AND is_active=TRUE""",
                conversation_id,
                level,
            )

    async def versions(self, conversation_id: UUID, limit: int = 50) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT * FROM conversation_summaries WHERE conversation_id=$1
                   ORDER BY created_at DESC LIMIT $2""",
                conversation_id,
                max(1, min(limit, 500)),
            )
        return _decode_many(rows)

    async def reset_for_recompaction(self, conversation_id: UUID) -> tuple[int, int]:
        """Re-calibrate summaries from the original messages.

        Keeps historical summary versions (inactive) and un-marks messages so the
        next Context Manager run rebuilds summaries from raw dialogue.
        """
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                messages_result = await conn.execute(
                    "UPDATE messages SET compacted=FALSE WHERE conversation_id=$1",
                    conversation_id,
                )
                summaries_result = await conn.execute(
                    """UPDATE conversation_summaries SET is_active=FALSE
                       WHERE conversation_id=$1 AND is_active=TRUE""",
                    conversation_id,
                )
                # Explicit re-calibration is a new compression epoch: old
                # completed chunk keys must not suppress the rebuild.
                await conn.execute(
                    "DELETE FROM compression_runs WHERE conversation_id=$1",
                    conversation_id,
                )
        return _affected(messages_result), _affected(summaries_result)


class CompressionRunRepository:
    """Idempotent bookkeeping for L1/L2 compression chunks."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def begin(
        self,
        conversation_id: UUID,
        *,
        idempotency_key: str,
        level: int = 1,
        chunk_index: int = 0,
        from_message_id: int | None = None,
        to_message_id: int | None = None,
    ) -> tuple[UUID, bool]:
        """Return ``(run_id, already_completed)``.

        A completed key is never executed again. A failed/interrupted key is
        retried and its attempts counter increases.
        """
        async with self.pool.acquire() as conn:
            existing = await conn.fetchrow(
                """SELECT id, status FROM compression_runs
                   WHERE conversation_id=$1 AND idempotency_key=$2""",
                conversation_id,
                idempotency_key,
            )
            if existing and existing["status"] == "completed":
                return UUID(str(existing["id"])), True
            if existing:
                await conn.execute(
                    """UPDATE compression_runs
                       SET status='running', attempts=attempts+1, error=NULL,
                           started_at=NOW(), updated_at=NOW()
                       WHERE id=$1""",
                    existing["id"],
                )
                return UUID(str(existing["id"])), False
            run_id = await conn.fetchval(
                """INSERT INTO compression_runs
                   (conversation_id, status, level, chunk_index, from_message_id,
                    to_message_id, idempotency_key)
                   VALUES($1,'running',$2,$3,$4,$5,$6)
                   RETURNING id""",
                conversation_id,
                level,
                chunk_index,
                from_message_id,
                to_message_id,
                idempotency_key,
            )
        return UUID(str(run_id)), False

    async def complete(self, run_id: UUID, report: dict[str, Any] | None = None) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """UPDATE compression_runs
                   SET status='completed', report=$2::jsonb, finished_at=NOW(),
                       updated_at=NOW(), error=NULL
                   WHERE id=$1""",
                run_id,
                json.dumps(report or {}, ensure_ascii=False, default=str),
            )

    async def fail(self, run_id: UUID, error: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """UPDATE compression_runs
                   SET status='failed', error=$2, finished_at=NOW(), updated_at=NOW()
                   WHERE id=$1""",
                run_id,
                error[:2000],
            )

    async def interrupt_stale(self, conversation_id: UUID, older_minutes: int) -> int:
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                """UPDATE compression_runs
                   SET status='interrupted', error=COALESCE(error,'stale run'),
                       finished_at=NOW(), updated_at=NOW()
                   WHERE conversation_id=$1 AND status='running'
                     AND updated_at < NOW() - make_interval(mins => $2)""",
                conversation_id,
                max(1, older_minutes),
            )
        return _affected(result)

    async def latest(self, conversation_id: UUID, limit: int = 20) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT * FROM compression_runs WHERE conversation_id=$1
                   ORDER BY updated_at DESC LIMIT $2""",
                conversation_id,
                max(1, min(limit, 100)),
            )
        return _decode_many(rows)


class ProjectRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:        self.pool = pool

    async def upsert(self, user_id: str, name: str, description: str = "") -> UUID:
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                """INSERT INTO projects(user_id, name, description)
                   VALUES($1, $2, $3)
                   ON CONFLICT(user_id, name) DO UPDATE
                     SET updated_at=NOW(),
                         description = CASE WHEN EXCLUDED.description <> ''
                                            THEN EXCLUDED.description
                                            ELSE projects.description END
                   RETURNING id""",
                user_id,
                name[:160],
                description,
            )

    async def get(self, project_id: UUID, user_id: str) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM projects WHERE id=$1 AND user_id=$2", project_id, user_id
            )
        return _decode(row)

    async def get_by_name(self, user_id: str, name: str) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM projects WHERE user_id=$1 AND name=$2", user_id, name[:160]
            )
        return _decode(row)

    async def list(self, user_id: str, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT * FROM projects WHERE user_id=$1
                   ORDER BY updated_at DESC LIMIT $2 OFFSET $3""",
                user_id,
                max(1, min(limit, 200)),
                max(0, offset),
            )
        return _decode_many(rows)

    async def update_description(self, project_id: UUID, description: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE projects SET description=$1, updated_at=NOW() WHERE id=$2",
                description,
                project_id,
            )

    async def update_phase(self, project_id: UUID, phase: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE projects SET phase=$1, updated_at=NOW() WHERE id=$2",
                (phase or "")[:80],
                project_id,
            )

    async def add_event(
        self,
        project_id: UUID,
        user_id: str,
        event_type: str,
        description: str,
        content_hash: str,
        source_message_ids: Sequence[int] = (),
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                """INSERT INTO project_events
                   (project_id, user_id, event_type, description, content_hash,
                    source_message_ids, metadata)
                   VALUES($1,$2,$3,$4,$5,$6::bigint[],$7::jsonb)
                   ON CONFLICT(project_id, content_hash) DO NOTHING""",
                project_id,
                user_id,
                event_type,
                description,
                content_hash,
                list(source_message_ids),
                json.dumps(metadata or {}, ensure_ascii=False, default=str),
            )
        return result.endswith("1")

    async def events(
        self, project_id: UUID, limit: int = 20, offset: int = 0
    ) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT * FROM project_events WHERE project_id=$1
                   ORDER BY occurred_at DESC LIMIT $2 OFFSET $3""",
                project_id,
                max(1, min(limit, 200)),
                max(0, offset),
            )
        return _decode_many(rows)

    async def latest_state(self, user_id: str, project_id: UUID) -> dict[str, Any] | None:
        """Current project_state memory plus the project row, for prompt injection."""
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """SELECT mi.* FROM memory_items mi
                   WHERE mi.user_id=$1 AND mi.project_id=$2 AND mi.kind='project_state'
                     AND mi.status='active'
                   ORDER BY mi.updated_at DESC LIMIT 1""",
                user_id,
                project_id,
            )
        return _decode(row)


class SearchSourceRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def save_many(
        self,
        conversation_id: UUID,
        message_id: int | None,
        results: Sequence[dict[str, Any]],
    ) -> list[UUID]:
        saved: list[UUID] = []
        if not results:
            return saved
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                for item in results:
                    source_id = await conn.fetchval(
                        """INSERT INTO search_sources
                           (conversation_id, message_id, title, url, snippet, fetched_text)
                           VALUES($1,$2,$3,$4,$5,$6) RETURNING id""",
                        conversation_id,
                        message_id,
                        str(item.get("title", ""))[:300],
                        str(item.get("url", ""))[:2000],
                        str(item.get("snippet", ""))[:1200],
                        str(item.get("text", ""))[: settings_page_chars()],
                    )
                    saved.append(source_id)
        return saved

    async def fetch_by_ids(self, source_ids: Sequence[UUID]) -> list[dict[str, Any]]:
        if not source_ids:
            return []
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM search_sources WHERE id=ANY($1::uuid[])", list(source_ids)
            )
        by_id = {row["id"]: row for row in rows}
        return [_decode(by_id[source_id]) for source_id in source_ids if source_id in by_id]

    async def list_for_conversation(
        self, conversation_id: UUID, limit: int = 50
    ) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT * FROM search_sources WHERE conversation_id=$1
                   ORDER BY created_at DESC LIMIT $2""",
                conversation_id,
                max(1, min(limit, 200)),
            )
        return _decode_many(rows)

    async def attach_message(self, source_ids: Sequence[UUID], message_id: int) -> None:
        if not source_ids:
            return
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE search_sources SET message_id=$2 WHERE id=ANY($1::uuid[])",
                list(source_ids),
                message_id,
            )


def settings_page_chars() -> int:
    # Local import avoids a circular import at module load time.
    from app.config import settings

    return settings.search_page_max_chars


class UsageRepository:
    def __init__(self, pool: asyncpg.Pool, enabled: bool = True) -> None:
        self.pool = pool
        self.enabled = enabled

    async def record(
        self,
        *,
        conversation_id: UUID | None,
        model: str,
        purpose: str,
        provider: str = "",
        input_tokens: int | None,
        output_tokens: int | None,
        estimated_input_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        latency_ms: int | None = None,
        cost_usd: float | None = None,
        protocol: str = "",
        provider_request_id: str | None = None,
        reasoning_tokens: int | None = None,
        created_at: datetime | None = None,
    ) -> None:
        if not self.enabled:
            return
        ratio = None
        if input_tokens is not None and estimated_input_tokens:
            ratio = float(input_tokens) / float(estimated_input_tokens)
        try:
            async with self.pool.acquire() as conn:
                await conn.execute(
                    """INSERT INTO model_usage
                       (conversation_id, model, purpose, provider, input_tokens, output_tokens,
                        estimated_input_tokens, cached_input_tokens, latency_ms, cost_usd,
                        estimation_ratio, protocol, provider_request_id, reasoning_tokens, created_at)
                       VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,COALESCE($15, NOW()))""",
                    conversation_id,
                    model,
                    purpose,
                    provider,
                    input_tokens,
                    output_tokens,
                    estimated_input_tokens,
                    cached_input_tokens,
                    latency_ms,
                    cost_usd,
                    ratio,
                    protocol,
                    provider_request_id,
                    reasoning_tokens,
                    created_at,
                )
        except Exception:  # pragma: no cover - telemetry must never break a chat
            logger.exception("Failed to persist model usage")

    async def summary(
        self, conversation_id: UUID | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            if conversation_id is None:
                rows = await conn.fetch(
                    "SELECT * FROM model_usage ORDER BY created_at DESC LIMIT $1", limit
                )
            else:
                rows = await conn.fetch(
                    """SELECT * FROM model_usage WHERE conversation_id=$1
                       ORDER BY created_at DESC LIMIT $2""",
                    conversation_id,
                    limit,
                )
        return _decode_many(rows)
