from __future__ import annotations

from uuid import UUID

import pytest
import pytest_asyncio
from qdrant_client import models

from app.memory import MemoryCandidate, MemoryInput, MemoryManager
from tests.conftest import create_conversation, insert_messages, make_settings
from tests.fakes import FakeEmbedder, FakeLLM


@pytest.fixture
def config():
    return make_settings()


@pytest_asyncio.fixture
async def memory(pool, qdrant, config):
    llm = FakeLLM()
    manager = MemoryManager(
        pool, qdrant, llm, embedder=FakeEmbedder(config.embedding_dimensions), config=config
    )
    await manager.initialize(warmup=False)
    return manager


async def _row(pool, memory_id):
    async with pool.acquire() as conn:
        return await conn.fetchrow("SELECT * FROM memory_items WHERE id=$1", memory_id)


async def _point_exists(memory, memory_id) -> bool:
    points = await memory.qdrant.retrieve(memory.collection, ids=[str(memory_id)])
    return bool(points)


@pytest.mark.asyncio
async def test_extraction_filters_secrets_and_invalid(memory) -> None:
    memory.llm.queue(
        "memory_extraction",
        {
            "memories": [
                {"kind": "fact", "content": "sk-abcdefghijklmnopqrstuvwxyz123456", "confidence": 0.9},
                {"kind": "fact", "content": "用户使用 Python 开发后端服务", "confidence": 0.9},
                {"kind": "unknown", "content": "项目采用 LangGraph 编排工作流", "confidence": 0.9, "project_name": "Agent"},
                {"kind": "fact", "content": "短", "confidence": 0.9},
                {"kind": "fact", "content": "低置信度但足够长的内容", "confidence": 0.1},
                {"kind": "fact", "content": "用户使用 Python 开发后端服务", "confidence": 0.9},
            ]
        },
    )
    candidates = await memory.extract_candidates("用户? ", "assistant")
    contents = [candidate.content for candidate in candidates]
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in contents
    assert contents.count("用户使用 Python 开发后端服务") == 1
    assert len(candidates) == 2
    assert {candidate.kind for candidate in candidates} == {"fact"}


@pytest.mark.asyncio
async def test_apply_creates_memory_and_vector(memory, pool) -> None:
    conversation_id = await create_conversation(pool)
    message_ids = await insert_messages(pool, conversation_id, [("user", "我用 Python")])
    result = await memory.apply_candidates(
        "local",
        [
            MemoryCandidate(
                kind="fact", content="用户使用 Python 开发后端服务", importance=0.8, confidence=0.9
            )
        ],
        conversation_id=conversation_id,
        source_message_ids=message_ids,
    )
    assert result.created == 1
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM memory_items")
    assert row["status"] == "active"
    assert row["source_message_ids"] == message_ids
    assert await _point_exists(memory, row["id"])


@pytest.mark.asyncio
async def test_exact_duplicate_is_merged_not_duplicated(memory, pool) -> None:
    candidate = MemoryCandidate(kind="fact", content="项目使用 PostgreSQL 作为主数据库")
    first = await memory.apply_candidates("local", [candidate])
    second = await memory.apply_candidates("local", [candidate])
    assert first.created == 1
    assert second.merged == 1
    async with pool.acquire() as conn:
        count = await conn.fetchval("SELECT COUNT(*) FROM memory_items")
    assert count == 1


@pytest.mark.asyncio
async def test_near_duplicate_uses_llm_resolution(memory, pool) -> None:
    existing_text = "用户的主力编程语言是 Python"
    new_text = "用户的主力编程语言是 Python 语言"
    memory.embedder.set_vector(existing_text, [1.0, 0.0] + [0.0] * 30)
    memory.embedder.set_vector(new_text, [0.97, 0.24] + [0.0] * 30)
    await memory.apply_candidates(
        "local", [MemoryCandidate(kind="fact", content=existing_text)]
    )
    async with pool.acquire() as conn:
        existing = await conn.fetchrow("SELECT * FROM memory_items")
    memory.llm.queue(
        "memory_conflict_resolution",
        {
            "resolutions": [
                {
                    "index": 0,
                    "action": "duplicate",
                    "target_memory_id": str(existing["id"]),
                    "reason": "same fact",
                }
            ]
        },
    )
    result = await memory.apply_candidates(
        "local", [MemoryCandidate(kind="fact", content=new_text)]
    )
    assert result.merged == 1
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT * FROM memory_items")
    assert len(rows) == 1
    assert rows[0]["id"] == existing["id"]


@pytest.mark.asyncio
async def test_conflict_supersedes_old_memory_and_index(memory, pool) -> None:
    old_text = "用户主力编程语言是 Python"
    new_text = "用户主力编程语言是 Rust"
    memory.embedder.set_vector(old_text, [1.0, 0.0] + [0.0] * 30)
    memory.embedder.set_vector(new_text, [0.95, 0.31] + [0.0] * 30)
    await memory.apply_candidates("local", [MemoryCandidate(kind="fact", content=old_text)])
    async with pool.acquire() as conn:
        old = await conn.fetchrow("SELECT * FROM memory_items")
    memory.llm.queue(
        "memory_conflict_resolution",
        {
            "resolutions": [
                {
                    "index": 0,
                    "action": "update",
                    "target_memory_id": str(old["id"]),
                    "merged_content": new_text,
                    "reason": "user switched language",
                }
            ]
        },
    )
    result = await memory.apply_candidates(
        "local", [MemoryCandidate(kind="fact", content=new_text, importance=0.9)]
    )
    assert result.updated == 1
    assert result.superseded == 1
    async with pool.acquire() as conn:
        rows = {
            row["content"]: dict(row)
            for row in await conn.fetch("SELECT * FROM memory_items")
        }
    assert rows[old_text]["status"] == "superseded"
    assert rows[new_text]["status"] == "active"
    assert str(rows[old_text]["superseded_by"]) == str(rows[new_text]["id"])
    assert await _point_exists(memory, rows[new_text]["id"])
    assert not await _point_exists(memory, old["id"])


@pytest.mark.asyncio
async def test_project_state_supersedes_previous_state(memory, pool) -> None:
    first = MemoryCandidate(
        kind="project_state",
        content="项目当前处于设计阶段，技术栈是 Python + LangGraph",
        project_name="Personal Agent",
        importance=0.9,
    )
    second = MemoryCandidate(
        kind="project_state",
        content="项目进入实现阶段，已完成记忆模块，下一步做上下文压缩",
        project_name="Personal Agent",
        importance=0.9,
    )
    await memory.apply_candidates("local", [first])
    result = await memory.apply_candidates("local", [second])
    assert result.created == 1
    assert result.superseded >= 1
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT * FROM memory_items WHERE kind='project_state' ORDER BY created_at"
        )
        project = await conn.fetchrow("SELECT * FROM projects")
    assert len(rows) == 2
    assert rows[0]["status"] == "superseded"
    assert rows[1]["status"] == "active"
    assert project["description"].startswith("项目进入实现阶段")
    assert await _point_exists(memory, rows[1]["id"])
    assert not await _point_exists(memory, rows[0]["id"])


@pytest.mark.asyncio
async def test_event_memory_creates_project_event(memory, pool) -> None:
    await memory.apply_candidates(
        "local",
        [
            MemoryCandidate(
                kind="event",
                content="2026-11-20 决定采用 Qdrant 作为向量数据库",
                project_name="Personal Agent",
            )
        ],
    )
    async with pool.acquire() as conn:
        events = await conn.fetch("SELECT * FROM project_events")
    assert len(events) == 1
    assert "Qdrant" in events[0]["description"]


@pytest.mark.asyncio
async def test_search_cross_conversation_and_filters(memory, pool) -> None:
    conversation_a = await create_conversation(pool)
    conversation_b = await create_conversation(pool)
    await memory.apply_candidates(
        "local",
        [MemoryCandidate(kind="fact", content="项目使用 PostgreSQL 保存规范数据")],
        conversation_id=conversation_a,
    )
    await memory.apply_candidates(
        "other-user",
        [MemoryCandidate(kind="fact", content="项目使用 MySQL 保存数据")],
        conversation_id=conversation_b,
    )
    results = await memory.search("local", "PostgreSQL 数据库选型")
    assert results
    assert all(result["memory_id"] for result in results)
    assert any("PostgreSQL" in result["content"] for result in results)
    assert all("MySQL" not in result["content"] for result in results)

    project_id = await memory.projects.upsert("local", "Project A")
    await memory.apply_candidates(
        "local",
        [MemoryCandidate(kind="preference", content="用户偏好使用开源工具和自托管服务")],
    )
    await memory.apply_candidates(
        "local",
        [
            MemoryCandidate(
                kind="procedure",
                content="部署流程：docker compose up -d --build",
                project_name="Project A",
            )
        ],
    )
    project_results = await memory.search(
        "local", "开源工具 部署流程", project_id=project_id
    )
    assert any(result["project_id"] == str(project_id) for result in project_results)
    # Global memories (no project) are shared into project-scoped retrieval.
    assert any(result["project_id"] is None for result in project_results)
    kind_results = await memory.search("local", "PostgreSQL", kinds=["procedure"])
    assert all(result["kind"] == "procedure" for result in kind_results)


@pytest.mark.asyncio
async def test_delete_removes_pg_status_and_vector(memory, pool) -> None:
    result = await memory.apply_candidates(
        "local", [MemoryCandidate(kind="fact", content="需要被删除的一条长期记忆内容")]
    )
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM memory_items")
    deleted = await memory.delete_memory("local", row["id"])
    assert deleted is True
    assert deleted and await pool.fetchval(
        "SELECT status FROM memory_items WHERE id=$1", row["id"]
    ) == "deleted"
    assert not await _point_exists(memory, row["id"])
    assert await memory.delete_memory("local", row["id"]) is False


@pytest.mark.asyncio
async def test_get_memory_returns_sources_and_audit(memory, pool) -> None:
    conversation_id = await create_conversation(pool)
    message_ids = await insert_messages(
        pool, conversation_id, [("user", "我们决定使用 Qdrant"), ("assistant", "好的")]
    )
    await memory.apply_candidates(
        "local",
        [MemoryCandidate(kind="fact", content="项目决定使用 Qdrant 作为向量数据库")],
        conversation_id=conversation_id,
        source_message_ids=message_ids,
    )
    async with pool.acquire() as conn:
        memory_id = await conn.fetchval("SELECT id FROM memory_items")
    detail = await memory.get_memory("local", memory_id)
    assert detail is not None
    assert [source["content"] for source in detail["sources"]] == [
        "我们决定使用 Qdrant",
        "好的",
    ]
    assert detail["events"]
    assert detail["events"][0]["action"] == "created"


@pytest.mark.asyncio
async def test_update_memory_reembeds_and_audits(memory, pool) -> None:
    created = await memory.create_memory(
        "local", MemoryInput(kind="fact", content="用户喜欢使用 Vim 编辑器")
    )
    updated = await memory.update_memory(
        "local",
        created["id"],
        MemoryInput(kind="fact", content="用户已经切换到 Neovim 编辑器"),
    )
    assert updated is not None
    assert updated["content"] == "用户已经切换到 Neovim 编辑器"
    async with pool.acquire() as conn:
        events = await conn.fetch(
            "SELECT action FROM memory_events WHERE memory_id=$1 ORDER BY created_at", created["id"]
        )
    actions = [event["action"] for event in events]
    assert "updated" in actions
    points = await memory.qdrant.retrieve(memory.collection, ids=[str(created["id"])])
    assert points and points[0].payload["content"] == "用户已经切换到 Neovim 编辑器"


@pytest.mark.asyncio
async def test_expire_due_archives_and_removes_vector(memory, pool) -> None:
    created = await memory.create_memory(
        "local", MemoryInput(kind="fact", content="临时记忆：本周使用测试分支", valid_days=1)
    )
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE memory_items SET valid_until=NOW() - INTERVAL '1 day' WHERE id=$1",
            created["id"],
        )
    count = await memory.expire_due("local")
    assert count == 1
    async with pool.acquire() as conn:
        status = await conn.fetchval(
            "SELECT status FROM memory_items WHERE id=$1", created["id"]
        )
    assert status == "archived"
    assert not await _point_exists(memory, created["id"])


@pytest.mark.asyncio
async def test_rebuild_index_from_postgres(memory, pool) -> None:
    await memory.apply_candidates(
        "local",
        [
            MemoryCandidate(kind="fact", content="第一条可重建的长期记忆内容"),
            MemoryCandidate(kind="fact", content="第二条可重建的长期记忆内容"),
        ],
    )
    count = await memory.rebuild_index(recreate=True)
    assert count == 2
    info = await memory.qdrant.get_collection(memory.collection)
    assert info.points_count == 2


@pytest.mark.asyncio
async def test_extraction_resolves_exact_quote_to_source_message(memory, pool) -> None:
    conversation_id = await create_conversation(pool)
    ids = await insert_messages(
        pool,
        conversation_id,
        [
            ("user", "我住在上海，平时主要用 Python 写后端。"),
            ("assistant", "了解，你在上海使用 Python。"),
        ],
    )
    source_messages = [
        {"id": ids[0], "role": "user", "content": "我住在上海，平时主要用 Python 写后端。"},
        {"id": ids[1], "role": "assistant", "content": "了解，你在上海使用 Python。"},
    ]
    memory.llm.queue(
        "memory_extraction",
        {
            "memories": [
                {
                    "kind": "fact",
                    "content": "用户居住在上海并使用 Python 写后端",
                    "confidence": 0.92,
                    "importance": 0.8,
                    "source_quote": "我住在上海",
                    "source_role": "user",
                    "event_time": "2026-01-02",
                }
            ]
        },
    )
    candidates = await memory.extract_candidates(
        "我住在上海",
        "了解",
        conversation_id=conversation_id,
        source_messages=source_messages,
        fallback_source_ids=ids,
    )
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.source_message_ids == [ids[0]]
    assert candidate.source_roles == ["user"]
    assert candidate.source_quotes == ["我住在上海"]
    assert candidate.quality_score and candidate.quality_score > 0.5
    result = await memory.apply_candidates(
        "local", candidates, conversation_id=conversation_id
    )
    assert result.created == 1
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM memory_items")
    assert row["source_message_ids"] == [ids[0]]
    assert row["source_roles"] == ["user"]
    assert row["source_quotes"]
    assert row["event_time"] is not None
    versions = await memory.version_history("local", UUID(str(row["id"])))
    assert len(versions) == 1


@pytest.mark.asyncio
async def test_memory_update_creates_version_and_timeline(memory, pool) -> None:
    created = await memory.create_memory(
        "local", MemoryInput(kind="project_state", content="项目当前处于设计阶段", project_phase="design")
    )
    updated = await memory.update_memory(
        "local",
        UUID(str(created["id"])),
        MemoryInput(kind="project_state", content="项目当前处于实现阶段", project_phase="implementation"),
    )
    assert updated is not None
    versions = await memory.version_history("local", UUID(str(created["id"])))
    assert len(versions) >= 2
    assert versions[0]["project_phase"] == "implementation"
    timeline = await memory.timeline("local", limit=10)
    assert timeline and timeline[0]["id"] == created["id"]


@pytest.mark.asyncio
async def test_index_health_detects_missing_vector(memory, pool) -> None:
    created = await memory.create_memory(
        "local", MemoryInput(kind="fact", content="用于检测索引一致性的记忆内容")
    )
    await memory.qdrant.delete(
        collection_name=memory.collection,
        points_selector=models.PointIdsList(points=[str(created["id"])]),
    )
    health = await memory.index_health("local")
    assert health["ok"] is False
    assert health["missing_vectors"] == 1
    await memory.rebuild_index(recreate=False)
    health = await memory.index_health("local")
    assert health["ok"] is True
