from __future__ import annotations

import json

import pytest
import pytest_asyncio

from app.context_manager import (
    ContextManager,
    sanitize_tool_messages,
    split_turns,
)
from app.memory import MemoryManager
from app.repositories import MessageRepository, ProjectRepository, SummaryRepository
from tests.conftest import create_conversation, insert_messages, make_settings
from tests.fakes import FakeEmbedder, FakeLLM


def test_split_turns_groups_tool_messages() -> None:
    rows = [
        {"id": 1, "role": "user", "content": "q1"},
        {"id": 2, "role": "assistant", "content": "a1"},
        {"id": 3, "role": "user", "content": "q2"},
        {"id": 4, "role": "assistant", "content": "a2", "tool_calls": [{"id": "call-1"}]},
        {"id": 5, "role": "tool", "content": "result"},
        {"id": 6, "role": "assistant", "content": "final"},
    ]
    turns = split_turns(rows)
    assert len(turns) == 2
    assert [row["id"] for row in turns[1]] == [3, 4, 5, 6]


def test_sanitize_tool_messages_keeps_pairs_and_drops_orphans() -> None:
    messages = [
        {"role": "assistant", "content": "calling", "tool_calls": [{"id": "call-1"}, {"id": "call-2"}]},
        {"role": "tool", "content": "ok", "tool_call_id": "call-1"},
        {"role": "tool", "content": "orphan", "tool_call_id": "call-9"},
    ]
    sanitized = sanitize_tool_messages(messages)
    assert sanitized[0]["tool_calls"] == [{"id": "call-1"}]
    assert [item.get("tool_call_id") for item in sanitized if item["role"] == "tool"] == ["call-1"]


@pytest.fixture
def config():
    return make_settings()


@pytest_asyncio.fixture
async def context(pool, qdrant, config):
    return await build_context_manager(pool, qdrant, config)


async def build_context_manager(pool, qdrant, config):
    llm = FakeLLM()
    memory = MemoryManager(
        pool, qdrant, llm, embedder=FakeEmbedder(config.embedding_dimensions), config=config
    )
    await memory.initialize(warmup=False)
    return ContextManager(
        pool,
        llm,
        memory,
        messages=MessageRepository(pool),
        summaries=SummaryRepository(pool),
        projects=ProjectRepository(pool),
        config=config,
    )


@pytest.mark.asyncio
async def test_build_context_includes_history_and_budget(context, pool, config) -> None:
    conversation_id = await create_conversation(pool)
    await insert_messages(
        pool,
        conversation_id,
        [("user", "第一个问题"), ("assistant", "第一个回答"), ("user", "第二个问题")],
    )
    built = await context.build_context(conversation_id, "local", "第二个问题")
    messages = built["messages"]
    assert messages[0]["role"] == "system"
    assert [message["content"] for message in messages[1:]] == [
        "第一个问题",
        "第一个回答",
        "第二个问题",
    ]
    assert built["estimated_tokens"] <= built["input_budget"]
    assert built["breakdown"]["history"] > 0
    assert built["compression"]["triggered"] is False


@pytest.mark.asyncio
async def test_query_appended_when_not_persisted(context, pool) -> None:
    conversation_id = await create_conversation(pool)
    await insert_messages(pool, conversation_id, [("user", "旧问题"), ("assistant", "旧回答")])
    built = await context.build_context(conversation_id, "local", "尚未写入数据库的新问题")
    assert built["messages"][-1] == {"role": "user", "content": "尚未写入数据库的新问题"}


@pytest.mark.asyncio
async def test_sliding_window_drops_complete_old_turns(pool, qdrant) -> None:
    config = make_settings(
        model_context_tokens=2200,
        model_output_tokens=400,
        context_soft_limit_ratio=0.99,
        context_warn_ratio=0.99,
        recent_turn_count=2,
    )
    llm = FakeLLM()
    memory = MemoryManager(
        pool, qdrant, llm, embedder=FakeEmbedder(config.embedding_dimensions), config=config
    )
    await memory.initialize(warmup=False)
    context = ContextManager(
        pool, llm, memory, messages=MessageRepository(pool), summaries=SummaryRepository(pool), config=config
    )
    conversation_id = await create_conversation(pool)
    messages: list[tuple[str, str]] = []
    for index in range(20):
        messages.append(("user", f"第 {index} 个问题：" + "内容" * 60))
        messages.append(("assistant", f"第 {index} 个回答：" + "回答" * 60))
    messages.append(("user", "最后一个问题"))
    await insert_messages(pool, conversation_id, messages)
    built = await context.build_context(conversation_id, "local", "最后一个问题")
    assert built["estimated_tokens"] <= built["input_budget"]
    assert built["breakdown"]["dropped_turns"] > 0
    contents = [message["content"] for message in built["messages"]]
    assert "最后一个问题" in contents
    assert "第 0 个问题：" + "内容" * 60 not in contents


@pytest.mark.asyncio
async def test_l1_compaction_persists_structured_summary_and_keeps_raw(pool, qdrant) -> None:
    context = await build_context_manager(
        pool, qdrant, make_settings(summary_level1_max_tokens=5000)
    )
    conversation_id = await create_conversation(pool)
    messages: list[tuple[str, str]] = []
    for index in range(14):
        messages.append(
            ("user", f"FACT-{index}: 关键事实 {index} " + "细节" * 80)
        )
        messages.append(("assistant", f"收到，记录事实 {index}"))
    await insert_messages(pool, conversation_id, messages)
    built = await context.build_context(conversation_id, "local", messages[-1][1])
    compression = built["compression"]
    assert compression["triggered"] is True
    assert compression["compressed_messages"] > 0
    assert compression["after_tokens"] <= built["input_budget"]
    async with pool.acquire() as conn:
        total = await conn.fetchval(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=$1", conversation_id
        )
        compacted = await conn.fetchval(
            """SELECT COUNT(*) FROM messages WHERE conversation_id=$1 AND compacted""",
            conversation_id,
        )
        summary = await conn.fetchrow(
            """SELECT * FROM conversation_summaries
               WHERE conversation_id=$1 AND level=1 AND is_active ORDER BY created_at DESC""",
            conversation_id,
        )
    assert total == len(messages)  # original messages are never deleted
    assert 0 < compacted < total
    assert summary is not None
    assert summary["structured"]
    assert summary["source_message_ids"]
    assert "L1" in built["messages"][0]["content"] or "历史摘要" in built["messages"][0]["content"]


@pytest.mark.asyncio
async def test_l1_rolls_into_l2(pool, qdrant) -> None:
    config = make_settings(
        summary_level1_max_tokens=10,
        summary_level2_max_tokens=200,
        context_soft_limit_ratio=0.3,
    )
    context = await build_context_manager(pool, qdrant, config)
    conversation_id = await create_conversation(pool)
    messages: list[tuple[str, str]] = []
    for index in range(12):
        messages.append(("user", f"DECISION-{index} 决定使用组件 {index} " + "说明" * 80))
        messages.append(("assistant", f"已记录决策 {index}"))
    await insert_messages(pool, conversation_id, messages)
    built = await context.build_context(conversation_id, "local", messages[-1][1])
    assert 2 in built["compression"]["levels"]
    async with pool.acquire() as conn:
        l1 = await conn.fetchval(
            """SELECT COUNT(*) FROM conversation_summaries
               WHERE conversation_id=$1 AND level=1 AND is_active""",
            conversation_id,
        )
        l2 = await conn.fetchrow(
            """SELECT * FROM conversation_summaries
               WHERE conversation_id=$1 AND level=2 AND is_active""",
            conversation_id,
        )
    assert l1 == 0
    assert l2 is not None
    parent_ids = l2["parent_summary_ids"]
    assert len(parent_ids) >= 1


@pytest.mark.asyncio
async def test_compaction_is_idempotent(context, pool) -> None:
    conversation_id = await create_conversation(pool)
    messages: list[tuple[str, str]] = []
    for index in range(14):
        messages.append(("user", f"FACT-{index}: 关键事实 " + "细节" * 80))
        messages.append(("assistant", "收到"))
    await insert_messages(pool, conversation_id, messages)
    first = await context.build_context(conversation_id, "local", messages[-1][1])
    assert first["compression"]["compressed_messages"] > 0
    async with pool.acquire() as conn:
        count_before = await conn.fetchval(
            "SELECT COUNT(*) FROM conversation_summaries WHERE conversation_id=$1",
            conversation_id,
        )
    second = await context.build_context(conversation_id, "local", messages[-1][1])
    async with pool.acquire() as conn:
        count_after = await conn.fetchval(
            "SELECT COUNT(*) FROM conversation_summaries WHERE conversation_id=$1",
            conversation_id,
        )
    assert count_after == count_before
    assert second["compression"]["compressed_messages"] == 0


@pytest.mark.asyncio
async def test_reset_rebuilds_summaries_from_raw_messages(context, pool) -> None:
    conversation_id = await create_conversation(pool)
    messages: list[tuple[str, str]] = []
    for index in range(14):
        messages.append(("user", f"FACT-{index}: 需要重新校正的事实 " + "细节" * 80))
        messages.append(("assistant", "收到"))
    await insert_messages(pool, conversation_id, messages)
    first = await context.build_context(conversation_id, "local", messages[-1][1])
    assert first["compression"]["compressed_messages"] > 0
    async with pool.acquire() as conn:
        before = await conn.fetchval(
            "SELECT COUNT(*) FROM conversation_summaries WHERE conversation_id=$1",
            conversation_id,
        )
    messages_reset, summaries_reset = await context.summaries.reset_for_recompaction(
        conversation_id
    )
    assert messages_reset == len(messages)
    assert summaries_reset >= 1
    async with pool.acquire() as conn:
        compacted = await conn.fetchval(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=$1 AND compacted",
            conversation_id,
        )
        active = await conn.fetchval(
            "SELECT COUNT(*) FROM conversation_summaries WHERE conversation_id=$1 AND is_active",
            conversation_id,
        )
    assert compacted == 0
    assert active == 0
    second = await context.build_context(conversation_id, "local", messages[-1][1])
    assert second["compression"]["compressed_messages"] > 0
    async with pool.acquire() as conn:
        after = await conn.fetchval(
            "SELECT COUNT(*) FROM conversation_summaries WHERE conversation_id=$1",
            conversation_id,
        )
    assert after > before


@pytest.mark.asyncio
async def test_summary_failure_keeps_messages_uncompacted(pool, qdrant) -> None:
    config = make_settings(
        model_context_tokens=4000,
        model_output_tokens=500,
        context_soft_limit_ratio=0.3,
        context_warn_ratio=0.8,
        context_safety_buffer_ratio=0.05,
    )
    llm = FakeLLM()
    llm.fail_purposes.add("context_summary")
    memory = MemoryManager(
        pool, qdrant, llm, embedder=FakeEmbedder(config.embedding_dimensions), config=config
    )
    await memory.initialize(warmup=False)
    context = ContextManager(
        pool, llm, memory, messages=MessageRepository(pool), summaries=SummaryRepository(pool), config=config
    )
    conversation_id = await create_conversation(pool)
    messages: list[tuple[str, str]] = []
    for index in range(10):
        messages.append(("user", f"第 {index} 轮：" + "内容" * 100))
        messages.append(("assistant", "回答" * 100))
    await insert_messages(pool, conversation_id, messages)
    built = await context.build_context(conversation_id, "local", messages[-1][1])
    assert built["compression"]["error"]
    async with pool.acquire() as conn:
        compacted = await conn.fetchval(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=$1 AND compacted",
            conversation_id,
        )
        summaries = await conn.fetchval(
            "SELECT COUNT(*) FROM conversation_summaries WHERE conversation_id=$1",
            conversation_id,
        )
    assert compacted == 0
    assert summaries == 0
    assert built["estimated_tokens"] <= built["input_budget"]


@pytest.mark.asyncio
async def test_long_conversation_keeps_budget_and_facts(context, pool) -> None:
    conversation_id = await create_conversation(pool)
    all_messages: list[tuple[str, str]] = []
    for round_index in range(12):
        batch = []
        for offset in range(5):
            index = round_index * 5 + offset
            batch.append(
                (
                    "user",
                    f"FACT-{index}: 长期事实 {index}，决策 {index} " + "细节说明" * 50,
                )
            )
            batch.append(("assistant", f"已记录事实 {index}"))
        await insert_messages(pool, conversation_id, batch)
        all_messages.extend(batch)
        built = await context.build_context(conversation_id, "local", batch[-2][1])
        assert built["estimated_tokens"] <= built["input_budget"]
    async with pool.acquire() as conn:
        total = await conn.fetchval(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=$1", conversation_id
        )
        summaries = await conn.fetch(
            "SELECT content, structured FROM conversation_summaries WHERE conversation_id=$1",
            conversation_id,
        )
        active_l2 = await conn.fetchval(
            """SELECT COUNT(*) FROM conversation_summaries
               WHERE conversation_id=$1 AND level=2 AND is_active""",
            conversation_id,
        )
        active_total = await conn.fetchval(
            """SELECT COUNT(*) FROM conversation_summaries
               WHERE conversation_id=$1 AND is_active""",
            conversation_id,
        )
    assert total == len(all_messages)
    assert summaries
    assert active_l2 <= 1
    assert active_total <= 2
    combined = "\n".join(str(row["content"]) for row in summaries)
    assert "FACT-0" in combined  # early facts survive in structured summaries
    assert any(row["structured"] for row in summaries)


@pytest.mark.asyncio
async def test_120_turn_conversation_stays_within_budget(context, pool) -> None:
    conversation_id = await create_conversation(pool)
    messages: list[tuple[str, str]] = []
    for index in range(120):
        messages.append(("user", f"FACT-{index}: 第 {index} 轮讨论的长期结论 " + "说明" * 40))
        messages.append(("assistant", f"已记录第 {index} 轮结论"))
    await insert_messages(pool, conversation_id, messages)
    built = await context.build_context(conversation_id, "local", messages[-2][1])
    assert built["estimated_tokens"] <= built["input_budget"]
    assert built["compression"]["compressed_messages"] > 0
    async with pool.acquire() as conn:
        total = await conn.fetchval(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=$1", conversation_id
        )
        summary_count = await conn.fetchval(
            "SELECT COUNT(*) FROM conversation_summaries WHERE conversation_id=$1",
            conversation_id,
        )
    assert total == 240
    assert summary_count >= 1
    # A second turn must not re-compact already summarized history.
    second = await context.build_context(conversation_id, "local", messages[-2][1])
    assert second["estimated_tokens"] <= second["input_budget"]
    async with pool.acquire() as conn:
        summary_count_after = await conn.fetchval(
            "SELECT COUNT(*) FROM conversation_summaries WHERE conversation_id=$1",
            conversation_id,
        )
    assert summary_count_after == summary_count


def test_structured_summary_parse_and_merge() -> None:
    from app.summarizer import StructuredSummary

    older = StructuredSummary.from_llm(
        {
            "project": {"name": "Agent", "tech_stack": ["Python"]},
            "decisions": ["使用 LangGraph"],
            "important_facts": ["用户偏好开源工具"],
        }
    )
    newer = StructuredSummary.from_llm(
        {
            "project": {"name": "Agent", "tech_stack": ["Python", "PostgreSQL"]},
            "decisions": ["使用 LangGraph", "使用 Qdrant"],
            "open_tasks": ["实现上下文压缩"],
        }
    )
    merged = older.merge(newer)
    assert merged.project.tech_stack == ["Python", "PostgreSQL"]
    assert merged.decisions == ["使用 LangGraph", "使用 Qdrant"]
    assert merged.open_tasks == ["实现上下文压缩"]
    rendered = merged.render_markdown()
    assert "PostgreSQL" in rendered
    assert "实现上下文压缩" in rendered


def test_structured_summary_tolerates_bad_types() -> None:
    from app.summarizer import StructuredSummary

    summary = StructuredSummary.from_llm(
        {
            "project": {"name": 123, "tech_stack": "Python,LangGraph"},
            "decisions": "只有一个字符串",
            "important_facts": [None, 42, "事实"],
        }
    )
    assert summary.project.name == "123"
    assert summary.project.tech_stack == ["Python,LangGraph"]
    assert summary.decisions == ["只有一个字符串"]
    assert summary.important_facts == ["None", "42", "事实"]


@pytest.mark.asyncio
async def test_manual_compression_is_idempotent_and_keeps_raw_messages(context, pool) -> None:
    conversation_id = await create_conversation(pool)
    messages: list[tuple[str, str]] = []
    for index in range(10):
        messages.append(("user", f"FACT-{index}: 第 {index} 轮讨论 " + "细节" * 40))
        messages.append(("assistant", f"回答 {index} " + "说明" * 40))
    await insert_messages(pool, conversation_id, messages)

    first = await context.manual_compress(conversation_id)
    assert first["status"] == "completed"
    assert first["compressed_messages"] > 0
    assert first["chunks"] >= 1
    assert first["actual_prompt_tokens"] > 0
    async with pool.acquire() as conn:
        summaries_before = await conn.fetchval(
            "SELECT COUNT(*) FROM conversation_summaries WHERE conversation_id=$1",
            conversation_id,
        )
        raw_before = await conn.fetchval(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=$1", conversation_id
        )
        run_status = await conn.fetchval(
            "SELECT status FROM compression_runs WHERE conversation_id=$1 ORDER BY started_at DESC LIMIT 1",
            conversation_id,
        )
    assert run_status == "completed"
    assert raw_before == len(messages)

    # Simulate a crash after the summary was persisted but before messages were
    # marked: the same chunk must resume, not duplicate the summary.
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE messages SET compacted=FALSE WHERE conversation_id=$1", conversation_id
        )
    second = await context.manual_compress(conversation_id)
    assert second["resumed"] is True or second["compressed_messages"] == 0
    async with pool.acquire() as conn:
        summaries_after = await conn.fetchval(
            "SELECT COUNT(*) FROM conversation_summaries WHERE conversation_id=$1",
            conversation_id,
        )
        raw_after = await conn.fetchval(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=$1", conversation_id
        )
    assert summaries_after == summaries_before
    assert raw_after == raw_before


def test_chunk_turns_keeps_tool_round_together_and_truncates_result(context) -> None:
    rows = [
        {"id": 1, "role": "user", "content": "查资料"},
        {
            "id": 2,
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call-1", "function": {"name": "search", "arguments": "{}"}}],
        },
        {"id": 3, "role": "tool", "content": "x" * 20_000, "tool_call_id": "call-1"},
    ]
    chunks = context._chunk_turns([rows])
    assert len(chunks) == 1
    assert [row["id"] for row in chunks[0]] == [1, 2, 3]
    assert chunks[0][2]["metadata"]["tool_result_truncated"] is True
    assert len(chunks[0][2]["content"]) < 20_000


@pytest.mark.asyncio
async def test_manual_compression_dry_run_does_not_call_llm(context, pool) -> None:
    conversation_id = await create_conversation(pool)
    messages: list[tuple[str, str]] = []
    for index in range(8):
        messages.append(("user", f"FACT-{index}: 讨论 " + "内容" * 30))
        messages.append(("assistant", "收到"))
    await insert_messages(pool, conversation_id, messages)
    before = len(context.llm.calls_for("context_summary"))
    report = await context.manual_compress(conversation_id, dry_run=True)
    assert report["status"] == "dry_run"
    assert len(context.llm.calls_for("context_summary")) == before
    async with pool.acquire() as conn:
        compacted = await conn.fetchval(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=$1 AND compacted", conversation_id
        )
    assert compacted == 0
