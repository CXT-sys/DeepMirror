from __future__ import annotations

import pytest
import pytest_asyncio
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.context_manager import ContextManager
from app.graph import build_graph
from app.memory import MemoryManager
from app.repositories import (
    ConversationRepository,
    MessageRepository,
    ProjectRepository,
    SearchSourceRepository,
    SummaryRepository,
)
from tests.conftest import TEST_DSN, create_conversation, make_settings
from tests.fakes import FakeEmbedder, FakeLLM, FakeWebSearch


@pytest_asyncio.fixture
async def saver():
    async with AsyncPostgresSaver.from_conn_string(TEST_DSN) as checkpointer:
        await checkpointer.setup()
        yield checkpointer


async def build_test_graph(pool, qdrant, saver, *, llm=None, web=None, config=None):
    config = config or make_settings()
    llm = llm or FakeLLM()
    web = web or FakeWebSearch()
    memory = MemoryManager(
        pool, qdrant, llm, embedder=FakeEmbedder(config.embedding_dimensions), config=config
    )
    await memory.initialize(warmup=False)
    context = ContextManager(
        pool,
        llm,
        memory,
        messages=MessageRepository(pool),
        summaries=SummaryRepository(pool),
        projects=ProjectRepository(pool),
        config=config,
    )
    graph = build_graph(
        llm,
        context,
        web,
        saver,
        memory=memory,
        conversations=ConversationRepository(pool),
        messages=MessageRepository(pool),
        search_sources=SearchSourceRepository(pool),
        config=config,
    )
    return graph, llm, web, memory, context


async def insert_user(pool, conversation_id, content: str) -> int:
    async with pool.acquire() as conn:
        return await conn.fetchval(
            "INSERT INTO messages(conversation_id, role, content) VALUES($1,'user',$2) RETURNING id",
            conversation_id,
            content,
        )


@pytest.mark.asyncio
async def test_graph_full_turn_and_checkpoint_resume(pool, qdrant, saver) -> None:
    graph, llm, _, _, _ = await build_test_graph(pool, qdrant, saver)
    conversation_id = await create_conversation(pool)
    config = {"configurable": {"thread_id": str(conversation_id)}}

    first_message_id = await insert_user(pool, conversation_id, "第一轮问题：我们使用 Python")
    result = await graph.ainvoke(
        {
            "user_id": "local",
            "conversation_id": str(conversation_id),
            "user_input": "第一轮问题：我们使用 Python",
            "user_message_id": first_message_id,
        },
        config=config,
    )
    assert result["answer"] == "这是测试回答。"
    assert result["assistant_message_id"] > 0
    assert result["context_metrics"]["estimated_tokens"] > 0

    second_message_id = await insert_user(pool, conversation_id, "第二轮问题：刚才用了什么语言？")
    result2 = await graph.ainvoke(
        {
            "user_id": "local",
            "conversation_id": str(conversation_id),
            "user_input": "第二轮问题：刚才用了什么语言？",
            "user_message_id": second_message_id,
        },
        config=config,
    )
    assert result2["answer"] == "这是测试回答。"
    async with pool.acquire() as conn:
        roles = await conn.fetch(
            "SELECT role FROM messages WHERE conversation_id=$1 ORDER BY id", conversation_id
        )
    assert [row["role"] for row in roles] == ["user", "assistant", "user", "assistant"]

    # The second prompt must contain the first turn (loaded from PostgreSQL).
    second_prompt = llm.calls_for("chat_answer")[-1]["messages"]
    joined = "\n".join(str(message.get("content", "")) for message in second_prompt)
    assert "第一轮问题：我们使用 Python" in joined
    assert "第一轮问题：第二轮问题" not in joined

    snapshot = await graph.aget_state(config)
    values = snapshot.values
    assert "context_messages" not in values
    assert values.get("memory_candidates") == []
    assert len(str(values.get("answer", ""))) < 500


@pytest.mark.asyncio
async def test_graph_search_branch_persists_sources(pool, qdrant, saver) -> None:
    llm = FakeLLM()
    llm.queue("search_planning", {"needs_search": True, "queries": ["最新 LangGraph 版本"]})
    web = FakeWebSearch(
        [
            {
                "title": "LangGraph 文档",
                "url": "https://example.com/langgraph",
                "snippet": "版本信息",
                "text": "LangGraph 最新版本信息正文。",
                "score": 0.9,
            }
        ]
    )
    graph, _, _, _, _ = await build_test_graph(pool, qdrant, saver, llm=llm, web=web)
    conversation_id = await create_conversation(pool)
    message_id = await insert_user(pool, conversation_id, "查一下最新的 LangGraph 版本")
    result = await graph.ainvoke(
        {
            "user_id": "local",
            "conversation_id": str(conversation_id),
            "user_input": "查一下最新的 LangGraph 版本",
            "user_message_id": message_id,
        },
        config={"configurable": {"thread_id": str(conversation_id)}},
    )
    assert web.queries == [["最新 LangGraph 版本"]]
    assert result["search_count"] == 1
    assert len(result["search_source_ids"]) == 1
    assert result["search_brief"][0]["url"] == "https://example.com/langgraph"
    assert "### 来源" in result["answer"]
    async with pool.acquire() as conn:
        source = await conn.fetchrow("SELECT * FROM search_sources")
    assert source["message_id"] == result["assistant_message_id"]
    assert source["url"] == "https://example.com/langgraph"


@pytest.mark.asyncio
async def test_graph_memory_extraction_and_update(pool, qdrant, saver) -> None:
    llm = FakeLLM()
    llm.queue(
        "memory_extraction",
        {
            "memories": [
                {
                    "kind": "fact",
                    "content": "用户使用 Python 开发后端服务",
                    "importance": 0.8,
                    "confidence": 0.9,
                }
            ]
        },
    )
    graph, _, _, memory, _ = await build_test_graph(pool, qdrant, saver, llm=llm)
    conversation_id = await create_conversation(pool)
    message_id = await insert_user(pool, conversation_id, "我用 Python 写后端")
    result = await graph.ainvoke(
        {
            "user_id": "local",
            "conversation_id": str(conversation_id),
            "user_input": "我用 Python 写后端",
            "user_message_id": message_id,
        },
        config={"configurable": {"thread_id": str(conversation_id)}},
    )
    assert result["memories_created"] == 1
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM memory_items")
    assert row["kind"] == "fact"
    assert set(row["source_message_ids"]) == {message_id, result["assistant_message_id"]}
    vector = await memory.qdrant.retrieve(memory.collection, ids=[str(row["id"])])
    assert vector


@pytest.mark.asyncio
async def test_checkpoint_survives_graph_rebuild(pool, qdrant) -> None:
    conversation_id = await create_conversation(pool)
    config = {"configurable": {"thread_id": str(conversation_id)}}

    async with AsyncPostgresSaver.from_conn_string(TEST_DSN) as first_saver:
        await first_saver.setup()
        graph, _, _, _, _ = await build_test_graph(pool, qdrant, first_saver)
        message_id = await insert_user(pool, conversation_id, "重启前的第一轮问题")
        await graph.ainvoke(
            {
                "user_id": "local",
                "conversation_id": str(conversation_id),
                "user_input": "重启前的第一轮问题",
                "user_message_id": message_id,
            },
            config=config,
        )

    # Simulate a process restart: new executor, new checkpointer, same database.
    async with AsyncPostgresSaver.from_conn_string(TEST_DSN) as second_saver:
        await second_saver.setup()
        llm = FakeLLM()
        graph2, _, _, _, _ = await build_test_graph(pool, qdrant, second_saver, llm=llm)
        message_id = await insert_user(pool, conversation_id, "重启后的第二轮问题")
        result = await graph2.ainvoke(
            {
                "user_id": "local",
                "conversation_id": str(conversation_id),
                "user_input": "重启后的第二轮问题",
                "user_message_id": message_id,
            },
            config=config,
        )
        assert result["assistant_message_id"] > 0
        prompt = llm.calls_for("chat_answer")[-1]["messages"]
        joined = "\n".join(str(message.get("content", "")) for message in prompt)
        assert "重启前的第一轮问题" in joined
    async with pool.acquire() as conn:
        count = await conn.fetchval(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=$1", conversation_id
        )
    assert count == 4


@pytest.mark.asyncio
async def test_graph_survives_search_and_memory_failures(pool, qdrant, saver) -> None:
    class FailingWebSearch(FakeWebSearch):
        async def search(self, queries, **kwargs):
            raise RuntimeError("search down")

    llm = FakeLLM()
    llm.queue("search_planning", {"needs_search": True, "queries": ["q"]})
    llm.fail_purposes.add("memory_extraction")
    graph, _, _, _, _ = await build_test_graph(
        pool, qdrant, saver, llm=llm, web=FailingWebSearch()
    )
    conversation_id = await create_conversation(pool)
    message_id = await insert_user(pool, conversation_id, "搜索一下最新消息")
    result = await graph.ainvoke(
        {
            "user_id": "local",
            "conversation_id": str(conversation_id),
            "user_input": "搜索一下最新消息",
            "user_message_id": message_id,
        },
        config={"configurable": {"thread_id": str(conversation_id)}},
    )
    assert result["answer"] == "这是测试回答。"
    assert result["search_count"] == 0
    assert result["memories_created"] == 0
