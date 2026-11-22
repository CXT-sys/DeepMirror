from __future__ import annotations

import httpx
import pytest
import pytest_asyncio

from app.context_manager import ContextManager
from app.main import RateLimiter, app
from app.memory import MemoryManager
from app.repositories import (
    ConversationRepository,
    MessageRepository,
    ProjectRepository,
    SearchSourceRepository,
    SummaryRepository,
    UsageRepository,
)
from tests.conftest import TEST_DSN, create_conversation, insert_messages, make_settings
from tests.fakes import FakeEmbedder, FakeGraph, FakeLLM, FakeWebSearch

AUTH = {"X-API-Key": "test-api-token"}


@pytest_asyncio.fixture
async def client(pool, qdrant):
    config = make_settings()
    llm = FakeLLM()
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
    app.state.pool = pool
    app.state.qdrant = qdrant
    app.state.llm = llm
    app.state.memory = memory
    app.state.context_manager = context
    app.state.conversations = ConversationRepository(pool)
    app.state.messages = MessageRepository(pool)
    app.state.summaries = SummaryRepository(pool)
    app.state.projects = ProjectRepository(pool)
    app.state.search_sources = SearchSourceRepository(pool)
    app.state.usage_repository = UsageRepository(pool)
    app.state.web_search = FakeWebSearch()
    app.state.graph = FakeGraph()
    app.state.rate_limiter = RateLimiter(1000)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        yield http


@pytest.mark.asyncio
async def test_health_needs_no_auth(client) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_chat_requires_api_key(client) -> None:
    response = await client.post("/chat", json={"message": "hello"})
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_chat_creates_conversation_and_user_message(client, pool) -> None:
    response = await client.post("/chat", json={"message": "你好"}, headers=AUTH)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["answer"] == "fake graph answer"
    assert payload["conversation_id"]
    assert payload["user_message_id"] > 0
    async with pool.acquire() as conn:
        conversation = await conn.fetchrow(
            "SELECT * FROM conversations WHERE id=$1", payload["conversation_id"]
        )
        messages = await conn.fetch(
            "SELECT * FROM messages WHERE conversation_id=$1", payload["conversation_id"]
        )
    assert conversation is not None
    assert len(messages) == 1
    assert messages[0]["role"] == "user"


@pytest.mark.asyncio
async def test_memory_crud_api(client) -> None:
    created = await client.post(
        "/memories",
        json={
            "content": "用户偏好使用 PostgreSQL 作为主数据库",
            "kind": "preference",
            "importance": 0.8,
            "confidence": 1.0,
        },
        headers=AUTH,
    )
    assert created.status_code == 200, created.text
    memory_id = created.json()["id"]

    listing = await client.get("/memories", params={"q": "PostgreSQL"}, headers=AUTH)
    assert listing.status_code == 200
    assert listing.json()["total"] == 1

    detail = await client.get(f"/memories/{memory_id}", headers=AUTH)
    assert detail.status_code == 200
    assert detail.json()["content"].startswith("用户偏好")

    patched = await client.patch(
        f"/memories/{memory_id}",
        json={"content": "用户偏好使用 PostgreSQL 17 作为主数据库"},
        headers=AUTH,
    )
    assert patched.status_code == 200
    assert "PostgreSQL 17" in patched.json()["content"]

    search = await client.get(
        "/memories/search", params={"query": "数据库"}, headers=AUTH
    )
    assert search.status_code == 200
    assert "results" in search.json()

    exported = await client.get("/memories/export", headers=AUTH)
    assert exported.status_code == 200
    assert exported.json()["count"] == 1

    deleted = await client.delete(f"/memories/{memory_id}", headers=AUTH)
    assert deleted.status_code == 200
    deleted_again = await client.delete(f"/memories/{memory_id}", headers=AUTH)
    assert deleted_again.status_code == 404


@pytest.mark.asyncio
async def test_conversation_and_message_endpoints(client, pool) -> None:
    conversation_id = await create_conversation(pool, title="手动会话")
    await insert_messages(
        pool, conversation_id, [("user", "问题"), ("assistant", "回答")]
    )
    listing = await client.get("/conversations", headers=AUTH)
    assert listing.status_code == 200
    assert listing.json()["results"][0]["title"] == "手动会话"

    detail = await client.get(f"/conversations/{conversation_id}", headers=AUTH)
    assert detail.status_code == 200

    messages = await client.get(
        f"/conversations/{conversation_id}/messages", headers=AUTH
    )
    assert messages.status_code == 200
    assert [item["role"] for item in messages.json()["results"]] == ["user", "assistant"]

    updated = await client.patch(
        f"/conversations/{conversation_id}", json={"title": "改名"}, headers=AUTH
    )
    assert updated.status_code == 200
    assert updated.json()["title"] == "改名"

    missing = await client.get(
        "/conversations/00000000-0000-4000-8000-000000000000", headers=AUTH
    )
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_project_endpoint_requires_valid_id(client, pool) -> None:
    projects = await client.get("/projects", headers=AUTH)
    assert projects.status_code == 200
    missing = await client.get(
        "/projects/00000000-0000-4000-8000-000000000000", headers=AUTH
    )
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_rate_limit_returns_429(client) -> None:
    app.state.rate_limiter = RateLimiter(1)
    first = await client.get("/conversations", headers=AUTH)
    second = await client.get("/conversations", headers=AUTH)
    assert first.status_code == 200
    assert second.status_code == 429
    app.state.rate_limiter = RateLimiter(1000)


@pytest.mark.asyncio
async def test_request_id_header(client) -> None:
    response = await client.get("/health")
    assert response.headers.get("X-Request-ID")
