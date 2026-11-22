from __future__ import annotations

import json
from typing import Any, AsyncIterator
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio

from app.context_manager import ContextManager
from app.llm import MessageStreamAccumulator, _merge_system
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
from app.telemetry import UsageRecorder
from tests.conftest import create_conversation, make_settings
from tests.fakes import FakeEmbedder, FakeLLM, FakeWebSearch

AUTH = {"X-API-Key": "test-api-token"}


class FakeOfficialLLM:
    """Implements only the methods used by app.official_chat."""

    def __init__(self) -> None:
        self.api_key = "fake-upstream-key"
        self.model = "deepseek-flash"
        self.bodies: list[dict[str, Any]] = []
        self.responses_url = "http://upstream.invalid/responses"
        self.chat_url = "http://upstream.invalid/chat/completions"

    async def create_message(self, body: dict[str, Any]) -> dict[str, Any]:
        self.bodies.append(body)
        return {
            "id": str(uuid4()),
            "type": "message",
            "role": "assistant",
            "model": "deepseek-flash",
            "content": [{"type": "text", "text": "代理测试回答"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 12,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 3,
            },
        }

    async def stream_message_raw(self, body, accumulator) -> AsyncIterator[bytes]:
        self.bodies.append(body)
        events = [
            ("message_start", {"type": "message_start", "message": {"id": "m1", "model": "deepseek-flash", "usage": {"input_tokens": 9, "output_tokens": 0}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "先思考"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-1"}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "流式"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "回答"}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "title": "测试标题"}, "usage": {"input_tokens": 9, "cache_read_input_tokens": 0, "output_tokens": 5}}),
            ("message_stop", {"type": "message_stop"}),
        ]
        for event, data in events:
            accumulator.consume(event, data)
            payload = json.dumps({"type": data["type"], **data}, ensure_ascii=False)
            yield f"event: {event}\ndata: {payload}\n\n".encode()

    async def models(self) -> list[dict[str, Any]]:
        return [{"id": "deepseek-flash", "object": "model", "owned_by": "deepseek"}]

    async def upload_file(self, data, filename, *, purpose=None, content_type="") -> dict[str, Any]:
        return {
            "id": "file-api-test",
            "type": "file",
            "size_bytes": len(data),
            "created_at": "2026-01-01T00:00:00+00:00",
            "filename": filename,
            "mime_type": content_type,
        }

    async def delete_file(self, file_id: str) -> dict[str, Any]:
        return {"id": file_id, "type": "file_deleted"}

    async def list_files(self, limit: int = 20) -> dict[str, Any]:
        return {"data": [], "has_more": False}

    async def transcribe(self, data: bytes, filename: str = "recording.wav") -> dict[str, Any]:
        return {"text": "语音转写", "duration_ms": 1000}

    async def synthesize(self, text: str, **_: Any) -> AsyncIterator[bytes]:
        yield b"\x00\x01"

    async def ocr(self, data: bytes, filename: str, *, purpose: str) -> dict[str, Any]:
        return {"pages": [{"index": 0, "text": "OCR 文本"}], "page_count": 1}


class FakeStreamGraph:
    async def astream(self, state, config=None, stream_mode=None):
        yield "custom", {"type": "meta", "run_id": state.get("run_id", "")}
        yield "custom", {"type": "delta", "text": "你好"}
        yield "custom", {"type": "delta", "text": "，世界"}
        yield "values", {
            "answer": "你好，世界",
            "assistant_message_id": 1,
            "context_metrics": {"estimated_tokens": 20, "input_budget": 1000},
        }


@pytest_asyncio.fixture
async def official_client(pool, qdrant):
    config = make_settings(thinking_mode=False, search_mode="native")
    llm = FakeOfficialLLM()
    memory_llm = FakeLLM()
    memory = MemoryManager(
        pool,
        qdrant,
        memory_llm,
        embedder=FakeEmbedder(config.embedding_dimensions),
        config=config,
    )
    await memory.initialize(warmup=False)
    context = ContextManager(
        pool,
        memory_llm,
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
    app.state.usage_recorder = UsageRecorder(app.state.usage_repository)
    app.state.web_search = FakeWebSearch(
        [
            {
                "title": "自定义来源",
                "url": "https://example.com/research",
                "snippet": "检索摘要",
                "text": "检索正文",
            }
        ]
    )
    app.state.graph = FakeStreamGraph()
    app.state.rate_limiter = RateLimiter(1000)
    app.state.background_tasks = set()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        yield http, llm


@pytest.mark.asyncio
async def test_messages_proxy_requires_auth_and_persists(official_client, pool) -> None:
    client, llm = official_client
    unauthorized = await client.post(
        "/anthropic/v1/messages",
        json={"model": "deepseek-flash", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert unauthorized.status_code == 401

    conversation_id = str(uuid4())
    response = await client.post(
        "/anthropic/v1/messages",
        headers={**AUTH, "X-Conversation-Id": conversation_id, "X-Search-Mode": "native"},
        json={
            "model": "deepseek-flash",
            "system": "system",
            "messages": [{"role": "user", "content": "测试代理"}],
            "thinking": {"type": "disabled"},
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers["X-Conversation-Id"] == conversation_id
    assert response.json()["content"][0]["text"] == "代理测试回答"
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT role, content FROM messages WHERE conversation_id=$1 ORDER BY id",
            conversation_id,
        )
    assert [row["role"] for row in rows] == ["user", "assistant"]
    assert rows[0]["content"] == "测试代理"


@pytest.mark.asyncio
async def test_messages_stream_preserves_thinking_and_title(official_client, pool) -> None:
    client, _ = official_client
    conversation_id = str(uuid4())
    response = await client.post(
        "/anthropic/v1/messages",
        headers={
            **AUTH,
            "X-Conversation-Id": conversation_id,
            "X-Search-Mode": "native",
            "X-Client-Message-Id": "client-u1",
            "X-Reply-Message-Id": "client-a1",
        },
        json={
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "流式测试"}],
            "thinking": {"type": "enabled"},
            "stream": True,
        },
    )
    assert response.status_code == 200
    body = response.text
    assert "thinking_delta" in body
    assert "signature_delta" in body
    assert "message_stop" in body
    async with pool.acquire() as conn:
        assistant = await conn.fetchrow(
            """SELECT content, metadata FROM messages
               WHERE conversation_id=$1 AND role='assistant'""",
            conversation_id,
        )
        title = await conn.fetchval(
            "SELECT title FROM conversations WHERE id=$1", conversation_id
        )
    assert assistant["content"] == "流式回答"
    metadata = assistant["metadata"]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    assert metadata["thinking"] == "先思考"
    assert any(block.get("type") == "thinking" for block in metadata["blocks"])
    assert title == "测试标题"


@pytest.mark.asyncio
async def test_custom_search_injects_evidence_and_removes_native_tools(official_client) -> None:
    client, llm = official_client
    response = await client.post(
        "/anthropic/v1/messages",
        headers={**AUTH, "X-Search-Mode": "custom"},
        json={
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "查一下 LangGraph"}],
            "thinking": {"type": "disabled"},
            "tools": [
                {"type": "deepseek_web_search", "name": "deepseek_web_search"},
                {"type": "deepseek_read_url", "name": "deepseek_read_url"},
            ],
        },
    )
    assert response.status_code == 200
    body = llm.bodies[-1]
    assert body.get("tools") in ([], None)
    assert "https://example.com/research" in body["system"]
    assert "自定义来源" in body["system"]


@pytest.mark.asyncio
async def test_ui_session_roundtrip_and_message_mirror(official_client, pool) -> None:
    client, _ = official_client
    session_id = str(uuid4())
    session = {
        "id": session_id,
        "title": "UI 会话",
        "createdAt": 1763000000000,
        "updatedAt": 1763000001000,
        "rootMessageId": None,
        "messages": [
            {
                "id": "u1",
                "role": "user",
                "content": "你好",
                "files": [],
                "createdAt": 1763000000000,
            },
            {
                "id": "a1",
                "role": "assistant",
                "createdAt": 1763000001000,
                "model": "deepseek-flash",
                "status": "done",
                "blocks": [{"type": "text", "text": "你好！"}],
            },
        ],
    }
    saved = await client.put(
        f"/ui/sessions/{session_id}", headers=AUTH, json=session
    )
    assert saved.status_code == 200, saved.text
    loaded = await client.get(f"/ui/sessions/{session_id}", headers=AUTH)
    assert loaded.status_code == 200
    assert loaded.json()["messages"][0]["content"] == "你好"
    listing = await client.get("/ui/sessions", headers=AUTH)
    assert listing.status_code == 200
    assert any(item["id"] == session_id for item in listing.json()["results"])
    async with pool.acquire() as conn:
        roles = await conn.fetch(
            "SELECT role FROM messages WHERE conversation_id=$1 ORDER BY id", session_id
        )
    assert [row["role"] for row in roles] == ["user", "assistant"]
    deleted = await client.delete(f"/ui/sessions/{session_id}", headers=AUTH)
    assert deleted.status_code == 200


@pytest.mark.asyncio
async def test_chat_stream_and_resume(official_client, pool) -> None:
    client, _ = official_client
    conversation_id = str(uuid4())
    run_id = str(uuid4())
    response = await client.post(
        "/chat/stream",
        headers=AUTH,
        json={
            "message": "流式",
            "conversation_id": conversation_id,
            "run_id": run_id,
            "stream": True,
            "search_mode": "custom",
        },
    )
    assert response.status_code == 200
    assert "event: delta" in response.text
    assert "event: done" in response.text
    resumed = await client.post(
        "/chat/stream",
        headers={**AUTH, "Last-Event-ID": "0"},
        json={"message": "ignored", "run_id": run_id},
    )
    assert resumed.status_code == 200
    assert '"text": "你好"' in resumed.text
    assert '"{\\"text\\"' not in resumed.text
    async with pool.acquire() as conn:
        status = await conn.fetchval("SELECT status FROM stream_runs WHERE id=$1", run_id)
    assert status == "completed"

    # ``/chat`` with stream=true must use the same SSE path.
    inline = await client.post(
        "/chat",
        headers=AUTH,
        json={
            "message": "内联流式",
            "conversation_id": str(uuid4()),
            "stream": True,
            "search_mode": "custom",
        },
    )
    assert inline.status_code == 200
    assert "event: done" in inline.text


@pytest.mark.asyncio
async def test_tool_endpoints_are_proxied(official_client) -> None:
    client, _ = official_client
    asr = await client.post(
        "/v1/tools/asr",
        headers=AUTH,
        files={"file": ("a.wav", b"RIFF", "audio/wav")},
    )
    assert asr.status_code == 200 and asr.json()["text"] == "语音转写"
    tts = await client.post(
        "/v1/tools/tts", headers=AUTH, json={"text": "你好", "voice_id": "stella"}
    )
    assert tts.status_code == 200 and tts.content == b"\x00\x01"
    ocr = await client.post(
        "/v1/tools/ocr",
        headers=AUTH,
        data={"purpose": "text_recognition"},
        files={"file": ("a.png", b"png", "image/png")},
    )
    assert ocr.status_code == 200 and ocr.json()["page_count"] == 1


def test_reasoning_content_is_preserved_for_tool_roundtrip() -> None:
    system, messages = _merge_system(
        [
            {"role": "system", "content": "rules"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "先想再调用工具",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"q":"x"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "tool result"},
        ]
    )
    assert system == "rules"
    assistant = messages[0]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0] == {
        "type": "thinking",
        "thinking": "先想再调用工具",
        "signature": "",
    }
    assert assistant["content"][1]["type"] == "tool_use"
    assert assistant["content"][1]["id"] == "call-1"
    assert messages[1]["role"] == "user"
    assert messages[1]["content"][0]["type"] == "tool_result"


def test_stream_accumulator_keeps_thinking_and_signature() -> None:
    accumulator = MessageStreamAccumulator(model="deepseek-flash")
    accumulator.consume(
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
    )
    accumulator.consume(
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "推理"}},
    )
    accumulator.consume(
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
    )
    accumulator.consume("content_block_stop", {"type": "content_block_stop", "index": 0})
    assert accumulator.thinking == "推理"
    assert accumulator.content[0]["signature"] == "sig"
