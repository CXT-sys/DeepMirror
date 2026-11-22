"""FastAPI application: HTTP surface for chat, memory, project and admin APIs."""

from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from hmac import compare_digest
from typing import Any, Optional
from uuid import UUID, uuid4

import asyncpg
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient

from app.config import settings
from app.context_manager import ContextManager
from app.database import check_database, run_migrations
from app.graph import build_graph
from app.llm import DeepSeekClient
from app.memory import MemoryInput, MemoryManager
from app.repositories import (
    ConversationRepository,
    MessageRepository,
    ProjectRepository,
    SearchSourceRepository,
    SummaryRepository,
    UsageRepository,
)
from app.search import WebSearch
from app.telemetry import UsageRecorder

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Pydantic API models
# ----------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=30000)
    conversation_id: Optional[UUID] = None
    project_id: Optional[UUID] = None


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    memories_saved: int = 0
    memories_updated: int = 0
    memories_superseded: int = 0
    search_sources: list[dict[str, Any]] = Field(default_factory=list)
    estimated_context_tokens: int = 0
    input_budget: int = 0
    context: dict[str, Any] = Field(default_factory=dict)
    user_message_id: int | None = None
    assistant_message_id: int | None = None
    project_id: str | None = None


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    project_id: UUID | None = None


class MemoryCreateRequest(MemoryInput):
    pass


class MemoryUpdateRequest(BaseModel):
    content: str | None = Field(default=None, min_length=2, max_length=4000)
    kind: str | None = None
    importance: float | None = None
    confidence: float | None = None
    project_name: str | None = None
    keywords: list[str] | None = None
    valid_days: int | None = None
    is_pinned: bool | None = None


class ReindexRequest(BaseModel):
    recreate: bool = True
    collection: str | None = None


# ----------------------------------------------------------------------
# Rate limiting (single-process, personal deployment)
# ----------------------------------------------------------------------
class RateLimiter:
    def __init__(self, limit: int, window_seconds: int = 60) -> None:
        self.limit = max(1, limit)
        self.window = window_seconds
        self._events: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        bucket = self._events.setdefault(key, deque())
        while bucket and now - bucket[0] > self.window:
            bucket.popleft()
        if len(bucket) >= self.limit:
            return False
        bucket.append(now)
        if len(self._events) > 2048:
            cutoff = now - self.window
            self._events = {
                host: events
                for host, events in self._events.items()
                if events and events[-1] > cutoff
            }
        return True


# ----------------------------------------------------------------------
# Lifespan
# ----------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate_api_token()
    settings.validate_llm_credentials()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info("Starting Personal Research Agent: %s", settings.public_summary())

    pool = await asyncpg.create_pool(settings.database_url, min_size=1, max_size=8)
    await run_migrations(pool)

    usage_repository = UsageRepository(pool, enabled=settings.model_usage_enabled)
    usage_recorder = UsageRecorder(usage_repository)
    llm = DeepSeekClient(usage_recorder=usage_recorder)
    if settings.qdrant_local_path:
        qdrant = AsyncQdrantClient(location=settings.qdrant_local_path)
    else:
        qdrant = AsyncQdrantClient(url=settings.qdrant_url, timeout=30)

    projects = ProjectRepository(pool)
    conversations = ConversationRepository(pool)
    messages = MessageRepository(pool)
    summaries = SummaryRepository(pool)
    search_sources = SearchSourceRepository(pool)
    memory = MemoryManager(pool, qdrant, llm, projects=projects)
    await memory.initialize()

    context_manager = ContextManager(
        pool,
        llm,
        memory,
        conversations=conversations,
        messages=messages,
        summaries=summaries,
        projects=projects,
    )
    web_search = WebSearch()

    app.state.pool = pool
    app.state.llm = llm
    app.state.qdrant = qdrant
    app.state.memory = memory
    app.state.context_manager = context_manager
    app.state.web_search = web_search
    app.state.usage_repository = usage_repository
    app.state.projects = projects
    app.state.conversations = conversations
    app.state.messages = messages
    app.state.summaries = summaries
    app.state.search_sources = search_sources

    # LangGraph owns its checkpoint connection/tables for the app lifespan.
    async with AsyncPostgresSaver.from_conn_string(settings.database_url) as saver:
        await saver.setup()
        app.state.graph = build_graph(
            llm,
            context_manager,
            web_search,
            saver,
            memory=memory,
            conversations=conversations,
            messages=messages,
            search_sources=search_sources,
        )
        try:
            yield
        finally:
            await web_search.close()
            await qdrant.close()
            await llm.close()
            await pool.close()


app = FastAPI(
    title="Personal Research Agent",
    version="0.2.0",
    description="DeepSeek API + LangGraph + PostgreSQL + Qdrant + SearXNG",
    lifespan=lifespan,
)

app.state.rate_limiter = RateLimiter(settings.api_rate_limit_per_minute)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = uuid4().hex[:12]
    request.state.request_id = request_id
    if request.url.path != "/health":
        limiter: RateLimiter = app.state.rate_limiter
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests"},
                headers={"X-Request-ID": request_id},
            )
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "%s %s -> %s (%sms, request_id=%s)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        request_id,
    )
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "")
    logger.exception("Unhandled error on %s %s (request_id=%s)", request.method, request.url.path, request_id)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
    )


# ----------------------------------------------------------------------
# Auth
# ----------------------------------------------------------------------
def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if not x_api_key or not compare_digest(x_api_key, settings.api_access_token):
        raise HTTPException(status_code=401, detail="Invalid API key")


Auth = Depends(require_api_key)


# ----------------------------------------------------------------------
# Health
# ----------------------------------------------------------------------
@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "model": settings.deepseek_model, "version": "0.2.0"}


@app.get("/health/ready")
async def ready() -> JSONResponse:
    pool = getattr(app.state, "pool", None)
    qdrant = getattr(app.state, "qdrant", None)
    database_ok = bool(pool and await check_database(pool))
    qdrant_ok = False
    if qdrant is not None:
        try:
            qdrant_ok = await qdrant.collection_exists(settings.qdrant_collection)
        except Exception:
            qdrant_ok = False
    status = 200 if database_ok and qdrant_ok else 503
    return JSONResponse(
        status_code=status,
        content={"database": database_ok, "qdrant": qdrant_ok, "model": settings.deepseek_model},
    )


# ----------------------------------------------------------------------
# Chat
# ----------------------------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, _: None = Auth) -> ChatResponse:
    pool: asyncpg.Pool = app.state.pool
    conversation_id = request.conversation_id or uuid4()
    user_id = settings.default_user_id

    await app.state.conversations.ensure(
        conversation_id, user_id, project_id=request.project_id
    )
    user_message_id = await app.state.messages.insert(
        conversation_id,
        "user",
        request.message,
        token_estimate=app.state.context_manager.tokens.count(request.message),
    )

    config = {"configurable": {"thread_id": str(conversation_id)}}
    try:
        result = await app.state.graph.ainvoke(
            {
                "user_id": user_id,
                "conversation_id": str(conversation_id),
                "project_id": str(request.project_id) if request.project_id else None,
                "user_input": request.message,
                "user_message_id": user_message_id,
            },
            config=config,
        )
    except ValueError as exc:
        # Budget errors are user-actionable, not server failures.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # Keep the user's original message so a retry is possible.
        logger.exception("Agent execution failed (request_id=%s)", getattr(request.state, "request_id", ""))
        raise HTTPException(
            status_code=502, detail=f"Agent execution failed: {type(exc).__name__}"
        ) from exc

    answer = result.get("answer") or "抱歉，本轮没有生成答案。"
    metrics = result.get("context_metrics", {}) or {}
    return ChatResponse(
        conversation_id=str(conversation_id),
        answer=answer,
        memories_saved=int(result.get("memories_created", 0)),
        memories_updated=int(result.get("memories_updated", 0)),
        memories_superseded=int(result.get("memories_superseded", 0)),
        search_sources=result.get("search_brief", []),
        estimated_context_tokens=int(metrics.get("estimated_tokens", 0)),
        input_budget=int(metrics.get("input_budget", 0)),
        context=metrics,
        user_message_id=user_message_id,
        assistant_message_id=result.get("assistant_message_id"),
        project_id=result.get("project_id"),
    )


# ----------------------------------------------------------------------
# Conversations
# ----------------------------------------------------------------------
@app.get("/conversations")
async def list_conversations(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    _: None = Auth,
) -> dict[str, Any]:
    rows = await app.state.conversations.list(settings.default_user_id, limit, offset)
    return {"results": rows}


@app.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: UUID, _: None = Auth) -> dict[str, Any]:
    conversation = await app.state.conversations.get(conversation_id, settings.default_user_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@app.patch("/conversations/{conversation_id}")
async def update_conversation(
    conversation_id: UUID, payload: ConversationUpdate, _: None = Auth
) -> dict[str, Any]:
    conversation = await app.state.conversations.update(
        conversation_id,
        settings.default_user_id,
        title=payload.title,
        project_id=payload.project_id,
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: UUID, _: None = Auth) -> dict[str, Any]:
    deleted = await app.state.conversations.delete(conversation_id, settings.default_user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": True, "conversation_id": str(conversation_id)}


@app.get("/conversations/{conversation_id}/messages")
async def list_messages(
    conversation_id: UUID,
    limit: int = Query(100, ge=1, le=500),
    before_id: int | None = Query(None, ge=1),
    _: None = Auth,
) -> dict[str, Any]:
    if await app.state.conversations.get(conversation_id, settings.default_user_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    rows = await app.state.messages.page(conversation_id, limit, before_id)
    return {"results": rows, "count": len(rows)}


@app.get("/conversations/{conversation_id}/summaries")
async def list_summaries(conversation_id: UUID, _: None = Auth) -> dict[str, Any]:
    rows = await app.state.summaries.versions(conversation_id)
    return {"results": rows}


@app.post("/conversations/{conversation_id}/resummarize")
async def resummarize_conversation(conversation_id: UUID, _: None = Auth) -> dict[str, Any]:
    """Mark raw messages uncompacted so the next turn re-calibrates summaries."""
    if await app.state.conversations.get(conversation_id, settings.default_user_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    messages_reset, summaries_reset = await app.state.summaries.reset_for_recompaction(
        conversation_id
    )
    return {
        "conversation_id": str(conversation_id),
        "messages_uncompacted": messages_reset,
        "summaries_deactivated": summaries_reset,
        "next_turn_rebuilds_summaries": True,
    }


@app.get("/conversations/{conversation_id}/sources")
async def list_sources(conversation_id: UUID, _: None = Auth) -> dict[str, Any]:
    rows = await app.state.search_sources.list_for_conversation(conversation_id)
    return {"results": rows}


@app.get("/usage")
async def usage(
    conversation_id: UUID | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    _: None = Auth,
) -> dict[str, Any]:
    rows = await app.state.usage_repository.summary(conversation_id, limit)
    return {"results": rows}


# ----------------------------------------------------------------------
# Memory
# ----------------------------------------------------------------------
@app.get("/memories")
async def list_memories(
    status: str = Query("active"),
    kind: str | None = Query(None),
    project_id: UUID | None = Query(None),
    q: str | None = Query(None, max_length=200),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    include_expired: bool = Query(False),
    _: None = Auth,
) -> dict[str, Any]:
    rows, total = await app.state.memory.list_memories(
        settings.default_user_id,
        status=status,
        kind=kind,
        project_id=project_id,
        query=q,
        limit=limit,
        offset=offset,
        include_expired=include_expired,
    )
    return {"results": rows, "total": total, "limit": limit, "offset": offset}


@app.post("/memories")
async def create_memory(payload: MemoryCreateRequest, _: None = Auth) -> dict[str, Any]:
    row = await app.state.memory.create_memory(settings.default_user_id, payload)
    return row


@app.get("/memories/search")
async def search_memories(
    query: str = Query(min_length=1, max_length=1000),
    project_id: UUID | None = Query(None),
    kind: str | None = Query(None),
    limit: int = Query(20, ge=1, le=50),
    _: None = Auth,
) -> dict[str, Any]:
    results = await app.state.memory.search(
        settings.default_user_id,
        query,
        limit=limit,
        project_id=project_id,
        kinds=[kind] if kind else None,
    )
    return {"results": results}


@app.get("/memories/export")
async def export_memories(_: None = Auth) -> dict[str, Any]:
    rows = await app.state.memory.export_memories(settings.default_user_id)
    return {"exported_at": time.time(), "count": len(rows), "results": rows}


@app.post("/memories/reindex")
async def reindex_memories(payload: ReindexRequest, _: None = Auth) -> dict[str, Any]:
    count = await app.state.memory.rebuild_index(
        recreate=payload.recreate, collection=payload.collection
    )
    return {"indexed": count, "collection": payload.collection or settings.qdrant_collection}


@app.post("/memories/expire")
async def expire_memories(_: None = Auth) -> dict[str, Any]:
    count = await app.state.memory.expire_due(settings.default_user_id)
    return {"archived": count}


@app.get("/memories/{memory_id}")
async def get_memory(memory_id: UUID, _: None = Auth) -> dict[str, Any]:
    memory = await app.state.memory.get_memory(settings.default_user_id, memory_id)
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return memory


@app.patch("/memories/{memory_id}")
async def update_memory(
    memory_id: UUID, payload: MemoryUpdateRequest, _: None = Auth
) -> dict[str, Any]:
    existing = await app.state.memory.get_memory(settings.default_user_id, memory_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    merged = MemoryInput(
        content=payload.content if payload.content is not None else existing["content"],
        kind=payload.kind or existing["kind"],
        importance=payload.importance
        if payload.importance is not None
        else float(existing.get("importance") or 0.5),
        confidence=payload.confidence
        if payload.confidence is not None
        else float(existing.get("confidence") or 0.75),
        project_name=payload.project_name
        if payload.project_name is not None
        else existing.get("project_name"),
        keywords=payload.keywords if payload.keywords is not None else existing.get("keywords") or [],
        valid_days=payload.valid_days,
        is_pinned=payload.is_pinned
        if payload.is_pinned is not None
        else bool(existing.get("is_pinned")),
    )
    try:
        updated = await app.state.memory.update_memory(
            settings.default_user_id, memory_id, merged
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return updated


@app.delete("/memories/{memory_id}")
async def delete_memory(memory_id: UUID, _: None = Auth) -> dict[str, Any]:
    deleted = await app.state.memory.delete_memory(settings.default_user_id, memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": True, "memory_id": str(memory_id)}


@app.post("/memories/{memory_id}/archive")
async def archive_memory(memory_id: UUID, _: None = Auth) -> dict[str, Any]:
    archived = await app.state.memory.archive_memory(settings.default_user_id, memory_id)
    if not archived:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"archived": True, "memory_id": str(memory_id)}


# ----------------------------------------------------------------------
# Projects
# ----------------------------------------------------------------------
@app.get("/projects")
async def list_projects(_: None = Auth) -> dict[str, Any]:
    rows = await app.state.projects.list(settings.default_user_id)
    return {"results": rows}


@app.get("/projects/{project_id}")
async def get_project(project_id: UUID, _: None = Auth) -> dict[str, Any]:
    project = await app.state.projects.get(project_id, settings.default_user_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    events = await app.state.projects.events(project_id, limit=50)
    state = await app.state.projects.latest_state(settings.default_user_id, project_id)
    return {"project": project, "current_state": state, "events": events}
