"""FastAPI application: HTTP surface for chat, memory, project and admin APIs."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID, uuid4

import asyncpg
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient

from app.config import settings
from app.context_manager import ContextManager
from app.database import check_database, run_migrations
from app.embeddings import build_embedder, build_reranker
from app.graph import build_graph
from app.llm import DeepSeekClient
from app.memory import MemoryInput, MemoryManager
from app.model_profile import ModelProfileCache
from app.official_chat import router as official_router
from app.repositories import (
    ConversationRepository,
    MessageRepository,
    ProjectRepository,
    SearchSourceRepository,
    SummaryRepository,
    UsageRepository,
)
from app.search import WebSearch
from app.security import require_api_key
from app.telemetry import UsageRecorder

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Pydantic API models
# ----------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=30000)
    conversation_id: Optional[UUID] = None
    project_id: Optional[UUID] = None
    thinking_mode: bool | None = None
    reasoning_effort: str | None = None
    search_mode: str | None = None
    stream: bool = False
    run_id: UUID | None = None
    continue_from_message_id: int | None = None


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
    thinking: str = ""
    blocks: list[dict[str, Any]] = Field(default_factory=list)
    protocol: str = ""
    search_mode: str = ""
    actual_prompt_tokens: int | None = None
    token_calibration: dict[str, Any] = Field(default_factory=dict)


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
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                """DELETE FROM stream_runs
                   WHERE created_at < NOW() - make_interval(secs => $1)""",
                settings.stream_retention_seconds,
            )
    except Exception:
        logger.debug("Could not prune old stream runs", exc_info=True)

    usage_repository = UsageRepository(pool, enabled=settings.model_usage_enabled)
    usage_recorder = UsageRecorder(usage_repository)
    llm = DeepSeekClient(usage_recorder=usage_recorder)
    # Learn the real context window instead of assuming 128K.
    profile_cache = ModelProfileCache(ttl_seconds=settings.model_profile_cache_seconds)
    try:
        profile = await profile_cache.get(llm, settings.deepseek_model)
        changed = ModelProfileCache.apply(settings, profile)
        if changed:
            logger.info("Applied model profile %s: %s", profile.model, changed)
    except Exception:
        logger.warning("Model capability discovery failed; using configured budget", exc_info=True)
    if settings.qdrant_local_path:
        qdrant = AsyncQdrantClient(location=settings.qdrant_local_path)
    else:
        qdrant = AsyncQdrantClient(url=settings.qdrant_url, timeout=30)

    projects = ProjectRepository(pool)
    conversations = ConversationRepository(pool)
    messages = MessageRepository(pool)
    summaries = SummaryRepository(pool)
    search_sources = SearchSourceRepository(pool)
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)
    memory = MemoryManager(
        pool,
        qdrant,
        llm,
        embedder=embedder,
        reranker=reranker,
        projects=projects,
    )
    await memory.initialize(warmup=False)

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
    app.state.usage_recorder = usage_recorder
    app.state.projects = projects
    app.state.conversations = conversations
    app.state.messages = messages
    app.state.summaries = summaries
    app.state.search_sources = search_sources
    app.state.embedder = embedder
    app.state.reranker = reranker
    app.state.model_profiles = profile_cache
    app.state.background_tasks = set()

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
            for closable in (embedder, reranker):
                close = getattr(closable, "close", None)
                if close is not None:
                    try:
                        await close()
                    except Exception:
                        logger.debug("Failed to close embedding/reranker client", exc_info=True)
            await pool.close()


app = FastAPI(
    title="Personal Research Agent",
    version="0.3.0",
    description="DeepSeek API + LangGraph + PostgreSQL + Qdrant + SearXNG",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Conversation-Id", "X-Search-Mode"],
)
app.include_router(official_router)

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
Auth = Depends(require_api_key)


# ----------------------------------------------------------------------
# Health
# ----------------------------------------------------------------------
@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "model": settings.deepseek_model, "version": "0.3.0"}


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
@app.post("/chat", response_model=None)
async def chat(request: ChatRequest, http_request: Request, _: None = Auth):
    if request.stream:
        # Same endpoint, SSE mode: reuse the resumable stream implementation.
        return await chat_stream(request, http_request, None, None)
    pool: asyncpg.Pool = app.state.pool
    conversation_id = request.conversation_id or uuid4()
    user_id = settings.default_user_id
    thinking_mode = (
        request.thinking_mode
        if request.thinking_mode is not None
        else settings.thinking_mode
    )
    search_mode = (request.search_mode or settings.search_mode).lower()
    if search_mode not in {"native", "custom", "auto"}:
        raise HTTPException(status_code=422, detail="search_mode must be native, custom or auto")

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
                "thinking_mode": thinking_mode,
                "reasoning_effort": request.reasoning_effort or settings.reasoning_effort,
                "search_mode": search_mode,
                "stream": False,
                "run_id": str(request.run_id or uuid4()),
            },
            config=config,
        )
    except ValueError as exc:
        # Budget errors are user-actionable, not server failures.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # Keep the user's original message so a retry is possible.
        logger.exception("Agent execution failed (request_id=%s)", getattr(http_request.state, "request_id", ""))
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
        thinking=result.get("answer_thinking", ""),
        blocks=result.get("answer_blocks", []),
        protocol=result.get("protocol", ""),
        search_mode=metrics.get("search_mode", search_mode),
        actual_prompt_tokens=metrics.get("actual_prompt_tokens"),
        token_calibration=metrics.get("token_calibration", {}),
    )


# ----------------------------------------------------------------------
# Streaming chat (resumable SSE)
# ----------------------------------------------------------------------
def _sse(seq: int, event: str, data: dict[str, Any]) -> bytes:
    return (
        f"id: {seq}\nevent: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
    ).encode("utf-8")


async def _append_stream_event(
    run_id: UUID, seq: int, event: str, data: dict[str, Any]
) -> None:
    try:
        async with app.state.pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO stream_events(run_id, seq, event, data)
                   VALUES($1,$2,$3,$4::jsonb) ON CONFLICT (run_id, seq) DO NOTHING""",
                run_id,
                seq,
                event,
                json.dumps(data, ensure_ascii=False, default=str),
            )
            await conn.execute(
                """UPDATE stream_runs SET last_seq=GREATEST(last_seq,$2),
                       updated_at=NOW() WHERE id=$1""",
                run_id,
                seq,
            )
    except Exception:
        logger.debug("Could not persist stream event", exc_info=True)


async def _finish_stream_run(
    run_id: UUID, status: str, *, answer: str = "", error: str | None = None
) -> None:
    try:
        async with app.state.pool.acquire() as conn:
            await conn.execute(
                """UPDATE stream_runs
                   SET status=$2, answer=CASE WHEN $3='' THEN answer ELSE $3 END,
                       error=$4, updated_at=NOW()
                   WHERE id=$1""",
                run_id,
                status,
                answer,
                error,
            )
    except Exception:
        logger.debug("Could not finish stream run", exc_info=True)


async def _replay_stream(run_id: UUID, last_event_id: int) -> AsyncIterator[bytes]:
    """Replay stored events, then tail a still-running run."""
    cursor = max(0, last_event_id)
    idle_rounds = 0
    while True:
        async with app.state.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT seq, event, data FROM stream_events
                   WHERE run_id=$1 AND seq>$2 ORDER BY seq ASC LIMIT 200""",
                run_id,
                cursor,
            )
            status = await conn.fetchval(
                "SELECT status FROM stream_runs WHERE id=$1", run_id
            )
        if not rows:
            if status in {None, "completed", "stopped", "error"}:
                return
            idle_rounds += 1
            if idle_rounds > 240:
                return
            await asyncio.sleep(0.5)
            continue
        idle_rounds = 0
        for row in rows:
            cursor = int(row["seq"])
            payload = row["data"]
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    payload = {"type": "message", "data": payload}
            yield _sse(cursor, str(row["event"]), payload or {})


@app.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    http_request: Request,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    _: None = Auth,
):
    run_id = payload.run_id or uuid4()
    if last_event_id:
        try:
            cursor = int(last_event_id)
        except ValueError:
            raise HTTPException(status_code=400, detail="Last-Event-ID must be an integer")
        return StreamingResponse(
            _replay_stream(run_id, cursor),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    conversation_id = payload.conversation_id or uuid4()
    user_id = settings.default_user_id
    await app.state.conversations.ensure(
        conversation_id, user_id, project_id=payload.project_id
    )
    user_message_id = await app.state.messages.insert(
        conversation_id,
        "user",
        payload.message,
        token_estimate=app.state.context_manager.tokens.count(payload.message),
    )
    search_mode = (payload.search_mode or settings.search_mode).lower()
    if search_mode not in {"native", "custom", "auto"}:
        raise HTTPException(status_code=422, detail="search_mode must be native, custom or auto")
    thinking_mode = (
        payload.thinking_mode
        if payload.thinking_mode is not None
        else settings.thinking_mode
    )
    async with app.state.pool.acquire() as conn:
        await conn.execute(
            """INSERT INTO stream_runs(id, conversation_id, user_id, status, mode, request)
               VALUES($1,$2,$3,'running',$4,$5::jsonb)""",
            run_id,
            conversation_id,
            user_id,
            search_mode,
            json.dumps(payload.model_dump(mode="json"), ensure_ascii=False),
        )
    return StreamingResponse(
        _run_custom_stream(
            payload,
            run_id,
            conversation_id,
            user_message_id,
            thinking_mode,
            search_mode,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Conversation-Id": str(conversation_id),
            "X-Run-Id": str(run_id),
        },
    )


async def _run_custom_stream(
    payload: ChatRequest,
    run_id: UUID,
    conversation_id: UUID,
    user_message_id: int,
    thinking_mode: bool,
    search_mode: str,
) -> AsyncIterator[bytes]:
    seq = 0
    answer = ""
    thinking = ""
    assistant_id: int | None = None
    status = "error"
    error_text: str | None = None
    final_metrics: dict[str, Any] = {}
    cancelled = False
    try:
        state = {
            "user_id": settings.default_user_id,
            "conversation_id": str(conversation_id),
            "project_id": str(payload.project_id) if payload.project_id else None,
            "user_input": payload.message,
            "user_message_id": user_message_id,
            "thinking_mode": thinking_mode,
            "reasoning_effort": payload.reasoning_effort or settings.reasoning_effort,
            "search_mode": search_mode,
            "stream": True,
            "run_id": str(run_id),
        }
        config = {"configurable": {"thread_id": str(conversation_id)}}
        async for mode, chunk in app.state.graph.astream(
            state, config=config, stream_mode=["custom", "values"]
        ):
            if mode == "custom" and isinstance(chunk, dict):
                event_type = str(chunk.get("type") or "message")
                if event_type == "delta":
                    answer += str(chunk.get("text") or "")
                elif event_type == "thinking":
                    thinking += str(chunk.get("text") or "")
                elif event_type == "error":
                    error_text = str(chunk.get("message") or "stream error")
                seq += 1
                await _append_stream_event(run_id, seq, event_type, chunk)
                yield _sse(seq, event_type, chunk)
            elif mode == "values" and isinstance(chunk, dict):
                if chunk.get("assistant_message_id"):
                    assistant_id = int(chunk["assistant_message_id"])
                if chunk.get("context_metrics"):
                    final_metrics = chunk["context_metrics"]
                if chunk.get("answer"):
                    answer = str(chunk["answer"])
        status = "completed" if not error_text else "error"
    except asyncio.CancelledError:
        status = "stopped"
        cancelled = True
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        status = "error"
        logger.exception("Custom streaming chat failed")
        seq += 1
        await _append_stream_event(
            run_id, seq, "error", {"type": "error", "message": error_text}
        )
        yield _sse(seq, "error", {"type": "error", "message": error_text})
    finally:
        if assistant_id is None and (answer or thinking) and status != "completed":
            try:
                assistant_id = await app.state.messages.insert(
                    conversation_id,
                    "assistant",
                    answer,
                    token_estimate=app.state.context_manager.tokens.count(answer),
                    metadata={
                        "status": "stopped" if status == "stopped" else "error",
                        "thinking": thinking,
                        "run_id": str(run_id),
                        "context": final_metrics,
                    },
                )
            except Exception:
                logger.warning("Could not persist partial stream", exc_info=True)
        await _finish_stream_run(
            run_id, status, answer=answer, error=error_text
        )
    if cancelled:
        return
    seq += 1
    done = {
        "type": "done",
        "run_id": str(run_id),
        "conversation_id": str(conversation_id),
        "assistant_message_id": assistant_id,
        "answer": answer,
        "thinking": thinking,
        "status": status,
        "metrics": final_metrics,
        "error": error_text,
    }
    try:
        await _append_stream_event(run_id, seq, "done", done)
    except Exception:
        pass
    yield _sse(seq, "done", done)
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


@app.post("/conversations/{conversation_id}/compress")
async def compress_conversation(
    conversation_id: UUID,
    force: bool = Query(True),
    dry_run: bool = Query(False),
    _: None = Auth,
) -> dict[str, Any]:
    if await app.state.conversations.get(conversation_id, settings.default_user_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    try:
        return await app.state.context_manager.manual_compress(
            conversation_id, force=force, dry_run=dry_run
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/conversations/{conversation_id}/compression-report")
async def compression_report(conversation_id: UUID, _: None = Auth) -> dict[str, Any]:
    if await app.state.conversations.get(conversation_id, settings.default_user_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return await app.state.context_manager.compression_report(conversation_id)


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
    phase: str | None = Query(None),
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
        phase=phase,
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
    phase: str | None = Query(None),
    since: str | None = Query(None),
    until: str | None = Query(None),
    limit: int = Query(20, ge=1, le=50),
    _: None = Auth,
) -> dict[str, Any]:
    def parse(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid date: {value}") from exc
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)

    results = await app.state.memory.search(
        settings.default_user_id,
        query,
        limit=limit,
        project_id=project_id,
        kinds=[kind] if kind else None,
        phase=phase,
        since=parse(since),
        until=parse(until),
    )
    return {"results": results}


@app.get("/memories/timeline")
async def memory_timeline(
    project_id: UUID | None = Query(None),
    since: str | None = Query(None),
    until: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    _: None = Auth,
) -> dict[str, Any]:
    def parse(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid date: {value}") from exc
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)

    rows = await app.state.memory.timeline(
        settings.default_user_id,
        project_id=project_id,
        since=parse(since),
        until=parse(until),
        limit=limit,
    )
    return {"results": rows, "count": len(rows)}


@app.post("/memories/index/verify")
async def verify_memory_index(_: None = Auth) -> dict[str, Any]:
    return await app.state.memory.index_health(settings.default_user_id)


@app.post("/memories/index/repair")
async def repair_memory_index(
    recreate: bool = Query(False), _: None = Auth
) -> dict[str, Any]:
    if recreate:
        indexed = await app.state.memory.rebuild_index(recreate=True)
        return {"reindexed": indexed, "recreated": True}
    removed = await app.state.memory.delete_orphan_vectors(settings.default_user_id)
    indexed = await app.state.memory.rebuild_index(recreate=False)
    return {"orphans_removed": removed, "reindexed": indexed, "recreated": False}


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


@app.get("/memories/{memory_id}/versions")
async def memory_versions(memory_id: UUID, _: None = Auth) -> dict[str, Any]:
    rows = await app.state.memory.version_history(settings.default_user_id, memory_id)
    return {"results": rows, "count": len(rows)}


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


# ----------------------------------------------------------------------
# Built chat-demo (optional). API routes are registered above, so the static
# mount only handles unmatched paths.
# ----------------------------------------------------------------------
from pathlib import Path  # noqa: E402

_frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")
