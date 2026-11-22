"""Deterministic fakes for unit/integration tests (no network, no downloads)."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict, deque
from typing import Any, Sequence
from uuid import UUID


class FakeEmbedder:
    """Hash-based bag-of-characters embedder with explicit vector overrides."""

    def __init__(self, dimensions: int = 32) -> None:
        self.dimensions = dimensions
        self.vectors: dict[str, list[float]] = {}

    def set_vector(self, text: str, vector: Sequence[float]) -> None:
        self.vectors[text] = list(vector)

    def _vector(self, text: str) -> list[float]:
        if text in self.vectors:
            return list(self.vectors[text])
        vector = [0.0] * self.dimensions
        for char in text:
            digest = hashlib.sha256(char.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeLLM:
    """Queue-based LLM fake keyed by purpose, with sensible defaults."""

    def __init__(self, model: str = "fake-model") -> None:
        self.model = model
        self.calls: list[dict[str, Any]] = []
        self.queues: dict[str, deque[str]] = defaultdict(deque)
        self.fail_purposes: set[str] = set()

    def queue(self, purpose: str, value: Any) -> None:
        raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        self.queues[purpose].append(raw)

    def calls_for(self, purpose: str) -> list[dict[str, Any]]:
        return [call for call in self.calls if call["purpose"] == purpose]

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        json_mode: bool = False,
        purpose: str = "chat",
        conversation_id: UUID | None = None,
        temperature: float | None = None,
        **_: Any,
    ) -> str:
        self.calls.append(
            {
                "purpose": purpose,
                "messages": messages,
                "conversation_id": conversation_id,
                "max_tokens": max_tokens,
            }
        )
        if purpose in self.fail_purposes:
            raise RuntimeError(f"fake LLM failure for {purpose}")
        queue = self.queues.get(purpose)
        if queue:
            return queue.popleft()
        return self._default(purpose, messages, max_tokens)

    def _default(
        self, purpose: str, messages: list[dict[str, str]], max_tokens: int | None
    ) -> str:
        if purpose == "chat_answer":
            return "这是测试回答。"
        if purpose == "search_planning":
            return json.dumps({"needs_search": False, "queries": [], "reason": "fake-planner"})
        if purpose == "memory_extraction":
            return json.dumps({"memories": []})
        if purpose == "memory_conflict_resolution":
            return json.dumps({"resolutions": []})
        if purpose == "context_summary":
            dialogue = messages[-1]["content"] if messages else ""
            raw_facts = [
                line.strip().strip('",')
                for line in dialogue.splitlines()
                if "FACT" in line or "决策" in line or "DECISION" in line
            ]
            # Emulate a real model constrained by max_tokens: Chinese text costs
            # roughly 1.6 estimated tokens per character in TokenCounter.
            char_budget = max(120, int((max_tokens or 300) * 0.6))
            per_fact = max(20, char_budget // max(2, min(8, len(raw_facts) or 1)))
            facts: list[str] = []
            for fact in raw_facts:
                cleaned = fact[:per_fact].strip()
                if cleaned and cleaned not in facts:
                    facts.append(cleaned)
            facts = facts[:8]
            return json.dumps(
                {
                    "project": {"name": "test-project", "goal": "验证上下文压缩", "tech_stack": ["Python"]},
                    "decisions": [],
                    "completed_tasks": [],
                    "open_tasks": [],
                    "important_facts": facts,
                    "constraints": [],
                    "events": [],
                },
                ensure_ascii=False,
            )
        return "ok"

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        fallback: dict[str, Any] | None = None,
        purpose: str = "json",
        conversation_id: UUID | None = None,
        max_tokens: int = 1800,
    ) -> dict[str, Any]:
        raw = await self.complete(
            messages,
            json_mode=True,
            purpose=purpose,
            conversation_id=conversation_id,
            max_tokens=max_tokens,
        )
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return fallback or {}
        return parsed if isinstance(parsed, dict) else (fallback or {})

    async def complete_with_usage(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        json_mode: bool = False,
        purpose: str = "chat",
        conversation_id: UUID | None = None,
        temperature: float | None = None,
        estimated_input_tokens: int | None = None,
        **_: Any,
    ):
        from types import SimpleNamespace

        text = await self.complete(
            messages,
            max_tokens=max_tokens,
            json_mode=json_mode,
            purpose=purpose,
            conversation_id=conversation_id,
            temperature=temperature,
        )
        usage = SimpleNamespace(
            model=self.model,
            purpose=purpose,
            prompt_tokens=max(1, int(estimated_input_tokens or 10)),
            completion_tokens=max(1, len(text) // 3),
            total_tokens=max(2, int(estimated_input_tokens or 10) + len(text) // 3),
            latency_ms=1,
            estimated_input_tokens=estimated_input_tokens,
            cached_input_tokens=0,
        )
        return SimpleNamespace(
            text=text,
            usage=usage,
            raw=None,
            blocks=[{"type": "text", "text": text}],
            thinking="",
            stop_reason="end_turn",
            title=None,
        )

    async def close(self) -> None:
        return None


class FakeWebSearch:
    def __init__(self, results: list[dict[str, Any]] | None = None) -> None:
        self.results = results or []
        self.queries: list[list[str]] = []

    async def search(self, queries: Sequence[str], **_: Any) -> list[dict[str, Any]]:
        self.queries.append(list(queries))
        return [dict(item) for item in self.results]

    async def close(self) -> None:
        return None


class FakeReranker:
    """Deterministic reranker: ``order`` maps document index -> score."""

    def __init__(self, scores: dict[int, float] | None = None) -> None:
        self.scores = scores or {}
        self.calls: list[tuple[str, list[str]]] = []

    async def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]] | None:
        self.calls.append((query, list(documents)))
        if not self.scores:
            return None
        return sorted(self.scores.items(), key=lambda item: item[1], reverse=True)

    async def close(self) -> None:
        return None


class FakeGraph:
    """Minimal graph stand-in for API tests (assistant message is pre-saved)."""

    def __init__(self, result: dict[str, Any] | None = None) -> None:
        self.result = result or {}
        self.invocations: list[dict[str, Any]] = []

    async def ainvoke(self, state: dict[str, Any], config: dict[str, Any] | None = None):
        self.invocations.append({"state": state, "config": config})
        return {
            "answer": "fake graph answer",
            "assistant_message_id": 1,
            "memories_created": 0,
            "memories_updated": 0,
            "memories_superseded": 0,
            "search_brief": [],
            "context_metrics": {"estimated_tokens": 10, "input_budget": 100},
            "project_id": state.get("project_id"),
            **self.result,
        }
