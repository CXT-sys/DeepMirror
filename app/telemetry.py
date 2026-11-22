"""Best-effort telemetry: token usage, latency and cost.

Telemetry must never break a chat, so every failure is logged and swallowed.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator
from uuid import UUID

from app.config import settings
from app.repositories import UsageRepository

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LLMUsage:
    model: str
    purpose: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: int | None = None
    estimated_input_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None


class UsageRecorder:
    """Writes usage rows through the repository; safe to call from hot paths."""

    def __init__(self, repository: UsageRepository | Any | None, enabled: bool = True) -> None:
        self.repository = repository
        self.enabled = enabled

    async def record(
        self,
        usage: LLMUsage,
        *,
        conversation_id: UUID | None = None,
        protocol: str = "",
        provider_request_id: str | None = None,
    ) -> None:
        if not self.enabled or self.repository is None:
            return
        cost = None
        if usage.prompt_tokens is not None and usage.completion_tokens is not None:
            input_price = settings.model_input_price_per_million
            output_price = settings.model_output_price_per_million
            if input_price or output_price:
                cost = (
                    usage.prompt_tokens * input_price / 1_000_000
                    + usage.completion_tokens * output_price / 1_000_000
                )
        await self.repository.record(
            conversation_id=conversation_id,
            model=usage.model,
            purpose=usage.purpose,
            provider=settings.llm_provider_name,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            estimated_input_tokens=usage.estimated_input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            latency_ms=usage.latency_ms,
            cost_usd=cost,
            protocol=protocol,
            provider_request_id=provider_request_id,
            reasoning_tokens=usage.reasoning_tokens,
        )


@contextmanager
def stopwatch() -> Iterator[dict[str, int]]:
    box: dict[str, int] = {}
    started = time.perf_counter()
    try:
        yield box
    finally:
        box["latency_ms"] = int((time.perf_counter() - started) * 1000)
