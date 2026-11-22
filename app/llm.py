"""OpenAI-compatible LLM client (DeepSeek production / SiliconFlow testing).

The client keeps the original public methods (``complete`` / ``complete_json``)
so existing call sites keep working, and adds usage-aware variants. Every call
records token usage and latency into ``model_usage`` through the telemetry
recorder; a telemetry failure never fails the call.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from openai import AsyncOpenAI, BadRequestError

from app.config import settings
from app.telemetry import LLMUsage, UsageRecorder, stopwatch
from app.utils import extract_json_object

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LLMResult:
    text: str
    usage: LLMUsage
    raw: Any | None = None


class DeepSeekClient:
    """Small wrapper around the OpenAI-compatible chat completions API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        usage_recorder: UsageRecorder | None = None,
        client: AsyncOpenAI | None = None,
        timeout: float = 90.0,
    ) -> None:
        self.model = model or settings.deepseek_model
        self.provider = provider or settings.llm_provider_name
        self.usage_recorder = usage_recorder
        self.client = client or AsyncOpenAI(
            api_key=api_key or settings.llm_api_key,
            base_url=base_url or settings.llm_base_url,
            timeout=timeout,
            max_retries=2,
        )

    # ------------------------------------------------------------------
    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        json_mode: bool = False,
        purpose: str = "chat",
        conversation_id: UUID | None = None,
        temperature: float | None = None,
    ) -> str:
        result = await self.complete_with_usage(
            messages,
            max_tokens=max_tokens,
            json_mode=json_mode,
            purpose=purpose,
            conversation_id=conversation_id,
            temperature=temperature,
        )
        return result.text

    async def complete_with_usage(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        json_mode: bool = False,
        purpose: str = "chat",
        conversation_id: UUID | None = None,
        temperature: float | None = None,
    ) -> LLMResult:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or settings.model_output_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        with stopwatch() as box:
            try:
                response = await self.client.chat.completions.create(**kwargs)
            except BadRequestError:
                if not json_mode:
                    raise
                # Some providers reject response_format; fall back to prompting.
                logger.warning("Provider rejected JSON mode; retrying without response_format")
                kwargs.pop("response_format", None)
                response = await self.client.chat.completions.create(**kwargs)

        text = response.choices[0].message.content or ""
        usage = LLMUsage(
            model=getattr(response, "model", self.model) or self.model,
            purpose=purpose,
            latency_ms=box["latency_ms"],
        )
        if response.usage is not None:
            usage.prompt_tokens = response.usage.prompt_tokens
            usage.completion_tokens = response.usage.completion_tokens
            usage.total_tokens = response.usage.total_tokens
            details = getattr(response.usage, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", None) if details is not None else None
            usage.cached_input_tokens = cached
        if self.usage_recorder is not None:
            await self.usage_recorder.record(usage, conversation_id=conversation_id)
        logger.info(
            "llm_call purpose=%s model=%s latency_ms=%s prompt_tokens=%s completion_tokens=%s",
            purpose,
            usage.model,
            usage.latency_ms,
            usage.prompt_tokens,
            usage.completion_tokens,
        )
        return LLMResult(text=text, usage=usage, raw=response)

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
            max_tokens=max_tokens,
            purpose=purpose,
            conversation_id=conversation_id,
        )
        parsed = extract_json_object(raw)
        if parsed is None:
            logger.warning(
                "LLM returned non-JSON output for purpose=%s (chars=%d)", purpose, len(raw)
            )
            return fallback or {}
        return parsed

    # ------------------------------------------------------------------
    async def ping(self) -> bool:
        """Cheap credential check used by the readiness endpoint."""
        try:
            await self.client.models.list()
            return True
        except Exception as exc:  # pragma: no cover - external dependency
            logger.warning("LLM health check failed: %s", type(exc).__name__)
            return False

    async def close(self) -> None:
        await self.client.close()

