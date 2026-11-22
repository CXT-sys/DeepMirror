"""DeepSeek API adapter.

The original public surface (``complete`` / ``complete_json``) is preserved.
On top of that this module implements the three official protocols used by the
chatbot product:

* Messages API  ``POST /anthropic/v1/messages`` (streaming, thinking, native
  ``deepseek_web_search`` / ``deepseek_read_url`` tools, citations, title,
  safety check, Files API);
* Responses API ``POST /responses``;
* Chat Completions ``POST /chat/completions``.

The adapter also exposes Files, ASR, TTS and OCR. It never discards thinking or
server-tool content blocks: they are returned in ``LLMResult.blocks`` and can be
persisted for the next request, which is required when a thinking model calls a
tool and the conversation continues.
"""

from __future__ import annotations

import asyncio
import codecs
import json
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Sequence
from uuid import UUID

import httpx
from openai import AsyncOpenAI, BadRequestError

from app.config import settings
from app.telemetry import LLMUsage, UsageRecorder, stopwatch
from app.utils import extract_json_object

logger = logging.getLogger(__name__)

ANTHROPIC_VERSION = "2023-06-01"
FILES_BETA = "files-api-2025-04-14"


def _to_responses_input(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Anthropic-style messages to the Responses API input shape."""
    output: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = message.get("content")
        if isinstance(content, str):
            output.append({"role": role, "content": content})
            continue
        parts: list[dict[str, Any]] = []
        for block in content or []:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                parts.append(
                    {
                        "type": "output_text" if role == "assistant" else "input_text",
                        "text": block.get("text", ""),
                    }
                )
            elif block_type == "image":
                source = block.get("source") or {}
                if source.get("type") == "url":
                    parts.append({"type": "input_image", "image_url": source.get("url")})
                elif source.get("type") == "file":
                    parts.append({"type": "input_image", "file_id": source.get("file_id")})
            elif block_type == "tool_use":
                output.append(
                    {
                        "type": "function_call",
                        "call_id": block.get("id", ""),
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    }
                )
            elif block_type == "tool_result":
                output.append(
                    {
                        "type": "function_call_output",
                        "call_id": block.get("tool_use_id", ""),
                        "output": _as_text(block.get("content")),
                    }
                )
        if parts:
            output.append({"role": role, "content": parts})
    return output


@dataclass(slots=True)
class LLMResult:
    text: str
    usage: LLMUsage
    raw: Any | None = None
    blocks: list[dict[str, Any]] = field(default_factory=list)
    thinking: str = ""
    stop_reason: str | None = None
    title: str | None = None


def _as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") == "image":
                    parts.append("[image]")
        return "".join(parts)
    return "" if content is None else str(content)


def _merge_system(messages: Sequence[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    systems: list[str] = []
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role in {"system", "developer"}:
            text = _as_text(message.get("content"))
            if text:
                systems.append(text)
            continue
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.get("tool_call_id") or message.get("tool_use_id") or "",
                "content": _as_text(message.get("content")),
            }
            if converted and converted[-1].get("role") == "user" and isinstance(
                converted[-1].get("content"), list
            ) and all(
                isinstance(item, dict) and item.get("type") == "tool_result"
                for item in converted[-1]["content"]
            ):
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
            continue
        if role == "latest_reminder":
            converted.append(
                {"role": "latest_reminder", "content": _as_text(message.get("content"))}
            )
            continue
        if role == "user":
            content = message.get("content")
            if isinstance(content, list):
                blocks: list[dict[str, Any]] = []
                for item in content:
                    if not isinstance(item, dict):
                        blocks.append({"type": "text", "text": str(item)})
                        continue
                    if item.get("type") in {"text", "input_text"}:
                        blocks.append({"type": "text", "text": str(item.get("text", ""))})
                    elif item.get("type") == "image_url":
                        url = item.get("image_url")
                        url = url.get("url") if isinstance(url, dict) else url
                        if url:
                            blocks.append({"type": "image", "source": {"type": "url", "url": url}})
                    elif item.get("type") == "image":
                        blocks.append(item)
                    elif item.get("type") in {"file", "document"}:
                        blocks.append(item)
                    else:
                        blocks.append({"type": "text", "text": json.dumps(item, ensure_ascii=False)})
                converted.append({"role": "user", "content": blocks})
            else:
                converted.append({"role": "user", "content": _as_text(content)})
            continue
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            reasoning = message.get("reasoning_content") or message.get("thinking")
            if reasoning:
                blocks.append(
                    {
                        "type": "thinking",
                        "thinking": str(reasoning),
                        "signature": str(
                            message.get("reasoning_signature")
                            or message.get("thinking_signature")
                            or ""
                        ),
                    }
                )
            content = message.get("content")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") in {
                        "text",
                        "thinking",
                        "tool_use",
                        "server_tool_use",
                        "web_search_tool_result",
                        "web_fetch_tool_result",
                    }:
                        blocks.append(dict(item))
                    elif isinstance(item, dict) and isinstance(item.get("text"), str):
                        blocks.append({"type": "text", "text": item["text"]})
                    elif isinstance(item, str):
                        blocks.append({"type": "text", "text": item})
            else:
                text = _as_text(content)
                if text:
                    blocks.append({"type": "text", "text": text})
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") or {}
                arguments = function.get("arguments")
                try:
                    parsed_input = (
                        json.loads(arguments) if isinstance(arguments, str) and arguments else {}
                    )
                except json.JSONDecodeError:
                    parsed_input = {"_raw": arguments}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id") or "",
                        "name": function.get("name") or call.get("name") or "tool",
                        "input": parsed_input,
                    }
                )
            if blocks:
                converted.append({"role": "assistant", "content": blocks})
            continue
    return "\n\n".join(system for system in systems if system), converted


def _usage_from_anthropic(
    usage: dict[str, Any] | None, model: str, purpose: str, latency_ms: int
) -> LLMUsage:
    usage = usage or {}
    prompt = (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_read_input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
    )
    completion = int(usage.get("output_tokens") or 0)
    details = usage.get("output_tokens_details") or {}
    return LLMUsage(
        model=str(usage.get("model") or model),
        purpose=purpose,
        prompt_tokens=prompt or None,
        completion_tokens=completion or None,
        total_tokens=(prompt + completion) or None,
        latency_ms=latency_ms,
        cached_input_tokens=int(usage.get("cache_read_input_tokens") or 0) or None,
        reasoning_tokens=int(details.get("thinking_tokens") or 0) or None,
    )


@dataclass
class MessageStreamAccumulator:
    """Collects a Messages API stream without losing blocks."""

    model: str = ""
    message_id: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    blocks: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None
    title: str | None = None
    error: str | None = None
    completed: bool = False
    _indexes: dict[int, int] = field(default_factory=dict)

    def consume(self, event: str, data: dict[str, Any]) -> None:
        event_type = str(data.get("type") or event)
        if event_type == "message_start":
            message = data.get("message") or {}
            self.message_id = str(message.get("id") or "")
            self.model = str(message.get("model") or self.model)
            self.usage.update(message.get("usage") or {})
        elif event_type == "content_block_start":
            index = int(data.get("index") or 0)
            block = data.get("content_block") or {}
            self._indexes[index] = len(self.blocks)
            self.blocks.append(dict(block))
        elif event_type == "content_block_delta":
            index = int(data.get("index") or 0)
            target = self._indexes.get(index)
            if target is None or target >= len(self.blocks):
                return
            block = self.blocks[target]
            delta = data.get("delta") or {}
            delta_type = delta.get("type")
            if delta_type == "text_delta":
                block["text"] = str(block.get("text", "")) + str(delta.get("text", ""))
            elif delta_type == "thinking_delta":
                block["thinking"] = str(block.get("thinking", "")) + str(
                    delta.get("thinking", "")
                )
            elif delta_type == "signature_delta":
                block["signature"] = str(block.get("signature", "")) + str(
                    delta.get("signature", "")
                )
            elif delta_type == "citations_delta":
                block.setdefault("citations", []).append(delta.get("citation") or {})
            elif delta_type == "input_json_delta":
                block["_partial_json"] = str(block.get("_partial_json", "")) + str(
                    delta.get("partial_json", "")
                )
        elif event_type == "content_block_stop":
            index = int(data.get("index") or 0)
            target = self._indexes.get(index)
            if target is not None and target < len(self.blocks):
                block = self.blocks[target]
                if "_partial_json" in block:
                    try:
                        block["input"] = json.loads(block.pop("_partial_json"))
                    except json.JSONDecodeError:
                        block["input"] = {"_raw": block.pop("_partial_json")}
        elif event_type == "message_delta":
            delta = data.get("delta") or {}
            self.stop_reason = delta.get("stop_reason") or self.stop_reason
            self.title = delta.get("title") or self.title
            self.usage.update(data.get("usage") or {})
        elif event_type == "message_stop":
            self.completed = True
        elif event_type == "error":
            error = data.get("error") or {}
            self.error = str(error.get("message") or data.get("message") or "stream error")
            self.usage.update(data.get("usage") or {})

    @property
    def text(self) -> str:
        return "".join(
            str(block.get("text", "")) for block in self.blocks if block.get("type") == "text"
        )

    @property
    def thinking(self) -> str:
        return "".join(
            str(block.get("thinking", ""))
            for block in self.blocks
            if block.get("type") == "thinking"
        )

    @property
    def content(self) -> list[dict[str, Any]]:
        return [
            {key: value for key, value in block.items() if not key.startswith("_")}
            for block in self.blocks
        ]


class DeepSeekClient:
    """Small, dependency-light adapter over the official DeepSeek APIs."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        usage_recorder: UsageRecorder | None = None,
        client: AsyncOpenAI | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 90.0,
    ) -> None:
        self.model = model or settings.deepseek_model
        self.provider = provider or settings.llm_provider_name
        self.usage_recorder = usage_recorder
        self.api_key = (api_key or settings.llm_api_key).strip()
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.client = client or AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=2,
        )
        self.http = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(
                timeout,
                connect=min(30.0, timeout),
                read=settings.deepseek_stream_timeout_seconds,
            )
        )
        self._owned_http = http_client is None
        self._models_cache: list[dict[str, Any]] | None = None

    # ------------------------------------------------------------------
    # URL helpers
    # ------------------------------------------------------------------
    @property
    def messages_url(self) -> str:
        return f"{self.base_url}/anthropic/v1/messages"

    @property
    def anthropic_files_url(self) -> str:
        return f"{self.base_url}/anthropic/v1/files"

    @property
    def tools_url(self) -> str:
        return f"{self.base_url}/v1/tools"

    @property
    def responses_url(self) -> str:
        return f"{self.base_url}/responses"

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _headers(self, *, beta: bool = False, json_body: bool = True) -> dict[str, str]:
        headers = {"x-api-key": self.api_key, "anthropic-version": ANTHROPIC_VERSION}
        if json_body:
            headers["Content-Type"] = "application/json"
        if beta:
            headers["anthropic-beta"] = FILES_BETA
        return headers

    def _record(self, usage: LLMUsage, conversation_id: UUID | None, protocol: str) -> None:
        if self.usage_recorder is not None:
            # Record is async; callers await _record_async when possible. This
            # helper is intentionally fire-and-forget for non-critical paths.
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(
                    self.usage_recorder.record(
                        usage, conversation_id=conversation_id, protocol=protocol
                    )
                )
            except RuntimeError:  # pragma: no cover - no running loop in sync tests
                pass

    async def _record_async(
        self, usage: LLMUsage, conversation_id: UUID | None, protocol: str
    ) -> None:
        if self.usage_recorder is not None:
            await self.usage_recorder.record(
                usage, conversation_id=conversation_id, protocol=protocol
            )

    # ------------------------------------------------------------------
    # Messages API
    # ------------------------------------------------------------------
    def build_messages_payload(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        safety_check: bool | None = None,
        title: bool | None = None,
        stream: bool = False,
        temperature: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        merged_system, converted = _merge_system(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or settings.model_output_tokens,
            "messages": converted or [{"role": "user", "content": ""}],
            "stream": stream,
        }
        if system:
            merged_system = f"{system}\n\n{merged_system}".strip() if merged_system else system
        if merged_system:
            payload["system"] = merged_system
        if thinking is not None:
            payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
        effort = reasoning_effort or settings.reasoning_effort
        if effort and effort != "none":
            payload["output_config"] = {"effort": effort}
        if tools:
            payload["tools"] = list(tools)
        if safety_check is not False and settings.safety_check_level:
            payload["safety_check"] = {"level": settings.safety_check_level}
        if title is not False and settings.conversation_title_enabled:
            payload["title"] = {"enabled": True}
        if temperature is not None:
            payload["temperature"] = temperature
        if metadata:
            payload["metadata"] = metadata
        return payload

    async def create_message(
        self, payload: dict[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        response = await self.http.post(
            self.messages_url,
            headers=self._headers(),
            json=payload,
            timeout=timeout or settings.deepseek_request_timeout_seconds,
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"DeepSeek Messages API {response.status_code}: {response.text[:800]}"
            )
        return response.json()

    async def stream_message_events(
        self, payload: dict[str, Any]
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield ``(event_name, data)`` for a Messages API SSE stream."""
        body = dict(payload)
        body["stream"] = True
        async with self.http.stream(
            "POST",
            self.messages_url,
            headers={**self._headers(), "Accept": "text/event-stream"},
            json=body,
            timeout=httpx.Timeout(
                settings.deepseek_stream_timeout_seconds,
                connect=30.0,
                read=settings.deepseek_stream_timeout_seconds,
            ),
        ) as response:
            if response.status_code >= 400:
                text = (await response.aread()).decode("utf-8", "replace")
                yield "error", {
                    "type": "error",
                    "error": {"message": f"DeepSeek Messages API {response.status_code}: {text[:800]}"},
                }
                return
            event_name = "message"
            data_lines: list[str] = []
            async for line in response.aiter_lines():
                if line == "":
                    if data_lines:
                        raw = "\n".join(data_lines)
                        try:
                            data = json.loads(raw)
                        except json.JSONDecodeError:
                            data = {"type": "error", "error": {"message": raw[:500]}}
                        yield event_name, data
                    event_name = "message"
                    data_lines = []
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_name = line[6:].strip() or "message"
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())

    async def stream_message_raw(
        self, payload: dict[str, Any], accumulator: MessageStreamAccumulator
    ) -> AsyncIterator[bytes]:
        """Proxy raw SSE bytes while feeding ``accumulator``.

        The browser receives exactly the upstream protocol (including
        ``signature_delta`` and server-tool blocks), not a lossy re-encoding.
        """
        body = dict(payload)
        body["stream"] = True
        async with self.http.stream(
            "POST",
            self.messages_url,
            headers={**self._headers(), "Accept": "text/event-stream"},
            json=body,
            timeout=httpx.Timeout(
                settings.deepseek_stream_timeout_seconds,
                connect=30.0,
                read=settings.deepseek_stream_timeout_seconds,
            ),
        ) as response:
            if response.status_code >= 400:
                text = (await response.aread()).decode("utf-8", "replace")
                accumulator.error = f"DeepSeek Messages API {response.status_code}: {text[:800]}"
                yield (
                    "event: error\ndata: "
                    + json.dumps(
                        {"type": "error", "error": {"message": accumulator.error}},
                        ensure_ascii=False,
                    )
                    + "\n\n"
                ).encode()
                return
            buffer = ""
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            event_name = "message"
            data_lines: list[str] = []
            async for chunk in response.aiter_bytes():
                yield chunk
                buffer += decoder.decode(chunk)
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.rstrip("\r")
                    if line == "":
                        if data_lines:
                            raw = "\n".join(data_lines)
                            try:
                                data = json.loads(raw)
                            except json.JSONDecodeError:
                                data = {"type": "error", "error": {"message": raw[:500]}}
                            accumulator.consume(event_name, data)
                        event_name = "message"
                        data_lines = []
                    elif line.startswith(":"):
                        continue
                    elif line.startswith("event:"):
                        event_name = line[6:].strip() or "message"
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
            buffer += decoder.decode(b"", final=True)

    # ------------------------------------------------------------------
    # Unified completion (keeps old callers working)
    # ------------------------------------------------------------------
    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        json_mode: bool = False,
        purpose: str = "chat",
        conversation_id: UUID | None = None,
        temperature: float | None = None,
        thinking_mode: bool | None = None,
        reasoning_effort: str | None = None,
        protocol: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        system: str | None = None,
        estimated_input_tokens: int | None = None,
    ) -> str:
        result = await self.complete_with_usage(
            messages,
            max_tokens=max_tokens,
            json_mode=json_mode,
            purpose=purpose,
            conversation_id=conversation_id,
            temperature=temperature,
            thinking_mode=thinking_mode,
            reasoning_effort=reasoning_effort,
            protocol=protocol,
            tools=tools,
            system=system,
            estimated_input_tokens=estimated_input_tokens,
        )
        return result.text

    async def complete_with_usage(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        json_mode: bool = False,
        purpose: str = "chat",
        conversation_id: UUID | None = None,
        temperature: float | None = None,
        thinking_mode: bool | None = None,
        reasoning_effort: str | None = None,
        protocol: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        system: str | None = None,
        estimated_input_tokens: int | None = None,
    ) -> LLMResult:
        chosen = (protocol or "").strip().lower()
        if chosen not in {"messages", "responses", "chat"}:
            # Internal JSON extraction/summarization keeps the cheap, reliable
            # Chat Completions path; an explicit thinking request uses Messages.
            chosen = "messages" if thinking_mode is True or tools else "chat"
        if chosen == "messages":
            return await self._complete_messages(
                messages,
                max_tokens=max_tokens,
                purpose=purpose,
                conversation_id=conversation_id,
                temperature=temperature,
                thinking_mode=thinking_mode,
                reasoning_effort=reasoning_effort,
                tools=tools,
                system=system,
                json_mode=json_mode,
                estimated_input_tokens=estimated_input_tokens,
            )
        if chosen == "responses":
            return await self._complete_responses(
                messages,
                max_tokens=max_tokens,
                purpose=purpose,
                conversation_id=conversation_id,
                thinking_mode=thinking_mode,
                reasoning_effort=reasoning_effort,
                system=system,
                estimated_input_tokens=estimated_input_tokens,
            )
        return await self._complete_chat(
            messages,
            max_tokens=max_tokens,
            json_mode=json_mode,
            purpose=purpose,
            conversation_id=conversation_id,
            temperature=temperature,
            thinking_mode=thinking_mode,
            reasoning_effort=reasoning_effort,
            estimated_input_tokens=estimated_input_tokens,
        )

    async def _complete_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None,
        json_mode: bool,
        purpose: str,
        conversation_id: UUID | None,
        temperature: float | None,
        thinking_mode: bool | None,
        reasoning_effort: str | None,
        estimated_input_tokens: int | None,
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
        extra_body: dict[str, Any] = {}
        if thinking_mode is not None:
            extra_body["thinking"] = {"type": "enabled" if thinking_mode else "disabled"}
        if reasoning_effort and reasoning_effort != "none":
            # Chat Completions accepts the OpenAI-compatible alias.
            extra_body["reasoning_effort"] = reasoning_effort
        if extra_body:
            kwargs["extra_body"] = extra_body

        with stopwatch() as box:
            try:
                response = await self.client.chat.completions.create(**kwargs)
            except BadRequestError:
                if not json_mode:
                    raise
                logger.warning("Provider rejected JSON mode; retrying without response_format")
                kwargs.pop("response_format", None)
                response = await self.client.chat.completions.create(**kwargs)

        message = response.choices[0].message
        text = message.content or ""
        thinking = getattr(message, "reasoning_content", None) or ""
        blocks: list[dict[str, Any]] = []
        if thinking:
            blocks.append({"type": "thinking", "thinking": thinking})
        if text:
            blocks.append({"type": "text", "text": text})
        for call in getattr(message, "tool_calls", None) or []:
            function = getattr(call, "function", None)
            arguments = getattr(function, "arguments", "") if function else ""
            try:
                parsed_input = json.loads(arguments) if arguments else {}
            except json.JSONDecodeError:
                parsed_input = {"_raw": arguments}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": getattr(call, "id", ""),
                    "name": getattr(function, "name", "") if function else "",
                    "input": parsed_input,
                }
            )
        usage = LLMUsage(
            model=getattr(response, "model", self.model) or self.model,
            purpose=purpose,
            latency_ms=box["latency_ms"],
            estimated_input_tokens=estimated_input_tokens,
        )
        if response.usage is not None:
            usage.prompt_tokens = response.usage.prompt_tokens
            usage.completion_tokens = response.usage.completion_tokens
            usage.total_tokens = response.usage.total_tokens
            details = getattr(response.usage, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", None) if details is not None else None
            usage.cached_input_tokens = cached
        await self._record_async(usage, conversation_id, "chat")
        logger.info(
            "llm_call purpose=%s protocol=chat model=%s latency_ms=%s prompt_tokens=%s completion_tokens=%s",
            purpose,
            usage.model,
            usage.latency_ms,
            usage.prompt_tokens,
            usage.completion_tokens,
        )
        return LLMResult(
            text=text,
            usage=usage,
            raw=response,
            blocks=blocks,
            thinking=thinking,
            stop_reason=getattr(response.choices[0], "finish_reason", None),
        )

    async def _complete_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None,
        purpose: str,
        conversation_id: UUID | None,
        temperature: float | None,
        thinking_mode: bool | None,
        reasoning_effort: str | None,
        tools: Sequence[dict[str, Any]] | None,
        system: str | None,
        json_mode: bool,
        estimated_input_tokens: int | None,
    ) -> LLMResult:
        if json_mode:
            instruction = "Return a single JSON object and no prose."
            system = f"{system}\n\n{instruction}" if system else instruction
        payload = self.build_messages_payload(
            messages,
            system=system,
            max_tokens=max_tokens,
            thinking=bool(thinking_mode),
            reasoning_effort=reasoning_effort,
            tools=tools,
            temperature=temperature,
        )
        with stopwatch() as box:
            response = await self.create_message(payload)
        blocks = [block for block in response.get("content", []) if isinstance(block, dict)]
        text = "".join(str(block.get("text", "")) for block in blocks if block.get("type") == "text")
        thinking = "".join(
            str(block.get("thinking", "")) for block in blocks if block.get("type") == "thinking"
        )
        usage = _usage_from_anthropic(
            response.get("usage"), self.model, purpose, box["latency_ms"]
        )
        usage.estimated_input_tokens = estimated_input_tokens
        await self._record_async(usage, conversation_id, "messages")
        logger.info(
            "llm_call purpose=%s protocol=messages model=%s latency_ms=%s prompt_tokens=%s completion_tokens=%s",
            purpose,
            usage.model,
            usage.latency_ms,
            usage.prompt_tokens,
            usage.completion_tokens,
        )
        return LLMResult(
            text=text,
            usage=usage,
            raw=response,
            blocks=blocks,
            thinking=thinking,
            stop_reason=response.get("stop_reason"),
            title=(response.get("title") if isinstance(response.get("title"), str) else None),
        )

    async def _complete_responses(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None,
        purpose: str,
        conversation_id: UUID | None,
        thinking_mode: bool | None,
        reasoning_effort: str | None,
        system: str | None,
        estimated_input_tokens: int | None,
    ) -> LLMResult:
        merged_system, converted = _merge_system(messages)
        if system:
            merged_system = f"{system}\n\n{merged_system}".strip() if merged_system else system
        payload: dict[str, Any] = {
            "model": self.model,
            "input": _to_responses_input(converted),
            "max_output_tokens": max_tokens or settings.model_output_tokens,
        }
        if merged_system:
            payload["instructions"] = merged_system
        if thinking_mode is not None:
            payload["reasoning"] = {
                "effort": "none" if not thinking_mode else (reasoning_effort or "high")
            }
        with stopwatch() as box:
            response = await self.http.post(
                self.responses_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=settings.deepseek_request_timeout_seconds,
            )
        if response.status_code >= 400:
            raise RuntimeError(f"DeepSeek Responses API {response.status_code}: {response.text[:800]}")
        body = response.json()
        text = str(body.get("output_text") or "")
        blocks: list[dict[str, Any]] = []
        thinking_parts: list[str] = []
        for item in body.get("output") or []:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "reasoning":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("text"):
                        thinking_parts.append(str(part["text"]))
            elif item.get("type") == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("type") == "output_text":
                        blocks.append({"type": "text", "text": part.get("text", "")})
        if thinking_parts:
            blocks.insert(0, {"type": "thinking", "thinking": "".join(thinking_parts)})
        usage_raw = body.get("usage") or {}
        prompt = int(usage_raw.get("input_tokens") or 0)
        completion = int(usage_raw.get("output_tokens") or 0)
        usage = LLMUsage(
            model=str(body.get("model") or self.model),
            purpose=purpose,
            prompt_tokens=prompt or None,
            completion_tokens=completion or None,
            total_tokens=(prompt + completion) or None,
            latency_ms=box["latency_ms"],
            cached_input_tokens=int((usage_raw.get("input_tokens_details") or {}).get("cached_tokens") or 0)
            or None,
            estimated_input_tokens=estimated_input_tokens,
        )
        await self._record_async(usage, conversation_id, "responses")
        return LLMResult(
            text=text,
            usage=usage,
            raw=body,
            blocks=blocks,
            thinking="".join(thinking_parts),
            stop_reason=str(body.get("status") or ""),
        )

    # ------------------------------------------------------------------
    # Streaming for the custom agent (/chat/stream)
    # ------------------------------------------------------------------
    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        purpose: str = "chat",
        conversation_id: UUID | None = None,
        thinking_mode: bool | None = None,
        reasoning_effort: str | None = None,
        estimated_input_tokens: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield normalized ``thinking_delta`` / ``text_delta`` / ``usage``."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or settings.model_output_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        extra_body: dict[str, Any] = {}
        if thinking_mode is not None:
            extra_body["thinking"] = {"type": "enabled" if thinking_mode else "disabled"}
        if reasoning_effort and reasoning_effort != "none":
            extra_body["reasoning_effort"] = reasoning_effort
        if extra_body:
            kwargs["extra_body"] = extra_body

        usage = LLMUsage(
            model=self.model,
            purpose=purpose,
            estimated_input_tokens=estimated_input_tokens,
        )
        started = asyncio.get_running_loop().time()
        try:
            stream = await self.client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if getattr(chunk, "usage", None) is not None:
                    usage.prompt_tokens = chunk.usage.prompt_tokens
                    usage.completion_tokens = chunk.usage.completion_tokens
                    usage.total_tokens = chunk.usage.total_tokens
                    details = getattr(chunk.usage, "prompt_tokens_details", None)
                    usage.cached_input_tokens = (
                        getattr(details, "cached_tokens", None) if details else None
                    )
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    yield {"type": "thinking_delta", "text": reasoning}
                if delta.content:
                    yield {"type": "text_delta", "text": delta.content}
        finally:
            usage.latency_ms = int((asyncio.get_running_loop().time() - started) * 1000)
            await self._record_async(usage, conversation_id, "chat")
        yield {"type": "usage", "usage": usage}

    async def stream_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        purpose: str = "chat",
        conversation_id: UUID | None = None,
        thinking_mode: bool | None = None,
        reasoning_effort: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        system: str | None = None,
        estimated_input_tokens: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield fine-grained events plus a final ``result`` event."""
        payload = self.build_messages_payload(
            messages,
            system=system,
            max_tokens=max_tokens,
            thinking=bool(thinking_mode),
            reasoning_effort=reasoning_effort,
            tools=tools,
            stream=True,
        )
        accumulator = MessageStreamAccumulator(model=self.model)
        started = asyncio.get_running_loop().time()
        async for event, data in self.stream_message_events(payload):
            if event == "ping" or data.get("type") == "ping":
                continue
            accumulator.consume(event, data)
            if data.get("type") == "message_start":
                yield {"type": "start", "message_id": accumulator.message_id}
            elif data.get("type") == "content_block_start":
                block = data.get("content_block") or {}
                yield {
                    "type": "block_start",
                    "index": data.get("index", 0),
                    "block": block,
                }
            elif data.get("type") == "content_block_delta":
                delta = data.get("delta") or {}
                if delta.get("type") == "thinking_delta":
                    yield {"type": "thinking_delta", "text": delta.get("thinking", "")}
                elif delta.get("type") == "text_delta":
                    yield {"type": "text_delta", "text": delta.get("text", "")}
                elif delta.get("type") == "citations_delta":
                    yield {"type": "citation", "citation": delta.get("citation")}
            elif data.get("type") == "error":
                yield {"type": "error", "message": accumulator.error}
            if data.get("type") in {"message_delta", "message_stop"}:
                pass
        usage = _usage_from_anthropic(
            accumulator.usage,
            accumulator.model or self.model,
            purpose,
            int((asyncio.get_running_loop().time() - started) * 1000),
        )
        usage.estimated_input_tokens = estimated_input_tokens
        await self._record_async(usage, conversation_id, "messages")
        yield {
            "type": "result",
            "text": accumulator.text,
            "thinking": accumulator.thinking,
            "blocks": accumulator.content,
            "stop_reason": accumulator.stop_reason,
            "title": accumulator.title,
            "usage": usage,
            "error": accumulator.error,
        }

    # ------------------------------------------------------------------
    # Files / ASR / TTS / OCR
    # ------------------------------------------------------------------
    async def upload_file(
        self,
        data: bytes,
        filename: str,
        *,
        purpose: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        form: dict[str, Any] = {"purpose": purpose} if purpose else {}
        response = await self.http.post(
            self.anthropic_files_url,
            headers=self._headers(beta=True, json_body=False),
            data=form,
            files={"file": (filename, data, content_type)},
            timeout=settings.deepseek_request_timeout_seconds,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Files API {response.status_code}: {response.text[:800]}")
        return response.json()

    async def delete_file(self, file_id: str) -> dict[str, Any]:
        response = await self.http.delete(
            f"{self.anthropic_files_url}/{file_id}",
            headers=self._headers(beta=True, json_body=False),
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Files API {response.status_code}: {response.text[:800]}")
        return response.json()

    async def list_files(self, limit: int = 20) -> dict[str, Any]:
        response = await self.http.get(
            self.anthropic_files_url,
            headers=self._headers(beta=True, json_body=False),
            params={"limit": limit},
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Files API {response.status_code}: {response.text[:800]}")
        return response.json()

    async def transcribe(self, data: bytes, filename: str = "recording.wav") -> dict[str, Any]:
        response = await self.http.post(
            f"{self.tools_url}/asr",
            headers={"Authorization": f"Bearer {self.api_key}"},
            files={"file": (filename, data)},
            timeout=settings.deepseek_request_timeout_seconds,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"ASR {response.status_code}: {response.text[:800]}")
        return response.json()

    async def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "stella",
        audio_format: str = "pcm",
        filter_markdown: bool = True,
    ) -> AsyncIterator[bytes]:
        payload = {
            "text": text,
            "voice_id": voice_id,
            "format": audio_format,
            "filter_markdown": filter_markdown,
        }
        async with self.http.stream(
            "POST",
            f"{self.tools_url}/tts",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=httpx.Timeout(300.0, connect=30.0, read=300.0),
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", "replace")
                raise RuntimeError(f"TTS {response.status_code}: {body[:800]}")
            async for chunk in response.aiter_bytes():
                yield chunk

    async def ocr(self, data: bytes, filename: str, *, purpose: str) -> dict[str, Any]:
        response = await self.http.post(
            f"{self.tools_url}/ocr",
            headers={"Authorization": f"Bearer {self.api_key}"},
            data={"purpose": purpose},
            files={"file": (filename, data)},
            timeout=settings.deepseek_request_timeout_seconds,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"OCR {response.status_code}: {response.text[:800]}")
        text = response.text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"OCR returned non-JSON output: {text[:500]}") from exc

    async def models(self) -> list[dict[str, Any]]:
        if self._models_cache is not None:
            return self._models_cache
        response = await self.http.get(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Models API {response.status_code}: {response.text[:300]}")
        data = response.json().get("data")
        self._models_cache = [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []
        return self._models_cache

    # ------------------------------------------------------------------
    # JSON helper / health
    # ------------------------------------------------------------------
    async def complete_json(
        self,
        messages: list[dict[str, Any]],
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
        if self._owned_http:
            await self.http.aclose()


__all__ = [
    "DeepSeekClient",
    "LLMResult",
    "MessageStreamAccumulator",
]
