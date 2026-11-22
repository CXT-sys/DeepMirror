"""Token estimation shared by the Context Manager, Memory Manager and API.

DeepSeek does not publish a standalone tokenizer that can be imported, so we use
``cl100k_base`` as a portable approximation and apply a conservative multiplier.
Real ``usage.prompt_tokens`` returned by the API is persisted to ``model_usage``
so the estimate can be calibrated against production traffic later.
"""

from __future__ import annotations

import json
import math
from typing import Any


class TokenCounter:
    def __init__(self, multiplier: float = 1.2, model: str = "cl100k_base") -> None:
        self.multiplier = max(1.0, float(multiplier))
        try:
            import tiktoken

            self.encoder: Any | None = tiktoken.get_encoding(model)
        except Exception:  # pragma: no cover - depends on optional wheel data
            self.encoder = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.encoder is not None:
            base = len(self.encoder.encode(text))
        else:
            # Intentionally errs high for mixed Chinese/English text.
            base = math.ceil(len(text) / 1.7)
        return math.ceil(base * self.multiplier)

    def count_message(self, message: dict[str, Any]) -> int:
        """Count one chat message including tool calls and structural overhead."""
        total = 0
        content = message.get("content")
        if isinstance(content, str):
            total += self.count(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += self.count(part["text"])
                else:
                    total += self.count(json.dumps(part, ensure_ascii=False, default=str))
        elif content is not None:
            total += self.count(json.dumps(content, ensure_ascii=False, default=str))
        tool_calls = message.get("tool_calls")
        if tool_calls:
            total += self.count(json.dumps(tool_calls, ensure_ascii=False, default=str))
        # Role, separators and per-message framing.
        return total + 6

    def count_messages(self, messages: list[dict[str, Any]]) -> int:
        return sum(self.count_message(message) for message in messages)

    def count_object(self, value: Any) -> int:
        try:
            payload = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            payload = str(value)
        return self.count(payload)
