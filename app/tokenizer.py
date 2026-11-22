"""Token estimation shared by the Context Manager, Memory Manager and API.

DeepSeek does not publish an importable tokenizer, so ``cl100k_base`` is used as
a portable conservative approximation. Three improvements matter here:

* message framing, tool calls/results and reasoning blocks are counted;
* images get an explicit multimodal estimate instead of being ignored;
* the estimator learns an EWMA calibration factor from real
  ``usage.prompt_tokens`` (persisted in ``model_usage``), so a systematic
  over/under-estimate does not accumulate.
"""

from __future__ import annotations

import json
import math
from typing import Any

from app.config import settings


class TokenCounter:
    def __init__(
        self,
        multiplier: float | None = None,
        model: str = "cl100k_base",
        *,
        image_tokens: int | None = None,
        calibration_alpha: float | None = None,
    ) -> None:
        self.multiplier = max(1.0, float(multiplier or settings.token_estimation_multiplier))
        self.image_tokens = int(image_tokens or settings.multimodal_image_tokens)
        self.calibration_alpha = float(
            calibration_alpha
            if calibration_alpha is not None
            else settings.token_calibration_alpha
        )
        self.calibration_factor = 1.0
        self.calibration_samples = 0
        try:
            import tiktoken

            self.encoder: Any | None = tiktoken.get_encoding(model)
        except Exception:  # pragma: no cover - depends on optional wheel data
            self.encoder = None

    # ------------------------------------------------------------------
    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.encoder is not None:
            base = len(self.encoder.encode(text))
        else:
            # Intentionally errs high for mixed Chinese/English text.
            base = math.ceil(len(text) / 1.7)
        return math.ceil(base * self.multiplier * self.calibration_factor)

    def _count_content(self, content: Any) -> int:
        if content is None:
            return 0
        if isinstance(content, str):
            return self.count(content)
        if not isinstance(content, list):
            return self.count(json.dumps(content, ensure_ascii=False, default=str))
        total = 0
        for part in content:
            if not isinstance(part, dict):
                total += self.count(str(part))
                continue
            part_type = part.get("type")
            if part_type in {"text", "input_text", "output_text"}:
                total += self.count(str(part.get("text", "")))
            elif part_type == "thinking":
                total += self.count(str(part.get("thinking", "")))
            elif part_type in {"image", "input_image", "image_url"}:
                total += self.image_tokens
            elif part_type in {"document", "file", "input_file"}:
                # A document's text is not in the block (file_id reference);
                # reserve a conservative default. The API reports exact usage.
                total += 2_000
            elif part_type == "tool_result":
                total += self._count_content(part.get("content"))
                total += 8
            elif part_type == "tool_use":
                total += self.count(str(part.get("name", "")))
                total += self.count(
                    json.dumps(part.get("input") or {}, ensure_ascii=False, default=str)
                )
                total += 8
            else:
                total += self.count(json.dumps(part, ensure_ascii=False, default=str))
        return total

    def count_message(self, message: dict[str, Any]) -> int:
        """Count one message including tool calls, reasoning and multimodal parts."""
        total = self._count_content(message.get("content"))
        if message.get("reasoning_content"):
            total += self.count(str(message["reasoning_content"]))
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

    # ------------------------------------------------------------------
    def observe(self, actual_prompt_tokens: int | None, estimated_tokens: int | None) -> float:
        """Learn from one real API response and return the new factor."""
        if not settings.token_calibration_enabled:
            return self.calibration_factor
        if not actual_prompt_tokens or not estimated_tokens or estimated_tokens < 64:
            return self.calibration_factor
        observed = max(0.5, min(2.0, actual_prompt_tokens / estimated_tokens))
        alpha = max(0.01, min(1.0, self.calibration_alpha))
        self.calibration_factor = (
            1 - alpha
        ) * self.calibration_factor + alpha * observed
        self.calibration_factor = max(0.5, min(2.0, self.calibration_factor))
        self.calibration_samples += 1
        return self.calibration_factor

    def stats(self) -> dict[str, float | int]:
        return {
            "multiplier": self.multiplier,
            "calibration_factor": round(self.calibration_factor, 4),
            "calibration_samples": self.calibration_samples,
            "image_tokens": self.image_tokens,
        }
