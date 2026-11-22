"""Model capability discovery.

The official ``GET /models`` response includes the real ``context_window`` and
``max_output_tokens``. Reading it at startup avoids hard-coding 128K while still
allowing an operator to pin a conservative value via ``MODEL_CONTEXT_TOKENS``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ModelProfile:
    model: str
    context_window: int | None = None
    max_output_tokens: int | None = None
    input_modalities: tuple[str, ...] = ()
    effort_levels: tuple[str, ...] = ()
    raw: dict[str, Any] | None = None

    @classmethod
    def from_api(cls, item: dict[str, Any]) -> "ModelProfile":
        effort = item.get("effort") or {}
        return cls(
            model=str(item.get("id") or ""),
            context_window=_positive_int(item.get("context_window")),
            max_output_tokens=_positive_int(item.get("max_output_tokens")),
            input_modalities=tuple(
                str(value) for value in item.get("input_modalities") or [] if value
            ),
            effort_levels=tuple(
                str(value) for value in effort.get("supported_levels") or [] if value
            ),
            raw=item,
        )


def _positive_int(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


class ModelProfileCache:
    def __init__(self, ttl_seconds: int = 3_600) -> None:
        self.ttl_seconds = max(60, int(ttl_seconds))
        self._cached_at = 0.0
        self._profiles: list[ModelProfile] = []

    async def get(self, client: Any, model: str) -> ModelProfile | None:
        now = time.monotonic()
        if not self._profiles or now - self._cached_at > self.ttl_seconds:
            try:
                items = await client.models()
            except Exception:
                logger.warning("Could not read model capabilities from /models", exc_info=True)
                return None
            self._profiles = [
                ModelProfile.from_api(item)
                for item in items
                if isinstance(item, dict) and item.get("id")
            ]
            self._cached_at = now
        for profile in self._profiles:
            if profile.model == model:
                return profile
        return self._profiles[0] if self._profiles else None

    @staticmethod
    def apply(settings: Any, profile: ModelProfile | None) -> dict[str, Any]:
        """Apply a profile to mutable settings; return what was changed."""
        if profile is None:
            return {}
        changed: dict[str, Any] = {}
        if settings.model_context_auto and profile.context_window:
            if profile.context_window != settings.model_context_tokens:
                changed["model_context_tokens"] = profile.context_window
                settings.model_context_tokens = profile.context_window
        if settings.model_context_auto and profile.max_output_tokens:
            # Keep the operator's conservative output reservation; only clamp
            # it down if the provider's cap or the context window requires it.
            desired = min(
                settings.model_output_tokens,
                profile.max_output_tokens,
                max(512, int(settings.model_context_tokens * 0.30)),
            )
            if desired != settings.model_output_tokens:
                changed["model_output_tokens"] = desired
                settings.model_output_tokens = desired
        return changed


__all__ = ["ModelProfile", "ModelProfileCache"]
