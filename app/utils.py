"""Small shared helpers (no business logic)."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def normalize_text(value: str) -> str:
    """Normalise for hashing / dedupe comparisons."""
    text = unicodedata.normalize("NFKC", value or "")
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text


def content_hash(value: str) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def truncate_chars(value: str, limit: int) -> str:
    if limit <= 0:
        return ""
    return value[:limit]


def extract_json_object(raw: str) -> dict[str, Any] | None:
    """Parse a JSON object from an LLM answer, tolerating fences and prose."""
    if not raw:
        return None
    candidates: list[str] = []
    fenced = _FENCE.search(raw)
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(raw.strip())
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    return None


def extract_json_array(raw: str) -> list[Any] | None:
    if not raw:
        return None
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def unit_float(value: Any, fallback: float) -> float:
    try:
        return clamp(float(value))
    except (TypeError, ValueError):
        return fallback


def token_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def keywords_from_text(text: str, limit: int = 10) -> list[str]:
    """Cheap keyword extraction used for metadata filters and fallbacks.

    Works for mixed Chinese/English: latin words plus CJK bigrams.
    """
    lowered = (text or "").casefold()
    latin = re.findall(r"[a-z0-9][a-z0-9_\-.]{1,}", lowered)
    cjk = re.findall(r"[\u4e00-\u9fff]", lowered)
    bigrams = ["".join(pair) for pair in zip(cjk, cjk[1:])] if len(cjk) > 1 else cjk
    seen: list[str] = []
    for token in latin + bigrams:
        if token not in seen:
            seen.append(token)
        if len(seen) >= limit:
            break
    return seen
