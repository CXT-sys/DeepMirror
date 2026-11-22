"""Embedding provider.

Local FastEmbed by default (no external Embedding API), but the model and cache
directory are configurable. ``MemoryManager`` accepts an injected embedder so
tests can run deterministically without downloading a model.
"""

from __future__ import annotations

import asyncio
import logging
from functools import lru_cache
from typing import Protocol, Sequence

from app.config import settings

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@lru_cache(maxsize=1)
def _model() -> object:
    from fastembed import TextEmbedding

    return TextEmbedding(
        model_name=settings.embedding_model,
        cache_dir=settings.fastembed_cache_path,
    )


def _prepare(text: str, task: str) -> str:
    # E5 models require asymmetric query:/passage: prefixes. The default
    # multilingual MiniLM model is trained without those prefixes.
    if "e5" in settings.embedding_model.lower():
        return f"{task}: {text}"
    return text


def _embed_many(texts: Sequence[str], task: str) -> list[list[float]]:
    if not texts:
        return []
    prepared = [_prepare(text, task) for text in texts]
    vectors = list(_model().embed(prepared))  # type: ignore[attr-defined]
    return [vector.tolist() for vector in vectors]


async def embed_documents(texts: Sequence[str]) -> list[list[float]]:
    return await asyncio.to_thread(_embed_many, list(texts), "passage")


async def embed_document(text: str) -> list[float]:
    vectors = await embed_documents([text])
    return vectors[0]


async def embed_query(text: str) -> list[float]:
    vectors = await asyncio.to_thread(_embed_many, [text], "query")
    return vectors[0]


class FastEmbedder:
    """Default embedder implementing the :class:`Embedder` protocol."""

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await embed_documents(texts)

    async def embed_query(self, text: str) -> list[float]:
        return await embed_query(text)
