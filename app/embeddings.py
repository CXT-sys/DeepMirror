"""Embedding and reranking providers.

Embedding is *cloud-first*: the application never downloads a model as a side
effect of startup. The default is an OpenAI-compatible ``POST /embeddings``
endpoint (SiliconFlow by default, model ``BAAI/bge-m3``), because the DeepSeek
chat API itself does not expose embeddings. ``FastEmbedder`` remains available
only when ``EMBEDDING_PROVIDER=local`` and the model has already been cached.

``MemoryManager`` accepts injected ``Embedder`` / ``Reranker`` implementations,
so tests never touch the network.
"""

from __future__ import annotations

import asyncio
import logging
import math
from functools import lru_cache
from typing import Any, Protocol, Sequence

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    async def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]] | None: ...


class EmbeddingError(RuntimeError):
    """Raised when the configured embedding provider cannot return vectors."""


def _endpoint(base_url: str, path: str) -> str:
    base = (base_url or "").rstrip("/")
    if not base:
        raise EmbeddingError("No embedding base URL is configured")
    if base.endswith("/v1"):
        return f"{base}{path}"
    return f"{base}/v1{path}"


class OpenAIEmbedder:
    """OpenAI-compatible cloud embedding client (no local model download)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int | None = None,
        timeout: float | None = None,
        send_dimensions: bool | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.effective_embedding_api_key).strip()
        self.base_url = base_url or settings.effective_embedding_base_url
        self.model = model or settings.embedding_model
        self.dimensions = int(dimensions or settings.embedding_dimensions)
        self.batch_size = max(1, int(batch_size or settings.embedding_batch_size))
        self.timeout = float(timeout or settings.embedding_timeout_seconds)
        self.send_dimensions = (
            settings.embedding_send_dimensions if send_dimensions is None else send_dimensions
        )
        self._client = client
        self._owned = client is None
    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        if self._owned and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _request(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.api_key:
            raise EmbeddingError(
                "No embedding API key. Set EMBEDDING_API_KEY or TEST_API_KEY in .env."
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "input": list(texts),
            "encoding_format": "float",
        }
        if self.send_dimensions:
            payload["dimensions"] = self.dimensions
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = _endpoint(self.base_url, "/embeddings")
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                response = await self.client.post(url, json=payload, headers=headers)
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise EmbeddingError(
                        f"Embedding provider returned {response.status_code}"
                    )
                if response.status_code >= 400:
                    detail = response.text[:500]
                    raise EmbeddingError(
                        f"Embedding provider returned {response.status_code}: {detail}"
                    )
                body = response.json()
                data = body.get("data")
                if not isinstance(data, list) or len(data) != len(texts):
                    raise EmbeddingError("Embedding provider returned an unexpected payload")
                ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
                vectors: list[list[float]] = []
                for item in ordered:
                    vector = item.get("embedding")
                    if not isinstance(vector, list) or not vector:
                        raise EmbeddingError("Embedding response is missing a vector")
                    if len(vector) != self.dimensions:
                        raise EmbeddingError(
                            f"Embedding dimension mismatch: provider returned {len(vector)}, "
                            f"configured {self.dimensions}. Update EMBEDDING_DIMENSIONS and "
                            "rebuild the Qdrant collection."
                        )
                    vectors.append([float(value) for value in vector])
                return vectors
            except (httpx.HTTPError, EmbeddingError) as exc:
                last_error = exc
                if attempt < 1:
                    await asyncio.sleep(0.5 * (2**attempt))
        raise EmbeddingError(f"Embedding request failed: {last_error}") from last_error

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        output: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            if not batch:
                continue
            output.extend(await self._request(batch))
        return output

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._request([text])
        return vectors[0]


# Backwards-compatible module-level helpers. They now use the cloud embedder
# rather than silently downloading FastEmbed weights.
_default_embedder: OpenAIEmbedder | None = None


def _cloud_embedder() -> OpenAIEmbedder:
    global _default_embedder
    if _default_embedder is None:
        _default_embedder = OpenAIEmbedder()
    return _default_embedder


async def embed_documents(texts: Sequence[str]) -> list[list[float]]:
    return await _cloud_embedder().embed_documents(texts)


async def embed_document(text: str) -> list[float]:
    vectors = await embed_documents([text])
    return vectors[0]


async def embed_query(text: str) -> list[float]:
    return await _cloud_embedder().embed_query(text)


@lru_cache(maxsize=1)
def _fastembed_model() -> object:
    from fastembed import TextEmbedding

    # Deliberately explicit: only reached when EMBEDDING_PROVIDER=local.
    return TextEmbedding(
        model_name=settings.embedding_model,
        cache_dir=settings.fastembed_cache_path,
    )


def _prepare_local(text: str, task: str) -> str:
    if "e5" in settings.embedding_model.lower():
        return f"{task}: {text}"
    return text


def _embed_local_many(texts: Sequence[str], task: str) -> list[list[float]]:
    if not texts:
        return []
    prepared = [_prepare_local(text, task) for text in texts]
    vectors = list(_fastembed_model().embed(prepared))  # type: ignore[attr-defined]
    return [vector.tolist() for vector in vectors]


class FastEmbedder:
    """Opt-in local embedder; requires an already cached model."""

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(_embed_local_many, list(texts), "passage")

    async def embed_query(self, text: str) -> list[float]:
        vectors = await asyncio.to_thread(_embed_local_many, [text], "query")
        return vectors[0]


def build_embedder(config: Any | None = None) -> Embedder:
    cfg = config or settings
    provider = (cfg.embedding_provider or "siliconflow").strip().lower()
    if provider == "local":
        logger.info("Using opt-in local FastEmbed model %s", cfg.embedding_model)
        return FastEmbedder()
    if not cfg.effective_embedding_api_key:
        logger.warning(
            "No cloud embedding credentials; memory writes will fail until "
            "EMBEDDING_API_KEY or TEST_API_KEY is configured"
        )
    logger.info(
        "Using cloud embedding provider=%s model=%s dimensions=%s",
        provider,
        cfg.embedding_model,
        cfg.embedding_dimensions,
    )
    return OpenAIEmbedder(
        api_key=cfg.effective_embedding_api_key,
        base_url=cfg.effective_embedding_base_url,
        model=cfg.embedding_model,
        dimensions=cfg.embedding_dimensions,
        batch_size=cfg.embedding_batch_size,
        timeout=cfg.embedding_timeout_seconds,
        send_dimensions=cfg.embedding_send_dimensions,
    )


class BGEAPIReranker:
    """SiliconFlow / OpenAI-compatible ``POST /rerank`` client for BGE."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        top_n: int | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.effective_reranker_api_key).strip()
        self.base_url = base_url or settings.effective_reranker_base_url
        self.model = model or settings.reranker_model
        self.timeout = float(timeout or settings.reranker_timeout_seconds)
        self.top_n = int(top_n or settings.reranker_top_n)
        self._client = client
        self._owned = client is None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        if self._owned and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]] | None:
        if not documents:
            return []
        if not self.api_key:
            logger.debug("Reranker skipped: no API key")
            return None
        payload = {
            "model": self.model,
            "query": query,
            "documents": list(documents),
            "top_n": min(int(top_n or self.top_n), len(documents)),
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = await self.client.post(
                _endpoint(self.base_url, "/rerank"), json=payload, headers=headers
            )
            if response.status_code >= 400:
                logger.warning(
                    "Reranker returned %s: %s", response.status_code, response.text[:300]
                )
                return None
            body = response.json()
            results = body.get("results")
            if not isinstance(results, list):
                return None
            ranked: list[tuple[int, float]] = []
            for item in results:
                if not isinstance(item, dict):
                    continue
                index = item.get("index")
                score = item.get("relevance_score", item.get("score"))
                if isinstance(index, int) and isinstance(score, (int, float)):
                    if not math.isfinite(float(score)):
                        continue
                    ranked.append((index, float(score)))
            ranked.sort(key=lambda entry: entry[1], reverse=True)
            return ranked
        except Exception:
            logger.warning("Reranker request failed; falling back to hybrid score", exc_info=True)
            return None


class NoopReranker:
    async def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]] | None:
        return None

    async def close(self) -> None:
        return None


def build_reranker(config: Any | None = None) -> Reranker:
    cfg = config or settings
    if not cfg.reranker_enabled:
        return NoopReranker()
    return BGEAPIReranker(
        api_key=cfg.effective_reranker_api_key,
        base_url=cfg.effective_reranker_base_url,
        model=cfg.reranker_model,
        timeout=cfg.reranker_timeout_seconds,
        top_n=cfg.reranker_top_n,
    )


__all__ = [
    "BGEAPIReranker",
    "Embedder",
    "EmbeddingError",
    "FastEmbedder",
    "NoopReranker",
    "OpenAIEmbedder",
    "Reranker",
    "build_embedder",
    "build_reranker",
    "embed_document",
    "embed_documents",
    "embed_query",
]
