"""Web search and page extraction (P3).

SearXNG provides the search API, trafilatura extracts readable page text.
Safety rules:

* only ``http``/``https`` URLs resolving to globally routable IPs are fetched
  (blocks localhost, private ranges, link-local/cloud metadata addresses);
* every redirect hop is re-validated;
* page downloads and extracted text are size-limited;
* web content is treated as untrusted data by the prompt layer.

Results are cached in-process for a short TTL to avoid duplicate SearXNG calls
within one conversation turn and to make repeated queries cheaper.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Sequence
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import httpx
import trafilatura

from app.config import settings

logger = logging.getLogger(__name__)

METADATA_HOSTS = {
    "metadata.google.internal",
    "metadata",
    "instance-data",
}
BLOCKED_HOST_SUFFIXES = (".local", ".internal", ".localhost", ".home.arpa", ".lan")
TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "spm",
    "ref",
    "from",
}
MAX_URL_LENGTH = 2048
MAX_DOWNLOAD_BYTES = 3_000_000
MAX_REDIRECTS = 4

Resolver = Callable[[str, int], Awaitable[list[str]]]


@dataclass(slots=True)
class CacheEntry:
    created: float
    value: list[dict[str, Any]]


@dataclass
class SearchCache:
    ttl_seconds: int = 300
    max_entries: int = 128
    _data: dict[str, CacheEntry] = field(default_factory=dict)
    _clock: Callable[[], float] = time.monotonic

    def get(self, key: str) -> list[dict[str, Any]] | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        if self._clock() - entry.created > self.ttl_seconds:
            self._data.pop(key, None)
            return None
        return [dict(item) for item in entry.value]

    def put(self, key: str, value: list[dict[str, Any]]) -> None:
        if len(self._data) >= self.max_entries:
            oldest = min(self._data, key=lambda item: self._data[item].created, default=None)
            if oldest is not None:
                self._data.pop(oldest, None)
        self._data[key] = CacheEntry(created=self._clock(), value=[dict(item) for item in value])

    def clear(self) -> None:
        self._data.clear()


def normalize_url(url: str) -> str:
    """Canonical URL used for de-duplication (keeps the query string)."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return url.strip()
    if parsed.scheme not in {"http", "https"}:
        return url.strip()
    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in TRACKING_PARAMS
    ]
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            path,
            "",
            urlencode(query),
            "",
        )
    )


class WebSearch:
    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        resolver: Resolver | None = None,
        cache: SearchCache | None = None,
        searxng_url: str | None = None,
        config: Any | None = None,
    ) -> None:
        self.config = config or settings
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(
                self.config.search_timeout_seconds, connect=self.config.search_connect_timeout_seconds
            ),
            headers={"User-Agent": self.config.search_user_agent},
            follow_redirects=False,
        )
        self.searxng_url = (searxng_url or self.config.searxng_url).rstrip("/")
        self.resolver = resolver or self._default_resolver
        self.cache = cache or SearchCache(
            ttl_seconds=self.config.search_cache_ttl_seconds,
            max_entries=self.config.search_cache_max_entries,
        )

    # ------------------------------------------------------------------
    async def search(
        self,
        queries: Sequence[str],
        *,
        max_results: int | None = None,
        max_fetch: int | None = None,
    ) -> list[dict[str, Any]]:
        normalized: list[str] = []
        for query in queries:
            text = str(query).strip()
            if text and text not in normalized:
                normalized.append(text)
        normalized = normalized[: self.config.search_max_queries]
        if not normalized:
            return []
        for attempt in range(max(1, self.config.search_max_rounds)):
            results = await self._run_queries(normalized)
            if results:
                break
            logger.info("Search round %s returned no usable results", attempt + 1)
        else:
            return []

        limit = max(1, min(max_results or self.config.search_max_results, 20))
        fetch_limit = max(0, min(max_fetch if max_fetch is not None else self.config.search_max_fetch, limit))
        results = results[:limit]
        fetched = await asyncio.gather(
            *(self._fetch(item) for item in results[:fetch_limit]),
            return_exceptions=True,
        )
        for index, item in enumerate(fetched):
            if isinstance(item, dict) and item.get("text"):
                results[index]["text"] = item["text"]
        return results

    async def _run_queries(self, queries: Sequence[str]) -> list[dict[str, Any]]:
        cache_key = "|".join(sorted(queries))
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        batches = await asyncio.gather(
            *(self._search_one(query) for query in queries), return_exceptions=True
        )
        merged: dict[str, dict[str, Any]] = {}
        for batch in batches:
            if isinstance(batch, Exception):
                logger.warning("Search query failed: %s", type(batch).__name__)
                continue
            for position, item in enumerate(batch):
                key = normalize_url(item["url"])
                if key in merged:
                    merged[key]["score"] += item["score"]
                    continue
                item = {**item, "score": item["score"] + max(0.0, 1.0 - position * 0.1)}
                merged[key] = item
        results = sorted(merged.values(), key=lambda item: item["score"], reverse=True)
        results = _dedupe_titles(results)
        if results:
            self.cache.put(cache_key, results)
        return results

    async def _search_one(self, query: str) -> list[dict[str, Any]]:
        response = await self.client.get(
            f"{self.searxng_url}/search",
            params={"q": query, "format": "json", "language": "auto", "safesearch": 0},
        )
        response.raise_for_status()
        payload = response.json()
        output: list[dict[str, Any]] = []
        for index, item in enumerate(payload.get("results", [])):
            if len(output) >= self.config.search_max_results:
                break
            url = str(item.get("url", "")).strip()
            if not url or not await self.is_public_http_url(url):
                continue
            parsed = urlparse(url)
            output.append(
                {
                    "title": str(item.get("title", "")).strip()[:300],
                    "url": url[:MAX_URL_LENGTH],
                    "snippet": str(item.get("content", "")).strip()[:1200],
                    "text": "",
                    "domain": parsed.hostname or "",
                    "score": max(0.1, 1.0 - index * 0.08),
                    "query": query,
                }
            )
        return output

    # ------------------------------------------------------------------
    # SSRF protection
    # ------------------------------------------------------------------
    async def is_public_http_url(self, url: str) -> bool:
        if not url or len(url) > MAX_URL_LENGTH:
            return False
        try:
            parsed = urlparse(url)
        except ValueError:
            return False
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        if parsed.username or parsed.password:
            return False
        host = parsed.hostname.lower().rstrip(".")
        if host in METADATA_HOSTS or host.endswith(BLOCKED_HOST_SUFFIXES):
            return False
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        if literal is not None:
            return _is_public_ip(literal)
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError:
            return False
        try:
            addresses = await self.resolver(host, port)
        except Exception:
            return False
        if not addresses:
            return False
        for address in addresses:
            try:
                if not _is_public_ip(ipaddress.ip_address(address)):
                    return False
            except ValueError:
                return False
        return True

    @staticmethod
    async def _default_resolver(host: str, port: int) -> list[str]:
        loop = asyncio.get_running_loop()
        records = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        return sorted({record[4][0] for record in records})

    # ------------------------------------------------------------------
    async def _fetch(self, result: dict[str, Any]) -> dict[str, str]:
        current_url = result.get("url", "")
        response_text = ""
        try:
            for _ in range(MAX_REDIRECTS + 1):
                if not await self.is_public_http_url(current_url):
                    return {"text": ""}
                async with self.client.stream(
                    "GET",
                    current_url,
                    headers={
                        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8,*/*;q=0.1",
                        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                    },
                ) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            return {"text": ""}
                        current_url = urljoin(current_url, location)
                        continue
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "")
                    if content_type and not any(
                        marker in content_type
                        for marker in ("text/html", "text/plain", "application/xhtml", "xml")
                    ):
                        return {"text": ""}
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > MAX_DOWNLOAD_BYTES:
                            break
                        chunks.append(chunk)
                    charset = response.encoding or "utf-8"
                    response_text = b"".join(chunks).decode(charset, errors="replace")
                    break
            else:
                return {"text": ""}
            if not response_text:
                return {"text": ""}
            text = await asyncio.to_thread(
                trafilatura.extract,
                response_text,
                url=current_url,
                include_comments=False,
                include_tables=True,
                favor_recall=False,
            )
            return {"text": (text or "")[: self.config.search_page_max_chars]}
        except Exception as exc:
            logger.info("Page fetch failed (%s): %s", type(exc).__name__, current_url)
            return {"text": ""}

    async def close(self) -> None:
        await self.client.aclose()


def _is_public_ip(address: ipaddress._BaseAddress) -> bool:
    if (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    ):
        return False
    return address.is_global


def _dedupe_titles(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove results with the same normalised title from the same domain."""
    seen: set[tuple[str, str]] = set()
    output: list[dict[str, Any]] = []
    for item in results:
        title_key = re.sub(r"[\W_]+", "", str(item.get("title", "")).casefold())[:80]
        key = (item.get("domain", ""), title_key)
        if title_key and key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output
