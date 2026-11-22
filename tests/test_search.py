from __future__ import annotations

import httpx
import pytest

from app.search import SearchCache, WebSearch, normalize_url
from tests.conftest import make_settings


def test_normalize_url_strips_tracking_and_fragment() -> None:
    assert (
        normalize_url("HTTPS://Example.com/a/?utm_source=x&b=2#frag")
        == "https://example.com/a?b=2"
    )
    assert normalize_url("https://example.com/") == "https://example.com/"


def test_normalize_url_keeps_non_http() -> None:
    assert normalize_url("ftp://example.com/file") == "ftp://example.com/file"


def make_web_search(handler, *, config=None, resolver=None) -> WebSearch:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return WebSearch(
        client=client,
        resolver=resolver,
        cache=SearchCache(ttl_seconds=300, max_entries=16),
        config=config or make_settings(),
    )


@pytest.mark.asyncio
async def test_is_public_http_url_blocks_private_and_metadata() -> None:
    async def resolver(host: str, port: int) -> list[str]:
        return {
            "public.example": ["93.184.216.34"],
            "private.example": ["10.0.0.5"],
            "mixed.example": ["93.184.216.34", "192.168.1.10"],
        }[host]

    web = make_web_search(lambda request: httpx.Response(200, json={}), resolver=resolver)
    assert await web.is_public_http_url("https://public.example/a") is True
    assert await web.is_public_http_url("https://private.example/a") is False
    assert await web.is_public_http_url("https://mixed.example/a") is False
    assert await web.is_public_http_url("http://127.0.0.1/a") is False
    assert await web.is_public_http_url("http://169.254.169.254/latest/meta-data") is False
    assert await web.is_public_http_url("http://[::1]/") is False
    assert await web.is_public_http_url("file:///etc/passwd") is False
    assert await web.is_public_http_url("http://metadata.google.internal/") is False
    assert await web.is_public_http_url("https://93.184.216.34/a") is True
    assert await web.is_public_http_url("http://public.example:not-a-port/a") is False
    await web.close()


@pytest.mark.asyncio
async def test_search_dedupes_domains_and_skips_private_urls() -> None:
    async def resolver(host: str, port: int) -> list[str]:
        return ["127.0.0.1"] if host == "private.example" else ["93.184.216.34"]

    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if request.url.path == "/search":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"title": "Alpha", "url": "https://public.example/a?utm_source=x", "content": "s1"},
                        {"title": "Alpha", "url": "https://public.example/a", "content": "dup"},
                        {"title": "Private", "url": "https://private.example/p", "content": "no"},
                        {"title": "Beta", "url": "https://second.example/b", "content": "s2"},
                        {"title": "Same title", "url": "https://third.example/c", "content": "s3"},
                        {"title": "Same title", "url": "https://third.example/d", "content": "s4"},
                    ]
                },
            )
        return httpx.Response(
            200,
            text="<html><head><title>Page</title></head><body><article><p>"
            + "Body text " * 80
            + "</p></article></body></html>",
            headers={"content-type": "text/html"},
        )

    web = make_web_search(handler, resolver=resolver)
    results = await web.search(["query one", "query two"])
    urls = [item["url"] for item in results]
    assert len(urls) == len(set(urls))
    assert all("private.example" not in url for url in urls)
    assert any("public.example" in url for url in urls)
    assert results[0]["text"]
    # Only search results (not every result) should have been fetched.
    assert sum(1 for url in requests if "/search" in url) == 2
    await web.close()


@pytest.mark.asyncio
async def test_search_cache_avoids_duplicate_requests() -> None:
    calls = {"search": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/search":
            calls["search"] += 1
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"title": "Cached", "url": "https://public.example/page", "content": "x"}
                    ]
                },
            )
        return httpx.Response(200, text="<article><p>cached body</p></article>")

    async def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    web = make_web_search(handler, resolver=resolver)
    first = await web.search(["same query"])
    second = await web.search(["same query"])
    assert calls["search"] == 1
    assert first and second
    await web.close()


@pytest.mark.asyncio
async def test_redirect_to_private_address_is_not_followed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
        return httpx.Response(200, text="<article><p>secret</p></article>")

    async def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    web = make_web_search(handler, resolver=resolver)
    assert await web.is_public_http_url("https://public.example/start") is True
    fetched = await web._fetch({"url": "https://public.example/start"})
    assert fetched["text"] == ""
    await web.close()


@pytest.mark.asyncio
async def test_page_text_is_truncated_to_configured_limit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="<html><body><article><p>" + "Very long content. " * 500 + "</p></article></body></html>",
            headers={"content-type": "text/html"},
        )

    async def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    config = make_settings(search_page_max_chars=400)
    web = make_web_search(handler, config=config, resolver=resolver)
    fetched = await web._fetch({"url": "https://public.example/page"})
    assert len(fetched["text"]) <= 400
    await web.close()


@pytest.mark.asyncio
async def test_non_html_content_type_is_skipped() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=b"%PDF-1.4", headers={"content-type": "application/pdf"}
        )

    async def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    web = make_web_search(handler, resolver=resolver)
    fetched = await web._fetch({"url": "https://public.example/file.pdf"})
    assert fetched["text"] == ""
    await web.close()
