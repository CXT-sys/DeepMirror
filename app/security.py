"""Shared API authentication.

The browser never receives the upstream DeepSeek key. It authenticates to this
backend with ``API_ACCESS_TOKEN`` via ``X-API-Key`` or a Bearer token; the
backend injects the real provider key when calling DeepSeek.
"""

from __future__ import annotations

from hmac import compare_digest

from fastapi import Depends, Header, HTTPException

from app.config import settings


def require_api_key(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    token = (x_api_key or "").strip()
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token or not compare_digest(token, settings.api_access_token):
        raise HTTPException(status_code=401, detail="Invalid API key")


Auth = Depends(require_api_key)

__all__ = ["Auth", "require_api_key"]
