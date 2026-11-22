# Upstream

This directory is based on the official DeepSeek chat demo:

- Repository: https://github.com/deepseek-ai/chat-demo
- Upstream commit at import time: `8ad7b56e196b87d8a3215dc09476d6d146ad3f0e`
- License: MIT (see `LICENSE`)

Local changes (do not rebase blindly):

1. `rspack.config.ts` defaults to same-origin and proxies API calls to the
   FastAPI backend in development.
2. `src/services/api/client.ts` sends the application access token plus
   conversation/message/search-mode headers. The upstream DeepSeek key never
   reaches the browser.
3. `src/services/chat/remote.ts` makes PostgreSQL the authoritative history
   store; IndexedDB is a cache/offline fallback.
4. `src/services/settings.ts` and the settings dialog add the
   `native` / `custom` search-mode switch.
5. API-key copy refers to the backend access token, not a DeepSeek key.

The backend compatibility surface is implemented in `app/official_chat.py`.
