"""Application configuration.

All runtime knobs live here and are read from environment variables / ``.env``.
Nothing in the business layer may hard-code a context window, token budget or
model name: every value below can be overridden without a code change.

Backward compatibility: existing environment variable names (``MODEL_CONTEXT_TOKENS``,
``CONTEXT_SOFT_LIMIT_RATIO``, ``RECENT_MESSAGE_COUNT`` ...) keep working so that an
already deployed ``.env`` does not have to be rewritten.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PLACEHOLDER_PREFIXES = ("replace-", "replace_", "changeme", "your-")


def _is_placeholder(value: str) -> bool:
    normalized = (value or "").strip().lower()
    if not normalized:
        return True
    if normalized in {"replace-me", "replaceme", "none", "null"}:
        return True
    return normalized.startswith(PLACEHOLDER_PREFIXES)


class Settings(BaseSettings):
    """Single source of truth for configuration.

    ``TEST_API_KEY`` / ``TEST_BASE_URL`` are the SiliconFlow credentials used
    while testing models. When ``DEEPSEEK_API_KEY`` is empty or still a
    placeholder, the test provider is used automatically, so the documented
    test workflow works without editing code. Real deployments only need to
    set ``DEEPSEEK_API_KEY`` / ``DEEPSEEK_MODEL``.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    # --- LLM provider -----------------------------------------------------
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    # Protocol used for chat answers: ``messages`` (Anthropic-compatible, the
    # native DeepSeek chatbot protocol), ``responses`` or ``chat``.
    deepseek_protocol: str = "messages"
    test_api_key: str = ""
    test_base_url: str = "https://api.siliconflow.cn/v1"

    # --- Thinking / native chatbot extensions ----------------------------
    thinking_mode: bool = False
    reasoning_effort: str = "high"  # low | high | max (aliases accepted)
    native_web_search: bool = True
    native_read_url: bool = True
    safety_check_level: str = "high"  # low | high
    conversation_title_enabled: bool = True
    # native: DeepSeek server tools; custom: our LangGraph research pipeline.
    # ``auto`` lets the request decide (the UI sends an explicit mode).
    search_mode: str = "custom"

    # --- Relational / vector stores --------------------------------------
    database_url: str = "postgresql://agent:agent@localhost:5432/agent"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "memories"
    qdrant_local_path: str = ""  # set to ":memory:" for in-process tests

    # --- Embedding (cloud by default; never download a model implicitly) --
    # ``siliconflow`` / ``openai_compatible`` use POST {base}/embeddings.
    # ``local`` is opt-in only and requires an explicitly cached FastEmbed model.
    embedding_provider: str = "siliconflow"
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimensions: int = 1024
    embedding_batch_size: int = 32
    embedding_timeout_seconds: float = 15.0
    embedding_send_dimensions: bool = False
    fastembed_cache_path: str = "/app/models"

    # --- BGE reranker (cloud API, optional but enabled by default) -------
    reranker_enabled: bool = True
    reranker_base_url: str = ""
    reranker_api_key: str = ""
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_top_n: int = 30
    reranker_timeout_seconds: float = 20.0

    # --- Optional services ------------------------------------------------
    redis_url: str = "redis://localhost:6379/0"
    searxng_url: str = "http://localhost:8080"
    searxng_timeout_seconds: float = 20.0

    # --- API / access control --------------------------------------------
    api_access_token: str = ""
    default_user_id: str = "local"
    api_rate_limit_per_minute: int = 120

    # --- Model context budget --------------------------------------------
    # Verify the real context window with GET {base_url}/models before deploying.
    model_context_tokens: int = 128_000
    model_output_tokens: int = 4_096
    # Read context_window/max_output_tokens from GET /models at startup.
    model_context_auto: bool = True
    model_profile_cache_seconds: int = 3_600
    # Conservative multiplier applied to the portable tokenizer.
    token_estimation_multiplier: float = 1.2
    # Learn actual_prompt_tokens / estimated_tokens from real calls.
    token_calibration_enabled: bool = True
    token_calibration_alpha: float = 0.2
    # Fraction of the usable window that triggers automatic compaction (P2).
    context_soft_limit_ratio: float = 0.72
    # The request still succeeds between soft and hard limit, but is reported as
    # a warning in API responses / logs.
    context_warn_ratio: float = 0.85
    # Reserved part of the raw context window kept free for estimation error.
    context_safety_buffer_ratio: float = 0.08
    # Keep the latest N complete turns verbatim during sliding-window trimming.
    recent_turn_count: int = 7
    # Legacy option kept for operability of already deployed .env files.
    recent_message_count: int = 14
    # L1 summary target budget (doc default: 2400 tokens).
    summary_level1_max_tokens: int = 2_400
    summary_level2_max_tokens: int = 3_000
    # Hard cap for a single summarization model call.
    summary_request_max_tokens: int = 2_200
    # Minimum token size of one L1 input chunk (protects against tiny summaries).
    summary_chunk_min_tokens: int = 800
    max_memory_items: int = 8
    # Never spend more than this many tokens on injected long-term memory.
    memory_inject_token_budget: int = 1_200
    # Multimodal input gets its own budget instead of competing with text.
    multimodal_image_tokens: int = 1_200
    multimodal_token_budget: int = 6_000
    max_images_per_request: int = 20
    # A single tool result is truncated to this budget before summarization.
    tool_result_max_tokens: int = 800
    # A finished compression run older than this is treated as stale.
    compression_stale_minutes: int = 30
    # Periodically rebuild a summary from raw messages (0 disables).
    compression_recalibrate_after_days: int = 7

    # --- Memory system ----------------------------------------------------
    memory_min_confidence: float = 0.55
    memory_min_quality: float = 0.35
    memory_max_candidates: int = 6
    memory_search_candidates: int = 30
    memory_min_score: float = 0.2
    # Long-term memory retrieval must never make a chat wait for a slow
    # embedding provider; fall back to keyword/empty context instead.
    memory_retrieval_timeout_seconds: float = 8.0
    memory_dedupe_similarity: float = 0.92
    memory_supersede_similarity: float = 0.86
    memory_keyword_limit: int = 10

    # --- Search -----------------------------------------------------------
    search_max_results: int = 5
    search_max_fetch: int = 4
    search_max_queries: int = 3
    search_max_rounds: int = 1
    search_connect_timeout_seconds: float = 8.0
    search_timeout_seconds: float = 20.0
    search_page_max_chars: int = 12_000
    search_inject_token_budget: int = 3_000
    search_cache_ttl_seconds: int = 300
    search_cache_max_entries: int = 128
    search_user_agent: str = "PersonalResearchAgent/0.2"

    # --- Logging / telemetry ---------------------------------------------
    log_level: str = "INFO"
    model_usage_enabled: bool = True
    # Optional cost accounting (USD per 1M tokens). Zero keeps cost NULL.
    model_input_price_per_million: float = 0.0
    model_output_price_per_million: float = 0.0

    # --- Official chat-demo / browser API --------------------------------
    # Comma-separated origins; empty means same-origin only.
    cors_origins: str = ""
    # Resumable SSE events are pruned after this many seconds.
    stream_retention_seconds: int = 86_400
    stream_max_events: int = 4_000
    # Reject oversized browser session snapshots (JSON bytes).
    ui_session_max_bytes: int = 8_000_000
    # Upstream timeout for the Messages proxy (thinking + deep search can be slow).
    deepseek_stream_timeout_seconds: float = 600.0
    deepseek_request_timeout_seconds: float = 180.0

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator(
        "deepseek_base_url",
        "test_base_url",
        "searxng_url",
        "qdrant_url",
        "embedding_base_url",
        "reranker_base_url",
        mode="before",
    )
    @classmethod
    def _strip_trailing_slash(cls, value: object) -> object:
        if isinstance(value, str):
            return value.rstrip("/")
        return value

    @field_validator(
        "context_soft_limit_ratio",
        "context_warn_ratio",
        "context_safety_buffer_ratio",
        "memory_min_confidence",
        "memory_min_score",
        "memory_dedupe_similarity",
        "memory_supersede_similarity",
    )
    @classmethod
    def _unit_interval(cls, value: float) -> float:
        if not 0 <= value <= 1:
            raise ValueError("ratio/value must be between 0 and 1")
        return value

    @field_validator("embedding_provider")
    @classmethod
    def _known_embedding_provider(cls, value: str) -> str:
        normalized = (value or "siliconflow").strip().lower()
        if normalized not in {"siliconflow", "openai", "openai_compatible", "local"}:
            raise ValueError("embedding_provider must be siliconflow, openai_compatible or local")
        return normalized

    @field_validator("deepseek_protocol")
    @classmethod
    def _known_protocol(cls, value: str) -> str:
        normalized = (value or "messages").strip().lower()
        if normalized not in {"messages", "responses", "chat"}:
            raise ValueError("deepseek_protocol must be messages, responses or chat")
        return normalized

    @field_validator("search_mode")
    @classmethod
    def _known_search_mode(cls, value: str) -> str:
        normalized = (value or "custom").strip().lower()
        if normalized not in {"native", "custom", "auto"}:
            raise ValueError("search_mode must be native, custom or auto")
        return normalized

    @field_validator("reasoning_effort")
    @classmethod
    def _known_effort(cls, value: str) -> str:
        normalized = (value or "high").strip().lower()
        aliases = {
            "minimal": "low",
            "medium": "high",
            "xhigh": "high",
            "ultra": "max",
            "none": "none",
        }
        normalized = aliases.get(normalized, normalized)
        if normalized not in {"none", "low", "high", "max"}:
            raise ValueError("reasoning_effort must be none, low, high or max")
        return normalized

    @field_validator("safety_check_level")
    @classmethod
    def _known_safety_level(cls, value: str) -> str:
        normalized = (value or "high").strip().lower()
        if normalized not in {"low", "high"}:
            raise ValueError("safety_check_level must be low or high")
        return normalized

    @model_validator(mode="after")
    def _check_budget_ordering(self) -> "Settings":
        if not 0 < self.context_soft_limit_ratio <= self.context_warn_ratio < 1:
            raise ValueError(
                "context_soft_limit_ratio must be <= context_warn_ratio, and both must be in (0, 1)"
            )
        if self.recent_turn_count < 1:
            raise ValueError("recent_turn_count must be >= 1")
        if self.model_output_tokens >= self.model_context_tokens:
            raise ValueError("model_output_tokens must be smaller than model_context_tokens")
        if self.model_context_tokens - self.reserved_output_tokens - self.safety_buffer_tokens < 512:
            raise ValueError(
                "model_context_tokens is too small after output reservation and safety buffer"
            )
        if not 0 < self.memory_dedupe_similarity <= 1:
            raise ValueError("memory_dedupe_similarity must be in (0, 1]")
        if self.memory_supersede_similarity > self.memory_dedupe_similarity:
            raise ValueError("memory_supersede_similarity must be <= memory_dedupe_similarity")
        return self

    # ------------------------------------------------------------------
    # Derived values
    # ------------------------------------------------------------------
    @property
    def uses_test_provider(self) -> bool:
        """True when the SiliconFlow test credentials are in effect."""
        return _is_placeholder(self.deepseek_api_key) and bool(self.test_api_key.strip())

    @property
    def llm_api_key(self) -> str:
        if _is_placeholder(self.deepseek_api_key):
            return self.test_api_key.strip()
        return self.deepseek_api_key.strip()

    @property
    def llm_base_url(self) -> str:
        if _is_placeholder(self.deepseek_api_key):
            return self.test_base_url
        return self.deepseek_base_url

    @property
    def llm_provider_name(self) -> str:
        return "siliconflow-test" if self.uses_test_provider else "deepseek"

    @property
    def effective_embedding_base_url(self) -> str:
        """Cloud embedding endpoint.

        Defaults to the SiliconFlow test provider because the DeepSeek chat API
        does not expose an embeddings endpoint. An explicit EMBEDDING_BASE_URL
        always wins.
        """
        if self.embedding_base_url:
            return self.embedding_base_url
        if self.embedding_provider in {"siliconflow", "openai", "openai_compatible"}:
            if self.test_base_url:
                return self.test_base_url
        return self.llm_base_url

    @property
    def effective_embedding_api_key(self) -> str:
        if self.embedding_api_key:
            return self.embedding_api_key.strip()
        if self.test_api_key:
            return self.test_api_key.strip()
        return self.llm_api_key

    @property
    def effective_reranker_base_url(self) -> str:
        if self.reranker_base_url:
            return self.reranker_base_url
        return self.effective_embedding_base_url

    @property
    def effective_reranker_api_key(self) -> str:
        if self.reranker_api_key:
            return self.reranker_api_key.strip()
        return self.effective_embedding_api_key

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def safety_buffer_tokens(self) -> int:
        return max(512, int(self.model_context_tokens * self.context_safety_buffer_ratio))

    @property
    def reserved_output_tokens(self) -> int:
        # Never reserve more than a third of the window; a smaller model must
        # still leave room for the prompt.
        return min(self.model_output_tokens, self.model_context_tokens // 3)

    @property
    def input_token_budget(self) -> int:
        """Hard input budget: window minus output reservation and safety buffer."""
        usable = self.model_context_tokens - self.reserved_output_tokens - self.safety_buffer_tokens
        if usable < 512:
            raise ValueError(
                "MODEL_CONTEXT_TOKENS is too small for the configured output reservation "
                "and safety buffer."
            )
        return usable

    @property
    def compress_trigger_tokens(self) -> int:
        """Compaction threshold (default 72% of the input budget)."""
        return max(1, int(self.input_token_budget * self.context_soft_limit_ratio))

    @property
    def warn_tokens(self) -> int:
        return max(1, int(self.input_token_budget * self.context_warn_ratio))

    def validate_llm_credentials(self) -> None:
        """Fail-fast check used by the API lifespan (not at import time)."""
        if _is_placeholder(self.llm_api_key) or len(self.llm_api_key) < 8:
            raise RuntimeError(
                "No usable LLM API key. Set DEEPSEEK_API_KEY (production) or "
                "TEST_API_KEY (SiliconFlow testing) in .env."
            )

    def validate_api_token(self) -> None:
        if _is_placeholder(self.api_access_token) or len(self.api_access_token) < 8:
            raise RuntimeError("Set a strong, non-placeholder API_ACCESS_TOKEN in .env")

    def public_summary(self) -> dict[str, object]:
        """Non-secret configuration summary safe to log."""
        return {
            "llm_provider": self.llm_provider_name,
            "model": self.deepseek_model,
            "context_tokens": self.model_context_tokens,
            "output_tokens": self.reserved_output_tokens,
            "input_budget": self.input_token_budget,
            "compress_trigger_tokens": self.compress_trigger_tokens,
            "embedding_model": self.embedding_model,
            "embedding_provider": self.embedding_provider,
            "embedding_dimensions": self.embedding_dimensions,
            "reranker_enabled": self.reranker_enabled,
            "search_mode": self.search_mode,
            "qdrant_collection": self.qdrant_collection,
            "search_enabled": bool(self.searxng_url),
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
