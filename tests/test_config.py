from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_test_provider_fallback() -> None:
    settings = Settings(
        deepseek_api_key="replace-me",
        test_api_key="sk-siliconflow-test-key",
        test_base_url="https://api.siliconflow.cn/v1",
    )
    assert settings.uses_test_provider is True
    assert settings.llm_api_key == "sk-siliconflow-test-key"
    assert settings.llm_base_url == "https://api.siliconflow.cn/v1"
    assert settings.llm_provider_name == "siliconflow-test"


def test_real_key_wins_over_test_key() -> None:
    settings = Settings(
        deepseek_api_key="sk-real-deepseek-key",
        test_api_key="sk-test",
        test_base_url="https://api.siliconflow.cn/v1",
    )
    assert settings.uses_test_provider is False
    assert settings.llm_api_key == "sk-real-deepseek-key"
    assert settings.llm_base_url == "https://api.deepseek.com"


def test_budget_math() -> None:
    settings = Settings(
        model_context_tokens=10_000,
        model_output_tokens=1_000,
        context_safety_buffer_ratio=0.1,
        context_soft_limit_ratio=0.72,
        context_warn_ratio=0.85,
    )
    assert settings.safety_buffer_tokens == 1_000
    assert settings.reserved_output_tokens == 1_000
    assert settings.input_token_budget == 8_000
    assert settings.compress_trigger_tokens == 5_760
    assert settings.warn_tokens == 6_800


def test_invalid_ratio_order_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(context_soft_limit_ratio=0.9, context_warn_ratio=0.8)


def test_tiny_context_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(model_context_tokens=1000, model_output_tokens=900)


def test_placeholder_key_rejected() -> None:
    settings = Settings(deepseek_api_key="replace-me", test_api_key="")
    with pytest.raises(RuntimeError):
        settings.validate_llm_credentials()


def test_public_summary_has_no_secret() -> None:
    settings = Settings(deepseek_api_key="sk-secret-value-123", deepseek_model="deepseek-chat")
    summary = settings.public_summary()
    serialized = str(summary)
    assert "sk-secret-value-123" not in serialized
    assert summary["model"] == "deepseek-chat"
    assert summary["input_budget"] > 0
