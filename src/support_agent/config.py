"""Typed, validated application settings loaded from environment / .env."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["openai", "google_genai"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # LLM
    llm_provider: Provider = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(0.1, ge=0.0, le=2.0)
    openai_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-3-small"

    # Agent behaviour
    max_agent_steps: int = Field(5, ge=1, le=10)
    kb_dir: str = "data/kb"
    kb_top_k: int = Field(4, ge=1, le=10)
    kb_min_score: float = Field(0.0, ge=0.0)  # raise to abstain on weak retrieval

    # Business rules (enforced in code, never by the model)
    refund_window_days: int = Field(30, ge=1, le=365)

    # Tools
    use_mcp: bool = False  # route tool calls through the MCP server (stdio)
    order_api_url: str | None = None  # if set, order data comes from this HTTP API
    order_api_key: SecretStr | None = None

    # Database
    database_url: str = "sqlite:///data/support.db"
    auto_create_tables: bool = True

    # API
    api_key: SecretStr | None = None  # customer-facing endpoints
    admin_api_key: SecretStr | None = None  # staff endpoints; falls back to api_key
    cors_origins: str = "http://localhost:8501"

    # LangSmith
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "customer-support-ai-agent"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    log_level: str = "INFO"
    demo_mode: bool = False

    @field_validator(
        "openai_api_key",
        "google_api_key",
        "api_key",
        "admin_api_key",
        "order_api_key",
        "langsmith_api_key",
        "order_api_url",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, value):
        """`KEY=` in .env means 'not set', not an empty value."""
        return None if isinstance(value, str) and not value.strip() else value

    @property
    def staff_key(self) -> SecretStr | None:
        return self.admin_api_key or self.api_key

    def missing_credentials(self) -> list[str]:
        if self.demo_mode:
            return []
        problems: list[str] = []
        if self.llm_provider == "openai" and not self.openai_api_key:
            problems.append("OPENAI_API_KEY is not set")
        if self.llm_provider == "google_genai" and not self.google_api_key:
            problems.append("GOOGLE_API_KEY is not set")
        if self.langsmith_tracing and not self.langsmith_api_key:
            problems.append("LANGSMITH_TRACING is true but LANGSMITH_API_KEY is not set")
        return problems


@lru_cache
def get_settings() -> Settings:
    return Settings()


def configure_environment(settings: Settings) -> None:
    """Export keys that LangChain / LangSmith SDKs read from os.environ."""
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    for name, secret in {
        "OPENAI_API_KEY": settings.openai_api_key,
        "GOOGLE_API_KEY": settings.google_api_key,
        "LANGSMITH_API_KEY": settings.langsmith_api_key,
    }.items():
        if secret:
            os.environ[name] = secret.get_secret_value()
    os.environ["LANGSMITH_TRACING"] = "true" if settings.langsmith_tracing else "false"
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
