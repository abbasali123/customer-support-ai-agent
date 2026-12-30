"""Model + embeddings factories (provider-agnostic)."""

from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from support_agent.config import Settings


def get_llm(settings: Settings) -> BaseChatModel:
    if settings.demo_mode:
        from support_agent.demo import DemoLLM

        return DemoLLM()  # type: ignore[return-value]
    return init_chat_model(
        settings.llm_model,
        model_provider=settings.llm_provider,
        temperature=settings.llm_temperature,
        max_retries=3,
        timeout=90,
    )


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.demo_mode:
        from support_agent.kb import HashEmbeddings

        return HashEmbeddings()
    if settings.llm_provider == "google_genai":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=settings.embedding_model)
