"""Wire settings -> database, knowledge base, order API, tools, LLM -> service."""

from __future__ import annotations

from sqlalchemy.orm import sessionmaker

from support_agent.config import Settings, configure_environment, get_settings
from support_agent.db import Base, make_engine, make_session_factory
from support_agent.kb import KnowledgeBase
from support_agent.llm import get_embeddings, get_llm
from support_agent.orders_api import DbOrderAPI, HttpOrderAPI, OrderAPI
from support_agent.seed import seed_demo_data
from support_agent.service import SupportService
from support_agent.tools import Tools


def build_session_factory(settings: Settings) -> sessionmaker:
    engine = make_engine(settings.database_url)
    if settings.auto_create_tables:
        Base.metadata.create_all(engine)
    sf = make_session_factory(engine)
    if settings.demo_mode:
        with sf() as s:
            seed_demo_data(s)
    return sf


def build_tools(settings: Settings, session_factory: sessionmaker | None = None) -> Tools:
    sf = session_factory or build_session_factory(settings)
    kb = KnowledgeBase.from_dir(settings.kb_dir, get_embeddings(settings))
    order_api: OrderAPI
    if settings.order_api_url:
        key = settings.order_api_key.get_secret_value() if settings.order_api_key else None
        order_api = HttpOrderAPI(settings.order_api_url, key)
    else:
        order_api = DbOrderAPI(sf)
    return Tools(settings, sf, kb, order_api)


def build_service(settings: Settings | None = None) -> SupportService:
    settings = settings or get_settings()
    configure_environment(settings)
    sf = build_session_factory(settings)
    tools = build_tools(settings, sf)
    toolbox_factory = None
    if settings.use_mcp:
        from support_agent.mcp_client import McpToolBox

        def toolbox_factory(customer_id, context):  # noqa: F811
            return McpToolBox(customer_id, context)

    return SupportService(settings, get_llm(settings), tools, sf, toolbox_factory)
