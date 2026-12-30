from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from support_agent.api.app import create_app
from support_agent.config import Settings
from support_agent.factory import build_service

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    for key in (
        "API_KEY",
        "ADMIN_API_KEY",
        "DEMO_MODE",
        "DATABASE_URL",
        "USE_MCP",
        "ORDER_API_URL",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        demo_mode=True,
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        kb_dir=str(ROOT / "data" / "kb"),
    )


@pytest.fixture
def service(settings):
    return build_service(settings)


@pytest.fixture
def client(service) -> TestClient:
    return TestClient(create_app(service, service.settings))
