import copy

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.modules.chat.application.chat_service import ChatService
from app.modules.chat.domain.entities import ChatSession
from app.modules.chat.presentation.routes import get_chat_service, get_llm_chat_service
from tests.test_chat_spans import FakeLLM, FakeRepo, default_settings  # noqa: F401  (autouse fixture)


class ApiRepo(FakeRepo):
    """FakeRepo where only session "s1" exists."""

    async def get_session(self, session_id):
        return ChatSession(id=session_id, user_id="u") if session_id == "s1" else None

    async def create_session(self, session_id, user_id):
        return ChatSession(id=session_id, user_id=user_id)


@pytest.fixture
def client():
    app.dependency_overrides[get_chat_service] = lambda: ChatService(ApiRepo(), FakeLLM())
    app.dependency_overrides[get_llm_chat_service] = app.dependency_overrides[get_chat_service]
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_create_session_returns_201(client):
    assert client.post("/api/sessions").status_code == 201


@pytest.mark.parametrize("method, path", [
    ("GET", "/api/sessions/nope"),
    ("PATCH", "/api/sessions/nope"),
    ("DELETE", "/api/sessions/nope"),
    ("GET", "/api/sessions/nope/messages"),
    ("POST", "/api/sessions/nope/chat"),
])
def test_missing_session_returns_404(client, method, path):
    body = {"title": "t"} if method == "PATCH" else {"content": "hi"}
    resp = client.request(method, path, json=body if method in ("PATCH", "POST") else None)
    assert resp.status_code == 404
    assert resp.json() == {"detail": "Session not found: nope"}


def test_session_routes_work_with_no_llm_provider(monkeypatch):
    from app.core import settings_store
    from app.modules.chat.infrastructure.repository import ChatRepository

    cfg = copy.deepcopy(settings_store.DEFAULTS)
    cfg["system"]["ollama"]["enabled"] = False
    monkeypatch.setattr(settings_store, "_cache", cfg)

    async def fake_get_all_sessions(self, user_id):
        return [ChatSession(id="s1", user_id=user_id, title="Hi")]

    monkeypatch.setattr(ChatRepository, "get_all_sessions", fake_get_all_sessions)
    from app.modules.chat.infrastructure.database import get_db

    app.dependency_overrides[get_db] = lambda: None
    try:
        resp = TestClient(app).get("/api/sessions")
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 200
    assert resp.json() == [{"id": "s1", "title": "Hi"}]


def test_chat_with_no_llm_provider_explains_fix(monkeypatch):
    from app.core import settings_store
    from app.modules.chat.infrastructure.database import get_db

    cfg = copy.deepcopy(settings_store.DEFAULTS)
    cfg["system"]["ollama"]["enabled"] = False
    monkeypatch.setattr(settings_store, "_cache", cfg)
    app.dependency_overrides[get_db] = lambda: None
    try:
        resp = TestClient(app).post("/api/sessions/s1/chat", json={"content": "hi"})
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 503
    assert "No LLM provider is enabled" in resp.json()["detail"]
