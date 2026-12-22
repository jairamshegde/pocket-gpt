from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core import settings_store
from app.modules.chat.application.chat_service import ChatService
from app.modules.chat.domain.entities import ChatMessage, ChatSession
from app.modules.chat.infrastructure.llm_service import AnthropicLLMService, OllamaLLMService, title_request
from app.main import app
from app.modules.chat.presentation import routes
from tests.test_chat_spans import FakeLLM, FakeRepo


class TitleLLM(FakeLLM):
    def __init__(self, title):
        super().__init__()
        self.reply = title

    async def generate_title(self, messages):
        return self.reply

CHAT = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ab"}]


async def test_title_messages_leave_out_the_system_prompt(monkeypatch):
    settings = {"system": {"system_prompt": "Your job is to teach Python."}}
    monkeypatch.setattr(settings_store, "_cache", settings)
    result = {}
    [_ async for _ in ChatService(FakeRepo(), FakeLLM()).stream_and_save("s1", "hi", result)]
    assert result["messages"] == CHAT


async def test_anthropic_title_request_has_no_system_prompt():
    sent = {}

    async def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(text=" Greeting ")])

    svc = AnthropicLLMService("key", "m")
    svc._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    assert await svc.generate_title(CHAT) == "Greeting"
    assert "system" not in sent
    assert sent["messages"] == title_request(CHAT)


def test_title_request_quotes_the_whole_chat_in_one_message():
    [message] = title_request([{"role": "user", "content": "use {braces}"}, {"role": "assistant", "content": "ok"}])
    assert message["role"] == "user"
    assert "<chat>\nUser: use {braces}\nAssistant: ok\n</chat>" in message["content"]


@pytest.mark.parametrize("reply", ["New Chat", "new chat.", '"New Chat"'])
async def test_chat_without_a_topic_keeps_the_default_title(reply):
    repo = FakeRepo()
    await ChatService(repo, TitleLLM(reply)).update_session_title("s1", CHAT)
    assert repo.title is None


async def test_title_never_replaces_a_renamed_chat():
    class RenamedRepo(FakeRepo):
        async def get_session(self, session_id):
            return ChatSession(id=session_id, user_id="u", title="My name for it")

    repo = RenamedRepo()
    await ChatService(repo, FakeLLM()).update_session_title("s1", CHAT)
    assert repo.title is None


@pytest.mark.parametrize("current, titled", [("New Chat", True), ("Kyoto trip", False)])
def test_only_untitled_chats_get_a_title(monkeypatch, current, titled):
    """Also on a later message: the first one may have had no topic."""
    class Repo(FakeRepo):
        async def get_session(self, session_id):
            return ChatSession(id=session_id, user_id="u", title=current)

    repo = Repo()
    repo.messages = [ChatMessage(role="user", content="hi"), ChatMessage(role="assistant", content="Hello!")]
    calls = []

    async def fake_background(session_id, messages):
        calls.append(len(messages))

    monkeypatch.setattr(routes, "_title_background", fake_background)
    app.dependency_overrides[routes.get_llm_chat_service] = lambda: ChatService(repo, FakeLLM())
    try:
        assert TestClient(app).post("/api/sessions/s1/chat", json={"content": "Kyoto?"}).status_code == 200
    finally:
        app.dependency_overrides.clear()
    assert calls == ([4] if titled else [])


async def test_ollama_titles_use_temperature_0():
    sent = {}

    def chat(**kwargs):
        sent.update(kwargs)
        return {"message": {"content": "Greeting"}}

    svc = OllamaLLMService("http://localhost:1", 5, "m", think=False)
    svc._client = SimpleNamespace(chat=chat)
    await svc.generate_title(CHAT)
    assert sent["options"] == {"temperature": 0}
