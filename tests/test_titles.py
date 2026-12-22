from types import SimpleNamespace

from app.core import settings_store
from app.modules.chat.application.chat_service import ChatService
from app.modules.chat.infrastructure.llm_service import TITLE_PROMPT, AnthropicLLMService
from tests.test_chat_spans import FakeLLM, FakeRepo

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
    assert sent["messages"] == CHAT + [TITLE_PROMPT]
