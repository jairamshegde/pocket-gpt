import logging

import pytest
from opentelemetry.trace import StatusCode

from app.core import settings_store
from app.modules.chat.application.chat_service import ChatService
from app.modules.chat.domain.entities import ChatMessage, ChatSession


class FakeRepo:
    def __init__(self):
        self.messages: list[ChatMessage] = []
        self.title = None

    async def get_session(self, session_id):
        return ChatSession(id=session_id, user_id="u")

    async def add_message(self, session_id, role, content, **tokens):
        msg = ChatMessage(role=role, content=content, session_id=session_id, **tokens)
        self.messages.append(msg)
        return msg

    async def get_messages(self, session_id):
        return list(self.messages)

    async def update_session_title(self, session_id, title):
        self.title = title


class FakeLLM:
    provider = "fake"
    model = "m1"

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.last_usage = None

    async def stream_chat(self, messages):
        if self.fail:
            raise RuntimeError("llm down")
        for chunk in ("a", "b"):
            yield chunk
        self.last_usage = {"input": 1, "output": 2, "total": 3}

    async def generate_title(self, messages):
        return "A title"


@pytest.fixture(autouse=True)
def default_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_store, "SETTINGS_FILE", tmp_path / "missing.json")
    monkeypatch.setattr(settings_store, "_cache", None)


def _span(exporter, name):
    return next(s for s in exporter.get_finished_spans() if s.name == name)


async def test_chat_turn_span_records_turn(span_exporter):
    svc = ChatService(FakeRepo(), FakeLLM())
    [_ async for _ in svc.stream_and_save("s1", "hello", {})]

    span = _span(span_exporter, "chat_turn")
    attrs = span.attributes
    assert attrs["openinference.span.kind"] == "CHAIN"
    assert attrs["session.id"] == "s1"
    assert attrs["input.value"] == "hello"
    assert attrs["output.value"] == "ab"
    assert attrs["llm.provider"] == "fake"
    assert attrs["llm.model_name"] == "m1"
    assert attrs["stream.stopped"] is False


async def test_chat_turn_span_marked_stopped_on_close(span_exporter, caplog):
    caplog.set_level(logging.ERROR)
    gen = ChatService(FakeRepo(), FakeLLM()).stream_and_save("s1", "hello", {})
    await gen.__anext__()
    await gen.aclose()

    span = _span(span_exporter, "chat_turn")
    assert span.attributes["stream.stopped"] is True
    assert span.status.status_code != StatusCode.ERROR
    assert "Failed to detach context" not in caplog.text


async def test_chat_turn_error_marks_span(span_exporter):
    svc = ChatService(FakeRepo(), FakeLLM(fail=True))
    with pytest.raises(RuntimeError):
        [_ async for _ in svc.stream_and_save("s1", "hello", {})]

    assert _span(span_exporter, "chat_turn").status.status_code == StatusCode.ERROR


async def test_generate_title_span(span_exporter):
    repo = FakeRepo()
    await ChatService(repo, FakeLLM()).update_session_title("s1", [{"role": "user", "content": "hi"}])

    span = _span(span_exporter, "generate_title")
    assert span.attributes["session.id"] == "s1"
    assert span.attributes["output.value"] == "A title"
    assert repo.title == "A title"


async def test_stop_closes_inner_llm_span_cleanly(span_exporter, caplog, monkeypatch):
    from app.modules.chat.infrastructure import llm_service

    def fake_chat(model, messages, stream, think):
        yield {"message": {"content": "a"}}
        yield {"message": {"content": "b"}, "done": True, "prompt_eval_count": 1, "eval_count": 1}

    ollama_svc = llm_service.OllamaLLMService("http://localhost:11434", 120, "m1", False)
    monkeypatch.setattr(ollama_svc._client, "chat", fake_chat)
    caplog.set_level(logging.ERROR)
    gen = ChatService(FakeRepo(), ollama_svc).stream_and_save("s1", "hi", {})
    await gen.__anext__()
    await gen.aclose()

    names = [s.name for s in span_exporter.get_finished_spans()]
    assert "ollama.chat" in names
    assert _span(span_exporter, "ollama.chat").parent.span_id == _span(span_exporter, "chat_turn").context.span_id
    assert "Failed to detach context" not in caplog.text


async def test_cancelled_stream_marked_stopped(span_exporter):
    """Starlette cancels the response task when the browser disconnects; that is a Stop too."""
    import asyncio

    class SlowLLM(FakeLLM):
        async def stream_chat(self, messages):
            yield "a"
            await asyncio.sleep(10)
            yield "b"

    first_chunk = asyncio.Event()

    async def consume():
        async for _ in ChatService(FakeRepo(), SlowLLM()).stream_and_save("s1", "hi", {}):
            first_chunk.set()

    task = asyncio.create_task(consume())
    await first_chunk.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    span = _span(span_exporter, "chat_turn")
    assert span.attributes["stream.stopped"] is True
    assert span.status.status_code != StatusCode.ERROR


async def test_service_without_llm_fails_with_clear_error():
    svc = ChatService(FakeRepo())
    with pytest.raises(RuntimeError, match="without an LLM service"):
        [_ async for _ in svc.stream_and_save("s1", "hi", {})]
    with pytest.raises(RuntimeError, match="without an LLM service"):
        await svc.update_session_title("s1", [])
