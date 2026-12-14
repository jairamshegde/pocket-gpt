import pytest
from opentelemetry.trace import StatusCode

from app.modules.chat.infrastructure import llm_service
from app.modules.chat.infrastructure.llm_service import OllamaLLMService, OpenAILLMService

MESSAGES = [{"role": "user", "content": "hello"}]


async def _collect(gen):
    return [chunk async for chunk in gen]


async def test_ollama_stream_emits_llm_span(span_exporter, monkeypatch):
    def fake_chat(model, messages, stream):
        yield {"message": {"content": "Hi"}}
        yield {"message": {"content": "!"}, "done": True, "prompt_eval_count": 3, "eval_count": 2}

    monkeypatch.setattr(llm_service.ollama, "chat", fake_chat)
    chunks = await _collect(OllamaLLMService().stream_chat(MESSAGES, "m1"))

    assert "".join(chunks) == "Hi!"
    (span,) = span_exporter.get_finished_spans()
    attrs = span.attributes
    assert span.name == "ollama.chat"
    assert attrs["openinference.span.kind"] == "LLM"
    assert attrs["llm.provider"] == "ollama"
    assert attrs["llm.model_name"] == "m1"
    assert attrs["llm.input_messages.0.message.role"] == "user"
    assert attrs["llm.input_messages.0.message.content"] == "hello"
    assert attrs["llm.output_messages.0.message.content"] == "Hi!"
    assert attrs["llm.token_count.prompt"] == 3
    assert attrs["llm.token_count.completion"] == 2
    assert attrs["llm.token_count.total"] == 5


async def test_ollama_error_marks_span(span_exporter, monkeypatch):
    def fake_chat(model, messages, stream):
        raise RuntimeError("down")
        yield  # pragma: no cover

    monkeypatch.setattr(llm_service.ollama, "chat", fake_chat)
    with pytest.raises(RuntimeError, match="down"):
        await _collect(OllamaLLMService().stream_chat(MESSAGES, "m1"))

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR


async def test_ollama_title_emits_llm_span(span_exporter, monkeypatch):
    monkeypatch.setattr(llm_service.ollama, "chat", lambda model, messages: {"message": {"content": " Greeting chat "}})
    title = await OllamaLLMService().generate_title(MESSAGES, "m1")

    assert title == "Greeting chat"
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "ollama.chat"
    assert span.attributes["llm.output_messages.0.message.content"] == " Greeting chat "


def test_services_expose_provider_and_model():
    assert OllamaLLMService().provider == "ollama"
    assert OllamaLLMService().model is None
    svc = OpenAILLMService("k", "http://x", "m")
    assert svc.provider == "openai"
    assert svc.model == "m"
    assert OpenAILLMService("k", "http://x", "m", provider="groq").provider == "groq"
