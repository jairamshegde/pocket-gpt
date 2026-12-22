import copy

import pytest
from opentelemetry.trace import StatusCode

from app.core import settings_store
from app.modules.chat.infrastructure import llm_service
from app.modules.chat.infrastructure.llm_service import OllamaLLMService, OpenAILLMService

MESSAGES = [{"role": "user", "content": "hello"}]


def _ollama(monkeypatch, fake_chat) -> OllamaLLMService:
    svc = OllamaLLMService("http://localhost:11434", 120, "m1", False)
    monkeypatch.setattr(svc._client, "chat", fake_chat)
    return svc


async def _collect(gen):
    return [chunk async for chunk in gen]


async def test_ollama_stream_emits_llm_span(span_exporter, monkeypatch):
    def fake_chat(model, messages, stream, think):
        yield {"message": {"content": "Hi"}}
        yield {"message": {"content": "!"}, "done": True, "prompt_eval_count": 3, "eval_count": 2}

    chunks = await _collect(_ollama(monkeypatch, fake_chat).stream_chat(MESSAGES))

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
    def fake_chat(model, messages, stream, think):
        raise RuntimeError("down")
        yield  # pragma: no cover

    with pytest.raises(RuntimeError, match="down"):
        await _collect(_ollama(monkeypatch, fake_chat).stream_chat(MESSAGES))

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR


async def test_ollama_title_emits_llm_span(span_exporter, monkeypatch):
    svc = _ollama(monkeypatch, lambda model, messages, think, options: {"message": {"content": " Greeting chat "}})
    title = await svc.generate_title(MESSAGES)

    assert title == "Greeting chat"
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "ollama.chat"
    assert span.attributes["llm.output_messages.0.message.content"] == " Greeting chat "


def test_services_expose_provider_and_model():
    ollama_svc = OllamaLLMService("http://localhost:11434", 120, "m1", False)
    assert ollama_svc.provider == "ollama"
    assert ollama_svc.model == "m1"
    svc = OpenAILLMService("k", "http://x", "m")
    assert svc.provider == "openai"
    assert svc.model == "m"
    assert OpenAILLMService("k", "http://x", "m", provider="groq").provider == "groq"


def test_ollama_uses_base_url_and_timeout_from_settings(monkeypatch):
    from app.core import settings_store

    cfg = copy.deepcopy(settings_store.DEFAULTS)
    cfg["system"]["ollama"].update(base_url="http://gpu-box:11434", timeout=7)
    monkeypatch.setattr(settings_store, "_cache", cfg)
    monkeypatch.setattr(llm_service, "load_settings", lambda: cfg)

    http = llm_service.get_llm_service()._client._client
    assert str(http.base_url) == "http://gpu-box:11434"
    assert http.timeout.read == 7


async def test_ollama_chats_with_model_from_settings(monkeypatch):
    cfg = copy.deepcopy(settings_store.DEFAULTS)
    cfg["system"]["ollama"]["default_model"] = "qwen3.5:4b-mlx"
    monkeypatch.setattr(llm_service, "load_settings", lambda: cfg)
    asked = []

    def fake_chat(model, messages, stream, think):
        asked.append(model)
        yield {"message": {"content": "ok"}, "done": True}

    svc = llm_service.get_llm_service()
    monkeypatch.setattr(svc._client, "chat", fake_chat)
    await _collect(svc.stream_chat(MESSAGES))
    assert asked == ["qwen3.5:4b-mlx"]


@pytest.mark.parametrize("think", [None, True])
async def test_ollama_think_setting_reaches_chat_not_title(monkeypatch, think):
    cfg = copy.deepcopy(settings_store.DEFAULTS)
    if think is not None:
        cfg["system"]["ollama"]["think"] = think
    monkeypatch.setattr(llm_service, "load_settings", lambda: cfg)
    asked = []

    def fake_chat(model, messages, think, stream=False, options=None):
        asked.append(think)
        if stream:
            return iter([{"message": {"content": "ok"}, "done": True}])
        return {"message": {"content": "Title"}}

    svc = llm_service.get_llm_service()
    monkeypatch.setattr(svc._client, "chat", fake_chat)
    await _collect(svc.stream_chat(MESSAGES))
    await svc.generate_title(MESSAGES)
    # chat follows the setting (off by default); the title never thinks, so it shows fast
    assert asked == [bool(think), False]


async def test_ollama_missing_model_explains_fix(monkeypatch):
    def fake_chat(model, messages, stream, think):
        raise llm_service.ollama.ResponseError(f"model '{model}' not found", 404)

    svc = OllamaLLMService("http://localhost:11434", 120, "gemma3:1b-it-fp16", False)
    monkeypatch.setattr(svc._client, "chat", fake_chat)
    with pytest.raises(RuntimeError) as err:
        await _collect(svc.stream_chat(MESSAGES))

    msg = str(err.value)
    assert "gemma3:1b-it-fp16" in msg
    assert "ollama pull gemma3:1b-it-fp16" in msg
    assert "Settings" in msg
    assert isinstance(err.value.__cause__, llm_service.ollama.ResponseError)  # original kept for logs


async def _ollama_error(monkeypatch, error: str, status: int) -> Exception:
    def fake_chat(model, messages, stream, think):
        raise llm_service.ollama.ResponseError(error, status)

    svc = _ollama(monkeypatch, fake_chat)
    with pytest.raises(Exception) as err:
        await _collect(svc.stream_chat(MESSAGES))
    return err.value


async def test_ollama_other_404_is_not_called_missing_model(monkeypatch):
    """A wrong base_url path also returns 404; that is not a missing model."""
    err = await _ollama_error(monkeypatch, "404 page not found", 404)
    assert isinstance(err, llm_service.ollama.ResponseError)


async def test_ollama_no_thinking_support_points_to_toggle(monkeypatch):
    err = await _ollama_error(monkeypatch, '"m1" does not support thinking', 400)
    assert "'m1' does not support thinking" in str(err)
    assert "Settings > Ollama > Thinking" in str(err)
    assert isinstance(err.__cause__, llm_service.ollama.ResponseError)


def test_ollama_services_share_one_client_per_host_and_timeout():
    a = OllamaLLMService("http://localhost:11434", 120, "m1", False)
    b = OllamaLLMService("http://localhost:11434", 120, "m2", True)
    c = OllamaLLMService("http://gpu-box:11434", 120, "m1", False)
    assert a._client is b._client  # no new connection pool per chat
    assert a._client is not c._client
