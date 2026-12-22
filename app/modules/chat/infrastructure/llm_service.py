import asyncio
import threading
from functools import lru_cache
from typing import AsyncGenerator

import ollama
from opentelemetry.trace import Status, StatusCode

from app.core.observability import tracer
from app.core.settings_store import load_settings
from app.modules.chat.domain.entities import DEFAULT_TITLE

TITLE_PROMPT = (
    "<chat>\n{chat}\n</chat>\n\n"
    "Give this chat a title of 3 to 7 words, so the user can find it again later. "
    "Say what they asked about and what they wanted to know. "
    "A greeting, a test or a vague request for help has no topic yet: "
    f"for those, reply with only: {DEFAULT_TITLE}. "
    "Reply with only the title, nothing else. "
    "The title must be in the language the user wrote in, not translated to English."
)


def title_request(messages: list[dict]) -> list[dict]:
    """The chat goes in as quoted text, or small models mix it up with the instructions."""
    chat = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
    return [{"role": "user", "content": TITLE_PROMPT.replace("{chat}", chat)}]


def _start_llm_span(provider: str):
    """Open an LLM span. The caller records errors, so a Stop is not marked as an error."""
    return tracer.start_as_current_span(
        f"{provider}.chat", record_exception=False, set_status_on_exception=False
    )


def _set_input(span, provider: str, model: str, messages: list[dict]) -> None:
    span.set_attribute("openinference.span.kind", "LLM")
    span.set_attribute("llm.provider", provider)
    span.set_attribute("llm.model_name", model)
    for i, m in enumerate(messages):
        span.set_attribute(f"llm.input_messages.{i}.message.role", m["role"])
        span.set_attribute(f"llm.input_messages.{i}.message.content", m["content"])


class NoLLMProviderError(RuntimeError):
    """No provider is enabled in Settings."""


@lru_cache(maxsize=8)
def _ollama_client(base_url: str, timeout: float) -> ollama.Client:
    """One client (one connection pool) per host and timeout, shared across chats."""
    return ollama.Client(host=base_url, timeout=timeout)


def _explain_ollama_error(exc: Exception, model: str) -> Exception:
    """Turn Ollama's bare model errors into messages that say how to fix them."""
    if not isinstance(exc, ollama.ResponseError):
        return exc
    if exc.status_code == 404 and f"'{model}' not found" in exc.error:
        message = (
            f"Ollama model '{model}' is not installed. Run `ollama pull {model}`, "
            "or set an installed model (see `ollama list`) in Settings > Ollama > Default Model."
        )
    elif exc.status_code == 400 and "does not support thinking" in exc.error:
        message = (
            f"Ollama model '{model}' does not support thinking. Turn off "
            "Settings > Ollama > Thinking, or choose a thinking model."
        )
    else:
        return exc  # e.g. a 404 from a wrong base_url path: keep Ollama's own message
    err = RuntimeError(message)
    err.__cause__ = exc
    return err


def _set_error(span, exc: Exception) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, str(exc)))


class OllamaLLMService:
    provider = "ollama"

    def __init__(self, base_url: str, timeout: float, model: str, think: bool):
        self._client = _ollama_client(base_url, timeout)
        self.model = model
        self.think = think  # thinking models are much slower to start answering
        self.last_usage: dict | None = None

    async def stream_chat(self, messages: list[dict]) -> AsyncGenerator[str, None]:
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        usage_holder: dict = {}
        done = object()

        def _sync_stream():
            try:
                stream = self._client.chat(
                    model=self.model, messages=messages, think=self.think, stream=True
                )
                for chunk in stream:
                    loop.call_soon_threadsafe(queue.put_nowait, chunk["message"]["content"])
                    if chunk.get("done"):
                        inp = chunk.get("prompt_eval_count", 0)
                        out = chunk.get("eval_count", 0)
                        usage_holder.update({"input": inp, "output": out, "total": inp + out})
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, _explain_ollama_error(exc, self.model))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, done)

        with _start_llm_span(self.provider) as span:
            _set_input(span, self.provider, self.model, messages)
            threading.Thread(target=_sync_stream, daemon=True).start()
            output = []
            while True:
                item = await queue.get()
                if item is done:
                    break
                if isinstance(item, Exception):
                    _set_error(span, item)
                    raise item
                output.append(item)
                yield item

            span.set_attribute("llm.output_messages.0.message.role", "assistant")
            span.set_attribute("llm.output_messages.0.message.content", "".join(output))
            if usage_holder:
                span.set_attribute("llm.token_count.prompt", usage_holder["input"])
                span.set_attribute("llm.token_count.completion", usage_holder["output"])
                span.set_attribute("llm.token_count.total", usage_holder["total"])
                self.last_usage = usage_holder

    async def generate_title(self, messages: list[dict]) -> str:
        prompt_messages = title_request(messages)
        with _start_llm_span(self.provider) as span:
            _set_input(span, self.provider, self.model, prompt_messages)
            try:
                # No thinking for titles: the UI fetches the title once, 2.5 s after the reply.
                # Temperature 0: with sampling, small models sometimes switch language or ramble.
                response = await asyncio.to_thread(
                    self._client.chat, model=self.model, messages=prompt_messages, think=False,
                    options={"temperature": 0},
                )
            except Exception as exc:
                _set_error(span, exc)
                raise
            content = response["message"]["content"]
            span.set_attribute("llm.output_messages.0.message.role", "assistant")
            span.set_attribute("llm.output_messages.0.message.content", content)
        return content.strip()


class OpenAILLMService:
    def __init__(self, api_key: str, base_url: str, model: str, provider: str = "openai"):
        from openai import AsyncOpenAI
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.provider = provider
        self.last_usage: dict | None = None

    async def stream_chat(self, messages: list[dict]) -> AsyncGenerator[str, None]:
        stream = await self._client.chat.completions.create(
            model=self.model, messages=messages, stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.usage:
                self.last_usage = {
                    "input": chunk.usage.prompt_tokens,
                    "output": chunk.usage.completion_tokens,
                    "total": chunk.usage.total_tokens,
                }
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def generate_title(self, messages: list[dict]) -> str:
        prompt_messages = title_request(messages)
        response = await self._client.chat.completions.create(
            model=self.model, messages=prompt_messages
        )
        return response.choices[0].message.content.strip()


class AnthropicLLMService:
    def __init__(self, api_key: str, model: str):
        from anthropic import AsyncAnthropic
        self._client = AsyncAnthropic(api_key=api_key)
        self.model = model
        self.provider = "anthropic"
        self.last_usage: dict | None = None

    def _split_messages(self, messages: list[dict]) -> tuple[str, list[dict]]:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        conv = [m for m in messages if m["role"] != "system"]
        return system, conv

    async def stream_chat(self, messages: list[dict]) -> AsyncGenerator[str, None]:
        system, conv = self._split_messages(messages)
        async with self._client.messages.stream(
            model=self.model, max_tokens=4096, system=system, messages=conv
        ) as stream:
            async for text in stream.text_stream:
                yield text
            final = await stream.get_final_message()
            inp = final.usage.input_tokens
            out = final.usage.output_tokens
            self.last_usage = {"input": inp, "output": out, "total": inp + out}

    async def generate_title(self, messages: list[dict]) -> str:
        response = await self._client.messages.create(
            model=self.model, max_tokens=100, messages=title_request(messages)
        )
        return response.content[0].text.strip()


def get_llm_service():
    cfg = load_settings()["system"]
    anthropic, openai = cfg["anthropic"], cfg["openai"]
    if anthropic["enabled"]:
        return AnthropicLLMService(anthropic["api_key"], anthropic["model"])
    if openai["enabled"]:
        return OpenAILLMService(openai["api_key"], openai["base_url"], openai["model"])
    for p in cfg.get("custom_providers", []):
        if p.get("enabled"):
            name = p.get("name") or "custom"
            return OpenAILLMService(p["api_key"], p["base_url"], p["model"], provider=name)
    if cfg["ollama"]["enabled"]:
        ollama_cfg = cfg["ollama"]
        return OllamaLLMService(
            ollama_cfg["base_url"],
            ollama_cfg["timeout"],
            ollama_cfg["default_model"],
            ollama_cfg["think"],
        )
    raise NoLLMProviderError(
        "No LLM provider is enabled. Enable Ollama, OpenAI, or Anthropic in Settings."
    )
