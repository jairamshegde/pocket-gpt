import asyncio
import threading
from typing import AsyncGenerator

import ollama

from app.core.settings_store import load_settings


class OllamaLLMService:
    def __init__(self):
        self.last_usage: dict | None = None

    async def stream_chat(self, messages: list[dict], model: str) -> AsyncGenerator[str, None]:
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        usage_holder: dict = {}

        def _sync_stream():
            try:
                for chunk in ollama.chat(model=model, messages=messages, stream=True):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk["message"]["content"])
                    if chunk.get("done"):
                        inp = chunk.get("prompt_eval_count", 0)
                        out = chunk.get("eval_count", 0)
                        usage_holder.update({"input": inp, "output": out, "total": inp + out})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=_sync_stream, daemon=True).start()

        while True:
            content = await queue.get()
            if content is None:
                break
            yield content

        if usage_holder:
            self.last_usage = usage_holder

    async def generate_title(self, messages: list[dict], model: str) -> str:
        prompt_messages = messages + [
            {
                "role": "user",
                "content": "Summarize this conversation topic in 3 to 5 words. Reply with only the title, nothing else.",
            }
        ]
        response = await asyncio.to_thread(lambda: ollama.chat(model=model, messages=prompt_messages))
        return response["message"]["content"].strip()


class OpenAILLMService:
    def __init__(self, api_key: str, base_url: str, model: str):
        from openai import AsyncOpenAI
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self.last_usage: dict | None = None

    async def stream_chat(self, messages: list[dict], model: str) -> AsyncGenerator[str, None]:
        stream = await self._client.chat.completions.create(
            model=self._model, messages=messages, stream=True,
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

    async def generate_title(self, messages: list[dict], model: str) -> str:
        prompt_messages = messages + [
            {
                "role": "user",
                "content": "Summarize this conversation topic in 3 to 5 words. Reply with only the title, nothing else.",
            }
        ]
        response = await self._client.chat.completions.create(
            model=self._model, messages=prompt_messages
        )
        return response.choices[0].message.content.strip()


class AnthropicLLMService:
    def __init__(self, api_key: str, model: str):
        from anthropic import AsyncAnthropic
        self._client = AsyncAnthropic(api_key=api_key)
        self._model = model
        self.last_usage: dict | None = None

    def _split_messages(self, messages: list[dict]) -> tuple[str, list[dict]]:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        conv = [m for m in messages if m["role"] != "system"]
        return system, conv

    async def stream_chat(self, messages: list[dict], model: str) -> AsyncGenerator[str, None]:
        system, conv = self._split_messages(messages)
        async with self._client.messages.stream(
            model=self._model, max_tokens=4096, system=system, messages=conv
        ) as stream:
            async for text in stream.text_stream:
                yield text
            final = await stream.get_final_message()
            inp = final.usage.input_tokens
            out = final.usage.output_tokens
            self.last_usage = {"input": inp, "output": out, "total": inp + out}

    async def generate_title(self, messages: list[dict], model: str) -> str:
        system, conv = self._split_messages(messages)
        conv = conv + [
            {
                "role": "user",
                "content": "Summarize this conversation topic in 3 to 5 words. Reply with only the title, nothing else.",
            }
        ]
        response = await self._client.messages.create(
            model=self._model, max_tokens=100, system=system, messages=conv
        )
        return response.content[0].text.strip()


def get_llm_service():
    cfg = load_settings()["system"]
    if cfg["anthropic"]["enabled"]:
        return AnthropicLLMService(cfg["anthropic"]["api_key"], cfg["anthropic"]["model"])
    if cfg["openai"]["enabled"]:
        return OpenAILLMService(cfg["openai"]["api_key"], cfg["openai"]["base_url"], cfg["openai"]["model"])
    for p in cfg.get("custom_providers", []):
        if p.get("enabled"):
            return OpenAILLMService(p["api_key"], p["base_url"], p["model"])
    if cfg["ollama"]["enabled"]:
        return OllamaLLMService()
    raise RuntimeError("No LLM provider is enabled. Enable Ollama, OpenAI, or Anthropic in Settings.")
