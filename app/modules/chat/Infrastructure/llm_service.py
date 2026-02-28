import asyncio
import threading
from typing import AsyncGenerator

import ollama


class OllamaLLMService:
    async def stream_chat(self, messages: list[dict], model: str) -> AsyncGenerator[str, None]:
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _sync_stream():
            try:
                for chunk in ollama.chat(model=model, messages=messages, stream=True):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk["message"]["content"])
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=_sync_stream, daemon=True).start()

        while True:
            content = await queue.get()
            if content is None:
                break
            yield content

    async def generate_title(self, messages: list[dict], model: str) -> str:
        prompt_messages = messages + [
            {
                "role": "user",
                "content": "Summarize this conversation topic in 3 to 5 words. Reply with only the title, nothing else.",
            }
        ]
        response = await asyncio.to_thread(lambda: ollama.chat(model=model, messages=prompt_messages))
        return response["message"]["content"].strip()
