from typing import Protocol, AsyncGenerator


class LLMServicePort(Protocol):
    model: str

    async def stream_chat(self, messages: list[dict]) -> AsyncGenerator[str, None]: ...
    async def generate_title(self, messages: list[dict]) -> str: ...
