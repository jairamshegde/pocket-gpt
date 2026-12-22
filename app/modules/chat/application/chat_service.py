import asyncio
import json
import logging
import time
import uuid
from contextlib import aclosing
from typing import AsyncGenerator

from app.modules.chat.domain.entities import DEFAULT_TITLE, ChatSession, ChatMessage
from app.modules.chat.domain.exceptions import ChatSessionNotFoundError
from app.modules.chat.application.ports import ChatRepositoryPort, LLMServicePort
from app.core.config import DEFAULT_USER_ID
from app.core.settings_store import load_settings
from app.core.observability import tracer
from opentelemetry.trace import Status, StatusCode

logger = logging.getLogger("pocket_gpt.chat")


class ChatService:
    def __init__(self, repo: ChatRepositoryPort, llm_svc: LLMServicePort | None = None):
        self.repo = repo
        self.llm_svc = llm_svc

    @property
    def _llm(self) -> LLMServicePort:
        if self.llm_svc is None:
            raise RuntimeError("ChatService was created without an LLM service")
        return self.llm_svc

    async def create_session(self) -> ChatSession:
        return await self.repo.create_session(str(uuid.uuid4()), DEFAULT_USER_ID)

    async def get_session(self, session_id: str) -> ChatSession:
        session = await self.repo.get_session(session_id)
        if session is None:
            raise ChatSessionNotFoundError(session_id)
        return session

    async def get_messages(self, session_id: str) -> list[ChatMessage]:
        await self.get_session(session_id)
        return await self.repo.get_messages(session_id)

    async def stream_and_save(
        self, session_id: str, user_content: str, result: dict
    ) -> AsyncGenerator[str, None]:
        provider = getattr(self._llm, "provider", "unknown")
        model_name = self._llm.model
        with tracer.start_as_current_span(
            "chat_turn", record_exception=False, set_status_on_exception=False
        ) as span:
            span.set_attribute("openinference.span.kind", "CHAIN")
            span.set_attribute("session.id", session_id)
            span.set_attribute("input.value", user_content)
            span.set_attribute("llm.provider", provider)
            span.set_attribute("llm.model_name", model_name)
            span.set_attribute("stream.stopped", False)
            accumulated: list[str] = []
            start = time.perf_counter()
            stopped = False
            try:
                inner = self._stream_and_save(session_id, user_content, result, accumulated)
                async with aclosing(inner):
                    async for chunk in inner:
                        yield chunk
            except (GeneratorExit, asyncio.CancelledError):
                stopped = True
                span.set_attribute("stream.stopped", True)
                raise
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise
            finally:
                span.set_attribute("output.value", "".join(accumulated))
                usage = getattr(self._llm, "last_usage", None) or {}
                logger.info(
                    "llm call finished",
                    extra={
                        "event": "llm_call",
                        "session_id": session_id,
                        "provider": provider,
                        "model": model_name,
                        "tokens_input": usage.get("input"),
                        "tokens_output": usage.get("output"),
                        "tokens_total": usage.get("total"),
                        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                        "stopped": stopped,
                    },
                )

    async def _stream_and_save(
        self, session_id: str, user_content: str, result: dict, accumulated: list[str]
    ) -> AsyncGenerator[str, None]:
        await self.repo.add_message(session_id, "user", user_content)
        messages = await self.repo.get_messages(session_id)
        system_prompt = load_settings()["system"]["system_prompt"]
        llm_messages = [{"role": "system", "content": system_prompt}]
        llm_messages += [{"role": m.role, "content": m.content} for m in messages]

        llm_stream = self._llm.stream_chat(llm_messages)
        async with aclosing(llm_stream):
            async for content in llm_stream:
                accumulated.append(content)
                yield json.dumps({"content": content}) + "\n"

        usage = getattr(self._llm, "last_usage", None) or {}
        if usage:
            yield json.dumps({"usage": usage}) + "\n"

        assistant_content = "".join(accumulated)
        await self.repo.add_message(
            session_id, "assistant", assistant_content,
            token_input=usage.get("input"),
            token_output=usage.get("output"),
            token_total=usage.get("total"),
        )
        # For the title: without the system prompt, or "hi" gets a title about the prompt's topic
        result["messages"] = llm_messages[1:] + [{"role": "assistant", "content": assistant_content}]

    async def get_all_sessions(self) -> list[ChatSession]:
        return await self.repo.get_all_sessions(DEFAULT_USER_ID)

    async def rename_session(self, session_id: str, title: str) -> None:
        await self.get_session(session_id)
        await self.repo.update_session_title(session_id, title)

    async def delete_session(self, session_id: str) -> None:
        await self.get_session(session_id)
        await self.repo.delete_session(session_id)

    async def update_session_title(self, session_id: str, messages: list[dict]) -> None:
        with tracer.start_as_current_span("generate_title") as span:
            span.set_attribute("openinference.span.kind", "CHAIN")
            span.set_attribute("session.id", session_id)
            title = await self._llm.generate_title(messages)
            span.set_attribute("output.value", title)
        if title.strip(" .\"'").casefold() == DEFAULT_TITLE.casefold():
            return  # no topic yet: try again after the next message
        session = await self.repo.get_session(session_id)
        if session and session.title == DEFAULT_TITLE:  # the user may have renamed it meanwhile
            await self.repo.update_session_title(session_id, title)
