import json
import uuid
from typing import AsyncGenerator

from app.modules.chat.domain.entities import ChatSession, ChatMessage
from app.modules.chat.domain.exceptions import ChatSessionNotFoundError
from app.modules.chat.application.ports import ChatRepositoryPort, LLMServicePort
from app.core.config import DEFAULT_USER_ID
from app.core.settings_store import load_settings


class ChatService:
    def __init__(self, repo: ChatRepositoryPort, llm_svc: LLMServicePort):
        self.repo = repo
        self.llm_svc = llm_svc

    async def create_session(self) -> ChatSession:
        return await self.repo.create_session(str(uuid.uuid4()), DEFAULT_USER_ID)

    async def get_session(self, session_id: str) -> ChatSession:
        session = await self.repo.get_session(session_id)
        if session is None:
            raise ChatSessionNotFoundError(session_id)
        return session

    async def get_messages(self, session_id: str) -> list[ChatMessage]:
        return await self.repo.get_messages(session_id)

    async def stream_and_save(
        self, session_id: str, user_content: str, model: str, result: dict
    ) -> AsyncGenerator[str, None]:
        await self.repo.add_message(session_id, "user", user_content)
        messages = await self.repo.get_messages(session_id)
        result["is_first_exchange"] = len(messages) == 1
        system_prompt = load_settings()["system"]["system_prompt"]
        llm_messages = [{"role": "system", "content": system_prompt}]
        llm_messages += [{"role": m.role, "content": m.content} for m in messages]
        accumulated = []

        async for content in self.llm_svc.stream_chat(llm_messages, model):
            accumulated.append(content)
            yield json.dumps({"content": content}) + "\n"

        usage = getattr(self.llm_svc, "last_usage", None)
        if usage:
            yield json.dumps({"usage": usage}) + "\n"

        assistant_content = "".join(accumulated)
        await self.repo.add_message(
            session_id, "assistant", assistant_content,
            token_input=usage.get("input") if usage else None,
            token_output=usage.get("output") if usage else None,
            token_total=usage.get("total") if usage else None,
        )
        result["messages"] = llm_messages + [{"role": "assistant", "content": assistant_content}]

    async def get_all_sessions(self) -> list[ChatSession]:
        return await self.repo.get_all_sessions(DEFAULT_USER_ID)

    async def rename_session(self, session_id: str, title: str) -> None:
        await self.get_session(session_id)
        await self.repo.update_session_title(session_id, title)

    async def delete_session(self, session_id: str) -> None:
        await self.get_session(session_id)
        await self.repo.delete_session(session_id)

    async def update_session_title(self, session_id: str, messages: list[dict], model: str) -> None:
        title = await self.llm_svc.generate_title(messages, model)
        await self.repo.update_session_title(session_id, title)
