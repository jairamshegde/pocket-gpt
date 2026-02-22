import json
import uuid
from typing import AsyncGenerator

from app.modules.chat.domain.models import ChatSession, ChatMessage
from app.core.config import DEFAULT_USER_ID


class ChatService:
    def __init__(self, repo, llm_svc):
        self.repo = repo
        self.llm_svc = llm_svc

    async def create_session(self) -> ChatSession:
        session_id = str(uuid.uuid4())
        return await self.repo.create_session(session_id, DEFAULT_USER_ID)

    async def get_session(self, session_id: str) -> ChatSession | None:
        return await self.repo.get_session(session_id)

    async def get_messages(self, session_id: str) -> list[ChatMessage]:
        return await self.repo.get_messages(session_id)

    async def stream_and_save(
        self,
        session_id: str,
        user_content: str,
        model: str,
        result: dict,
    ) -> AsyncGenerator[str, None]:
        await self.repo.add_message(session_id, "user", user_content)
        messages = await self.repo.get_messages(session_id)
        result["is_first_exchange"] = len(messages) == 1

        llm_messages = [{"role": m.role, "content": m.content} for m in messages]
        accumulated = []

        async for content in self.llm_svc.stream_chat(llm_messages, model):
            accumulated.append(content)
            yield json.dumps({"content": content}) + "\n"

        assistant_content = "".join(accumulated)
        await self.repo.add_message(session_id, "assistant", assistant_content)
        result["messages"] = llm_messages + [{"role": "assistant", "content": assistant_content}]
