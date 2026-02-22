from app.modules.chat.Infrastructure.database import AsyncSessionLocal
from app.modules.chat.Infrastructure.repository import ChatRepository
from app.modules.chat.Infrastructure import llm_service


async def update_session_title_task(session_id: str, messages: list[dict], model: str) -> None:
    title = await llm_service.generate_title(messages, model)
    async with AsyncSessionLocal() as db:
        repo = ChatRepository(db)
        await repo.update_session_title(session_id, title)
