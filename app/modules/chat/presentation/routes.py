from fastapi import APIRouter, Depends, Request, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.chat.Infrastructure.database import get_db
from app.modules.chat.Infrastructure.repository import ChatRepository
from app.modules.chat.Infrastructure import llm_service
from app.modules.chat.Infrastructure.tasks import update_session_title_task
from app.modules.chat.Application.chat_service import ChatService
from app.modules.chat.presentation.schemas import (
    SessionResponse,
    ChatRequest,
    MessageSchema,
    MessageListResponse,
)

router = APIRouter()


def get_chat_service(db: AsyncSession = Depends(get_db)) -> ChatService:
    return ChatService(ChatRepository(db), llm_service)


@router.post("/sessions", response_model=SessionResponse)
async def create_session(service: ChatService = Depends(get_chat_service)):
    session = await service.create_session()
    return SessionResponse(id=session.id, title=session.title)


@router.post("/sessions/{session_id}/chat")
async def chat(
    session_id: str,
    request: ChatRequest,
    raw_request: Request,
    background_tasks: BackgroundTasks,
    service: ChatService = Depends(get_chat_service),
):
    session = await service.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    result = {}

    async def generate():
        async for chunk in service.stream_and_save(session_id, request.content, request.model, result):
            if await raw_request.is_disconnected():
                break
            yield chunk
        if result.get("is_first_exchange") and result.get("messages"):
            background_tasks.add_task(update_session_title_task, session_id, result["messages"], request.model)

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@router.get("/sessions/{session_id}/messages", response_model=MessageListResponse)
async def get_messages(
    session_id: str,
    service: ChatService = Depends(get_chat_service),
):
    messages = await service.get_messages(session_id)
    return MessageListResponse(
        messages=[MessageSchema(role=m.role, content=m.content) for m in messages]
    )
