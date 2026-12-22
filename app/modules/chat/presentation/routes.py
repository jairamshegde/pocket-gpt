import json
import logging
from contextlib import aclosing

from fastapi import APIRouter, Depends, Request, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.chat.infrastructure.database import get_db, AsyncSessionLocal
from app.modules.chat.infrastructure.repository import ChatRepository
from app.modules.chat.infrastructure.llm_service import get_llm_service
from app.modules.chat.application.chat_service import ChatService
from app.modules.chat.domain.entities import DEFAULT_TITLE
from app.modules.chat.presentation.schemas import (
    SessionResponse,
    ChatRequest,
    MessageSchema,
    MessageListResponse,
    UserProfile,
    RenameSessionRequest,
)
from app.core.config import settings

logger = logging.getLogger("pocket_gpt.chat")

router = APIRouter()


def get_chat_service(db: AsyncSession = Depends(get_db)) -> ChatService:
    return ChatService(ChatRepository(db))


def get_llm_chat_service(db: AsyncSession = Depends(get_db)) -> ChatService:
    """Only the chat route needs an LLM; it fails here if no provider is enabled."""
    return ChatService(ChatRepository(db), get_llm_service())


async def _title_background(session_id: str, messages: list[dict]) -> None:
    async with AsyncSessionLocal() as db:
        svc = ChatService(ChatRepository(db), get_llm_service())
        await svc.update_session_title(session_id, messages)


@router.get("/profile", response_model=UserProfile)
async def get_profile():
    return UserProfile(name=settings.default_user_name, email=settings.default_user_email)


@router.get("/sessions", response_model=list[SessionResponse])
async def list_sessions(service: ChatService = Depends(get_chat_service)):
    sessions = await service.get_all_sessions()
    return [SessionResponse(id=s.id, title=s.title) for s in sessions]


@router.post("/sessions", response_model=SessionResponse, status_code=201)
async def create_session(service: ChatService = Depends(get_chat_service)):
    session = await service.create_session()
    return SessionResponse(id=session.id, title=session.title)


@router.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session_route(session_id: str, service: ChatService = Depends(get_chat_service)):
    session = await service.get_session(session_id)
    return SessionResponse(id=session.id, title=session.title)


@router.patch("/sessions/{session_id}", response_model=SessionResponse)
async def rename_session_route(
    session_id: str,
    request: RenameSessionRequest,
    service: ChatService = Depends(get_chat_service),
):
    await service.rename_session(session_id, request.title)
    return SessionResponse(id=session_id, title=request.title)


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session_route(session_id: str, service: ChatService = Depends(get_chat_service)):
    await service.delete_session(session_id)


@router.post("/sessions/{session_id}/chat")
async def chat(
    session_id: str,
    request: ChatRequest,
    raw_request: Request,
    background_tasks: BackgroundTasks,
    service: ChatService = Depends(get_llm_chat_service),
):
    session = await service.get_session(session_id)

    result = {}

    async def generate():
        try:
            stream = service.stream_and_save(session_id, request.content, result)
            async with aclosing(stream):
                async for chunk in stream:
                    if await raw_request.is_disconnected():
                        break
                    yield chunk
            if session.title == DEFAULT_TITLE and result.get("messages"):
                background_tasks.add_task(
                    _title_background, session_id, result["messages"]
                )
        except Exception as exc:
            logger.exception(
                "chat stream failed", extra={"event": "chat_error", "session_id": session_id}
            )
            yield json.dumps({"error": str(exc)}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@router.get("/sessions/{session_id}/messages", response_model=MessageListResponse)
async def get_messages(session_id: str, service: ChatService = Depends(get_chat_service)):
    messages = await service.get_messages(session_id)
    return MessageListResponse(
        messages=[MessageSchema.model_validate(m, from_attributes=True) for m in messages]
    )
