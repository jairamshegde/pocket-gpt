from typing import Optional
from pydantic import BaseModel
from app.core.config import DEFAULT_MODEL


class SessionResponse(BaseModel):
    id: str
    title: str


class ChatRequest(BaseModel):
    content: str
    model: Optional[str] = DEFAULT_MODEL


class MessageSchema(BaseModel):
    role: str
    content: str


class MessageListResponse(BaseModel):
    messages: list[MessageSchema]
