from typing import Optional
from pydantic import BaseModel
from app.core.config import settings


class SessionResponse(BaseModel):
    id: str
    title: str


class ChatRequest(BaseModel):
    content: str
    model: Optional[str] = settings.default_model


class MessageSchema(BaseModel):
    role: str
    content: str
    token_input: Optional[int] = None
    token_output: Optional[int] = None
    token_total: Optional[int] = None


class MessageListResponse(BaseModel):
    messages: list[MessageSchema]


class UserProfile(BaseModel):
    name: str
    email: str


class RenameSessionRequest(BaseModel):
    title: str
