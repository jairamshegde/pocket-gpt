from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ChatMessage:
    role: str
    content: str
    id: int | None = None
    session_id: str | None = None
    created_at: datetime | None = None
    token_input: int | None = None
    token_output: int | None = None
    token_total: int | None = None


@dataclass
class ChatSession:
    id: str
    user_id: str
    title: str = "New Chat"
    created_at: datetime | None = None
    messages: list[ChatMessage] = field(default_factory=list)
