from dataclasses import dataclass, field
from datetime import datetime

DEFAULT_TITLE = "New Chat"  # also means: no topic yet, so the chat still needs a title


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
    title: str = DEFAULT_TITLE
    created_at: datetime | None = None
    messages: list[ChatMessage] = field(default_factory=list)
