from pydantic import BaseModel


class SessionResponse(BaseModel):
    id: str
    title: str


class ChatRequest(BaseModel):
    content: str


class MessageSchema(BaseModel):
    role: str
    content: str
    token_input: int | None = None
    token_output: int | None = None
    token_total: int | None = None


class MessageListResponse(BaseModel):
    messages: list[MessageSchema]


class UserProfile(BaseModel):
    name: str
    email: str


class RenameSessionRequest(BaseModel):
    title: str
