from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete as sql_delete

from app.modules.chat.infrastructure.db_models import ChatSessionORM, ChatMessageORM
from app.modules.chat.domain.entities import DEFAULT_TITLE, ChatSession, ChatMessage


def _to_session(orm: ChatSessionORM) -> ChatSession:
    return ChatSession(id=orm.id, user_id=orm.user_id, title=orm.title, created_at=orm.created_at)


def _to_message(orm: ChatMessageORM) -> ChatMessage:
    return ChatMessage(
        id=orm.id,
        session_id=orm.session_id,
        role=orm.role,
        content=orm.content,
        created_at=orm.created_at,
        token_input=orm.token_input,
        token_output=orm.token_output,
        token_total=orm.token_total,
    )


class ChatRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_session(self, session_id: str, user_id: str) -> ChatSession:
        orm = ChatSessionORM(id=session_id, user_id=user_id, title=DEFAULT_TITLE)
        self.db.add(orm)
        await self.db.commit()
        await self.db.refresh(orm)
        return _to_session(orm)

    async def get_session(self, session_id: str) -> ChatSession | None:
        result = await self.db.execute(
            select(ChatSessionORM).where(ChatSessionORM.id == session_id)
        )
        orm = result.scalar_one_or_none()
        return _to_session(orm) if orm else None

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        token_input: int | None = None,
        token_output: int | None = None,
        token_total: int | None = None,
    ) -> ChatMessage:
        orm = ChatMessageORM(
            session_id=session_id,
            role=role,
            content=content,
            token_input=token_input,
            token_output=token_output,
            token_total=token_total,
        )
        self.db.add(orm)
        await self.db.commit()
        await self.db.refresh(orm)
        return _to_message(orm)

    async def get_messages(self, session_id: str) -> list[ChatMessage]:
        result = await self.db.execute(
            select(ChatMessageORM)
            .where(ChatMessageORM.session_id == session_id)
            .order_by(ChatMessageORM.created_at)
        )
        return [_to_message(o) for o in result.scalars().all()]

    async def update_session_title(self, session_id: str, title: str) -> None:
        await self.db.execute(
            update(ChatSessionORM).where(ChatSessionORM.id == session_id).values(title=title)
        )
        await self.db.commit()

    async def delete_session(self, session_id: str) -> None:
        await self.db.execute(
            sql_delete(ChatMessageORM).where(ChatMessageORM.session_id == session_id)
        )
        await self.db.execute(sql_delete(ChatSessionORM).where(ChatSessionORM.id == session_id))
        await self.db.commit()

    async def get_all_sessions(self, user_id: str) -> list[ChatSession]:
        result = await self.db.execute(
            select(ChatSessionORM)
            .where(ChatSessionORM.user_id == user_id)
            .order_by(ChatSessionORM.created_at.desc())
        )
        return [_to_session(o) for o in result.scalars().all()]
