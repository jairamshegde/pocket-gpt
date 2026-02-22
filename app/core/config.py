import os

DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://gpt_admin:password123@localhost:5433/micro_chat_gpt_db",
)

DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "gemma3:1b-it-fp16")

DEFAULT_USER_ID: str = os.getenv("DEFAULT_USER_ID", "default_user")
