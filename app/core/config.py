from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://gpt_admin:password123@localhost:5433/micro_chat_gpt_db"
    default_model: str = "gemma3:1b-it-fp16"
    default_user_id: str = "default_user"
    default_user_name: str = "Default User"
    default_user_email: str = "user@local.host"

    class Config:
        env_file = ".env"


settings = Settings()

DATABASE_URL = settings.database_url
DEFAULT_MODEL = settings.default_model
DEFAULT_USER_ID = settings.default_user_id
DEFAULT_USER_NAME = settings.default_user_name
DEFAULT_USER_EMAIL = settings.default_user_email
