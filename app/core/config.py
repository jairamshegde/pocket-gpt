from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    database_url: str = "postgresql+asyncpg://gpt_admin:password123@localhost:5433/pocket_gpt_db"
    default_model: str = "gemma3:1b-it-fp16"
    default_user_id: str = "default_user"
    default_user_name: str = "Default User"
    default_user_email: str = "user@local.host"


settings = Settings()

DATABASE_URL = settings.database_url
DEFAULT_USER_ID = settings.default_user_id
