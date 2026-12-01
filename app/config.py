"""Application settings loaded from environment variables / .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.0

    shop_db_path: str = "data/shop.db"
    checkpoint_db_path: str = "data/checkpoints.db"

    # Business rules
    return_window_days: int = 30
    # Guardrail: max specialist-agent hops the supervisor may make in one user turn
    max_agent_hops: int = 4

    # Public demo protection: max chat/approval requests per client IP per hour (0 = unlimited)
    rate_limit_per_hour: int = 0


@lru_cache
def get_settings() -> Settings:
    return Settings()
