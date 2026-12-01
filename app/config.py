"""Application settings loaded from environment variables / .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # env_ignore_empty: a variable set to "" on a hosting dashboard falls back to its default
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"  # supervisor (routing + final answer)
    # Specialists use a smaller model: Groq rate limits are per model, so this doubles throughput
    worker_model: str = "openai/gpt-oss-20b"
    llm_temperature: float = 0.0

    shop_db_path: str = "data/shop.db"
    checkpoint_db_path: str = "data/checkpoints.db"

    # Business rules
    return_window_days: int = 30
    # Guardrail: max specialist-agent hops the supervisor may make in one user turn
    max_agent_hops: int = 4
    # Guardrail: max LLM calls inside one specialist run (stops tool-retry loops)
    max_worker_model_calls: int = 5
    # Recent messages a specialist sees (keeps prompts small)
    worker_context_messages: int = 6

    # Voice (Groq Whisper STT + Groq TTS; browser speech synthesis is the client-side fallback)
    stt_model: str = "whisper-large-v3-turbo"
    tts_enabled: bool = True
    tts_model: str = "canopylabs/orpheus-v1-english"
    tts_voice: str = "troy"
    tts_max_chars: int = 600
    max_audio_bytes: int = 5 * 1024 * 1024  # ~5 min of compressed speech

    # Public demo protection: max chat/approval requests per client IP per hour (0 = unlimited)
    rate_limit_per_hour: int = 0


@lru_cache
def get_settings() -> Settings:
    return Settings()
