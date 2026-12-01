from langchain_core.language_models import BaseChatModel

from app.config import get_settings


def get_llm(model: str | None = None) -> BaseChatModel:
    from langchain_groq import ChatGroq

    settings = get_settings()
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    return ChatGroq(
        model=model or settings.groq_model,
        temperature=settings.llm_temperature,
        api_key=settings.groq_api_key,
        max_retries=2,
    )
