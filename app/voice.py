"""Voice I/O: speech-to-text (Groq Whisper) and text-to-speech (Groq TTS).

The browser falls back to its built-in speech synthesis if server TTS is unavailable
(e.g. model terms not accepted, or rate-limited), so voice replies always work.
"""

import re
from functools import lru_cache

from app.config import get_settings

# Biases Whisper towards the vocabulary of this domain.
STT_PROMPT = (
    "Customer support call for ShopAssist, an Indian electronics store. "
    "The customer may say an email like aarav.sharma1@example.com, a customer ID like 7, "
    "an order number like 1006, or products like MacBook Air, Galaxy S24, WH-1000XM5."
)

_SPOKEN_DOT = re.compile(r"\s+dot\s+", re.I)
# "name at example.com" / "name at example dot com" -> "name@example.com"
_SPOKEN_EMAIL = re.compile(r"\b([\w.+-]+)\s+at\s+([\w-]+(?:\.[\w-]+)*\.(?:com|in|org|net|co|io))\b", re.I)


class VoiceUnavailableError(Exception):
    """Raised when the speech provider rejects or fails the request."""


@lru_cache
def _client():
    from groq import Groq

    settings = get_settings()
    if not settings.groq_api_key:
        raise VoiceUnavailableError("GROQ_API_KEY is not configured")
    return Groq(api_key=settings.groq_api_key, max_retries=1, timeout=30)


def normalize_transcript(text: str) -> str:
    """Turn spoken forms of emails into written ones so identity verification works by voice."""
    text = text.strip()
    if " at " in text.lower():
        text = _SPOKEN_DOT.sub(".", text)
        text = _SPOKEN_EMAIL.sub(lambda m: f"{m.group(1).rstrip('.')}@{m.group(2)}".lower(), text)
    return text


def transcribe(audio: bytes, filename: str = "audio.webm") -> str:
    settings = get_settings()
    try:
        result = _client().audio.transcriptions.create(
            model=settings.stt_model,
            file=(filename, audio),
            language="en",
            prompt=STT_PROMPT,
            response_format="json",
            temperature=0.0,
        )
    except VoiceUnavailableError:
        raise
    except Exception as e:  # provider errors -> clean 503 for the client
        raise VoiceUnavailableError(f"Transcription failed: {e}") from e
    return normalize_transcript(result.text)


_MD = [
    (re.compile(r"\*\*(.+?)\*\*"), r"\1"),          # bold
    (re.compile(r"`([^`]*)`"), r"\1"),               # code
    (re.compile(r"^\s*(?:[-*•]|\d+\.)\s+", re.M), ""),  # list markers
    (re.compile(r"#+\s*"), ""),                      # headings
    (re.compile(r"₹\s?"), "rupees "),
    (re.compile(r"\bRs\.?\s?", re.I), "rupees "),
]


def speakable(text: str, max_chars: int | None = None) -> str:
    """Strip markdown/symbols and cap length so the reply sounds natural when spoken."""
    max_chars = max_chars or get_settings().tts_max_chars
    for pattern, repl in _MD:
        text = pattern.sub(repl, text)
    text = re.sub(r"\s*\n+\s*", ". ", text)
    text = re.sub(r"\.\s*\.", ".", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    if len(text) > max_chars:
        cut = text[:max_chars]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        text = cut[: end + 1] if end > max_chars // 3 else cut.rsplit(" ", 1)[0] + "."
    return text


def synthesize(text: str) -> bytes:
    settings = get_settings()
    if not settings.tts_enabled:
        raise VoiceUnavailableError("Server text-to-speech is disabled")
    try:
        response = _client().audio.speech.create(
            model=settings.tts_model,
            voice=settings.tts_voice,
            input=speakable(text),
            response_format="wav",
        )
        return response.read()
    except VoiceUnavailableError:
        raise
    except Exception as e:
        raise VoiceUnavailableError(f"Speech synthesis failed: {e}") from e
