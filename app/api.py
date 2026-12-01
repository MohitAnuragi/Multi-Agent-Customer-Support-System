"""FastAPI application.

    uvicorn app.api:app --reload
"""

import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import voice
from app.config import get_settings
from app.db import repository as repo
from app.ratelimit import rate_limit
from app.service import (
    ApprovalPendingError,
    ChatResult,
    NoPendingApprovalError,
    SupportService,
    make_checkpointer,
)


def create_service() -> SupportService:
    from app.db.seed import build_database
    from app.graph import build_graph
    from app.llm import get_llm

    settings = get_settings()
    if not Path(settings.shop_db_path).exists():
        build_database(settings.shop_db_path)
    return SupportService(build_graph(get_llm(), checkpointer=make_checkpointer(),
                                      worker_llm=get_llm(settings.worker_model)))


_service_lock = threading.Lock()


def _ensure_service() -> SupportService:
    """Create the service once. Also called lazily, because serverless runtimes
    (e.g. Vercel) may not run the ASGI lifespan startup event."""
    if not hasattr(app.state, "service"):  # tests inject their own service
        with _service_lock:
            if not hasattr(app.state, "service"):
                app.state.service = create_service()
    return app.state.service


@asynccontextmanager
async def lifespan(app: FastAPI):
    _ensure_service()
    yield


app = FastAPI(
    title="ShopAssist Multi-Agent Support API",
    description="Supervisor + specialist LangGraph agents for e-commerce customer support.",
    version="1.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000, examples=["My email is aarav.sharma1@example.com. Where is my last order?"])
    thread_id: str | None = Field(default=None, description="Omit to start a new conversation.")


class ApprovalRequest(BaseModel):
    approved: bool
    note: str = Field(default="", max_length=500)


def _service() -> SupportService:
    return _ensure_service()


STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Demo chat UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/demo/accounts")
def demo_accounts() -> list[dict]:
    """Sample customer accounts for trying the demo (synthetic data)."""
    _ensure_service()  # makes sure the demo database exists on a fresh serverless instance
    return repo.demo_accounts()


@app.post("/chat", response_model=ChatResult, dependencies=[Depends(rate_limit)])
def chat(req: ChatRequest) -> ChatResult:
    try:
        return _service().chat(req.message, req.thread_id)
    except ApprovalPendingError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/threads/{thread_id}/approval", response_model=ChatResult, dependencies=[Depends(rate_limit)])
def resolve_approval(thread_id: str, req: ApprovalRequest) -> ChatResult:
    """Human-in-the-loop endpoint for support staff to approve/reject a pending refund."""
    try:
        return _service().resolve_approval(thread_id, req.approved, req.note)
    except NoPendingApprovalError as e:
        raise HTTPException(status_code=404, detail=str(e))


AUDIO_TYPES = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "mp4", "audio/mpeg": "mp3",
               "audio/wav": "wav", "audio/x-wav": "wav", "audio/mp3": "mp3"}


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


@app.post("/voice/transcribe", dependencies=[Depends(rate_limit)])
async def transcribe_audio(request: Request) -> dict:
    """Speech-to-text. Send the recorded audio as the raw request body (e.g. audio/webm)."""
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type not in AUDIO_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported audio type '{content_type}'")
    audio = await request.body()
    if not audio:
        raise HTTPException(status_code=400, detail="Empty audio")
    if len(audio) > get_settings().max_audio_bytes:
        raise HTTPException(status_code=413, detail="Recording is too long")
    try:
        text = await run_in_threadpool(voice.transcribe, audio, f"speech.{AUDIO_TYPES[content_type]}")
    except voice.VoiceUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"text": text}


@app.post("/voice/speak", dependencies=[Depends(rate_limit)])
async def speak(req: SpeakRequest) -> Response:
    """Text-to-speech (WAV). Returns 503 if unavailable; the web UI then uses browser speech."""
    try:
        audio = await run_in_threadpool(voice.synthesize, req.text)
    except voice.VoiceUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return Response(content=audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.get("/threads/{thread_id}/history")
def history(thread_id: str) -> list[dict]:
    return _service().history(thread_id)
