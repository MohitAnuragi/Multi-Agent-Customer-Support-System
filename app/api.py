"""FastAPI application.

    uvicorn app.api:app --reload
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import get_settings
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
    return SupportService(build_graph(get_llm(), checkpointer=make_checkpointer()))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "service"):  # tests inject their own service
        app.state.service = create_service()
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
    return app.state.service


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResult)
def chat(req: ChatRequest) -> ChatResult:
    try:
        return _service().chat(req.message, req.thread_id)
    except ApprovalPendingError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/threads/{thread_id}/approval", response_model=ChatResult)
def resolve_approval(thread_id: str, req: ApprovalRequest) -> ChatResult:
    """Human-in-the-loop endpoint for support staff to approve/reject a pending refund."""
    try:
        return _service().resolve_approval(thread_id, req.approved, req.note)
    except NoPendingApprovalError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/threads/{thread_id}/history")
def history(thread_id: str) -> list[dict]:
    return _service().history(thread_id)
