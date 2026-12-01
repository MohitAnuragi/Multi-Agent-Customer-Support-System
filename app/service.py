"""Thin service layer over the graph: chat turns, human approvals, persistence."""

import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app.config import get_settings


class ApprovalPendingError(Exception):
    """Raised when a new message arrives while the thread waits for human approval."""


class NoPendingApprovalError(Exception):
    pass


@dataclass
class ChatResult:
    thread_id: str
    reply: str | None
    status: str  # "ok" | "pending_approval"
    customer_id: int | None = None
    pending_approval: dict[str, Any] | None = None
    agents_used: list[str] = field(default_factory=list)


def make_checkpointer(path: str | None = None) -> SqliteSaver:
    path = path or get_settings().checkpoint_db_path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


class SupportService:
    def __init__(self, graph):
        self.graph = graph

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}

    def _pending(self, thread_id: str):
        return list(self.graph.get_state(self._config(thread_id)).interrupts)

    def chat(self, message: str, thread_id: str | None = None) -> ChatResult:
        thread_id = thread_id or str(uuid.uuid4())
        if self._pending(thread_id):
            raise ApprovalPendingError("This conversation is waiting for a support agent to review a refund.")
        before = self._message_count(thread_id)
        self.graph.invoke({"messages": [HumanMessage(content=message)]}, self._config(thread_id))
        return self._result(thread_id, before)

    def resolve_approval(self, thread_id: str, approved: bool, note: str = "") -> ChatResult:
        pending = self._pending(thread_id)
        if not pending:
            raise NoPendingApprovalError("No approval is pending for this conversation.")
        before = self._message_count(thread_id)
        decision = {"approved": approved, "note": note}
        self.graph.invoke(Command(resume={i.id: decision for i in pending}), self._config(thread_id))
        return self._result(thread_id, before)

    def history(self, thread_id: str) -> list[dict[str, str]]:
        """Customer-visible conversation (internal routing/specialist messages hidden)."""
        messages = self.graph.get_state(self._config(thread_id)).values.get("messages", [])
        out = []
        for m in messages:
            if isinstance(m, HumanMessage):
                out.append({"role": "customer", "content": m.content})
            elif isinstance(m, AIMessage) and not m.content.startswith("["):
                out.append({"role": "assistant", "content": m.content})
        return out

    # ----------------------------------------------------------------- helpers
    def _message_count(self, thread_id: str) -> int:
        return len(self.graph.get_state(self._config(thread_id)).values.get("messages", []))

    def _result(self, thread_id: str, before: int) -> ChatResult:
        snapshot = self.graph.get_state(self._config(thread_id))
        messages = snapshot.values.get("messages", [])
        new = messages[before:]
        agents = sorted({m.content[1:].split("]", 1)[0] for m in new
                         if isinstance(m, AIMessage) and m.content.startswith("[")
                         and not m.content.startswith("[supervisor]")})
        customer_id = snapshot.values.get("customer_id")
        if snapshot.interrupts:
            if snapshot.interrupts[0].value.get("type") == "refund_approval" and "billing_agent" not in agents:
                agents.append("billing_agent")  # the paused tool call belongs to the billing agent
            return ChatResult(
                thread_id=thread_id,
                reply="Your refund request has been sent to a support agent for approval. Please hold on.",
                status="pending_approval",
                customer_id=customer_id,
                pending_approval=snapshot.interrupts[0].value,
                agents_used=agents,
            )
        reply = next((m.content for m in reversed(new)
                      if isinstance(m, AIMessage) and not m.content.startswith("[")), None)
        return ChatResult(thread_id=thread_id, reply=reply, status="ok",
                          customer_id=customer_id, agents_used=agents)
