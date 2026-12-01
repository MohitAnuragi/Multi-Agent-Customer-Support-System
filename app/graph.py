"""Supervisor multi-agent graph.

    START -> verify -> supervisor -> (product | orders | billing | policy)_agent -> supervisor -> ... -> END

- verify:      deterministic (regex + DB) identity check; no LLM call. Guests can still ask
               product/policy questions; account agents require verification.
- supervisor:  LLM with structured output. Decides the next specialist and the exact sub-task,
               or FINISHes with the final customer-facing reply (merging specialist results).
- specialists: ReAct agents (see agents/specialists.py) run as subgraphs.
- guardrail:   at most `max_agent_hops` specialist calls per user turn.
"""

import logging
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agents.specialists import SPECIALISTS, SPECIALISTS_BY_NAME, build_specialist
from app.config import get_settings
from app.db import repository as repo

AgentName = Literal["product_agent", "orders_agent", "billing_agent", "policy_agent", "FINISH"]
AGENT_PREFIX = "[{name}] "
WRITE_TOOLS = {"request_refund", "cancel_order"}
logger = logging.getLogger(__name__)


class SupportState(MessagesState):
    customer_id: int | None
    customer_name: str | None
    hops: int  # specialist calls in the current user turn


class Route(BaseModel):
    """The supervisor's routing decision."""

    next: AgentName = Field(description="Specialist to call next, or FINISH when the customer's request is fully answered.")
    task: str = Field(default="", description="When calling a specialist: the precise sub-task for it, with all relevant details (ids, product names, reasons).")
    response: str = Field(default="", description="When FINISH: the final, friendly reply to the customer combining all specialist results.")


SUPERVISOR_PROMPT = """You are the supervisor of a customer-support team for "ShopAssist", an Indian electronics e-commerce store.
You never look up data yourself. You route work to specialists and then write the final reply.

SPECIALISTS:
{team}

CUSTOMER STATUS: {status}

HOW TO WORK:
1. Break the customer's latest message into parts. Call ONE specialist at a time with a precise `task`.
2. Specialist results appear in the conversation prefixed with their name, e.g. "[orders_agent] ...".
3. Do not call the same specialist twice for the same task. When every part is answered, choose FINISH
   and write `response`: a concise, friendly answer for the customer using ONLY facts stated by specialists.
   Never add details (specs, prices, dates, policies) that no specialist reported.
4. Account questions (orders, payments, refunds) need a verified customer. If the customer is NOT verified
   and asks about their account, FINISH and ask for their registered email, phone number or customer ID
   (an order ID is NOT enough to verify). If CUSTOMER STATUS is VERIFIED, never ask for verification again,
   even if earlier messages in the conversation did.
   If a specialist replied VERIFICATION_REQUIRED, do the same.
5. Greetings, thanks, or anything unrelated to the store: FINISH directly with a short polite reply.
6. A "SYSTEM RECORD (authoritative)" line is the true outcome of an action (e.g. refund APPROVED/REJECTED,
   order cancelled). Report exactly that outcome to the customer; it is final for this turn.
{budget}"""


ROUTER_INSTRUCTION = (
    "(Internal instruction, not from the customer) Based on the conversation above, decide the next step "
    "for the customer's latest request: either the next specialist with its task, or FINISH with the final reply."
)


def _team_description() -> str:
    return "\n".join(f"- {s.name}: {s.description}" for s in SPECIALISTS)


def _last_human_text(state: SupportState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def build_graph(llm: BaseChatModel, checkpointer=None, worker_llm: BaseChatModel | None = None):
    settings = get_settings()
    # JSON-schema mode (constrained decoding) is more reliable than forced tool-calling for routing.
    router = llm.with_structured_output(Route, method="json_schema").with_retry(stop_after_attempt=3)
    workers = {s.name: build_specialist(s, worker_llm or llm) for s in SPECIALISTS}

    # ------------------------------------------------------------------ verify
    def verify(state: SupportState) -> dict:
        update: dict = {"hops": 0}  # new user turn -> reset hop budget
        if state.get("customer_id") is None:
            customer = repo.find_customer(_last_human_text(state))
            if customer:
                update |= {"customer_id": customer["customer_id"], "customer_name": customer["name"]}
        return update

    # -------------------------------------------------------------- supervisor
    def supervisor(state: SupportState) -> Command:
        if state.get("customer_id") is not None:
            status = f"VERIFIED as {state.get('customer_name')} (customer id {state['customer_id']})."
        else:
            status = "NOT verified (guest). Product and policy questions are fine."
        remaining = settings.max_agent_hops - state.get("hops", 0)
        budget = (f"\nYou may call at most {remaining} more specialist(s) this turn."
                  if remaining > 0 else "\nSpecialist budget exhausted: you MUST choose FINISH now.")

        system = SystemMessage(SUPERVISOR_PROMPT.format(team=_team_description(), status=status, budget=budget))
        # Always end on a user-role instruction: if the history ends on an assistant message,
        # some models "continue" it instead of producing the routing JSON.
        instruction = HumanMessage(content=ROUTER_INSTRUCTION)
        try:
            decision: Route = router.invoke([system, *state["messages"], instruction])
        except Exception:  # LLM/JSON failure after retries -> degrade gracefully, never crash the chat
            logger.exception("Supervisor routing failed")
            decision = Route(next="FINISH", response=_fallback_reply(state))

        if decision.next != "FINISH" and remaining > 0:
            return Command(goto=decision.next, update={"messages": [
                AIMessage(content=f"[supervisor] Routing to {decision.next}: {decision.task}")
            ]})

        reply = decision.response.strip() or _fallback_reply(state)
        return Command(goto=END, update={"messages": [AIMessage(content=reply)]})

    # ------------------------------------------------------------- specialists
    def make_worker_node(name: str):
        spec = SPECIALISTS_BY_NAME[name]
        worker = workers[name]

        def run_worker(state: SupportState) -> dict:
            if spec.requires_verification and state.get("customer_id") is None:
                content = "VERIFICATION_REQUIRED"
            else:
                task = state["messages"][-1].content  # the supervisor's routing message
                result = worker.invoke({
                    "messages": [
                        *_recent_context(state["messages"][:-1], settings.worker_context_messages),
                        HumanMessage(content=f"Task from supervisor: {task}"),
                    ],
                    "customer_id": state.get("customer_id"),
                })
                content = result["messages"][-1].content
                # Outcomes of state-changing actions are passed on verbatim so the
                # supervisor can't misreport them (e.g. "pending" vs "approved").
                records = [m.content for m in result["messages"]
                           if isinstance(m, ToolMessage) and m.name in WRITE_TOOLS]
                if records:
                    content += "\nSYSTEM RECORD (authoritative): " + " | ".join(records)
            return {
                "messages": [AIMessage(content=AGENT_PREFIX.format(name=name) + content)],
                "hops": state.get("hops", 0) + 1,
            }

        return run_worker

    graph = StateGraph(SupportState)
    graph.add_node("verify", verify)
    graph.add_node("supervisor", supervisor, destinations=tuple(s.name for s in SPECIALISTS) + (END,))
    for spec in SPECIALISTS:
        graph.add_node(spec.name, make_worker_node(spec.name))
        graph.add_edge(spec.name, "supervisor")
    graph.add_edge(START, "verify")
    graph.add_edge("verify", "supervisor")
    return graph.compile(checkpointer=checkpointer, name="shopassist_support")


def _recent_context(messages: list, n: int) -> list:
    """Last n customer/assistant messages, skipping internal supervisor routing notes."""
    visible = [m for m in messages if not (isinstance(m, AIMessage) and m.content.startswith("[supervisor]"))]
    return visible[-n:]


def _fallback_reply(state: SupportState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage) and msg.content.startswith("[") and not msg.content.startswith("[supervisor]"):
            return msg.content.split("] ", 1)[-1]
    return "Sorry, I couldn't complete that request. Could you rephrase it?"
