"""Specialist (worker) agents. Each one is a ReAct agent with a narrow toolset and prompt."""

from dataclasses import dataclass
from datetime import date
from typing import NotRequired

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models import BaseChatModel

from app.config import get_settings
from app.tools.shop_tools import BILLING_TOOLS, ORDER_TOOLS, POLICY_TOOLS, PRODUCT_TOOLS


class WorkerState(AgentState):
    """Agent state + the verified customer id (set by the graph, never by the LLM)."""

    customer_id: NotRequired[int | None]


COMMON_RULES = """
RULES:
- Only answer the part of the request that belongs to your specialty; other specialists handle the rest.
- Use your tools to get facts. Never invent order ids, prices, dates, tracking numbers or policies.
- Describe products ONLY with details present in tool results (name, brand, price, stock, warranty,
  description). Do not add specs such as drivers, chips, battery or connectivity unless the tool returned them.
- Identity verification is handled by the system, not by you. Never ask for an email, phone number or
  customer ID. If a tool returns VERIFICATION_REQUIRED, reply exactly: "VERIFICATION_REQUIRED".
- Be concise and factual; your answer is passed to a supervisor who writes the final reply.
- Prices are in Indian Rupees (Rs). Today's date is {today}.
"""


@dataclass(frozen=True)
class SpecialistSpec:
    name: str
    description: str  # shown to the supervisor for routing
    prompt: str
    tools: list
    requires_verification: bool


SPECIALISTS: list[SpecialistSpec] = [
    SpecialistSpec(
        name="product_agent",
        description="Product catalog: search products, compare specs/prices, stock availability, warranty length, recommendations.",
        prompt="You are the Product Specialist of an electronics store. Help customers find and compare products and recommend options that fit their needs and budget.",
        tools=PRODUCT_TOOLS,
        requires_verification=False,
    ),
    SpecialistSpec(
        name="orders_agent",
        description="Customer's orders: order history, order details/items, delivery status, shipment tracking, cancelling processing orders. Needs a verified customer.",
        prompt="You are the Orders & Shipping Specialist. Look up the verified customer's orders, track shipments and cancel orders that are still processing (only after explicit customer confirmation).",
        tools=ORDER_TOOLS,
        requires_verification=True,
    ),
    SpecialistSpec(
        name="billing_agent",
        description="Customer's payments and refunds: payment history, refund eligibility, submitting refund requests (human-approved), refund status. Needs a verified customer.",
        prompt="You are the Billing & Refunds Specialist. Check payments, check refund eligibility before requesting a refund, and submit refund requests with the customer's reason. If the customer did not give a reason, ask for it instead of inventing one.",
        tools=BILLING_TOOLS,
        requires_verification=True,
    ),
    SpecialistSpec(
        name="policy_agent",
        description="Store policies & FAQs: return/refund policy, shipping times and charges, warranty, payment methods/EMI, cancellation rules, support hours.",
        prompt="You are the Policy & FAQ Specialist. Answer strictly from the store policy search results and mention which policy you used. If the policies don't cover it, say so.",
        tools=POLICY_TOOLS,
        requires_verification=False,
    ),
]

SPECIALISTS_BY_NAME = {s.name: s for s in SPECIALISTS}


def build_specialist(spec: SpecialistSpec, llm: BaseChatModel):
    return create_agent(
        llm,
        tools=spec.tools,
        system_prompt=spec.prompt + COMMON_RULES.format(today=date.today().isoformat()),
        state_schema=WorkerState,
        # Stops runaway tool-retry loops (each loop iteration costs a full LLM call)
        middleware=[ModelCallLimitMiddleware(run_limit=get_settings().max_worker_model_calls, exit_behavior="end")],
        name=spec.name,
    )
