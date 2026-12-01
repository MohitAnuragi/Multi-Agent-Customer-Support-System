"""Tools used by the specialist agents.

Security model: account tools never accept a customer id from the LLM. The id is read
from the graph state (`runtime.state["customer_id"]`), which is only set by the
verification step. The LLM therefore cannot access another customer's data.
"""

import json
from typing import Any

from langchain.tools import ToolRuntime, tool
from langgraph.types import interrupt

from app.db import repository as repo
from app.knowledge.retriever import get_retriever

NOT_VERIFIED = "VERIFICATION_REQUIRED: the customer is not verified. Ask them for their registered email, phone number or customer ID."


def _dump(data: Any) -> str:
    return json.dumps(data, default=str)


def _customer_id(runtime: ToolRuntime) -> int | None:
    return runtime.state.get("customer_id")


# --------------------------------------------------------------------------- #
# Product agent (public, no verification needed)
# --------------------------------------------------------------------------- #
@tool
def list_product_categories() -> str:
    """List all product categories with the number of products and the price range."""
    return _dump(repo.list_categories())


@tool
def search_products(
    query: str = "", category: str | None = None, max_price: float | None = None, in_stock_only: bool = False
) -> str:
    """Search the catalog by keywords (name, brand, features), optional category, max price (INR) and stock."""
    results = repo.search_products(query, category, max_price, in_stock_only)
    return _dump(results) if results else "No products matched. Try fewer or different keywords."


@tool
def get_product_details(product_id: int) -> str:
    """Get full details of a product: specs, price, stock and warranty."""
    product = repo.get_product(product_id)
    return _dump(product) if product else f"No product with id {product_id}."


# --------------------------------------------------------------------------- #
# Orders & shipping agent (verified customers only)
# --------------------------------------------------------------------------- #
@tool
def list_my_orders(runtime: ToolRuntime, limit: int = 5) -> str:
    """List the verified customer's most recent orders (id, date, status, total)."""
    cid = _customer_id(runtime)
    if cid is None:
        return NOT_VERIFIED
    return _dump(repo.list_orders(cid, limit)) or "No orders found."


@tool
def get_order_details(order_id: int, runtime: ToolRuntime) -> str:
    """Get items, status, totals and shipment/tracking info for one of the customer's orders."""
    cid = _customer_id(runtime)
    if cid is None:
        return NOT_VERIFIED
    order = repo.get_order(cid, order_id)
    return _dump(order) if order else f"Order {order_id} was not found on this account."


@tool
def cancel_order(order_id: int, runtime: ToolRuntime) -> str:
    """Cancel one of the customer's orders. Only works while the order is still 'processing'.
    Only call this after the customer has explicitly confirmed they want to cancel."""
    cid = _customer_id(runtime)
    if cid is None:
        return NOT_VERIFIED
    return repo.cancel_order(cid, order_id)


# --------------------------------------------------------------------------- #
# Billing & refunds agent (verified customers only)
# --------------------------------------------------------------------------- #
@tool
def get_payment_history(runtime: ToolRuntime) -> str:
    """List the customer's payments (order id, method, amount, date, status)."""
    cid = _customer_id(runtime)
    if cid is None:
        return NOT_VERIFIED
    return _dump(repo.list_payments(cid)) or "No payments found."


@tool
def check_refund_eligibility(order_id: int, runtime: ToolRuntime) -> str:
    """Check whether one of the customer's orders is eligible for a refund under the return policy."""
    cid = _customer_id(runtime)
    if cid is None:
        return NOT_VERIFIED
    return _dump(repo.refund_eligibility(cid, order_id))


@tool
def request_refund(order_id: int, reason: str, runtime: ToolRuntime) -> str:
    """Submit a refund request for an eligible order. A human support agent must approve it
    before it is processed. Requires the customer's reason for the refund."""
    cid = _customer_id(runtime)
    if cid is None:
        return NOT_VERIFIED
    eligibility = repo.refund_eligibility(cid, order_id)
    if not eligibility["eligible"]:
        return f"Refund not possible: {eligibility['reason']}"

    # Human-in-the-loop: pause the whole graph until a support agent approves/rejects.
    decision = interrupt({
        "type": "refund_approval",
        "customer_id": cid,
        "order_id": order_id,
        "amount": eligibility["amount"],
        "reason": reason,
        "days_since_delivery": eligibility["days_since_delivery"],
    })
    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
    note = decision.get("note", "") if isinstance(decision, dict) else ""

    refund_id = repo.record_refund(cid, order_id, eligibility["amount"], reason, approved, note)
    if approved:
        return (f"Refund #{refund_id} APPROVED for order {order_id}: Rs {eligibility['amount']:.2f} "
                "will reach the original payment method in 5-7 business days.")
    return f"Refund #{refund_id} for order {order_id} was REJECTED by support. Reviewer note: {note or 'none'}."


@tool
def get_refund_status(runtime: ToolRuntime) -> str:
    """List the customer's refund requests and their status."""
    cid = _customer_id(runtime)
    if cid is None:
        return NOT_VERIFIED
    return _dump(repo.list_refunds(cid)) or "No refund requests found."


# --------------------------------------------------------------------------- #
# Policy / FAQ agent (RAG)
# --------------------------------------------------------------------------- #
@tool
def search_store_policies(query: str) -> str:
    """Search the store's official policies (returns, refunds, shipping, warranty, payments, cancellation, privacy)."""
    hits = get_retriever().search(query, k=2)
    if not hits:
        return "No relevant policy found."
    return "\n\n".join(f"[{h['title']}] {h['text']}" for h in hits)


PRODUCT_TOOLS = [list_product_categories, search_products, get_product_details]
ORDER_TOOLS = [list_my_orders, get_order_details, cancel_order]
BILLING_TOOLS = [get_payment_history, check_refund_eligibility, request_refund, get_refund_status]
POLICY_TOOLS = [search_store_policies]
