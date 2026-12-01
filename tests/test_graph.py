"""End-to-end graph tests with a scripted LLM (no API key / network needed)."""

from datetime import date, timedelta

from langchain_core.messages import AIMessage

from app.graph import Route


def tool_call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


def test_guest_product_question_routes_to_product_agent(make_service):
    service, llm = make_service([
        Route(next="product_agent", task="Find laptops under 70000"),
        tool_call("search_products", category="Laptops", max_price=70000),
        AIMessage(content="IdeaPad Slim 5 (Rs 62990) and Inspiron 14 (Rs 55990)."),
        Route(next="FINISH", response="Under Rs 70,000 we have the IdeaPad Slim 5 and the Inspiron 14."),
    ])
    result = service.chat("Suggest a laptop under 70k")
    assert result.status == "ok"
    assert result.agents_used == ["product_agent"]
    assert "IdeaPad" in result.reply
    assert result.customer_id is None
    assert not llm.script


def test_unverified_account_question_is_blocked_without_calling_agent_llm(make_service):
    service, llm = make_service([
        Route(next="orders_agent", task="Show latest order"),
        # orders agent must NOT call the LLM: verification is enforced in code
        Route(next="FINISH", response="Please share your registered email, phone or customer ID."),
    ])
    result = service.chat("Where is my order?")
    assert "email" in result.reply
    assert result.customer_id is None
    assert not llm.script


def test_verification_persists_across_turns(make_service):
    service, _ = make_service([
        Route(next="FINISH", response="Thanks, you're verified!"),
        Route(next="FINISH", response="Anything else?"),
    ])
    first = service.chat("Hi, my customer id is 7")
    assert first.customer_id == 7
    second = service.chat("thanks", thread_id=first.thread_id)
    assert second.customer_id == 7
    assert [m["role"] for m in service.history(first.thread_id)] == ["customer", "assistant"] * 2


def _refundable_order(db_conn):
    cutoff = (date.today() - timedelta(days=30)).isoformat()
    return db_conn.execute(
        "SELECT o.order_id, o.customer_id FROM orders o JOIN shipments s USING(order_id) "
        "WHERE o.status='delivered' AND s.delivered_date >= ? LIMIT 1", (cutoff,)
    ).fetchone()


def test_refund_requires_human_approval(make_service, db_conn):
    order = _refundable_order(db_conn)
    service, llm = make_service([
        Route(next="billing_agent", task=f"Refund order {order['order_id']}, reason: defective"),
        tool_call("request_refund", order_id=order["order_id"], reason="defective"),
        # --- graph pauses here for human approval ---
        AIMessage(content="Refund approved."),
        Route(next="FINISH", response="Good news: your refund was approved."),
    ])
    result = service.chat(f"My customer id is {order['customer_id']}. Refund order {order['order_id']}, it is defective.")
    assert result.status == "pending_approval"
    assert result.pending_approval["order_id"] == order["order_id"]
    assert result.agents_used == ["billing_agent"]
    assert db_conn.execute("SELECT COUNT(*) FROM refunds WHERE order_id=?", (order["order_id"],)).fetchone()[0] == 0

    # New customer messages are blocked while waiting
    import pytest

    from app.service import ApprovalPendingError
    with pytest.raises(ApprovalPendingError):
        service.chat("hello?", thread_id=result.thread_id)

    final = service.resolve_approval(result.thread_id, approved=True, note="Verified defect")
    assert final.status == "ok"
    assert "approved" in final.reply
    refund = db_conn.execute("SELECT status FROM refunds WHERE order_id=?", (order["order_id"],)).fetchone()
    assert refund["status"] == "approved"
    # the real tool outcome is forwarded verbatim to the supervisor
    messages = service.graph.get_state(service._config(result.thread_id)).values["messages"]
    assert any("SYSTEM RECORD (authoritative)" in m.content and "APPROVED" in m.content for m in messages)
    assert not llm.script


def test_hop_budget_forces_finish(make_service):
    service, _ = make_service([
        Route(next="policy_agent", task="shipping"), tool_call("search_store_policies", query="shipping"), AIMessage(content="3-7 days"),
        Route(next="policy_agent", task="shipping"), tool_call("search_store_policies", query="shipping"), AIMessage(content="3-7 days"),
        Route(next="policy_agent", task="shipping"), tool_call("search_store_policies", query="shipping"), AIMessage(content="3-7 days"),
        Route(next="policy_agent", task="shipping"), tool_call("search_store_policies", query="shipping"), AIMessage(content="3-7 days"),
        Route(next="policy_agent", task="again"),  # over budget -> ignored, falls back to last agent answer
    ])
    result = service.chat("How long is shipping?")
    assert result.reply == "3-7 days"
