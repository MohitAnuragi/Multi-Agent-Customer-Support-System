from datetime import date, timedelta

from app.db import repository as repo


def test_find_customer_by_email_phone_and_id(db_conn):
    row = db_conn.execute("SELECT * FROM customers WHERE customer_id = 5").fetchone()
    assert repo.find_customer(f"hi, my email is {row['email'].upper()}")["customer_id"] == 5
    assert repo.find_customer(f"My email is {row['email']}. Where is my order?")["customer_id"] == 5
    assert repo.find_customer(f"call me on {row['phone'][3:]}")["customer_id"] == 5
    assert repo.find_customer("my customer id is 5")["customer_id"] == 5
    assert repo.find_customer("where is my order?") is None
    assert repo.find_customer("customer id 99999") is None


def test_search_products_is_injection_safe():
    injected = repo.search_products("headphones' OR '1'='1")
    assert injected and all(r["category"] == "Headphones" for r in injected)  # treated as plain text
    assert repo.search_products("xyzzy nothing") == []
    assert repo.extract_max_price("laptop below 70k") == 70000 and repo.extract_max_price("under Rs 9,999") == 9999
    results = repo.search_products("", category="Laptops", max_price=70000)
    assert results and all(r["category"] == "Laptops" and r["price"] <= 70000 for r in results)


def test_orders_are_scoped_to_customer(db_conn):
    other = db_conn.execute("SELECT order_id FROM orders WHERE customer_id != 1 LIMIT 1").fetchone()[0]
    assert repo.get_order(1, other) is None
    assert "not found" in repo.cancel_order(1, other)
    own = repo.list_orders(1)
    assert own and repo.get_order(1, own[0]["order_id"])["customer_id"] == 1


def test_cancel_only_processing_orders(db_conn):
    row = db_conn.execute("SELECT order_id, customer_id FROM orders WHERE status='delivered' LIMIT 1").fetchone()
    assert "can no longer be cancelled" in repo.cancel_order(row["customer_id"], row["order_id"])


def test_refund_eligibility_rules(db_conn):
    row = db_conn.execute(
        "SELECT o.order_id, o.customer_id, s.delivered_date FROM orders o JOIN shipments s USING(order_id) "
        "WHERE o.status='delivered' ORDER BY s.delivered_date DESC LIMIT 1"
    ).fetchone()
    delivered = date.fromisoformat(row["delivered_date"])
    assert repo.refund_eligibility(row["customer_id"], row["order_id"], today=delivered)["eligible"]
    late = repo.refund_eligibility(row["customer_id"], row["order_id"], today=delivered + timedelta(days=31))
    assert not late["eligible"] and "return window" in late["reason"]
    assert not repo.refund_eligibility(row["customer_id"] + 1, row["order_id"])["eligible"]


def test_policy_retriever_finds_relevant_section():
    from app.knowledge.retriever import get_retriever

    hits = get_retriever().search("how long does delivery take?")
    assert hits[0]["title"] == "Shipping and Delivery"
    assert get_retriever().search("can I return opened earphones")[0]["title"] == "Non-returnable Items"
