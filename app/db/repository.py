"""Data-access layer.

Every query is parameterized (no string formatting of user/LLM input), and every
account-level query is scoped by `customer_id`, so a customer can never read or
modify another customer's data even if the LLM passes someone else's order id.
"""

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Any

from app.config import get_settings


@contextmanager
def get_conn(db_path: str | None = None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path or get_settings().shop_db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _rows(cur: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(r) for r in cur.fetchall()]


# --------------------------------------------------------------------------- #
# Customer verification
# --------------------------------------------------------------------------- #
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")  # no trailing "." from end of sentence
PHONE_RE = re.compile(r"\+?\d[\d\s-]{8,14}\d")
CUSTOMER_ID_RE = re.compile(r"\b(?:customer\s*(?:id|number|no\.?)?\s*(?:is|:|#)?\s*)(\d{1,6})\b", re.I)


def find_customer(text: str, db_path: str | None = None) -> dict[str, Any] | None:
    """Find a customer from an identifier mentioned in free text (email, phone or customer id)."""
    with get_conn(db_path) as conn:
        if m := EMAIL_RE.search(text):
            row = conn.execute(
                "SELECT customer_id, name FROM customers WHERE lower(email) = lower(?)", (m.group(),)
            ).fetchone()
            if row:
                return dict(row)
        if m := PHONE_RE.search(text):
            digits = re.sub(r"\D", "", m.group())[-10:]
            row = conn.execute(
                "SELECT customer_id, name FROM customers WHERE substr(phone, -10) = ?", (digits,)
            ).fetchone()
            if row:
                return dict(row)
        if m := CUSTOMER_ID_RE.search(text):
            row = conn.execute(
                "SELECT customer_id, name FROM customers WHERE customer_id = ?", (int(m.group(1)),)
            ).fetchone()
            if row:
                return dict(row)
    return None


# --------------------------------------------------------------------------- #
# Product catalog (public)
# --------------------------------------------------------------------------- #
def list_categories(db_path: str | None = None) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        return _rows(conn.execute(
            "SELECT category, COUNT(*) AS products, MIN(price) AS min_price, MAX(price) AS max_price "
            "FROM products GROUP BY category ORDER BY category"
        ))


def search_products(
    query: str = "",
    category: str | None = None,
    max_price: float | None = None,
    in_stock_only: bool = False,
    limit: int = 8,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    sql = "SELECT product_id, name, brand, category, price, stock FROM products WHERE 1=1"
    params: list[Any] = []
    for word in query.split():
        sql += " AND (name LIKE ? OR brand LIKE ? OR description LIKE ? OR category LIKE ?)"
        params += [f"%{word}%"] * 4
    if category:
        sql += " AND category LIKE ?"
        params.append(f"%{category}%")
    if max_price is not None:
        sql += " AND price <= ?"
        params.append(max_price)
    if in_stock_only:
        sql += " AND stock > 0"
    sql += " ORDER BY price DESC LIMIT ?"
    params.append(min(limit, 20))
    with get_conn(db_path) as conn:
        return _rows(conn.execute(sql, params))


def get_product(product_id: int, db_path: str | None = None) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM products WHERE product_id = ?", (product_id,)).fetchone()
        return dict(row) if row else None


# --------------------------------------------------------------------------- #
# Orders & shipping (customer-scoped)
# --------------------------------------------------------------------------- #
def list_orders(customer_id: int, limit: int = 5, db_path: str | None = None) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        return _rows(conn.execute(
            "SELECT order_id, order_date, status, total FROM orders "
            "WHERE customer_id = ? ORDER BY order_date DESC, order_id DESC LIMIT ?",
            (customer_id, min(limit, 20)),
        ))


def get_order(customer_id: int, order_id: int, db_path: str | None = None) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        order = conn.execute(
            "SELECT * FROM orders WHERE order_id = ? AND customer_id = ?", (order_id, customer_id)
        ).fetchone()
        if not order:
            return None
        items = _rows(conn.execute(
            "SELECT p.product_id, p.name, oi.quantity, oi.unit_price, p.warranty_months "
            "FROM order_items oi JOIN products p ON p.product_id = oi.product_id WHERE oi.order_id = ?",
            (order_id,),
        ))
        shipment = conn.execute("SELECT * FROM shipments WHERE order_id = ?", (order_id,)).fetchone()
        return {**dict(order), "items": items, "shipment": dict(shipment) if shipment else None}


def cancel_order(customer_id: int, order_id: int, db_path: str | None = None) -> str:
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT status FROM orders WHERE order_id = ? AND customer_id = ?", (order_id, customer_id)
        ).fetchone()
        if not row:
            return f"Order {order_id} was not found on this account."
        if row["status"] != "processing":
            return f"Order {order_id} is '{row['status']}' and can no longer be cancelled (only 'processing' orders can)."
        conn.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (order_id,))
        conn.execute("UPDATE payments SET status = 'refunded' WHERE order_id = ?", (order_id,))
        return f"Order {order_id} has been cancelled. Any payment will be refunded to the original method in 5-7 business days."


# --------------------------------------------------------------------------- #
# Billing & refunds (customer-scoped)
# --------------------------------------------------------------------------- #
def list_payments(customer_id: int, limit: int = 10, db_path: str | None = None) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        return _rows(conn.execute(
            "SELECT p.payment_id, p.order_id, p.method, p.amount, p.paid_at, p.status "
            "FROM payments p JOIN orders o ON o.order_id = p.order_id "
            "WHERE o.customer_id = ? ORDER BY p.paid_at DESC LIMIT ?",
            (customer_id, min(limit, 20)),
        ))


def refund_eligibility(
    customer_id: int, order_id: int, today: date | None = None, db_path: str | None = None
) -> dict[str, Any]:
    """Apply the return policy: delivered, within the return window, not already refunded."""
    today = today or date.today()
    window = get_settings().return_window_days
    order = get_order(customer_id, order_id, db_path)
    if not order:
        return {"eligible": False, "reason": f"Order {order_id} was not found on this account."}
    if order["status"] != "delivered":
        return {"eligible": False, "reason": f"Order status is '{order['status']}'; only delivered orders can be refunded."}
    with get_conn(db_path) as conn:
        existing = conn.execute(
            "SELECT status FROM refunds WHERE order_id = ? AND status = 'approved'", (order_id,)
        ).fetchone()
    if existing:
        return {"eligible": False, "reason": "A refund has already been approved for this order."}
    delivered = date.fromisoformat(order["shipment"]["delivered_date"])
    days = (today - delivered).days
    if days > window:
        return {
            "eligible": False,
            "reason": f"Delivered {days} days ago; the return window is {window} days. Warranty claims may still apply.",
        }
    return {"eligible": True, "amount": order["total"], "days_since_delivery": days, "return_window_days": window}


def record_refund(
    customer_id: int, order_id: int, amount: float, reason: str, approved: bool,
    reviewer_note: str = "", db_path: str | None = None,
) -> int:
    with get_conn(db_path) as conn:
        owner = conn.execute(
            "SELECT 1 FROM orders WHERE order_id = ? AND customer_id = ?", (order_id, customer_id)
        ).fetchone()
        if not owner:
            raise ValueError("Order does not belong to customer")
        cur = conn.execute(
            "INSERT INTO refunds (order_id, amount, reason, status, reviewer_note, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (order_id, amount, reason, "approved" if approved else "rejected", reviewer_note,
             datetime.now().isoformat(timespec="seconds")),
        )
        if approved:
            conn.execute("UPDATE payments SET status = 'refunded' WHERE order_id = ?", (order_id,))
        return cur.lastrowid


def list_refunds(customer_id: int, db_path: str | None = None) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        return _rows(conn.execute(
            "SELECT r.refund_id, r.order_id, r.amount, r.reason, r.status, r.reviewer_note, r.created_at "
            "FROM refunds r JOIN orders o ON o.order_id = r.order_id "
            "WHERE o.customer_id = ? ORDER BY r.created_at DESC",
            (customer_id,),
        ))


# --------------------------------------------------------------------------- #
# Demo helpers (public demo page)
# --------------------------------------------------------------------------- #
def demo_accounts(
    limit: int = 3, today: date | None = None, db_path: str | None = None
) -> list[dict[str, Any]]:
    """Sample customers that have an order still inside the return window (good for trying refunds)."""
    cutoff = ((today or date.today()) - timedelta(days=get_settings().return_window_days)).isoformat()
    with get_conn(db_path) as conn:
        return _rows(conn.execute(
            "SELECT c.customer_id, c.name, c.email, MAX(o.order_id) AS refundable_order_id "
            "FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
            "JOIN shipments s ON s.order_id = o.order_id "
            "WHERE o.status = 'delivered' AND s.delivered_date >= ? "
            "AND o.order_id NOT IN (SELECT order_id FROM refunds WHERE status = 'approved') "
            "GROUP BY c.customer_id ORDER BY c.customer_id LIMIT ?",
            (cutoff, limit),
        ))
