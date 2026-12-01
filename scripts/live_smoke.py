"""Live end-to-end smoke test against the real Groq model:  python -m scripts.live_smoke"""

import sqlite3
import time
from datetime import date, timedelta

from langgraph.checkpoint.memory import InMemorySaver

from app.config import get_settings
from app.db.seed import build_database
from app.graph import build_graph
from app.llm import get_llm
from app.service import SupportService

settings = get_settings()
build_database(settings.shop_db_path)
conn = sqlite3.connect(settings.shop_db_path)
cutoff = (date.today() - timedelta(days=30)).isoformat()
cid, email, oid = conn.execute(
    "SELECT c.customer_id, c.email, o.order_id FROM orders o JOIN customers c USING(customer_id) "
    "JOIN shipments s USING(order_id) WHERE o.status='delivered' AND s.delivered_date >= ? LIMIT 1", (cutoff,)
).fetchone()

service = SupportService(build_graph(get_llm(), checkpointer=InMemorySaver()))


def turn(msg, tid=None):
    t = time.time()
    r = service.chat(msg, tid)
    print(f"\nYOU: {msg}\nBOT [{r.status}, agents={r.agents_used}, cust={r.customer_id}, {time.time()-t:.1f}s]: {r.reply}")
    return r


turn("Hi! Suggest a good laptop under 70000 rupees that is in stock.")
turn("How many days do I have to return a product, and is shipping free?")
turn("Where is my last order?")
r = turn(f"My email is {email}. Show my 3 most recent orders, and what's your warranty policy?")
r = turn(f"I want a refund for order {oid}, the product stopped working.", r.thread_id)
if r.status == "pending_approval":
    print("PENDING APPROVAL:", r.pending_approval)
    r = service.resolve_approval(r.thread_id, True, "Defect confirmed")
    print(f"BOT after approval [{r.status}, agents={r.agents_used}]: {r.reply}")
turn("Show me details of order 1001", r.thread_id)
