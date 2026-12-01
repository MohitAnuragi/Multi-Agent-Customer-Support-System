"""Interactive terminal chat:  python -m app.cli"""

from app.api import create_service
from app.service import ApprovalPendingError


def main() -> None:
    service = create_service()
    thread_id = None
    print("ShopAssist support (type 'exit' to quit)\n"
          "Tip: verify with e.g. 'my email is aarav.sharma1@example.com'\n")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"exit", "quit"}:
            break
        if not message:
            continue
        try:
            result = service.chat(message, thread_id)
        except ApprovalPendingError as e:
            print(f"[!] {e}")
            continue
        thread_id = result.thread_id

        while result.status == "pending_approval":
            req = result.pending_approval
            print(f"\n--- SUPPORT AGENT APPROVAL NEEDED ---\n"
                  f"Refund for order {req['order_id']} | Rs {req['amount']:.2f} | "
                  f"delivered {req['days_since_delivery']} days ago | reason: {req['reason']}")
            approved = input("Approve? [y/n]: ").strip().lower().startswith("y")
            note = input("Note for customer (optional): ").strip()
            result = service.resolve_approval(thread_id, approved, note)

        print(f"Assistant: {result.reply}")
        if result.agents_used:
            print(f"   (agents: {', '.join(result.agents_used)})")
        print()


if __name__ == "__main__":
    main()
