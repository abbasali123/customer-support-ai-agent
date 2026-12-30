"""`support` command-line interface."""

from __future__ import annotations

import argparse
import sys

from support_agent.config import get_settings
from support_agent.errors import SupportAgentError


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="support", description="Customer Support AI Agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("seed", help="Insert fictional demo customers/orders (only if DB is empty)")
    sub.add_parser("customers", help="List customers")
    sub.add_parser("mcp-server", help="Run the MCP tools server over stdio")

    chat = sub.add_parser("chat", help="Chat as a customer (interactive, or one-shot with -m)")
    chat.add_argument("--customer", required=True, help="customer id, e.g. C-1001")
    chat.add_argument("-m", "--message", help="send one message and exit")

    rf = sub.add_parser("refunds", help="List refund requests")
    rf.add_argument("--status", choices=["pending", "approved", "rejected"])
    for name in ("approve", "reject"):
        sp = sub.add_parser(name, help=f"{name.title()} a refund request (human decision)")
        sp.add_argument("refund_id", type=int)
        sp.add_argument("--by", default="cli-user", help="who is deciding")
    tk = sub.add_parser("tickets", help="List tickets")
    tk.add_argument("--status", choices=["open", "resolved"])
    sub.add_parser("metrics", help="Show agent performance metrics")

    args = p.parse_args(argv)
    settings = get_settings()
    if args.cmd == "mcp-server":
        from support_agent.mcp_server import main as run_mcp

        run_mcp()
        return 0
    if args.cmd == "seed":  # data only: no LLM credentials needed
        from support_agent.factory import build_session_factory
        from support_agent.seed import seed_demo_data

        with build_session_factory(settings)() as s:
            print("Seeded demo data." if seed_demo_data(s) else "Database already has data.")
        return 0
    missing = settings.missing_credentials()
    if missing:
        print(f"Missing credentials: {', '.join(missing)} (see .env.example, or DEMO_MODE=true)")
        return 2

    from support_agent.factory import build_service

    svc = build_service(settings)
    try:
        if args.cmd == "customers":
            for c in svc.list_customers():
                print(f"{c.id}  {c.name:<14} {c.tier:<9} {c.email}")
        elif args.cmd == "chat":
            conv = None
            while True:
                text = args.message or input("you> ").strip()
                if not text:
                    continue
                r = svc.chat(args.customer, text, conv)
                conv = r.conversation_id
                flag = " [ESCALATED]" if r.escalated else ""
                print(f"agent ({r.agent}){flag}> {r.reply}")
                if r.citations:
                    print("  sources:", "; ".join(r.citations))
                if args.message:
                    break
        elif args.cmd == "refunds":
            for r in svc.list_refunds(args.status):
                print(f"#{r.id} {r.status:<9} ${r.amount:<8.2f} {r.order_id} ({r.customer_id})")
        elif args.cmd in ("approve", "reject"):
            r = svc.decide_refund(args.refund_id, args.cmd == "approve", args.by)
            print(f"Refund #{r.id} -> {r.status} by {r.decided_by}")
        elif args.cmd == "tickets":
            for t in svc.list_tickets(args.status):
                esc = " ESCALATED" if t.escalated else ""
                print(f"#{t.id} {t.status:<8} {t.priority:<7}{esc} {t.subject}")
        elif args.cmd == "metrics":
            print(svc.metrics().model_dump_json(indent=2))
    except SupportAgentError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
