"""Business tools. Every tool is scoped to ONE customer id that the model can never choose.

`Tools` holds the logic (explicit customer_id). `LocalToolBox` binds a customer and is what the
agents call in-process; the MCP server exposes the same `Tools` over the Model Context Protocol and
`McpToolBox` (mcp_client.py) is the remote counterpart with the identical interface.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from support_agent.config import Settings
from support_agent.db import (
    CustomerRow,
    InvoiceRow,
    RefundRow,
    TicketRow,
)
from support_agent.kb import KnowledgeBase
from support_agent.orders_api import OrderAPI, OrderRecord
from support_agent.schemas import ToolResult

logger = logging.getLogger(__name__)

TOOL_DOCS = {
    "search_knowledge_base": "query -> policy/FAQ passages (shipping, returns, billing, account)",
    "lookup_order": "order_id -> status, items, carrier, tracking, delivery dates",
    "list_orders": "(no args) -> this customer's recent orders",
    "get_customer": "(no args) -> this customer's profile",
    "list_invoices": "(no args) -> this customer's invoices and payment status",
    "request_refund": "order_id, amount, reason -> submits a refund REQUEST for human approval",
    "create_ticket": "subject, description, priority -> opens a ticket for the human team",
}


def _aware(dt: datetime | None) -> datetime | None:
    if dt is not None and dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


class ToolBox(Protocol):
    def call(self, tool: str, args: dict[str, Any]) -> ToolResult: ...


class Tools:
    def __init__(
        self,
        settings: Settings,
        session_factory: sessionmaker,
        kb: KnowledgeBase,
        order_api: OrderAPI,
    ) -> None:
        self.settings = settings
        self._sf = session_factory
        self._kb = kb
        self._orders = order_api

    # ---- read tools ----
    def search_knowledge_base(self, query: str) -> list[dict]:
        hits = self._kb.search(query, self.settings.kb_top_k, self.settings.kb_min_score)
        return [h.model_dump(include={"source", "section", "text"}) for h in hits]

    def _owned_order(self, customer_id: str, order_id: str) -> OrderRecord:
        order = self._orders.get_order(order_id)
        # Same message for "missing" and "someone else's": never reveal other customers' orders.
        if order is None or order.customer_id != customer_id:
            raise LookupError(f"No order '{order_id}' found on this customer's account.")
        return order

    def lookup_order(self, customer_id: str, order_id: str) -> dict:
        order = self._owned_order(customer_id, order_id)
        data = order.model_dump(mode="json")
        est = _aware(order.estimated_delivery)
        if order.status == "shipped" and est and est < datetime.now(UTC) - timedelta(days=1):
            data["delayed"] = True
        return data

    def list_orders(self, customer_id: str) -> list[dict]:
        return [
            o.model_dump(mode="json", include={"id", "status", "total", "items", "placed_at"})
            for o in self._orders.list_orders(customer_id)[:10]
        ]

    def get_customer(self, customer_id: str) -> dict:
        with self._sf() as s:
            c = s.get(CustomerRow, customer_id)
            if c is None:
                raise LookupError("Customer not found.")
            return {"id": c.id, "name": c.name, "email": c.email, "tier": c.tier}

    def list_invoices(self, customer_id: str) -> list[dict]:
        with self._sf() as s:
            rows = s.scalars(
                select(InvoiceRow)
                .where(InvoiceRow.customer_id == customer_id)
                .order_by(InvoiceRow.issued_at.desc())
                .limit(10)
            )
            return [
                {
                    "id": r.id,
                    "order_id": r.order_id,
                    "amount": r.amount,
                    "status": r.status,
                    "issued_at": r.issued_at.isoformat(),
                }
                for r in rows
            ]

    # ---- write tools ----
    def request_refund(self, customer_id: str, order_id: str, amount: float, reason: str) -> dict:
        """Create a PENDING request. Policy is enforced here, in code, not by the model."""
        order = self._owned_order(customer_id, order_id)
        if order.status != "delivered":
            raise ValueError(
                f"Order {order.id} is '{order.status}'; refunds apply only to delivered orders."
            )
        delivered = _aware(order.delivered_at)
        window = timedelta(days=self.settings.refund_window_days)
        if delivered is None or datetime.now(UTC) - delivered > window:
            raise ValueError(
                f"Order {order.id} is outside the {self.settings.refund_window_days}-day "
                "refund window."
            )
        if amount is None or amount <= 0:
            raise ValueError("Refund amount must be greater than zero.")
        with self._sf() as s:
            existing = list(
                s.scalars(
                    select(RefundRow).where(
                        RefundRow.order_id == order.id,
                        RefundRow.status.in_(["pending", "approved"]),
                    )
                )
            )
            committed = sum(r.amount for r in existing)
            if any(r.status == "pending" for r in existing):
                raise ValueError(f"A refund request for order {order.id} is already pending.")
            if amount + committed > order.total + 1e-9:
                raise ValueError(
                    f"Amount exceeds the refundable balance (${order.total - committed:.2f})."
                )
            row = RefundRow(
                customer_id=customer_id,
                order_id=order.id,
                amount=round(amount, 2),
                reason=(reason or "")[:1000],
            )
            s.add(row)
            s.commit()
            return {
                "refund_id": row.id,
                "status": "pending_approval",
                "amount": row.amount,
                "order_id": order.id,
                "note": "A human agent must approve this before any money is returned.",
            }

    def create_ticket(
        self,
        customer_id: str,
        subject: str,
        description: str = "",
        priority: str = "normal",
        category: str = "general",
        conversation_id: int | None = None,
        escalated: bool = False,
    ) -> dict:
        if not subject.strip():
            raise ValueError("Ticket subject is required.")
        with self._sf() as s:
            row = TicketRow(
                customer_id=customer_id,
                conversation_id=conversation_id,
                subject=subject.strip()[:300],
                description=description[:4000],
                category=category,
                priority=priority if priority in {"low", "normal", "high"} else "normal",
                escalated=escalated,
            )
            s.add(row)
            s.commit()
            return {"ticket_id": row.id, "status": "open", "priority": row.priority}


class LocalToolBox:
    """In-process toolbox bound to one customer (the identity comes from auth, not the model)."""

    def __init__(self, tools: Tools, customer_id: str, context: dict[str, Any] | None = None):
        self._tools = tools
        self._customer_id = customer_id
        self._context = context or {}  # conversation_id / category set by the graph

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        t, cid = self._tools, self._customer_id
        try:
            match tool:
                case "search_knowledge_base":
                    data = t.search_knowledge_base(str(args.get("query", "")))
                case "lookup_order":
                    data = t.lookup_order(cid, str(args.get("order_id", "")))
                case "list_orders":
                    data = t.list_orders(cid)
                case "get_customer":
                    data = t.get_customer(cid)
                case "list_invoices":
                    data = t.list_invoices(cid)
                case "request_refund":
                    data = t.request_refund(
                        cid,
                        str(args.get("order_id", "")),
                        args.get("amount"),
                        str(args.get("reason", "")),
                    )
                case "create_ticket":
                    data = t.create_ticket(
                        cid,
                        str(args.get("subject", "")),
                        str(args.get("description", "")),
                        str(args.get("priority", "normal")),
                        category=self._context.get("category", "general"),
                        conversation_id=self._context.get("conversation_id"),
                        escalated=bool(args.get("escalated", False)),
                    )
                case _:
                    return ToolResult(ok=False, error=f"Unknown tool '{tool}'.")
        except (LookupError, ValueError) as exc:
            return ToolResult(ok=False, error=str(exc))
        except Exception as exc:  # a broken backend must not crash the conversation
            logger.exception("tool %s failed", tool)
            return ToolResult(
                ok=False, error=f"Tool temporarily unavailable ({type(exc).__name__})."
            )
        return ToolResult(ok=True, data=data)
