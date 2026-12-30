"""Support service: one customer turn end to end, plus the human-side operations
(refund approval, ticket queue), persistent memory and monitoring."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from support_agent.agents.graph import ToolBoxFactory, build_graph
from support_agent.config import Settings
from support_agent.db import (
    AgentRunRow,
    ConversationRow,
    CustomerRow,
    InvoiceRow,
    MemoryRow,
    MessageRow,
    RefundRow,
    TicketRow,
)
from support_agent.errors import NotFoundError, ValidationError
from support_agent.metrics import compute_metrics
from support_agent.prompts import MEMORY_SYSTEM
from support_agent.schemas import (
    Category,
    ChatResponse,
    ConversationOut,
    CustomerOut,
    MemoryUpdate,
    MessageOut,
    MetricsOut,
    RefundOut,
    TicketOut,
)
from support_agent.tools import LocalToolBox, Tools

logger = logging.getLogger(__name__)
MAX_MEMORY_FACTS = 20
FALLBACK = (
    "I'm sorry, I'm having trouble right now. I've passed your message to our support team "
    "(ticket #{ticket_id}) and they will follow up by email."
)


def _now() -> datetime:
    return datetime.now(UTC)


class SupportService:
    def __init__(
        self,
        settings: Settings,
        llm: BaseChatModel,
        tools: Tools,
        session_factory: sessionmaker[Session],
        toolbox_factory: ToolBoxFactory | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.tools = tools
        self._sf = session_factory
        self._local: Callable[[str, dict[str, Any]], LocalToolBox] = lambda cid, ctx: LocalToolBox(
            tools, cid, ctx
        )
        self._graph = build_graph(llm, toolbox_factory or self._local, settings)

    # ---------------- customer turn ----------------
    def chat(
        self, customer_id: str, message: str, conversation_id: int | None = None
    ) -> ChatResponse:
        started = time.perf_counter()
        with self._sf() as s:
            customer = s.get(CustomerRow, customer_id)
            if customer is None:
                raise NotFoundError(f"Customer '{customer_id}' not found.")
            conv = self._conversation(s, customer_id, conversation_id)
            history = [{"role": m.role, "content": m.content} for m in conv.messages[-8:]]
            memory = [m.fact for m in self._memory_rows(s, customer_id)]
            s.add(MessageRow(conversation_id=conv.id, role="customer", content=message))
            s.commit()
            conv_id = conv.id
            cust = {"id": customer.id, "name": customer.name, "tier": customer.tier}

        try:
            state = self._graph.invoke(
                {
                    "customer_id": customer_id,
                    "conversation_id": conv_id,
                    "customer": cust,
                    "memory": memory,
                    "history": history,
                    "message": message,
                },
                config={
                    "run_name": "support_turn",
                    "tags": ["support-agent"],
                    "metadata": {"customer_id": customer_id, "conversation_id": conv_id},
                },
            )
        except Exception:
            logger.exception("agent turn failed")
            state = self._failure_state(customer_id, conv_id, message)

        latency_ms = int((time.perf_counter() - started) * 1000)
        triage = state.get("triage")
        category = triage.category if triage else Category.GENERAL
        escalated = bool(state.get("escalated"))
        calls = state.get("tool_calls", [])
        reply = state.get("reply") or FALLBACK.format(ticket_id=state.get("ticket_id") or "-")

        with self._sf() as s:
            s.add(MessageRow(conversation_id=conv_id, role="assistant", content=reply))
            s.add(
                AgentRunRow(
                    conversation_id=conv_id,
                    customer_id=customer_id,
                    category=category.value,
                    agent=state.get("agent", "error"),
                    sentiment=triage.sentiment if triage else "neutral",
                    tools=[{"tool": c.tool, "ok": c.ok} for c in calls],
                    steps=state.get("steps", len(calls)),
                    escalated=escalated,
                    resolved_by_ai=not escalated and state.get("agent") != "error",
                    latency_ms=latency_ms,
                )
            )
            s.commit()
        self._remember(customer_id, message, reply)

        return ChatResponse(
            conversation_id=conv_id,
            reply=reply,
            category=category,
            agent=state.get("agent", "error"),
            escalated=escalated,
            ticket_id=state.get("ticket_id"),
            refund_id=state.get("refund_id"),
            citations=state.get("citations", []),
            tool_calls=calls,
            latency_ms=latency_ms,
        )

    def _failure_state(self, customer_id: str, conv_id: int, message: str) -> dict:
        """Model/backend outage: never leave the customer hanging; open a ticket for humans."""
        ticket_id = None
        try:
            res = self._local(customer_id, {"conversation_id": conv_id}).call(
                "create_ticket",
                {
                    "subject": "[Escalated] AI assistant error",
                    "description": f"The assistant failed to handle: {message[:500]}",
                    "priority": "high",
                    "escalated": True,
                },
            )
            if res.ok and isinstance(res.data, dict):
                ticket_id = res.data.get("ticket_id")
        except Exception:
            logger.exception("could not create fallback ticket")
        return {
            "agent": "error",
            "escalated": True,
            "ticket_id": ticket_id,
            "reply": FALLBACK.format(ticket_id=ticket_id or "-"),
        }

    @staticmethod
    def _conversation(s: Session, customer_id: str, conversation_id: int | None) -> ConversationRow:
        if conversation_id is None:
            conv = ConversationRow(customer_id=customer_id)
            s.add(conv)
            s.flush()
            return conv
        conv = s.get(ConversationRow, conversation_id)
        if conv is None or conv.customer_id != customer_id:  # never expose others' chats
            raise NotFoundError(f"Conversation {conversation_id} not found.")
        return conv

    def get_conversation(self, conversation_id: int, customer_id: str | None = None):
        with self._sf() as s:
            conv = s.get(ConversationRow, conversation_id)
            if conv is None or (customer_id and conv.customer_id != customer_id):
                raise NotFoundError(f"Conversation {conversation_id} not found.")
            return ConversationOut(
                id=conv.id,
                customer_id=conv.customer_id,
                messages=[
                    MessageOut(role=m.role, content=m.content, created_at=m.created_at)
                    for m in conv.messages
                ],
            )

    # ---------------- memory ----------------
    @staticmethod
    def _memory_rows(s: Session, customer_id: str) -> list[MemoryRow]:
        return list(
            s.scalars(
                select(MemoryRow).where(MemoryRow.customer_id == customer_id).order_by(MemoryRow.id)
            )
        )

    def _remember(self, customer_id: str, message: str, reply: str) -> None:
        try:
            update: MemoryUpdate = self.llm.with_structured_output(MemoryUpdate).invoke(
                [
                    SystemMessage(MEMORY_SYSTEM),
                    HumanMessage(
                        f"<customer_message>\n{message}\n</customer_message>\n"
                        f"<history>\nassistant: {reply}\n</history>"
                    ),
                ]
            )
        except Exception:
            logger.warning("memory update failed", exc_info=True)
            return
        with self._sf() as s:
            rows = self._memory_rows(s, customer_id)
            known = {r.fact.lower() for r in rows}
            for fact in update.facts:
                fact = " ".join(fact.split())[:200]
                if fact and fact.lower() not in known:
                    s.add(MemoryRow(customer_id=customer_id, fact=fact))
                    known.add(fact.lower())
            s.flush()
            rows = self._memory_rows(s, customer_id)
            for old in rows[: max(0, len(rows) - MAX_MEMORY_FACTS)]:
                s.delete(old)
            s.commit()

    def get_memory(self, customer_id: str) -> list[str]:
        with self._sf() as s:
            return [r.fact for r in self._memory_rows(s, customer_id)]

    def delete_memory(self, customer_id: str) -> int:
        """Privacy: let a customer (or staff on their behalf) erase what we remember."""
        with self._sf() as s:
            rows = self._memory_rows(s, customer_id)
            for r in rows:
                s.delete(r)
            s.commit()
            return len(rows)

    # ---------------- staff: customers, tickets, refunds ----------------
    def list_customers(self) -> list[CustomerOut]:
        with self._sf() as s:
            return [
                CustomerOut(id=c.id, name=c.name, email=c.email, tier=c.tier)
                for c in s.scalars(select(CustomerRow).order_by(CustomerRow.id))
            ]

    def list_tickets(
        self, status: str | None = None, escalated: bool | None = None
    ) -> list[TicketOut]:
        with self._sf() as s:
            stmt = select(TicketRow).order_by(TicketRow.id.desc())
            if status:
                stmt = stmt.where(TicketRow.status == status)
            if escalated is not None:
                stmt = stmt.where(TicketRow.escalated.is_(escalated))
            return [TicketOut.model_validate(t, from_attributes=True) for t in s.scalars(stmt)]

    def resolve_ticket(self, ticket_id: int) -> TicketOut:
        with self._sf() as s:
            t = s.get(TicketRow, ticket_id)
            if t is None:
                raise NotFoundError(f"Ticket {ticket_id} not found.")
            t.status, t.resolved_at = "resolved", _now()
            s.commit()
            return TicketOut.model_validate(t, from_attributes=True)

    def list_refunds(self, status: str | None = None) -> list[RefundOut]:
        with self._sf() as s:
            stmt = select(RefundRow).order_by(RefundRow.id.desc())
            if status:
                stmt = stmt.where(RefundRow.status == status)
            return [RefundOut.model_validate(r, from_attributes=True) for r in s.scalars(stmt)]

    def decide_refund(self, refund_id: int, approve: bool, decided_by: str) -> RefundOut:
        """The ONLY path that moves a refund out of 'pending'. Always a human decision."""
        with self._sf() as s:
            r = s.get(RefundRow, refund_id)
            if r is None:
                raise NotFoundError(f"Refund {refund_id} not found.")
            if r.status != "pending":
                raise ValidationError(f"Refund {refund_id} is already {r.status}.")
            r.status = "approved" if approve else "rejected"
            r.decided_by, r.decided_at = decided_by[:100], _now()
            if approve:
                inv = s.scalar(select(InvoiceRow).where(InvoiceRow.order_id == r.order_id))
                if inv and r.amount >= inv.amount - 1e-9:
                    inv.status = "refunded"
            s.commit()
            return RefundOut.model_validate(r, from_attributes=True)

    # ---------------- monitoring ----------------
    def metrics(self, days: int = 30) -> MetricsOut:
        with self._sf() as s:
            return compute_metrics(s, days)
