"""Business rules that decide routing and escalation. Deterministic code, not model judgement."""

from __future__ import annotations

import re

from support_agent.schemas import Triage

ESCALATE = "escalate"

ALLOWED_TOOLS: dict[str, frozenset[str]] = {
    "orders": frozenset({"lookup_order", "list_orders", "search_knowledge_base", "create_ticket"}),
    "billing": frozenset(
        {
            "list_invoices",
            "lookup_order",
            "list_orders",
            "request_refund",
            "search_knowledge_base",
            "create_ticket",
        }
    ),
    "technical": frozenset({"search_knowledge_base", "get_customer", "create_ticket"}),
    "general": frozenset({"search_knowledge_base"}),
}


def route_for(triage: Triage) -> str:
    """Pick the specialist, or escalate immediately to a human for sensitive situations."""
    if triage.wants_human or triage.legal_or_safety:
        return ESCALATE
    if triage.is_complaint and triage.sentiment == "negative" and triage.urgency == "high":
        return ESCALATE
    return triage.category.value


def ticket_priority(triage: Triage) -> str:
    """Escalated tickets are never 'low': a human was asked for or the AI gave up."""
    return "high" if triage.legal_or_safety or triage.urgency == "high" else "normal"


_REFUND_CLAIM = re.compile(r"\b(refunded|processed|issued|approved|on its way)\b", re.I)


def sanitize_refund_reply(answer: str, refund_id: int, amount: float) -> str:
    """A refund can only be *requested* by the AI. Never let the reply claim otherwise."""
    if "pending" in answer.lower() and not _REFUND_CLAIM.search(answer):
        return answer
    return (
        f"I've submitted refund request #{refund_id} for ${amount:.2f}. It is now pending approval "
        "by our support team. Once it is approved, the refund goes to your original payment method "
        "and typically appears within 5 to 10 business days."
    )
