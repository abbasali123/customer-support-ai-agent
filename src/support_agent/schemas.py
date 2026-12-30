"""Pydantic models: LLM structured outputs, tool results and API payloads."""

from __future__ import annotations

import json
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Category(StrEnum):
    ORDERS = "orders"
    BILLING = "billing"
    TECHNICAL = "technical"
    GENERAL = "general"


# ---------------- LLM structured outputs ----------------
class Triage(BaseModel):
    """First-pass classification of a customer message."""

    category: Category = Field(description="Which specialist should handle this.")
    is_complaint: bool = Field(description="Customer is expressing dissatisfaction.")
    sentiment: Literal["negative", "neutral", "positive"] = "neutral"
    urgency: Literal["low", "medium", "high"] = "low"
    wants_human: bool = Field(
        default=False, description="Customer explicitly asks for a person/agent/manager."
    )
    legal_or_safety: bool = Field(
        default=False, description="Mentions legal action, fraud, safety harm or data breach."
    )
    summary: str = Field(default="", description="One-sentence summary of the request.")


ToolName = Literal[
    "search_knowledge_base",
    "lookup_order",
    "list_orders",
    "get_customer",
    "list_invoices",
    "request_refund",
    "create_ticket",
]


class AgentAction(BaseModel):
    """One step of a specialist agent: call a tool OR give the final answer."""

    thought: str = Field(default="", description="Brief reasoning for this step.")
    tool: ToolName | None = Field(default=None, description="Tool to call, or null if done.")
    query: str = Field(default="", description="search_knowledge_base: the search query.")
    order_id: str = Field(default="", description="lookup_order / request_refund: order id.")
    amount: float | None = Field(default=None, description="request_refund: amount to refund.")
    reason: str = Field(default="", description="request_refund: why the refund is requested.")
    subject: str = Field(default="", description="create_ticket: short subject.")
    description: str = Field(default="", description="create_ticket: details for the human team.")
    priority: Literal["low", "normal", "high"] = "normal"
    final_answer: str = Field(
        default="", description="The reply to the customer when tool is null."
    )
    needs_human: bool = Field(
        default=False, description="Set when the request cannot be resolved safely by the AI."
    )


class MemoryUpdate(BaseModel):
    """Durable facts worth remembering about the customer for future conversations."""

    facts: list[str] = Field(
        default_factory=list,
        description="Short, durable, non-sensitive facts (preferences, recurring issues).",
    )


# ---------------- Tool plumbing ----------------
class ToolResult(BaseModel):
    ok: bool
    data: dict | list | str | None = None
    error: str | None = None

    def render(self) -> str:
        if not self.ok:
            return f"ERROR: {self.error}"
        return json.dumps(self.data, default=str, ensure_ascii=False)


class Passage(BaseModel):
    source: str
    section: str
    text: str
    score: float = 0.0

    @property
    def cite(self) -> str:
        return f"{self.source} › {self.section}"


# ---------------- API payloads ----------------
class ToolCall(BaseModel):
    tool: str
    ok: bool
    summary: str = ""


class ChatRequest(BaseModel):
    customer_id: str = Field(min_length=1, max_length=40)
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: int | None = None


class ChatResponse(BaseModel):
    conversation_id: int
    reply: str
    category: Category
    agent: str
    escalated: bool = False
    ticket_id: int | None = None
    refund_id: int | None = None
    citations: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    latency_ms: int = 0


class MessageOut(BaseModel):
    role: str
    content: str
    created_at: datetime


class ConversationOut(BaseModel):
    id: int
    customer_id: str
    messages: list[MessageOut]


class TicketOut(BaseModel):
    id: int
    customer_id: str
    conversation_id: int | None
    subject: str
    description: str
    category: str
    priority: str
    status: str
    escalated: bool
    created_at: datetime


class RefundOut(BaseModel):
    id: int
    customer_id: str
    order_id: str
    amount: float
    reason: str
    status: str
    decided_by: str | None = None
    created_at: datetime
    decided_at: datetime | None = None


class CustomerOut(BaseModel):
    id: str
    name: str
    email: str
    tier: str


class MetricsOut(BaseModel):
    total_runs: int
    resolution_rate: float  # resolved by AI with no escalation
    escalation_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_tool_calls: float
    by_category: dict[str, int]
    by_agent: dict[str, int]
    tool_usage: dict[str, int]
    tool_error_rate: float
    pending_refunds: int
    open_tickets: int
    daily: list[dict]
