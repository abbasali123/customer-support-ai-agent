"""LangGraph workflow for one customer turn.

    START -> triage --(policy)--> orders | billing | technical | general --> finalize -> END
                         \\--> escalate (human handoff) -------------------/

Specialists run a bounded tool loop (structured-output actions). Safety rules - tool scoping,
refund policy, escalation triggers, wording of refund replies - are enforced in code.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from support_agent.agents.policy import (
    ALLOWED_TOOLS,
    ESCALATE,
    route_for,
    sanitize_refund_reply,
    ticket_priority,
)
from support_agent.config import Settings
from support_agent.prompts import ROLES, SPECIALIST_COMMON, TRIAGE_SYSTEM
from support_agent.schemas import AgentAction, ToolCall, Triage
from support_agent.tools import TOOL_DOCS, ToolBox

logger = logging.getLogger(__name__)

ToolBoxFactory = Callable[[str, dict[str, Any]], ToolBox]
HANDOFF = (
    "I'm connecting you with a member of our support team who can help with this. "
    "I've opened ticket #{ticket_id} with the details so you won't need to repeat yourself. "
    "You can expect a reply by email."
)


class TurnState(TypedDict, total=False):
    customer_id: str
    conversation_id: int
    customer: dict
    memory: list[str]
    history: list[dict]
    message: str
    triage: Triage
    route: str
    agent: str
    observations: list[dict]
    tool_calls: list[ToolCall]
    steps: int
    answer: str
    needs_human: bool
    escalated: bool
    ticket_id: int | None
    refund_id: int | None
    citations: list[str]
    reply: str


def summarize_result(result: Any) -> str:
    """Short human-readable description of a tool result for the UI and logs."""
    if not result.ok:
        return str(result.error)[:140]
    data = result.data
    if isinstance(data, list):
        return f"{len(data)} result(s)"
    if isinstance(data, dict):
        keys = ("id", "ticket_id", "refund_id", "status", "carrier", "amount", "name")
        parts = [
            f"{k}={data[k]}" for k in keys if k in data and not isinstance(data[k], list | dict)
        ]
        return ", ".join(parts[:4]) or "ok"
    return "ok"


def _history_text(history: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:]) or "(none)"


def _action_args(a: AgentAction) -> dict[str, Any]:
    return {
        "query": a.query or a.thought,
        "order_id": a.order_id,
        "amount": a.amount,
        "reason": a.reason,
        "subject": a.subject,
        "description": a.description,
        "priority": a.priority,
    }


def _specialist_prompt(agent: str, state: TurnState) -> str:
    tools = "\n".join(f"- {t}: {TOOL_DOCS[t]}" for t in sorted(ALLOWED_TOOLS[agent]))
    cust = state.get("customer", {})
    memory = "\n".join(f"- {m}" for m in state.get("memory", [])) or "(nothing yet)"
    return (
        SPECIALIST_COMMON.format(role=ROLES[agent], tools=tools)
        + f"\n\nCUSTOMER: {cust.get('name', 'unknown')} (tier: {cust.get('tier', 'standard')})"
        + f"\nWHAT WE REMEMBER ABOUT THEM:\n{memory}"
    )


def build_graph(
    llm: BaseChatModel, toolbox_factory: ToolBoxFactory, settings: Settings
) -> CompiledStateGraph:
    triage_llm = llm.with_structured_output(Triage)
    action_llm = llm.with_structured_output(AgentAction)

    def triage(state: TurnState) -> dict:
        result: Triage = triage_llm.invoke(
            [
                SystemMessage(TRIAGE_SYSTEM),
                HumanMessage(
                    f"<history>\n{_history_text(state.get('history', []))}\n</history>\n"
                    f"<customer_message>\n{state['message']}\n</customer_message>"
                ),
            ]
        )
        return {"triage": result, "route": route_for(result)}

    def route(state: TurnState) -> str:
        return state["route"]

    def specialist(agent: str):
        def run(state: TurnState) -> dict:
            toolbox = toolbox_factory(
                state["customer_id"],
                {
                    "category": state["triage"].category.value,
                    "conversation_id": state.get("conversation_id"),
                },
            )
            observations: list[dict] = []
            calls: list[ToolCall] = []
            system = _specialist_prompt(agent, state)
            answer, needs_human = "", False
            for _ in range(settings.max_agent_steps):
                obs_text = (
                    "\n".join(
                        f"[{i}] {o['tool']}({o['args']}) -> {o['result']}"
                        for i, o in enumerate(observations, 1)
                    )
                    or "(no tool calls yet)"
                )
                action: AgentAction = action_llm.invoke(
                    [
                        SystemMessage(system),
                        HumanMessage(
                            f"<history>\n{_history_text(state.get('history', []))}\n</history>\n"
                            f"<customer_message>\n{state['message']}\n</customer_message>\n"
                            f"<observations>\n{obs_text}\n</observations>"
                        ),
                    ]
                )
                if action.tool is None:
                    answer, needs_human = action.final_answer.strip(), action.needs_human
                    break
                if action.tool not in ALLOWED_TOOLS[agent]:
                    observations.append(
                        {
                            "tool": action.tool,
                            "args": {},
                            "result": f"ERROR: tool not available to the {agent} agent",
                        }
                    )
                    calls.append(ToolCall(tool=action.tool, ok=False, summary="not permitted"))
                    continue
                args = _action_args(action)
                result = toolbox.call(action.tool, args)
                observations.append(
                    {
                        "tool": action.tool,
                        "args": {k: v for k, v in args.items() if v not in ("", None)},
                        "result": result.render()[:2500],
                        "ok": result.ok,
                        "data": result.data,
                    }
                )
                calls.append(
                    ToolCall(tool=action.tool, ok=result.ok, summary=summarize_result(result))
                )
            else:  # loop exhausted without a final answer
                needs_human = True
            if not answer:
                needs_human = True
            return {
                "agent": agent,
                "observations": observations,
                "tool_calls": calls,
                "steps": len(calls) + (1 if answer else 0),
                "answer": answer,
                "needs_human": needs_human,
            }

        return run

    def escalate_node(state: TurnState) -> dict:
        tri = state["triage"]
        toolbox = toolbox_factory(
            state["customer_id"],
            {"category": tri.category.value, "conversation_id": state.get("conversation_id")},
        )
        findings = "\n".join(
            f"- {o['tool']}: {o['result'][:300]}" for o in state.get("observations", [])
        )
        description = (
            f"AI summary: {tri.summary or state['message'][:200]}\n"
            f"Sentiment: {tri.sentiment} | Urgency: {tri.urgency}"
            f"{' | LEGAL/SAFETY FLAG' if tri.legal_or_safety else ''}"
            f"{' | Customer asked for a human' if tri.wants_human else ''}\n"
            f"Latest message: {state['message'][:600]}\n"
            f"{('What the AI already checked:' + chr(10) + findings) if findings else ''}"
        )
        result = toolbox.call(
            "create_ticket",
            {
                "subject": f"[Escalated] {(tri.summary or state['message'])[:120]}",
                "description": description,
                "priority": ticket_priority(tri),
                "escalated": True,
            },
        )
        calls = list(state.get("tool_calls", []))
        calls.append(ToolCall(tool="create_ticket", ok=result.ok, summary=summarize_result(result)))
        ticket_id = (
            result.data.get("ticket_id") if result.ok and isinstance(result.data, dict) else None
        )
        reply = (
            HANDOFF.format(ticket_id=ticket_id)
            if ticket_id
            else ("I'm connecting you with a member of our support team. Please hold on.")
        )
        partial = state.get("answer", "").strip()
        if partial:
            reply = f"{partial}\n\n{reply}"
        return {
            "agent": state.get("agent") or ESCALATE,
            "escalated": True,
            "ticket_id": ticket_id,
            "tool_calls": calls,
            "reply": reply,
        }

    def after_specialist(state: TurnState) -> str:
        return "escalate" if state.get("needs_human") else "finalize"

    def finalize(state: TurnState) -> dict:
        answer = state.get("answer", "")
        refund_id, refund_amount, ticket_id = None, 0.0, state.get("ticket_id")
        citations: list[str] = []
        for o in state.get("observations", []):
            if not o.get("ok"):
                continue
            data = o.get("data")
            if o["tool"] == "request_refund" and isinstance(data, dict):
                refund_id, refund_amount = data.get("refund_id"), float(data.get("amount", 0))
            elif o["tool"] == "create_ticket" and isinstance(data, dict):
                ticket_id = data.get("ticket_id")
            elif o["tool"] == "search_knowledge_base" and isinstance(data, list):
                for p in data[:2]:  # top-ranked passages only
                    cite = f"{p['source']} › {p['section']}"
                    if cite not in citations:
                        citations.append(cite)
        if refund_id:
            answer = sanitize_refund_reply(answer, refund_id, refund_amount)
        return {
            "reply": answer,
            "refund_id": refund_id,
            "ticket_id": ticket_id,
            "citations": citations if citations else [],
            "escalated": False,
        }

    builder = StateGraph(TurnState)
    builder.add_node("triage", triage)
    for name in ("orders", "billing", "technical", "general"):
        builder.add_node(name, specialist(name))
    builder.add_node("escalate", escalate_node)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage",
        route,
        {
            "orders": "orders",
            "billing": "billing",
            "technical": "technical",
            "general": "general",
            ESCALATE: "escalate",
        },
    )
    for name in ("orders", "billing", "technical", "general"):
        builder.add_conditional_edges(
            name, after_specialist, {"escalate": "escalate", "finalize": "finalize"}
        )
    builder.add_edge("escalate", END)
    builder.add_edge("finalize", END)
    return builder.compile()
