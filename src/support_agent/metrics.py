"""Agent performance monitoring: aggregate AgentRun rows into operational metrics."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from support_agent.db import AgentRunRow, RefundRow, TicketRow
from support_agent.schemas import MetricsOut


def _p95(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))])


def compute_metrics(session: Session, days: int = 30) -> MetricsOut:
    since = datetime.now(UTC) - timedelta(days=days)
    runs = list(session.scalars(select(AgentRunRow).where(AgentRunRow.created_at >= since)))
    total = len(runs)
    tools: Counter[str] = Counter()
    tool_errors = tool_total = 0
    daily: dict[str, dict] = {}
    for r in runs:
        for t in r.tools or []:
            tools[t["tool"]] += 1
            tool_total += 1
            tool_errors += 0 if t.get("ok") else 1
        day = r.created_at.strftime("%Y-%m-%d")
        d = daily.setdefault(day, {"date": day, "runs": 0, "escalated": 0})
        d["runs"] += 1
        d["escalated"] += int(r.escalated)
    latencies = [r.latency_ms for r in runs]
    return MetricsOut(
        total_runs=total,
        resolution_rate=round(sum(r.resolved_by_ai for r in runs) / total, 3) if total else 0.0,
        escalation_rate=round(sum(r.escalated for r in runs) / total, 3) if total else 0.0,
        avg_latency_ms=round(sum(latencies) / total, 1) if total else 0.0,
        p95_latency_ms=_p95(latencies),
        avg_tool_calls=round(sum(len(r.tools or []) for r in runs) / total, 2) if total else 0.0,
        by_category=dict(Counter(r.category for r in runs)),
        by_agent=dict(Counter(r.agent for r in runs)),
        tool_usage=dict(tools),
        tool_error_rate=round(tool_errors / tool_total, 3) if tool_total else 0.0,
        pending_refunds=session.scalar(
            select(func.count()).select_from(RefundRow).where(RefundRow.status == "pending")
        )
        or 0,
        open_tickets=session.scalar(
            select(func.count()).select_from(TicketRow).where(TicketRow.status == "open")
        )
        or 0,
        daily=sorted(daily.values(), key=lambda d: d["date"]),
    )
