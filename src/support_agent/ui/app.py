"""Streamlit front end: customer chat, staff console (approvals + tickets), monitoring."""

from __future__ import annotations

import streamlit as st

from support_agent.config import get_settings
from support_agent.errors import SupportAgentError
from support_agent.factory import build_service
from support_agent.schemas import ChatResponse

st.set_page_config(page_title="Customer Support AI Agent", page_icon="🎧", layout="wide")

AGENT_ICON = {
    "orders": "📦 Orders agent",
    "billing": "💳 Billing agent",
    "technical": "🛠️ Technical agent",
    "general": "📚 General agent",
    "escalate": "🧑‍💼 Human handoff",
    "error": "⚠️ Fallback",
}


@st.cache_resource(show_spinner=False)
def get_service():
    return build_service(get_settings())


def render_meta(r: ChatResponse) -> None:
    cols = st.columns([2, 3])
    cols[0].caption(AGENT_ICON.get(r.agent, r.agent) + f" · {r.latency_ms} ms")
    if r.escalated:
        st.warning(f"Escalated to a human agent · ticket #{r.ticket_id}")
    if r.refund_id:
        st.info(f"Refund request #{r.refund_id} is **pending human approval**.")
    if r.tool_calls:
        with st.expander(f"🔧 Tools used ({len(r.tool_calls)})"):
            for c in r.tool_calls:
                st.markdown(f"{'✅' if c.ok else '❌'} `{c.tool}` — {c.summary[:110]}")
    if r.citations:
        st.caption("Sources: " + " · ".join(r.citations))


def main() -> None:
    settings = get_settings()
    st.title("🎧 Customer Support AI Agent")
    st.caption("Specialist agents · RAG over the help center · MCP tools · human-approved refunds")
    missing = settings.missing_credentials()
    if missing:
        st.error(f"Missing credentials: {', '.join(missing)}. Copy `.env.example` to `.env`.")
        st.stop()
    if settings.demo_mode:
        st.info(
            "🧪 **Demo mode** — fictional store data and an offline stand-in model. No API keys."
        )
    svc = get_service()

    customers = svc.list_customers()
    with st.sidebar:
        st.header("Signed-in customer")
        cid = st.selectbox(
            "Customer",
            [c.id for c in customers],
            format_func=lambda i: next(f"{c.name} ({c.tier})" for c in customers if c.id == i),
        )
        if st.button("➕ New conversation"):
            st.session_state.pop(f"conv-{cid}", None)
            st.session_state.pop(f"msgs-{cid}", None)
            st.rerun()
        facts = svc.get_memory(cid)
        st.subheader("🧠 What the agent remembers")
        for f in facts:
            st.markdown(f"- {f}")
        if not facts:
            st.caption("Nothing yet.")
        st.divider()
        st.caption("Refunds are only ever *requested* by the AI; staff approve them.")

    t_chat, t_console, t_monitor = st.tabs(
        ["💬 Customer chat", "🧑‍💼 Agent console", "📊 Monitoring"]
    )

    with t_chat:
        msgs = st.session_state.setdefault(f"msgs-{cid}", [])
        if not msgs:
            st.caption(
                "Try: “Where is my order?” · “I'd like a refund for my headphones” · "
                "“How long does standard shipping take?” · “I want to talk to a manager”"
            )
        for m in msgs:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("meta"):
                    render_meta(m["meta"])
        if prompt := st.chat_input("Message support"):
            msgs.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"), st.spinner("Thinking…"):
                try:
                    r = svc.chat(cid, prompt, st.session_state.get(f"conv-{cid}"))
                except SupportAgentError as exc:
                    st.error(str(exc))
                else:
                    st.session_state[f"conv-{cid}"] = r.conversation_id
                    msgs.append({"role": "assistant", "content": r.reply, "meta": r})
                    st.rerun()

    with t_console:
        st.subheader("Refund requests awaiting approval")
        pending = svc.list_refunds("pending")
        if not pending:
            st.caption("No refunds pending.")
        for r in pending:
            c1, c2, c3, c4 = st.columns([3, 2, 1, 1])
            c1.markdown(
                f"**#{r.id}** · order `{r.order_id}` · {r.customer_id}  \n_{r.reason[:90]}_"
            )
            c2.metric("Amount", f"${r.amount:,.2f}")
            if c3.button("✅ Approve", key=f"ap{r.id}"):
                svc.decide_refund(r.id, True, "console-user")
                st.rerun()
            if c4.button("❌ Reject", key=f"rj{r.id}"):
                svc.decide_refund(r.id, False, "console-user")
                st.rerun()
        decided = [r for r in svc.list_refunds() if r.status != "pending"][:5]
        if decided:
            st.caption(
                "Recent decisions: "
                + " · ".join(f"#{r.id} {r.status} by {r.decided_by}" for r in decided)
            )
        st.divider()
        st.subheader("Open tickets")
        tickets = svc.list_tickets("open")
        tickets.sort(key=lambda t: (not t.escalated, t.priority != "high"))
        if not tickets:
            st.caption("No open tickets.")
        for t in tickets:
            c1, c2 = st.columns([8, 1])
            badge = "🔴 ESCALATED" if t.escalated else "🟡 ticket"
            with c1.expander(f"{badge} · #{t.id} · {t.priority} · {t.subject}"):
                st.text(t.description)
                st.caption(f"Customer {t.customer_id} · category {t.category}")
            if c2.button("Resolve", key=f"rs{t.id}"):
                svc.resolve_ticket(t.id)
                st.rerun()

    with t_monitor:
        m = svc.metrics()
        if not m.total_runs:
            st.info("No conversations yet. Chat as a customer to generate metrics.")
        else:
            a, b, c, d, e = st.columns(5)
            a.metric("Conversations handled", m.total_runs)
            b.metric("Resolved by AI", f"{m.resolution_rate:.0%}")
            c.metric("Escalated", f"{m.escalation_rate:.0%}")
            d.metric("Avg latency", f"{m.avg_latency_ms:.0f} ms")
            e.metric("Tool error rate", f"{m.tool_error_rate:.0%}")
            left, right = st.columns(2)
            left.markdown("**Volume by category**")
            left.bar_chart(m.by_category)
            right.markdown("**Tool usage**")
            right.bar_chart(m.tool_usage)
            l2, r2 = st.columns(2)
            l2.metric("p95 latency", f"{m.p95_latency_ms:.0f} ms")
            r2.metric("Pending refunds / open tickets", f"{m.pending_refunds} / {m.open_tickets}")


main()
