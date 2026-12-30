import pytest

from support_agent.agents.graph import build_graph
from support_agent.demo import DemoLLM
from support_agent.errors import NotFoundError, ValidationError
from support_agent.schemas import AgentAction
from support_agent.service import SupportService
from support_agent.tools import LocalToolBox


def test_order_status_uses_tools_and_stays_with_ai(service):
    r = service.chat("C-1001", "Where is my order?")
    assert r.category.value == "orders" and not r.escalated
    assert [c.tool for c in r.tool_calls] == ["list_orders", "lookup_order"]
    assert "BC-48213" in r.reply and "UPS" in r.reply


def test_delayed_order_opens_ticket_without_escalating(service):
    r = service.chat("C-1003", "Where is my package?")
    assert r.ticket_id and not r.escalated and f"#{r.ticket_id}" in r.reply


def test_kb_answers_carry_citations(service):
    r = service.chat("C-1001", "How long does standard shipping take?")
    assert "3 to 5 business days" in r.reply
    assert r.citations and r.citations[0].startswith("Shipping and Delivery")


def test_refund_needs_human_approval_end_to_end(service):
    r = service.chat("C-1001", "I'd like a refund for my headphones please")
    assert r.refund_id and "pending approval" in r.reply
    [pending] = service.list_refunds("pending")
    assert pending.id == r.refund_id and pending.amount == 129.0
    approved = service.decide_refund(r.refund_id, True, "alice")
    assert approved.status == "approved" and approved.decided_by == "alice"
    with pytest.raises(ValidationError, match="already approved"):
        service.decide_refund(r.refund_id, False, "bob")  # decisions are final


def test_rejected_refund(service):
    r = service.chat("C-1002", "I want a refund for my monitor")
    assert service.decide_refund(r.refund_id, False, "alice").status == "rejected"
    assert service.metrics().pending_refunds == 0


def test_approving_full_refund_marks_invoice_refunded(service):
    r = service.chat("C-1001", "I'd like a refund for my headphones please")
    service.decide_refund(r.refund_id, True, "alice")
    with service._sf() as s:
        from support_agent.db import InvoiceRow

        assert s.get(InvoiceRow, "INV-9002").status == "refunded"


def test_policy_violation_is_explained_not_submitted(service):
    r = service.chat("C-1001", "I want a refund for the yoga mat")
    assert r.refund_id is None and "30-day" in r.reply and not r.escalated


@pytest.mark.parametrize(
    "message",
    [
        "I want to speak to a human",
        "I'll sue you for this fraud",
        "This is unacceptable, I'm furious!",
    ],
)
def test_sensitive_messages_escalate_immediately(service, message):
    r = service.chat("C-1001", message)
    assert r.escalated and r.ticket_id and r.agent == "escalate"
    [ticket] = service.list_tickets(escalated=True)
    assert ticket.priority in {"high", "normal"} and ticket.subject.startswith("[Escalated]")


def test_unanswerable_question_escalates_with_context(service):
    r = service.chat("C-1001", "What is the capital of France?")
    assert r.escalated and "couldn't find" in r.reply
    ticket = service.list_tickets(escalated=True)[0]
    assert "What is the capital of France?" in ticket.description


def test_conversation_continuity_and_isolation(service):
    first = service.chat("C-1001", "Where is my order?")
    again = service.chat("C-1001", "Thanks!", first.conversation_id)
    conv = service.get_conversation(first.conversation_id, "C-1001")
    assert again.conversation_id == first.conversation_id and len(conv.messages) == 4
    with pytest.raises(NotFoundError):  # another customer cannot read or continue it
        service.chat("C-1002", "hi", first.conversation_id)
    with pytest.raises(NotFoundError):
        service.get_conversation(first.conversation_id, "C-1002")
    with pytest.raises(NotFoundError):
        service.chat("C-9999", "hello")


def test_memory_is_learned_persisted_and_deletable(service):
    assert service.get_memory("C-1002") == []
    service.chat("C-1002", "I prefer email. Where is my order BC-48300?")
    service.chat("C-1002", "I prefer email. Where is my order BC-48300?")  # no duplicates
    assert service.get_memory("C-1002") == ["Prefers email contact."]
    r = service.chat("C-1002", "Status of order BC-48300?")  # memory shapes the next reply
    assert "by email" in r.reply
    assert service.delete_memory("C-1002") == 1 and service.get_memory("C-1002") == []


def test_monitoring_records_every_turn(service):
    service.chat("C-1001", "Where is my order?")
    service.chat("C-1001", "I want a human")
    m = service.metrics()
    assert m.total_runs == 2 and m.escalation_rate == 0.5 and m.resolution_rate == 0.5
    assert m.by_category["orders"] == 1 and m.tool_usage["lookup_order"] == 1
    assert m.open_tickets == 1 and m.p95_latency_ms >= 0


def test_resolve_ticket(service):
    r = service.chat("C-1001", "I want a human")
    assert service.resolve_ticket(r.ticket_id).status == "resolved"
    with pytest.raises(NotFoundError):
        service.resolve_ticket(999)


# ---- guardrails against a misbehaving model ----
class ScriptedActions(DemoLLM):
    """DemoLLM for triage/memory, but AgentAction comes from a script."""

    def __init__(self, actions):
        self._actions = iter(actions)

    def with_structured_output(self, schema, **kw):
        inner = super().with_structured_output(schema)
        if schema is not AgentAction:
            return inner
        outer = self

        class S:
            def invoke(self, _messages):
                return next(outer._actions)

        return S()


def make(service, actions) -> SupportService:
    return SupportService(service.settings, ScriptedActions(actions), service.tools, service._sf)


def test_agent_cannot_call_tools_outside_its_role(service):
    svc = make(
        service,
        [
            AgentAction(tool="request_refund", order_id="BC-47102", amount=5.0, reason="x"),
            AgentAction(final_answer="done"),
        ],
    )
    r = svc.chat("C-1001", "Where is my order?")  # orders agent may not request refunds
    assert r.tool_calls[0].ok is False and r.refund_id is None
    assert svc.list_refunds() == []


def test_model_claiming_refund_is_approved_gets_corrected(service):
    svc = make(
        service,
        [
            AgentAction(tool="request_refund", order_id="BC-47102", amount=129.0, reason="x"),
            AgentAction(final_answer="Your refund is approved and has been processed!"),
        ],
    )
    r = svc.chat("C-1001", "I want a refund for my headphones")
    assert r.refund_id and "pending approval" in r.reply and "processed" not in r.reply


def test_runaway_tool_loop_escalates(service):
    svc = make(service, [AgentAction(tool="list_orders")] * 20)
    r = svc.chat("C-1001", "Where is my order?")
    assert r.escalated and len(r.tool_calls) == service.settings.max_agent_steps + 1


def test_llm_outage_degrades_gracefully(service):
    class DownGraph:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("provider down")

    service._graph = DownGraph()
    r = service.chat("C-1001", "Where is my order?")
    assert r.escalated and r.agent == "error" and "ticket" in r.reply
    assert service.list_tickets(escalated=True)[0].priority == "high"
    assert service.metrics().escalation_rate == 1.0


def test_graph_builds_with_custom_toolbox_factory(service):
    calls = []

    def factory(cid, ctx):
        calls.append(cid)
        return LocalToolBox(service.tools, cid, ctx)

    graph = build_graph(DemoLLM(), factory, service.settings)
    out = graph.invoke({"customer_id": "C-1001", "message": "Where is my order?", "history": []})
    assert out["reply"] and calls


def test_named_item_is_not_confused_with_earlier_order_in_conversation(service):
    first = service.chat("C-1001", "Where is my order?")  # mentions BC-48213 (shipped)
    r = service.chat("C-1001", "I'd like a refund for my headphones", first.conversation_id)
    assert r.refund_id and "129.00" in r.reply  # BC-47102, not the in-transit order


def test_follow_up_refers_to_previous_order(service):
    first = service.chat("C-1001", "Please check order BC-47102")
    r = service.chat("C-1001", "I want a refund for that order", first.conversation_id)
    assert r.refund_id


def test_tool_call_summaries_are_readable(service):
    r = service.chat("C-1001", "Where is my order?")
    assert r.tool_calls[0].summary == "1 result(s)" or "result(s)" in r.tool_calls[0].summary
    assert "status=shipped" in r.tool_calls[1].summary and "{" not in r.tool_calls[1].summary
