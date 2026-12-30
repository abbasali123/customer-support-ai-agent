from support_agent.agents.policy import ESCALATE, route_for, sanitize_refund_reply, ticket_priority
from support_agent.schemas import Category, Triage


def t(**kw) -> Triage:
    base = dict(category=Category.ORDERS, is_complaint=False)
    return Triage(**{**base, **kw})


def test_routes_to_category_by_default():
    assert route_for(t(category=Category.BILLING)) == "billing"


def test_human_request_and_legal_escalate_immediately():
    assert route_for(t(wants_human=True)) == ESCALATE
    assert route_for(t(legal_or_safety=True)) == ESCALATE


def test_angry_urgent_complaint_escalates_but_mild_complaint_does_not():
    assert route_for(t(is_complaint=True, sentiment="negative", urgency="high")) == ESCALATE
    assert route_for(t(is_complaint=True, sentiment="negative", urgency="medium")) == "orders"


def test_ticket_priority():
    assert ticket_priority(t(legal_or_safety=True)) == "high"
    assert ticket_priority(t(urgency="high")) == "high"
    assert ticket_priority(t(is_complaint=True)) == "normal"
    assert ticket_priority(t()) == "normal"  # escalations are never "low"


def test_refund_reply_never_claims_money_moved():
    bad = "Great news, your refund has been approved and processed!"
    out = sanitize_refund_reply(bad, 7, 129.0)
    assert "#7" in out and "pending approval" in out and "processed" not in out


def test_clean_pending_reply_is_kept():
    ok = "I've submitted request #7; it is pending review by our team."
    assert sanitize_refund_reply(ok, 7, 129.0) == ok
