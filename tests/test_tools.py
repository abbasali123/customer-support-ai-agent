from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import update

from support_agent.db import OrderRow
from support_agent.factory import build_tools
from support_agent.tools import LocalToolBox


@pytest.fixture
def tools(settings):
    return build_tools(settings)


def box(tools, cid="C-1001", **ctx):
    return LocalToolBox(tools, cid, ctx)


def test_lookup_own_order(tools):
    r = box(tools).call("lookup_order", {"order_id": "bc-48213"})  # case-insensitive
    assert r.ok and r.data["status"] == "shipped" and r.data["carrier"] == "UPS"


def test_cannot_see_another_customers_order(tools):
    r = box(tools).call("lookup_order", {"order_id": "BC-48300"})  # belongs to C-1002
    missing = box(tools).call("lookup_order", {"order_id": "BC-00000"})
    assert not r.ok and not missing.ok
    # indistinguishable apart from the id the caller typed: no existence leak
    assert r.error.replace("BC-48300", "X") == missing.error.replace("BC-00000", "X")


def test_delayed_flag(tools):
    r = box(tools, "C-1003").call("lookup_order", {"order_id": "BC-47777"})
    assert r.data["delayed"] is True


def test_list_orders_and_invoices_are_scoped(tools):
    orders = box(tools, "C-1002").call("list_orders", {}).data
    assert {o["id"] for o in orders} == {"BC-48300", "BC-46555"}
    invoices = box(tools, "C-1002").call("list_invoices", {}).data
    assert all(i["id"] in {"INV-9003", "INV-9004"} for i in invoices)


def test_refund_creates_pending_request_only(tools):
    r = box(tools).call(
        "request_refund", {"order_id": "BC-47102", "amount": 129.0, "reason": "defective"}
    )
    assert r.ok and r.data["status"] == "pending_approval"


@pytest.mark.parametrize(
    ("order_id", "amount", "fragment"),
    [
        ("BC-48213", 10.0, "delivered"),  # still in transit
        ("BC-39001", 42.5, "refund window"),  # 75 days ago
        ("BC-47102", 0, "greater than zero"),
        ("BC-47102", 500.0, "refundable balance"),
        ("BC-99999", 10.0, "No order"),
    ],
)
def test_refund_policy_enforced_in_code(tools, order_id, amount, fragment):
    r = box(tools).call("request_refund", {"order_id": order_id, "amount": amount, "reason": "x"})
    assert not r.ok and fragment in r.error


def test_duplicate_pending_refund_rejected(tools):
    args = {"order_id": "BC-47102", "amount": 50.0, "reason": "x"}
    assert box(tools).call("request_refund", args).ok
    again = box(tools).call("request_refund", args)
    assert not again.ok and "already pending" in again.error


def test_window_is_configurable(settings):
    t = build_tools(settings.model_copy(update={"refund_window_days": 90}))
    r = box(t).call("request_refund", {"order_id": "BC-39001", "amount": 42.5, "reason": "x"})
    assert r.ok


def test_naive_datetimes_handled(tools):
    with tools._sf() as s:  # SQLite returns naive datetimes
        s.execute(
            update(OrderRow)
            .where(OrderRow.id == "BC-47102")
            .values(delivered_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(days=2))
        )
        s.commit()
    assert (
        box(tools).call("request_refund", {"order_id": "BC-47102", "amount": 10, "reason": "x"}).ok
    )


def test_create_ticket_and_validation(tools):
    ok = box(tools, category="billing", conversation_id=None).call(
        "create_ticket", {"subject": "Help", "description": "d", "priority": "high"}
    )
    assert ok.ok and ok.data["priority"] == "high"
    assert not box(tools).call("create_ticket", {"subject": "  "}).ok


def test_unknown_tool_and_backend_error(tools, monkeypatch):
    assert "Unknown tool" in box(tools).call("drop_database", {}).error
    monkeypatch.setattr(tools, "list_orders", lambda cid: 1 / 0)
    r = box(tools).call("list_orders", {})
    assert not r.ok and "temporarily unavailable" in r.error
