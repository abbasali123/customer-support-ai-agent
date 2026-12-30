from fastapi.testclient import TestClient

from support_agent.api.app import create_app
from support_agent.config import Settings


def test_health_is_open_and_reports_mode(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["demo_mode"] is True


def test_chat_roundtrip(client):
    r = client.post("/chat", json={"customer_id": "C-1001", "message": "Where is my order?"})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == "orders" and "BC-48213" in body["reply"]
    conv = client.get(f"/customers/C-1001/conversations/{body['conversation_id']}").json()
    assert [m["role"] for m in conv["messages"]] == ["customer", "assistant"]
    # a different customer cannot read it
    assert (
        client.get(f"/customers/C-1002/conversations/{body['conversation_id']}").status_code == 404
    )


def test_validation_and_unknown_customer(client):
    assert client.post("/chat", json={"customer_id": "C-1001", "message": ""}).status_code == 422
    r = client.post("/chat", json={"customer_id": "C-0000", "message": "hi"})
    assert r.status_code == 404


def test_human_approval_flow_over_http(client):
    chat = client.post(
        "/chat", json={"customer_id": "C-1001", "message": "I'd like a refund for my headphones"}
    ).json()
    assert chat["refund_id"]
    pending = client.get("/refunds", params={"status": "pending"}).json()
    assert [r["id"] for r in pending] == [chat["refund_id"]]
    ok = client.post(f"/refunds/{chat['refund_id']}/approve", json={"decided_by": "alice"})
    assert ok.json()["status"] == "approved"
    assert client.post(f"/refunds/{chat['refund_id']}/reject").status_code == 422  # already decided
    assert client.post("/refunds/999/approve").status_code == 404


def test_tickets_metrics_and_memory(client):
    client.post("/chat", json={"customer_id": "C-1001", "message": "Let me talk to a manager"})
    tickets = client.get("/tickets", params={"escalated": True}).json()
    assert len(tickets) == 1
    assert client.post(f"/tickets/{tickets[0]['id']}/resolve").json()["status"] == "resolved"
    assert client.get("/metrics").json()["total_runs"] == 1
    assert client.get("/customers/C-1001/memory").json()["facts"] == ["Prefers email contact."]
    assert client.delete("/customers/C-1001/memory").json() == {"deleted": 1}
    assert len(client.get("/customers").json()) == 3


def _secured(service, **keys) -> TestClient:
    settings = Settings.model_validate({**service.settings.model_dump(), **keys})
    return TestClient(create_app(service, settings))


def test_customer_and_staff_keys_are_separate(service):
    c = _secured(service, api_key="cust", admin_api_key="staff")
    msg = {"customer_id": "C-1001", "message": "hi"}
    assert c.get("/health").status_code == 200
    assert c.post("/chat", json=msg).status_code == 401
    assert c.post("/chat", json=msg, headers={"X-API-Key": "cust"}).status_code == 200
    # a customer key must NOT open staff endpoints
    assert c.get("/refunds", headers={"X-API-Key": "cust"}).status_code == 401
    assert c.get("/refunds", headers={"X-API-Key": "staff"}).status_code == 200
    assert c.get("/metrics").status_code == 401


def test_staff_key_falls_back_to_api_key(service):
    c = _secured(service, api_key="one")
    assert c.get("/tickets", headers={"X-API-Key": "one"}).status_code == 200
    assert c.get("/tickets", headers={"X-API-Key": "wrong"}).status_code == 401
