import httpx
import pytest

from support_agent.orders_api import HttpOrderAPI


def api(handler) -> HttpOrderAPI:
    client = httpx.Client(
        base_url="https://orders.example.com", transport=httpx.MockTransport(handler)
    )
    return HttpOrderAPI("https://orders.example.com", client=client)


ORDER = {"id": "BC-1", "customer_id": "C-1", "status": "shipped", "total": 10.0}


def test_get_and_list():
    def handler(req):
        if req.url.path == "/orders/BC-1":
            return httpx.Response(200, json=ORDER)
        if req.url.path == "/customers/C-1/orders":
            return httpx.Response(200, json=[ORDER])
        return httpx.Response(404)

    a = api(handler)
    assert a.get_order("BC-1").status == "shipped"
    assert a.get_order("BC-2") is None
    assert [o.id for o in a.list_orders("C-1")] == ["BC-1"]


def test_transient_5xx_is_retried():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, json=ORDER)

    assert api(handler).get_order("BC-1").id == "BC-1" and calls["n"] == 3


def test_persistent_failure_raises():
    with pytest.raises(httpx.HTTPStatusError):
        api(lambda req: httpx.Response(500)).get_order("BC-1")
