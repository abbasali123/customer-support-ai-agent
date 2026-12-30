import pytest

from support_agent.factory import build_tools
from support_agent.mcp_client import McpToolBox, parse_tool_result
from support_agent.mcp_server import build_mcp


@pytest.fixture
def env(settings, monkeypatch):
    """The MCP server runs as a subprocess and reads the same settings from the environment."""
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("DATABASE_URL", settings.database_url)
    monkeypatch.setenv("KB_DIR", settings.kb_dir)
    build_tools(settings)  # create + seed the database the subprocess will use


def test_server_registers_every_tool(settings):
    mcp = build_mcp(build_tools(settings))
    import asyncio

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert names == {
        "search_knowledge_base", "lookup_order", "list_orders", "get_customer",
        "list_invoices", "request_refund", "create_ticket",
    }  # fmt: skip


def test_tools_over_real_stdio_subprocess(env):
    box = McpToolBox("C-1001", {"category": "orders", "conversation_id": None})
    ok = box.call("lookup_order", {"order_id": "BC-48213"})
    assert ok.ok and ok.data["carrier"] == "UPS"
    # customer scoping survives the MCP boundary
    other = box.call("lookup_order", {"order_id": "BC-48300"})
    assert not other.ok and "No order" in other.error
    # policy errors come back as structured results, not crashes
    refund = box.call("request_refund", {"order_id": "BC-48213", "amount": 5, "reason": "x"})
    assert not refund.ok and "delivered" in refund.error
    ticket = box.call("create_ticket", {"subject": "hello", "description": "d"})
    assert ticket.ok and ticket.data["ticket_id"] == 1


def test_agent_runs_through_mcp(settings, env):
    from support_agent.factory import build_service

    svc = build_service(settings.model_copy(update={"use_mcp": True}))
    r = svc.chat("C-1001", "Where is my order?")
    assert [c.tool for c in r.tool_calls] == [
        "list_orders",
        "lookup_order",
    ] and "BC-48213" in r.reply


def test_dead_mcp_server_degrades_to_tool_error():
    from mcp import StdioServerParameters

    box = McpToolBox("C-1001", params=StdioServerParameters(command="/nonexistent-binary"))
    r = box.call("list_orders", {})
    assert not r.ok and "MCP call failed" in r.error


def test_parse_tool_result_handles_garbage():
    class R:
        isError = False
        content = [type("T", (), {"text": "not json"})()]

    assert not parse_tool_result(R()).ok
