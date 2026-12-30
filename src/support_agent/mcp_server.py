"""MCP server exposing the support tools over the Model Context Protocol (stdio).

Run standalone:  python -m support_agent.mcp_server
Any MCP-capable client (Claude Desktop, IDEs, other agents) can use these tools. The agent itself
uses them when USE_MCP=true. Each call takes an explicit `customer_id`; the trusted caller supplies
it from the authenticated session, never from model output.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from support_agent.tools import LocalToolBox, Tools


def build_mcp(tools: Tools) -> FastMCP:
    mcp = FastMCP("support-tools", log_level="WARNING")

    def run(customer_id: str, tool: str, args: dict, context: dict | None = None) -> str:
        return LocalToolBox(tools, customer_id, context).call(tool, args).model_dump_json()

    @mcp.tool()
    def search_knowledge_base(customer_id: str, query: str) -> str:
        """Search company policies and FAQs (shipping, returns, billing, account help)."""
        return run(customer_id, "search_knowledge_base", {"query": query})

    @mcp.tool()
    def lookup_order(customer_id: str, order_id: str) -> str:
        """Get status, tracking and delivery dates for one of the customer's orders."""
        return run(customer_id, "lookup_order", {"order_id": order_id})

    @mcp.tool()
    def list_orders(customer_id: str) -> str:
        """List the customer's recent orders."""
        return run(customer_id, "list_orders", {})

    @mcp.tool()
    def get_customer(customer_id: str) -> str:
        """Get the customer's profile."""
        return run(customer_id, "get_customer", {})

    @mcp.tool()
    def list_invoices(customer_id: str) -> str:
        """List the customer's invoices and payment status."""
        return run(customer_id, "list_invoices", {})

    @mcp.tool()
    def request_refund(customer_id: str, order_id: str, amount: float, reason: str) -> str:
        """Submit a refund REQUEST. A human must approve it before money moves."""
        return run(
            customer_id,
            "request_refund",
            {"order_id": order_id, "amount": amount, "reason": reason},
        )

    @mcp.tool()
    def create_ticket(
        customer_id: str,
        subject: str,
        description: str = "",
        priority: str = "normal",
        category: str = "general",
        conversation_id: int | None = None,
        escalated: bool = False,
    ) -> str:
        """Open a support ticket for the human team."""
        return run(
            customer_id,
            "create_ticket",
            {
                "subject": subject,
                "description": description,
                "priority": priority,
                "escalated": escalated,
            },
            {"category": category, "conversation_id": conversation_id},
        )

    return mcp


def main() -> None:
    from support_agent.config import get_settings
    from support_agent.factory import build_tools

    build_mcp(build_tools(get_settings())).run(transport="stdio")


if __name__ == "__main__":
    main()
