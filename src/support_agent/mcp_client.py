"""Toolbox that calls the support tools through an MCP server (stdio subprocess)."""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from support_agent.schemas import ToolResult


def parse_tool_result(result: Any) -> ToolResult:
    """Convert an MCP CallToolResult into our ToolResult."""
    text = "".join(getattr(c, "text", "") for c in result.content)
    if result.isError:
        return ToolResult(ok=False, error=text or "MCP tool error.")
    try:
        return ToolResult.model_validate_json(text)
    except ValueError:
        return ToolResult(ok=False, error="Malformed response from MCP server.")


class McpToolBox:
    """Same interface as LocalToolBox. One short-lived stdio session per call (simple, robust)."""

    def __init__(
        self,
        customer_id: str,
        context: dict[str, Any] | None = None,
        params: StdioServerParameters | None = None,
    ) -> None:
        self._customer_id = customer_id
        self._context = context or {}
        self._params = params or StdioServerParameters(
            command=sys.executable,
            args=["-m", "support_agent.mcp_server"],
            env=dict(os.environ),
        )

    def _arguments(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        payload = {"customer_id": self._customer_id, **args}
        if tool == "create_ticket":
            payload["category"] = self._context.get("category", "general")
            payload["conversation_id"] = self._context.get("conversation_id")
        if tool == "request_refund":
            payload["amount"] = float(args.get("amount") or 0)
        return payload

    async def _acall(self, tool: str, args: dict[str, Any]) -> ToolResult:
        async with (
            stdio_client(self._params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            result = await session.call_tool(tool, self._arguments(tool, args))
            return parse_tool_result(result)

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        try:
            return asyncio.run(asyncio.wait_for(self._acall(tool, args), timeout=30))
        except Exception as exc:
            return ToolResult(ok=False, error=f"MCP call failed ({type(exc).__name__}).")
