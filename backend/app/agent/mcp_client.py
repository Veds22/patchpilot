"""Client side of the MCP hop. The graph calls repo-tools only through here."""
import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient
from langsmith import traceable

from app.config import settings

_tools: dict | None = None
_lock = asyncio.Lock()


def tool_text(res) -> str:  # adapter versions return a str or a list of content blocks
    if isinstance(res, str):
        return res
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in res)


async def _get_tools() -> dict:
    global _tools
    async with _lock:
        if _tools is None:
            client = MultiServerMCPClient(
                {"repo-tools": {"url": settings.mcp_url, "transport": "streamable_http"}})
            _tools = {t.name: t for t in await client.get_tools()}
    return _tools


@traceable(run_type="tool", name="mcp_tool_call")
async def call_mcp_tool(name: str, run_id: str, args: dict) -> str:
    tools = await _get_tools()
    if name not in tools:
        raise ValueError(f"unknown MCP tool: {name}")
    # run_id is always set here by our code, never by the LLM
    return tool_text(await tools[name].ainvoke({**args, "run_id": run_id}))