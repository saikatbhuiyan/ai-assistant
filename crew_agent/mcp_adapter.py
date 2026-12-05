"""
Lets a CrewAI agent use the project's MCP time server.

CrewAI calls tools made with its @tool decorator. This module turns such a
call into an MCP tool call. The server is the same mcp_tools/time_server,
unchanged.

It doesn't use mcp_tools/mcp_client.py, because that needs fastmcp 4, which
needs the MCP SDK 2, while CrewAI needs the MCP SDK 1. Being a protocol, MCP
doesn't need both sides in one environment: the server runs with the
project's own Python and packages, and this side uses the MCP SDK 1 that
CrewAI installs.
"""

import asyncio
from pathlib import Path

from crewai.tools import tool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_tools import TIME_SERVER

# The Python in the project's .venv, which has fastmcp to run the server
PROJECT_PYTHON = Path(__file__).parent.parent / ".venv" / "bin" / "python"

# As in mcp_client.py: a server that stops responding mustn't block forever
TIMEOUT_SECONDS = 30


async def call_mcp_tool(tool_name, arguments=None, server=TIME_SERVER) -> str:
    """
    Starts the server, runs one of its tools, stops it, and returns the result.

    Raises:
        RuntimeError: If the project's .venv is missing, or the tool fails.
        TimeoutError: If the server takes longer than TIMEOUT_SECONDS.
    """
    if not PROJECT_PYTHON.exists():
        raise RuntimeError(
            f"{PROJECT_PYTHON} not found. The MCP server runs in the project's "
            ".venv, so create it as the README's Setup describes"
        )

    params = StdioServerParameters(command=str(PROJECT_PYTHON), args=[str(server)])

    async with asyncio.timeout(TIMEOUT_SECONDS):
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments or {})

    text = "\n".join(part.text for part in result.content if part.type == "text")

    if result.isError:
        raise RuntimeError(f"MCP tool {tool_name} failed: {text}")

    return text


# A small model sometimes asks for the same tool many times in one reply, and
# CrewAI runs every call: one run started the server 1,450 times in 8 minutes.
# max_iter limits replies, not tool calls, so this limits the calls. Calls past
# the limit fail at once, without starting the server. The count isn't reset
# between crew.kickoff() calls, so it's per process: main.py runs one crew
MAX_CALLS = 3


@tool("mcp_current_time", max_usage_count=MAX_CALLS)
def mcp_current_time() -> str:
    """Returns the current date and time from the MCP time server."""

    # CrewAI calls tools as ordinary functions, so the async call runs here
    return asyncio.run(call_mcp_tool("get_current_time"))
