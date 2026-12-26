"""The agent the API serves, with the MCP servers its tools run on."""

import os
from contextlib import asynccontextmanager

from langchain_agent.agent import build_agent
from langchain_agent.mcp_adapter import to_langchain_tools
from langchain_agent.rag import create_search_knowledge
from mcp_tools import TIME_SERVER, WEATHER_SERVER
from mcp_tools.mcp_manager import close_servers, create_tool_registry


@asynccontextmanager
async def running_agent():
    """
    Starts the MCP servers, gives (agent, clients), and stops the servers at
    the end. clients has one connected client per server.

    Starting them takes about a second, so the API does it once, not for each
    question. The evaluation uses this too, so it tests the agent that's served.
    """
    servers = [TIME_SERVER, os.getenv("WEATHER_SERVER_URL") or WEATHER_SERVER]
    clients, tool_registry = await create_tool_registry(servers)

    try:
        tools = to_langchain_tools(tool_registry) + [create_search_knowledge()]
        yield build_agent(tools), clients
    finally:
        await close_servers(clients)
