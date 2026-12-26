"""
Whether the agent could answer a question now. It needs the model server, the
model itself, and the MCP servers, so each is asked. None of the checks runs
the model, so they're quick and can be repeated often.
"""

import asyncio

from openai import OpenAIError

from langchain_agent.model import MODEL, model
from mcp_tools.mcp_client import discover_tools

# Seconds for each check. A health check that hangs is no use
CHECK_TIMEOUT = 2


async def find_problems(clients) -> list[str]:
    """What keeps the agent from answering. Empty if it's ready."""

    checks = [check_model(), *(check_mcp_server(client) for client in clients)]

    return [problem for problem in await asyncio.gather(*checks) if problem]


async def check_model() -> str | None:
    """Asks the model server which models it has."""

    # The agent's own client, so this checks the address the agent really uses.
    # With an address of its own, it could be right while the agent's is wrong
    client = model.root_async_client.with_options(timeout=CHECK_TIMEOUT, max_retries=0)

    try:
        names = [entry.id async for entry in client.models.list()]
    except OpenAIError:
        return "The model server can't be reached."

    # Ollama lists a model pulled without a tag as "name:latest"
    if MODEL not in names and f"{MODEL}:latest" not in names:
        return f"The model {MODEL} isn't installed."


async def check_mcp_server(client) -> str | None:
    """Asks an MCP server for its tools."""

    # client.is_connected() isn't enough: it stays True after the server dies.
    # client.ping() isn't in the MCP version these servers use
    try:
        async with asyncio.timeout(CHECK_TIMEOUT):
            await discover_tools(client)
    except Exception:
        return "An MCP server doesn't answer. Restart the API to start it again."
