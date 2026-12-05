import asyncio
import os
import signal
from pprint import pprint

from dotenv import load_dotenv

from graph_agent.graph import build_graph, run_graph
from graph_agent.state import create_graph_state
from mcp_tools import TIME_SERVER, WEATHER_SERVER
from mcp_tools.mcp_manager import close_servers, create_tool_registry

load_dotenv()


async def ask_human(request) -> str:
    """Shows the action waiting for approval and returns the reply."""

    print(f"\n{request['message']}")
    print("Action:", request["action"])

    # In a thread, so waiting for a person doesn't block the MCP connection
    try:
        return await asyncio.to_thread(input, "Approve? (yes/no): ")
    except EOFError:
        # No more input, such as a closed pipe: nobody approved it
        print()
        return "no"


async def main():

    if not os.getenv("MODEL"):
        raise SystemExit("Set MODEL in the .env file, for example MODEL=qwen3:4b")

    # As in runner.py: lets Ctrl+C stop input() and a model call
    signal.signal(signal.SIGINT, signal.default_int_handler)

    servers = [TIME_SERVER, os.getenv("WEATHER_SERVER_URL") or WEATHER_SERVER]

    clients, tool_registry = await create_tool_registry(servers)

    try:
        tools = [entry["tool"] for entry in tool_registry.values()]

        print("Available tools:")
        for tool in tools:
            print(tool.name)

        graph = build_graph(tools, tool_registry)

        user_request = input("\nYou: ").strip()

        if not user_request:
            return

        # Pauses before each tool to ask for approval. The answer node prints
        # the reply, and the graph returns its final state
        result = await run_graph(graph, create_graph_state(user_request), ask_human)

        print("\nFinal state:")
        pprint(result, sort_dicts=False)

    finally:
        await close_servers(clients)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
