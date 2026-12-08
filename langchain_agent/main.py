"""
The LangChain agent. It can search the notes in knowledge/ and, by default,
use the tools of the project's MCP time and weather servers. With --local, it
uses the tools in langchain_agent/tools.py instead of the servers'.
"""

import argparse
import asyncio
import os
import signal

from langchain_agent.agent import ask_agent, build_agent
from langchain_agent.mcp_adapter import to_langchain_tools
from langchain_agent.rag import create_search_knowledge
from langchain_agent.tools import LOCAL_TOOLS
from mcp_tools import TIME_SERVER, WEATHER_SERVER
from mcp_tools.mcp_manager import close_servers, create_tool_registry


def show(messages):
    """Prints each tool call and its result, then the final answer."""

    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"Tool call: {call['name']}({call['args']})")

        if message.type == "tool":
            print(f"Tool result: {message.content}")

    print(f"\nAgent: {messages[-1].content}")


async def answer(question, tools):

    # One list, wherever each tool comes from: the model chooses among them all
    tools = tools + [create_search_knowledge()]
    print("Tools:", ", ".join(tool.name for tool in tools))

    show(await ask_agent(build_agent(tools), question))


async def run(question, local):

    if local:
        await answer(question, LOCAL_TOOLS)
        return

    servers = [TIME_SERVER, os.getenv("WEATHER_SERVER_URL") or WEATHER_SERVER]
    clients, tool_registry = await create_tool_registry(servers)

    try:
        await answer(question, to_langchain_tools(tool_registry))
    finally:
        await close_servers(clients)


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local", action="store_true", help="use the local tools, not the MCP servers"
    )
    args = parser.parse_args()

    # As in runner.py: lets Ctrl+C stop input() and a model call
    signal.signal(signal.SIGINT, signal.default_int_handler)

    question = input("You: ").strip()

    if not question:
        return

    asyncio.run(run(question, args.local))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
