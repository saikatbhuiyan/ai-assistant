import asyncio
import os
import signal

from dotenv import load_dotenv
from openai import OpenAI

from executor import execute_action
from loop import run_agent_loop
from mcp_tools import TIME_SERVER, WEATHER_SERVER
from mcp_tools.mcp_manager import close_servers, create_tool_registry
from planner import planner

load_dotenv()

client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))


def format_answer(state) -> str:
    """Turns what the agent observed into a reply for the user."""

    prompt = f"""
The user asked:
{state["user_request"]}

Actions performed:
{state["actions"]}

Observations:
{state["observations"]}

Answer the user naturally.
Copy passwords, numbers and times exactly as they appear in the observations.
If an observation is an error, say what you couldn't get. Don't make it up.
Do not mention internal planning.
Do not mention state.
Do not mention tools.
"""
    response = client.chat.completions.create(
        model=os.getenv("MODEL") or "",
        messages=[{"role": "user", "content": prompt}],
    )

    return (
        response.choices[0].message.content or "The model returned an empty reply."
    )


async def main():

    if not os.getenv("MODEL"):
        raise SystemExit("Set MODEL in the .env file, for example MODEL=qwen3:4b")

    # asyncio's Ctrl+C handling can't interrupt input() or a model call.
    # Python's default raises KeyboardInterrupt there, so finally still runs
    signal.signal(signal.SIGINT, signal.default_int_handler)

    # A URL connects to a weather server that is already running over HTTP.
    # Otherwise the local script is started like the time server
    servers = [TIME_SERVER, os.getenv("WEATHER_SERVER_URL") or WEATHER_SERVER]

    clients, tool_registry = await create_tool_registry(servers)

    try:
        tools = [entry["tool"] for entry in tool_registry.values()]

        print("Available tools:")
        for tool in tools:
            print(tool.name)

        user_request = input("\nYou: ").strip()

        if not user_request:
            return

        state = await run_agent_loop(
            user_request,
            planner,
            execute_action,
            format_answer,
            tools,
            tool_registry,
        )

        print("\nAI:", state["final_answer"])

    finally:
        await close_servers(clients)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
