import asyncio

from mcp_tools import TIME_SERVER, WEATHER_SERVER
from mcp_tools.mcp_manager import close_servers, create_tool_registry, run_tool


async def main():

    clients, tool_registry = await create_tool_registry([TIME_SERVER, WEATHER_SERVER])

    try:
        print("Available tools:\n")

        for tool_name in tool_registry:
            print(tool_name)

        # Only the tool is named; the registry picks the server
        result = await run_tool(tool_registry, "get_weather", {"city": "Delhi"})

        print("\nTool result:")
        print(result)

    finally:
        await close_servers(clients)


if __name__ == "__main__":
    asyncio.run(main())
