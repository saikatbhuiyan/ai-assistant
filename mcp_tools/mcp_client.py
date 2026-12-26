import os
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport

# Without a limit, a server that stops responding blocks the agent forever
TIMEOUT_SECONDS = 30


async def connect(server):
    """
    Connects to an MCP server, starting it first if it's a local script.

    Args:
        server (Path | str): A server script such as TIME_SERVER, or the URL of
            a server already running over HTTP.

    Returns:
        Client: The connected client, to pass to the other functions.
    """

    # A local server is started with only a few of our environment variables, and
    # TZ isn't one of them. In a container, the time server would then use UTC
    if isinstance(server, Path) and (time_zone := os.getenv("TZ")):
        server = PythonStdioTransport(server, env={"TZ": time_zone})

    # timeout limits each request; init_timeout limits connecting
    client = Client(server, timeout=TIMEOUT_SECONDS, init_timeout=TIMEOUT_SECONDS)
    await client.__aenter__()

    return client


async def disconnect(client):
    """
    Disconnects from the MCP server and stops it.
    """

    # close(), not __aexit__(): FastMCP keeps the server running after
    # __aexit__ so it can be reused, while close() also stops it
    await client.close()


async def discover_tools(client):
    """
    Asks the MCP server which tools it offers.

    Returns:
        list: The tools, each with a name and a description.
    """

    return await client.list_tools()


async def execute_tool(client, tool_name, arguments=None):
    """
    Runs a tool on the MCP server.

    Args:
        client (Client): The connected client.
        tool_name (str): The name of the tool to run.
        arguments (dict): The tool's arguments, for example {"length": 16}.

    Returns:
        The tool's result, for example 4 for roll_dice.
    """

    result = await client.call_tool(tool_name, arguments or {})

    return result.data
