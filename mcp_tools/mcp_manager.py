from mcp_tools.mcp_client import connect, disconnect, discover_tools, execute_tool


async def create_tool_registry(servers):
    """
    Connects to every server and records which client owns which tool.

    Args:
        servers (list): The server scripts, for example [TIME_SERVER, WEATHER_SERVER].

    Returns:
        tuple: (clients, tool_registry). clients has one connected client per
        server, to pass to close_servers(). tool_registry maps each tool name
        to {"client": the client that runs it, "tool": its name, description
        and arguments}.

    Raises:
        ValueError: If two servers offer a tool with the same name.
    """

    clients = []
    tool_registry = {}

    try:
        for server in servers:
            client = await connect(server)
            clients.append(client)

            for tool in await discover_tools(client):
                # Overwriting would make the first server's tool unreachable
                if tool.name in tool_registry:
                    raise ValueError(f"Two servers offer a tool named {tool.name}")

                tool_registry[tool.name] = {"client": client, "tool": tool}

    except BaseException:
        # The caller never receives the clients, so only we can stop
        # the servers already started
        await close_servers(clients)
        raise

    return clients, tool_registry


async def close_servers(clients):
    """
    Disconnects from every server and stops it.
    """

    for client in clients:
        await disconnect(client)


async def run_tool(tool_registry, tool_name, arguments=None):
    """
    Runs a tool on whichever server offers it.

    Returns:
        The tool's result, for example "Sunny, 32°C" for get_weather in Delhi.

    Raises:
        ValueError: If no server offers the tool.
    """

    entry = tool_registry.get(tool_name)

    if entry is None:
        raise ValueError(f"Unknown tool: {tool_name}")

    return await execute_tool(entry["client"], tool_name, arguments)
