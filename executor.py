from mcp_tools.mcp_manager import run_tool


async def execute_action(action, state, tool_registry):
    """
    Runs the planner's action and returns what happened.

    Args:
        action (dict): For example {"tool": "get_weather", "arguments": {"city": "Delhi"}}.
        state (dict): The agent state. Not used yet.
        tool_registry (dict): From create_tool_registry().

    Returns:
        str: The observation: the tool's result as text.
    """

    # "or {}" also covers a planner that replies with "arguments": null
    result = await run_tool(
        tool_registry, action.get("tool"), action.get("arguments") or {}
    )

    # execute_tool() already unwraps the result, but it may be a number
    return str(result)
