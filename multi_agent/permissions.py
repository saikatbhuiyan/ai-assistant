"""
Which tools each agent may use.

The model only suggests a tool. The program decides whether it runs, so a
prompt, or text inside a document, can't give an agent a tool it isn't listed
for here. Anything not listed is refused.

The workers don't call tools yet, so nothing checks this table yet. The names
are the manager's worker names and the tools the project's MCP servers and
tools.py offer.
"""

TOOL_PERMISSIONS = {
    "research": frozenset({"get_weather", "get_current_time", "read_text_file"}),
    "coding": frozenset({"read_text_file"}),
    "review": frozenset({"read_text_file"}),
    # The manager only chooses the next worker, so it needs no tools
    "manager": frozenset(),
}


def is_tool_allowed(agent_name, tool_name) -> bool:
    """True if the agent may use the tool. An unknown agent may use none."""

    return tool_name in TOOL_PERMISSIONS.get(agent_name, frozenset())
