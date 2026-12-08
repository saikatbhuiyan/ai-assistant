"""
The project's MCP servers' tools as LangChain tools.

The lesson uses langchain-mcp-adapters, but every version of it needs the MCP
SDK 1, and fastmcp 4 needs the MCP SDK 2, so installing it would break the
project's MCP servers and clients. The project's own client already connects
to the servers and runs their tools, so each tool only needs a LangChain
wrapper: its name, description, and argument schema, all from the server.
"""

from langchain_core.tools import StructuredTool, ToolException

from mcp_tools.mcp_manager import run_tool


def to_langchain_tools(tool_registry) -> list[StructuredTool]:
    """One LangChain tool for each tool in a registry from create_tool_registry()."""

    return [as_langchain_tool(tool_registry, entry["tool"]) for entry in tool_registry.values()]


def as_langchain_tool(tool_registry, mcp_tool) -> StructuredTool:
    """A LangChain tool that runs mcp_tool on the server that offers it."""

    async def call(**arguments):
        try:
            return await run_tool(tool_registry, mcp_tool.name, arguments)
        except Exception as error:
            # A ToolException goes back to the model as the tool's result, so
            # it can try something else. Any other error would end the run
            raise ToolException(f"{type(error).__name__}: {error}") from error

    return StructuredTool(
        name=mcp_tool.name,
        description=mcp_tool.description or "",
        args_schema=mcp_tool.input_schema,
        coroutine=call,
        handle_tool_error=True,
    )
