"""An MCP server exposing the tool registry. Requires ``pip install 'dynome-agents[mcp]'``."""
from __future__ import annotations

import json

from .registry import Registry
from .tools import build_registry
from .workspace import ToolError, Workspace

INSTRUCTIONS = (
    "Tools for analysing and simulating molecular ensembles with dynome. All paths are relative "
    "to one workspace directory. Start with list_files and describe. Arrays are saved as .npy "
    "files under results/ and summarised in the reply. Units: nanometres, picoseconds, radians.")


def make_server(workspace: Workspace, registry: Registry | None = None):
    """Build the MCP server object for a workspace."""
    try:
        import mcp.types as types
        from mcp.server.lowlevel import Server
    except ImportError as exc:
        raise ImportError("the MCP server needs the MCP SDK: pip install 'dynome-agents[mcp]'") from exc
    registry = registry or build_registry()

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[
            types.Tool(name=t.name, description=t.description, input_schema=t.schema,
                       annotations=types.ToolAnnotations(read_only_hint=not t.changes_files))
            for t in registry.tools()])

    async def call_tool(ctx, params):
        import anyio
        try:
            # Tools block (file I/O, numerics, simulations): keep the event loop free.
            result = await anyio.to_thread.run_sync(
                lambda: registry.call(workspace, params.name, params.arguments or {}))
        except ToolError as exc:
            return types.CallToolResult(content=[types.TextContent(type="text", text=str(exc))],
                                        is_error=True)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result, indent=1, default=str))],
            structured_content=json.loads(json.dumps(result, default=str)))

    from . import __version__
    return Server("dynome", version=__version__, instructions=INSTRUCTIONS,
                  on_list_tools=list_tools, on_call_tool=call_tool)


def serve_stdio(workspace: Workspace) -> None:
    """Run the server over standard input and output until the client disconnects."""
    try:
        import anyio
        from mcp.server.stdio import stdio_server
    except ImportError as exc:
        raise ImportError("the MCP server needs the MCP SDK: pip install 'dynome-agents[mcp]'") from exc
    server = make_server(workspace)

    async def main():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    anyio.run(main)
