"""Dynome for AI agents: one typed tool registry behind a command line and an MCP server."""
__version__ = "0.1.0"

from .registry import Registry, Tool, validate
from .tools import build_registry
from .workspace import ToolError, Workspace

__all__ = ["Registry", "Tool", "ToolError", "Workspace", "build_registry", "validate"]
