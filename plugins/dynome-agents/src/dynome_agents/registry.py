"""Tools: a name, a description, a JSON Schema for the arguments and a function."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .workspace import ToolError, Workspace

_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
          "array": list, "object": dict}


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    fn: Callable
    needs: str | None = None          # plugin this tool comes from, for error messages
    changes_files: bool = False       # writes something other than a results/ array

    def __call__(self, workspace: Workspace, arguments: dict | None = None) -> dict:
        args = validate(arguments or {}, self.schema, self.name)
        return self.fn(workspace, **args)


def _check(value, spec, where):
    kind = spec.get("type")
    if kind:
        ok = isinstance(value, _TYPES[kind]) and not (
            kind in ("integer", "number") and isinstance(value, bool))
        if not ok:
            raise ToolError(f"{where} must be of type {kind}, got {type(value).__name__} "
                            f"({value!r})")
    if "enum" in spec and value not in spec["enum"]:
        raise ToolError(f"{where} must be one of {spec['enum']}, got {value!r}")
    if "minimum" in spec and value < spec["minimum"]:
        raise ToolError(f"{where} must be at least {spec['minimum']}, got {value!r}")
    if "exclusiveMinimum" in spec and value <= spec["exclusiveMinimum"]:
        raise ToolError(f"{where} must be greater than {spec['exclusiveMinimum']}, got {value!r}")
    if kind == "array":
        if "minItems" in spec and len(value) < spec["minItems"]:
            raise ToolError(f"{where} needs at least {spec['minItems']} item(s)")
        if "maxItems" in spec and len(value) > spec["maxItems"]:
            raise ToolError(f"{where} takes at most {spec['maxItems']} item(s)")
        if "items" in spec and "type" in spec["items"]:
            for i, item in enumerate(value):
                _check(item, spec["items"], f"{where}[{i}]")


def validate(arguments: dict, schema: dict, tool: str) -> dict:
    """Check arguments against the tool's schema and fill in defaults."""
    if not isinstance(arguments, dict):
        raise ToolError(f"arguments for {tool} must be an object")
    props = schema.get("properties", {})
    unknown = sorted(set(arguments) - set(props))
    if unknown:
        raise ToolError(f"{tool} does not take {unknown}; its arguments are {sorted(props)}")
    missing = [k for k in schema.get("required", []) if k not in arguments]
    if missing:
        raise ToolError(f"{tool} needs {missing}")
    out = {}
    for name, spec in props.items():
        if name in arguments and arguments[name] is not None:
            _check(arguments[name], spec, f"{tool}.{name}")
            out[name] = arguments[name]
        elif "default" in spec:
            out[name] = spec["default"]
    return out


class Registry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool
        return tool

    def names(self) -> list:
        return sorted(self._tools)

    def tools(self) -> list:
        return [self._tools[n] for n in self.names()]

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(f"no tool named {name!r}; available: {', '.join(self.names())}") from None

    def call(self, workspace: Workspace, name: str, arguments: dict | None = None) -> dict:
        """Run a tool. Every failure the caller can act on comes back as a ToolError."""
        tool = self.get(name)
        try:
            return tool(workspace, arguments)
        except ToolError:
            raise
        except (ValueError, KeyError, IndexError, FileExistsError, FileNotFoundError,
                PermissionError, NotImplementedError, RuntimeError, ImportError) as exc:
            message = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
            raise ToolError(f"{name} failed: {message}") from exc
