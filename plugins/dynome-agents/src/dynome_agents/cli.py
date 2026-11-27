"""The ``dynome`` command.

    dynome tools                                  list the tools
    dynome describe protein.pdb                   run a tool (first argument is its main path)
    dynome rmsd traj.dynome --selection "name CA" --frame 0
    dynome call build_msm --json '{"path": "sim.dynome", "lag": 20}'
    dynome mcp --root ./project                   start the MCP server for agents

Results are printed as JSON. Exit status is 0 on success, 2 when the tool reports an error.
"""
from __future__ import annotations

import argparse
import json
import sys

from .tools import build_registry
from .workspace import ToolError, Workspace


def _positional(tool):
    """Required string arguments become positionals, in schema order."""
    props = tool.schema.get("properties", {})
    return [k for k in tool.schema.get("required", []) if props[k].get("type") == "string"]


def _add_tool_parser(sub, tool):
    p = sub.add_parser(tool.name, help=tool.description.split(".")[0] + ".",
                       description=tool.description)
    props = tool.schema.get("properties", {})
    positional = _positional(tool)
    for name in positional:
        p.add_argument(name, help=props[name].get("description", ""))
    for name, spec in props.items():
        if name in positional:
            continue
        flag = "--" + name.replace("_", "-")
        required = name in tool.schema.get("required", [])
        help_text = spec.get("description", "")
        if "default" in spec:
            help_text = (help_text + f" Default: {spec['default']}.").strip()
        kind = spec.get("type")
        if kind == "boolean":
            p.add_argument(flag, dest=name, action=argparse.BooleanOptionalAction, default=None,
                           help=help_text)
        elif kind in ("array", "object"):
            p.add_argument(flag, dest=name, type=_json_value(flag), required=required,
                           metavar="JSON", help=(help_text + " Given as JSON.").strip())
        else:
            caster = {"integer": int, "number": float}.get(kind, str)
            p.add_argument(flag, dest=name, type=caster, required=required,
                           choices=spec.get("enum"), help=help_text)
    p.set_defaults(_tool=tool.name)


def _json_value(flag):
    def parse(text):
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(f"{flag} needs JSON, e.g. '[[0, 5]]' ({exc})")
    return parse


def build_parser(registry):
    parser = argparse.ArgumentParser(
        prog="dynome", description="Analyse and simulate molecular ensembles with dynome.")
    parser.add_argument("--root", default=".", help="Workspace directory tools may read and "
                        "write in. Default: the current directory.")
    parser.add_argument("--max-steps", type=int, default=5_000_000,
                        help="Most simulation steps one call may request. Default: 5,000,000.")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.add_parser("tools", help="List the available tools.").add_argument(
        "--schemas", action="store_true", help="Print full argument schemas as JSON.")
    call = sub.add_parser("call", help="Run a tool with arguments given as JSON.")
    call.add_argument("tool")
    call.add_argument("--json", dest="arguments", default="{}", help="Arguments as a JSON object.")
    sub.add_parser("mcp", help="Start the MCP server on standard input/output.")
    for tool in registry.tools():
        _add_tool_parser(sub, tool)
    return parser


def main(argv=None) -> int:
    registry = build_registry()
    parser = build_parser(registry)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        workspace = Workspace(args.root, args.max_steps)
        if args.command == "tools":
            if args.schemas:
                print(json.dumps([{"name": t.name, "description": t.description,
                                   "input_schema": t.schema} for t in registry.tools()], indent=1))
            else:
                width = max(len(t.name) for t in registry.tools())
                for t in registry.tools():
                    print(f"{t.name:<{width}}  {t.description.split('. ')[0].rstrip('.')}.")
            return 0
        if args.command == "mcp":
            from .server import serve_stdio
            serve_stdio(workspace)
            return 0
        if args.command == "call":
            try:
                arguments = json.loads(args.arguments)
            except json.JSONDecodeError as exc:
                raise ToolError(f"--json is not valid JSON: {exc}")
            result = registry.call(workspace, args.tool, arguments)
        else:
            arguments = {k: v for k, v in vars(args).items()
                         if k not in ("root", "max_steps", "command", "_tool") and v is not None}
            result = registry.call(workspace, args._tool, arguments)
    except ToolError as exc:
        print(json.dumps({"error": str(exc)}, indent=1), file=sys.stderr)
        return 2
    except ImportError as exc:
        print(json.dumps({"error": str(exc)}, indent=1), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
