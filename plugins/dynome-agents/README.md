# dynome-agents

[Dynome](../../README.md) for AI agents: one registry of typed tools, reachable from a command
line and from an MCP server.

```bash
pip install "dynome-agents[all]"     # tools + MCP server + kinetics + simulation + file formats
```

## Command line

```bash
dynome tools                                          # what is available
dynome describe protein.pdb
dynome rmsd traj.dynome --selection "protein and name CA"
dynome convert traj.xtc traj.dynome --top protein.pdb
dynome build_msm sim.dynome --lag 20 --n-metastable 3
dynome simulate protein.pdb run.dynome --n-steps 50000 --report-interval 500
dynome call contacts --json '{"path": "traj.dynome", "cutoff_nm": 0.5}'
```

Results are JSON on standard output. Errors are JSON on standard error with exit status 2.

## MCP server

```bash
dynome --root /path/to/project mcp
```

Register that command with any MCP client, for example in a Claude Code `.mcp.json`:

```json
{"mcpServers": {"dynome": {"command": "dynome", "args": ["--root", "/path/to/project", "mcp"]}}}
```

## How the tools behave

- **One workspace.** Tools read and write only inside `--root`. Paths that leave it, including
  through symbolic links, are refused.
- **Small replies.** Arrays are saved as `.npy` files under `results/` and the reply carries
  their shape, statistics and first values, so a reply stays small for any trajectory length.
- **Nothing overwritten silently.** Tools that write files refuse to replace an existing one
  unless `overwrite` is set, and never replace a directory that is not a dynome store.
- **A cap on compute.** One call may request at most `--max-steps` simulation steps (default
  5,000,000). The operator sets it; an agent cannot raise it.
- **Errors say what to do.** Bad arguments, unknown tools, empty selections and data that
  cannot support an analysis come back as a message the caller can act on.

`build_msm` appears when `dynome-kinetics` is installed; `simulate` and `adaptive_sampling`
when `dynome-sim` is. Simulation tools offer implicit solvent and vacuum.
