#!/usr/bin/env python
"""A stand-in for the `bioemu2` command: same arguments and output files, made-up structures."""
import json
import os
import sys

import mdtraj as md
import numpy as np

args = sys.argv[1:]
if os.environ.get("FAKE_BIOEMU_FAIL"):
    print("torch.OutOfMemoryError: CUDA out of memory", file=sys.stderr)
    sys.exit(1)
assert args[0] == "sample-equilibrium", args
opt = {args[i]: args[i + 1] for i in range(1, len(args) - 1) if args[i].startswith("--")}
out = opt["--out"]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "args.json"), "w") as fh:
    json.dump(args, fh)
if os.environ.get("FAKE_BIOEMU_EMPTY"):
    sys.exit(0)
chains = []
for block in open(opt["--system"]).read().split("  - entity_type: ")[1:]:
    if block.startswith("protein"):
        ids = block.split("asym_ids: [")[1].split("]")[0].split(", ")
        seq = block.split("sequence: ")[1].split()[0]
        chains += [(c, seq) for c in ids]
three = {"A": "ALA", "G": "GLY", "S": "SER", "E": "GLU", "K": "LYS", "L": "LEU"}
n, rng = int(opt["--num-samples"]), np.random.default_rng(int(opt.get("--seed", 0)))
rows, base, serial = [], [], 0
for chain, seq in chains:
    for r, aa in enumerate(seq):
        for j, atom in enumerate(("N", "CA", "C", "O")):
            serial += 1
            x, y, z = r * 3.8 + j * 0.9, j * 0.7, len(base) % 3 * 0.1
            base.append((x, y, z))
            rows.append(f"ATOM {serial} {atom[0]} {atom} . {three.get(aa, 'ALA')} {chain} {r + 1} {x:.3f} {y:.3f} {z:.3f} 1")
head = ["data_fake", "loop_"] + ["_atom_site." + c for c in (
    "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_seq_id "
    "Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num").split()]
with open(os.path.join(out, "topology.cif"), "w") as fh:
    fh.write("\n".join(head + rows) + "\n#\n")
xyz = (np.asarray(base)[None] / 10.0 + rng.normal(0, 0.02, (n, len(base), 3))).astype(np.float32)
with md.formats.XTCTrajectoryFile(os.path.join(out, "samples.xtc"), "w") as fh:
    fh.write(xyz, time=np.arange(n, dtype=np.float32), step=np.arange(n))
status = ["passed"] * n
if os.environ.get("FAKE_BIOEMU_REJECT"):
    for k in os.environ["FAKE_BIOEMU_REJECT"].split(","):
        status[int(k)] = "rejected"
with open(os.path.join(out, "physicality.json"), "w") as fh:
    json.dump([{"frame": k, "status": s, "reason": None if s == "passed" else "clash"} for k, s in enumerate(status)], fh)
