#!/usr/bin/env python
"""A stand-in for the `boltz` command: same arguments, same output layout, made-up structures."""
import json
import os
import sys

import numpy as np

args = sys.argv[1:]
if os.environ.get("FAKE_BOLTZ_FAIL"):
    print("RuntimeError: CUDA out of memory", file=sys.stderr)
    sys.exit(1)
if os.environ.get("FAKE_BOLTZ_NO_CUEQ") and "--no_kernels" not in args:
    print("ModuleNotFoundError: No module named 'cuequivariance_torch'", file=sys.stderr)
    sys.exit(1)
assert args[0] == "predict", args
yaml_path = args[1]
opt = {args[i]: args[i + 1] for i in range(2, len(args) - 1) if args[i].startswith("--")}
with open(os.path.join(os.path.dirname(yaml_path), "fake_boltz_args.json"), "w") as fh:
    json.dump(args, fh)
name = os.path.splitext(os.path.basename(yaml_path))[0]
seqs = [l.split(":")[1].strip() for l in open(yaml_path) if l.strip().startswith("sequence:")]
three = {"A": "ALA", "G": "GLY", "S": "SER", "E": "GLU", "K": "LYS", "L": "LEU"}
out = os.path.join(opt["--out_dir"], f"boltz_results_{name}", "predictions", name)
os.makedirs(out, exist_ok=True)
if os.environ.get("FAKE_BOLTZ_EMPTY"):
    sys.exit(0)
ext = "cif" if opt.get("--output_format") == "mmcif" or os.environ.get("FAKE_BOLTZ_CIF") else "pdb"
rng = np.random.default_rng(int(opt.get("--seed", 0)))
n_res = sum(len(s) for s in seqs)
for k in range(int(opt["--diffusion_samples"])):
    lines, serial = [], 0
    for c, seq in enumerate(seqs):
        for r, aa in enumerate(seq):
            for j, atom in enumerate(("N", "CA", "C", "O")):
                serial += 1
                x, y, z = r * 3.8 + j * 0.9 + rng.normal(0, 0.2), c * 10.0 + j * 0.7, k * 0.5
                lines.append(f"ATOM  {serial:5d}  {atom:<3s} {three.get(aa, 'ALA')} {chr(65 + c)}{r + 1:4d}    "
                             f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 80.00           {atom[0]}")
        lines.append("TER")
    with open(os.path.join(out, f"{name}_model_{k}.{ext}"), "w") as fh:
        fh.write("\n".join(lines) + "\nEND\n")
    np.savez(os.path.join(out, f"plddt_{name}_model_{k}.npz"), plddt=np.linspace(0.5, 0.9, n_res) - 0.01 * k)
    with open(os.path.join(out, f"confidence_{name}_model_{k}.json"), "w") as fh:
        json.dump({"confidence_score": 0.9 - 0.05 * k, "ptm": 0.8, "iptm": 0.0 if len(seqs) == 1 else 0.7,
                   "complex_plddt": 0.7}, fh)
print("fake boltz done")
