"""Native XYZ reader and writer (coordinates in angstroms on disk)."""
from __future__ import annotations

import numpy as np

from ..core.elements import normalize_symbol
from ..core.ensemble import Ensemble
from ..core.topology import Topology


def read_xyz(path, top: Topology | None = None) -> Ensemble:
    frames, symbols = [], None
    with open(path) as fh:
        lines = fh.read().splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        rows = [ln.split() for ln in lines[i + 2:i + 2 + n]]
        if len(rows) != n or any(len(r) < 4 for r in rows):
            raise ValueError(f"truncated XYZ frame starting at line {i + 1} of {path}")
        if symbols is None:
            symbols = [normalize_symbol(r[0]) for r in rows]
        frames.append([[float(r[1]), float(r[2]), float(r[3])] for r in rows])
        i += n + 2
    if not frames:
        raise ValueError(f"no frames found in {path}")
    if top is None:
        n = len(symbols)
        top = Topology(symbols, symbols, np.zeros(n, dtype=int), ["MOL"], [1], [0], ["A"])
    return Ensemble(np.asarray(frames) / 10.0, top, time=np.arange(len(frames), dtype=float),
                    provenance={"source": "file", "format": "xyz", "path": str(path)})


def write_xyz(ens: Ensemble, path) -> None:
    xyz = ens.xyz.astype(np.float64) * 10.0
    with open(path, "w") as fh:
        for f in range(ens.n_frames):
            fh.write(f"{ens.n_atoms}\nframe {f}\n")
            for el, (x, y, z) in zip(ens.topology.atom_elements, xyz[f]):
                fh.write(f"{str(el) or 'X':<3s} {x:14.6f} {y:14.6f} {z:14.6f}\n")
