"""Hand an ensemble to PyMOL, VMD or ChimeraX: a PDB file plus a script that opens and styles it."""
from __future__ import annotations

import os

import numpy as np

from .viewer import ViewError, _per_atom

PROGRAMS = ("pymol", "vmd", "chimerax")
_EXT = {"pymol": ".pml", "vmd": ".tcl", "chimerax": ".cxc"}


def export(ens, prefix, program: str, color=None, frames=None, align: bool = True) -> dict:
    """Write ``<prefix>.pdb`` and a script for ``program`` that loads and styles it.

    ``color`` is an array with one number per atom or per residue (or the name of an
    annotation); it is written to the PDB temperature-factor column and the script colours by
    it. Open the result with ``pymol x.pml``, ``vmd -e x.tcl`` or ``chimerax x.cxc``.

    Returns the two paths written. Existing files with those names are replaced.
    """
    if program not in PROGRAMS:
        raise ViewError(f"program must be one of {PROGRAMS}, got {program!r}")
    if ens.n_frames == 0:
        raise ViewError("the ensemble has no frames")
    prefix = os.fspath(prefix)
    shown = ens[frames] if frames is not None else (ens.load() if getattr(ens, "is_lazy", False) else ens)
    bfactors, lo, hi = None, 0.0, 1.0
    if color is not None:
        if isinstance(color, str):
            if color not in ens.annotations:
                raise ViewError(f"{color!r} is not an annotation of this ensemble")
            color = ens.annotations[color]
        bfactors = _per_atom(ens, color, "color")
        if bfactors.min() < -99.99 or bfactors.max() > 999.99:
            raise ViewError("color values must lie between -99.99 and 999.99 to fit a PDB file; "
                            "rescale them first")
        lo, hi = float(bfactors.min()), float(bfactors.max())
        if hi <= lo:
            hi = lo + 1.0
    if align and shown.n_frames > 1 and shown.n_atoms >= 3:
        ca = shown.topology.select("name CA")
        shown = shown.copy()
        shown.superpose(shown, 0, atom_indices=ca if len(ca) >= 3 else None)
    pdb, script = prefix + ".pdb", prefix + _EXT[program]
    shown.save(pdb, bfactors=bfactors)
    name = os.path.basename(pdb)
    obj = "".join(c if c.isalnum() else "_" for c in os.path.basename(prefix)) or "ensemble"
    protein = len(shown.topology.select("name CA")) >= 4
    if program == "pymol":
        lines = [f"load {name}, {obj}", "hide everything",
                 f"show {'cartoon' if protein else 'sticks'}, {obj}"]
        if protein:
            lines.append(f"show sticks, {obj} and hetatm")
        lines.append(f"spectrum b, red_yellow_blue, {obj}, minimum={lo:g}, maximum={hi:g}"
                     if bfactors is not None else f"spectrum count, rainbow, {obj} and name CA"
                     if protein else f"util.cbag {obj}")
        lines += ["orient", "set all_states, 0", "mplay" if shown.n_frames > 1 else "zoom"]
    elif program == "vmd":
        rep = "NewCartoon" if protein else "Licorice"
        method = "Beta" if bfactors is not None else ("Index" if protein else "Name")
        lines = [f"mol new {{{name}}} type pdb waitfor all", "mol delrep 0 top",
                 f"mol representation {rep}", f"mol color {method}", "mol selection all",
                 "mol addrep top"]
        if bfactors is not None:
            lines.append(f"mol scaleminmax top 0 {lo:g} {hi:g}")
        lines += ["display resetview", "animate goto 0"]
    else:
        lines = [f"open {name} coordsets true" if shown.n_frames > 1 else f"open {name}",
                 "hide atoms", "show cartoons" if protein else "show atoms; style stick"]
        lines.append(f"color bfactor range {lo:g},{hi:g} palette red:yellow:blue"
                     if bfactors is not None else "rainbow" if protein else "color byhetero")
        lines += ["view"] + (["coordset #1 1,"] if shown.n_frames > 1 else [])
    with open(script, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return {"structure": pdb, "script": script, "n_frames": int(shown.n_frames),
            "color_range": [lo, hi] if bfactors is not None else None}
