# dynome-view

See [dynome](../../README.md) ensembles: an interactive 3D viewer with linked plots, standard
figures, and exports to PyMOL, VMD and ChimeraX.

```bash
pip install "dynome-view[plots]"
```

## Interactive viewer

```python
import dynome as dn
import dynome_view as dv

ens = dn.load("traj.dynome")
ca = ens.topology.select("name CA")

dv.view(ens)                                              # displays in a notebook
dv.view(ens, values=dn.rmsd(ens, ens, 0, atom_indices=ca), value_label="RMSD (nm)")
dv.view(ens, scatter=tica_xy, scatter_labels=("tIC 1", "tIC 2"))    # click the map, see the frame
dv.view(ens, color=dn.rmsf(ens, ens, 0)).save("flexibility.html")   # colour by any per-atom
                                                                    # or per-residue number
```

- **Linked plot.** Give one number per frame (`values`) or two (`scatter`). Clicking a point
  shows that frame; the slider, the play button and the arrow keys move the marker.
- **Self-contained.** `save` writes one HTML file with the 3D engine and the coordinates
  inside it. It opens in any browser with no internet connection and can be emailed.
- **Kept small.** Long ensembles are thinned to at most 200 evenly spaced frames, fewer for
  large systems, so a page stays under about 25 MB. `frames=` picks exact frames and
  `selection=` shows part of the system.

The 3D engine is [3Dmol.js](https://3dmol.org) (BSD-3-Clause), bundled in the package.

## Figures

`plot_free_energy`, `plot_ramachandran`, `plot_contact_map`, `plot_timeseries` and
`plot_implied_timescales` return matplotlib figures. They use the ensemble's weights, so an
ensemble reweighted by an MSM gives equilibrium figures.

## Other programs

```python
dv.export(ens, "result", "pymol", color=dn.rmsf(ens, ens, 0))   # result.pdb + result.pml
dv.export(ens, "result", "vmd")                                  # result.pdb + result.tcl
dv.export(ens, "result", "chimerax")                             # result.pdb + result.cxc
```

Each writes a PDB file and a short script that loads and styles it: `pymol result.pml`,
`vmd -e result.tcl`, `chimerax result.cxc`.
