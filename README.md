# Dynome

Analysis and simulation of molecular ensembles. Dynome is built to replace MDTraj as the
community default: existing MDTraj scripts keep working, and the same object holds conformations
from MD, generative emulators and structure predictors.

The name means the complete set of a molecule's motions, as "genome" means the complete set
of genes.

**Status: 0.1.0, the first milestone.** The core, native PDB/XYZ readers, the compatibility
layer and the analysis functions below are implemented and tested against MDTraj. The on-disk
store, GPU kernels and the plugins for prediction, emulation, simulation, kinetics, viewing and
agents are planned and not in this release.

## Install

```bash
pip install dynome              # core: needs only NumPy
pip install "dynome[formats]"   # adds XTC, DCD, HDF5, NetCDF and others through MDTraj
```

## Use

```python
import dynome as dn

ens = dn.load("protein.pdb")
ca = ens.topology.select("protein and name CA")
r = dn.rmsd(ens, ens, frame=0, atom_indices=ca)      # nm
phi_idx, phi = dn.compute_phi(ens)                    # radians
sasa = dn.shrake_rupley(ens, mode="residue")          # nm^2
```

### Moving from MDTraj

Change one line:

```python
import dynome.compat as md      # was: import mdtraj as md

t = md.load("traj.xtc", top="protein.pdb")
md.rmsd(t, t, 0)
md.compute_contacts(t, scheme="closest-heavy")
```

Covered so far: `load`, `load_pdb`, `load_frame`, `load_topology`, `join`, `Trajectory`,
`Topology`, the selection language, `rmsd`, `rmsf`, `compute_distances`,
`compute_displacements`, `compute_angles`, `compute_dihedrals`, `compute_phi`, `compute_psi`,
`compute_omega`, `compute_rg`, `compute_center_of_mass`, `compute_center_of_geometry`,
`compute_contacts`, `compute_neighbors` and `shrake_rupley`.

Not yet covered: secondary structure (`compute_dssp`), hydrogen-bond detection, NMR observables
and `compute_chi*`. Topologies read from PDB carry only `CONECT` bonds; standard residue bonds
are not generated yet.

Known differences from MDTraj, each pinned by a test:

- **Atom names** are kept as written in the file. MDTraj renames some by default; pass
  `standard_names=False` to MDTraj to get the same names.
- **`rmsf` with `atom_indices`** equals the RMSF of those atoms sliced out first. MDTraj's own
  two routes to that number disagree with each other.
- **`shrake_rupley`** treats frames independently. MDTraj's value for a frame can shift by
  about 0.1% depending on which frames are computed with it.

### Ensembles are more than trajectories

```python
ens = dn.Ensemble(xyz, topology,
                  time=None,                       # emulator samples have no time order
                  weights=w,                       # statistical weight per frame
                  annotations={"plddt": plddt},    # per-atom or per-residue arrays
                  provenance={"source": "emulator", "model": "..."})

ens.average(dn.compute_rg(ens))     # weighted ensemble average
ens.effective_sample_size           # Kish effective number of frames
ens.resample(1000, seed=0)          # unweighted draw by weight
ens.save("run.dyn.npz")             # keeps weights, annotations and provenance
```

### Plugins

Other packages add sources (things that make ensembles), analyses and sinks through the
`dynome.plugins` entry-point group. See `dynome/plugins.py` for the contract.

## Units

Nanometres, radians, picoseconds and degrees for unit-cell angles, as in MDTraj.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The suite compares every function with MDTraj on a 20-model NMR ensemble (PDB entry 2EQQ).

## Licence

MIT. Dynome contains no MDTraj source code; MDTraj is an optional dependency used for file
formats and as the reference in tests.
